mod codec;
mod store;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, RwLock, mpsc};

use crate::ir::{Access, ResourceKind, Stage};
use crate::sha256::{self, Sha256};
use crate::{
    AirInput, EntryArtifact, FunctionConstantInfo, FunctionConstantValues, FunctionReflection,
    MslTemplate, PassPipeline, RequiredFeatures, ResourceBinding, StageVariable, TargetProfile,
    TranslateError, TranslatedLibrary,
};
use codec::{decode, encode};
pub use store::flush;
use store::{entry_path, pending_entry, queue_entry, read_entry, root};

/// The SHA-256 of every file in this crate, as lowercase hexadecimal.
///
/// `build.rs` computes it and re-runs whenever any of those files changes.
pub const CACHE_VERSION: &str = env!("METAL_TRANSLATE_CACHE_VERSION");

/// The container magic, which changes when the entry encoding does.
const MAGIC: &[u8; 8] = b"RMMTLC03";

/// Directory to hold the cache, overriding the user's cache directory.
///
/// Set to `0`, `off` or the empty string to translate every library afresh.
const DIRECTORY_VARIABLE: &str = "ROSEMARY_SHADER_CACHE";

/// Set to keep the entries of every other build of this crate on disk.
const KEEP_VARIABLE: &str = "ROSEMARY_SHADER_CACHE_KEEP";

/// Which frontend produced an entry, so that two frontends given identical
/// bytes cannot collide.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Frontend {
    AirText,
    AirBitcode,
    Msl,
}

impl Frontend {
    fn tag(self) -> u8 {
        match self {
            Self::AirText => 0,
            Self::AirBitcode => 1,
            Self::Msl => 2,
        }
    }
}

/// What the cache did over the life of the process.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    /// Reads and writes which failed, or entries which did not decode. Every
    /// one of them is recoverable - the library is translated instead - and a
    /// count that climbs is the only sign a cache directory is unusable.
    pub errors: u64,
}

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);

/// The directory this build's entries live in, for a runtime which keeps
/// what it derives from them (a driver's compiled pipelines) beside them:
/// pruned with them, and disabled with them.
pub fn directory() -> Option<&'static Path> {
    root()
}

/// What the cache has done so far, for a runtime which reports counters.
pub fn stats() -> Stats {
    Stats {
        hits: HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        writes: WRITES.load(Ordering::Relaxed),
        errors: ERRORS.load(Ordering::Relaxed),
    }
}

/// [`crate::translate`] through the on-disk cache.
///
/// A cache which cannot be read or written is not an error: the library is
/// translated exactly as it would have been without one.
pub fn translate_cached(
    input: AirInput<'_>,
    target: &TargetProfile,
) -> Result<TranslatedLibrary, TranslateError> {
    translate_cached_with(input, target, PassPipeline::from_env())
}

/// [`crate::translate_with`] through the on-disk cache.
pub fn translate_cached_with(
    input: AirInput<'_>,
    target: &TargetProfile,
    passes: &PassPipeline,
) -> Result<TranslatedLibrary, TranslateError> {
    translate_specialized_cached(input, target, passes, &FunctionConstantValues::new())
}

/// [`crate::translate_specialized`] through the on-disk cache.
///
/// The values are part of the key, so each set of them a guest makes a
/// function with is an entry of its own.
pub fn translate_specialized_cached(
    input: AirInput<'_>,
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
) -> Result<TranslatedLibrary, TranslateError> {
    let (frontend, bytes) = match input {
        AirInput::Text(text) => (Frontend::AirText, text.as_bytes()),
        AirInput::Bitcode(bytes) => (Frontend::AirBitcode, bytes),
    };
    cached(frontend, bytes, target, passes, constants, || {
        crate::translate_specialized(input, target, passes, constants)
    })
}

/// [`crate::translate_msl`] through the on-disk cache.
pub fn translate_msl_cached(
    source: &str,
    target: &TargetProfile,
) -> Result<TranslatedLibrary, TranslateError> {
    translate_msl_cached_with(source, target, PassPipeline::from_env())
}

/// [`crate::translate_msl_with`] through the on-disk cache.
pub fn translate_msl_cached_with(
    source: &str,
    target: &TargetProfile,
    passes: &PassPipeline,
) -> Result<TranslatedLibrary, TranslateError> {
    translate_msl_cached_with_macros(source, &[], target, passes)
}

/// [`crate::translate_msl_with_macros`] through the on-disk cache. The
/// macros are part of the key: they change what the source says.
pub fn translate_msl_cached_with_macros(
    source: &str,
    macros: &[(String, String)],
    target: &TargetProfile,
    passes: &PassPipeline,
) -> Result<TranslatedLibrary, TranslateError> {
    translate_msl_specialized_cached(
        source,
        macros,
        target,
        passes,
        &FunctionConstantValues::new(),
    )
}

/// Cache source specialization using both macro definitions and constant values.
pub fn translate_msl_specialized_cached(
    source: &str,
    macros: &[(String, String)],
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
) -> Result<TranslatedLibrary, TranslateError> {
    msl_cached(root(), source, macros, target, passes, constants, || {
        crate::translate_msl_specialized(source, macros, target, passes, constants)
    })
}

/// Source retained so a library can specialize with new values. Its parsed
/// template is needed only when a variant misses the disk cache.
pub struct MslSource {
    source: String,
    macros: Vec<(String, String)>,
    /// Precomputed digest of `(macros, source)` so specialization lookups
    /// never re-hash the full MSL text.
    input_digest: [u8; 32],
    template: OnceLock<Result<MslTemplate, TranslateError>>,
}

impl MslSource {
    /// Load a library with its reflection, retaining source only if it can
    /// specialize. The existing cache entry is enough to do both.
    pub fn load_cached(
        source: &str,
        macros: &[(String, String)],
        target: &TargetProfile,
        passes: &PassPipeline,
    ) -> Result<(TranslatedLibrary, Option<Self>), TranslateError> {
        Self::load_in(root(), source, macros, target, passes)
    }

    fn load_in(
        root: Option<&Path>,
        source: &str,
        macros: &[(String, String)],
        target: &TargetProfile,
        passes: &PassPipeline,
    ) -> Result<(TranslatedLibrary, Option<Self>), TranslateError> {
        let input_digest = msl_input_digest(source, macros);
        let mut parsed = None;
        let library = match root {
            Some(root) => cached_digest_in(
                root,
                Frontend::Msl,
                &input_digest,
                target,
                passes,
                &FunctionConstantValues::new(),
                || {
                    let template = crate::compile_msl_template(source, macros)?;
                    let library = crate::translate_msl_template(&template, target, passes)?;
                    parsed = Some(template);
                    Ok(library)
                },
            )?,
            None => {
                let template = crate::compile_msl_template(source, macros)?;
                let library = crate::translate_msl_template(&template, target, passes)?;
                parsed = Some(template);
                library
            }
        };
        let retained = (!library.function_constants.is_empty()).then(|| Self {
            source: source.to_owned(),
            macros: macros.to_vec(),
            input_digest,
            template: parsed.map_or_else(OnceLock::new, |template| OnceLock::from(Ok(template))),
        });
        Ok((library, retained))
    }

    pub fn specialize_cached(
        &self,
        target: &TargetProfile,
        passes: &PassPipeline,
        constants: &FunctionConstantValues,
    ) -> Result<TranslatedLibrary, TranslateError> {
        self.specialize_in(root(), target, passes, constants)
    }

    fn specialize_in(
        &self,
        root: Option<&Path>,
        target: &TargetProfile,
        passes: &PassPipeline,
        constants: &FunctionConstantValues,
    ) -> Result<TranslatedLibrary, TranslateError> {
        let translate = || {
            let template = self
                .template
                .get_or_init(|| crate::compile_msl_template(&self.source, &self.macros))
                .as_ref()
                .map_err(Clone::clone)?;
            crate::translate_msl_template_specialized(template, target, passes, constants)
        };
        match root {
            Some(root) => cached_digest_in(
                root,
                Frontend::Msl,
                &self.input_digest,
                target,
                passes,
                constants,
                translate,
            ),
            None => translate(),
        }
    }
}

fn msl_cached(
    root: Option<&Path>,
    source: &str,
    macros: &[(String, String)],
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
    translate: impl FnOnce() -> Result<TranslatedLibrary, TranslateError>,
) -> Result<TranslatedLibrary, TranslateError> {
    let Some(root) = root else {
        return translate();
    };
    let input_digest = msl_input_digest(source, macros);
    cached_digest_in(
        root,
        Frontend::Msl,
        &input_digest,
        target,
        passes,
        constants,
        translate,
    )
}

/// Stream-hash `(macros, source)` without allocating a concatenated copy.
/// Count-prefixed framing ensures no source content can collide with any
/// macro list.
fn msl_input_digest(source: &str, macros: &[(String, String)]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(&(macros.len() as u64).to_le_bytes());
    for (name, value) in macros {
        hasher.update_field(name.as_bytes());
        hasher.update_field(value.as_bytes());
    }
    hasher.update_field(source.as_bytes());
    hasher.finish()
}

fn raw_input_digest(bytes: &[u8]) -> [u8; 32] {
    sha256::digest(bytes)
}

fn cached(
    frontend: Frontend,
    bytes: &[u8],
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
    translate: impl FnOnce() -> Result<TranslatedLibrary, TranslateError>,
) -> Result<TranslatedLibrary, TranslateError> {
    match root() {
        Some(root) => cached_in(root, frontend, bytes, target, passes, constants, translate),
        None => translate(),
    }
}

/// As [`cached`], against a named directory rather than the process-wide one.
///
/// `translate` must run exactly the `passes` the key is made from.
fn cached_in(
    root: &Path,
    frontend: Frontend,
    bytes: &[u8],
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
    translate: impl FnOnce() -> Result<TranslatedLibrary, TranslateError>,
) -> Result<TranslatedLibrary, TranslateError> {
    let input_digest = raw_input_digest(bytes);
    cached_digest_in(
        root,
        frontend,
        &input_digest,
        target,
        passes,
        constants,
        translate,
    )
}

/// Coalesces concurrent cold misses for the same `(path, key)` so parallel
/// shader compilation workers do not duplicate work for the same shader.
enum InFlightState {
    Pending,
    Finished(Result<Arc<TranslatedLibrary>, TranslateError>),
    /// Leader unwound before publishing a result; waiters retry independently.
    Abandoned,
}

struct InFlightEntry {
    state: Mutex<InFlightState>,
    done: Condvar,
}

type InFlightKey = (PathBuf, [u8; 32]);

fn in_flight_map() -> &'static Mutex<HashMap<InFlightKey, Arc<InFlightEntry>>> {
    static IN_FLIGHT: LazyLock<Mutex<HashMap<InFlightKey, Arc<InFlightEntry>>>> =
        LazyLock::new(|| Mutex::new(HashMap::new()));
    &IN_FLIGHT
}

/// Removes the in-flight entry and wakes waiters even if translation unwinds.
struct InFlightGuard {
    map_key: InFlightKey,
    entry: Arc<InFlightEntry>,
    completed: bool,
}

impl InFlightGuard {
    fn finish(mut self, result: Result<Arc<TranslatedLibrary>, TranslateError>) {
        // Remove from map first so future callers see the pending/disk entry
        // directly, then publish under `entry.state` and wake waiters. Never
        // nest `in_flight_map` and `entry.state`.
        in_flight_map()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&self.map_key);
        {
            let mut state = self
                .entry
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            *state = InFlightState::Finished(result);
        }
        self.completed = true;
        self.entry.done.notify_all();
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.completed {
            in_flight_map()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .remove(&self.map_key);
            // Publish `Abandoned` under `entry.state` so no waiter can miss
            // the notification between checking state and entering `wait()`.
            {
                let mut state = self
                    .entry
                    .state
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                *state = InFlightState::Abandoned;
            }
            self.entry.done.notify_all();
        }
    }
}

fn cached_digest_in(
    root: &Path,
    frontend: Frontend,
    input_digest: &[u8; 32],
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
    translate: impl FnOnce() -> Result<TranslatedLibrary, TranslateError>,
) -> Result<TranslatedLibrary, TranslateError> {
    let key = key_from_digest(frontend, input_digest, target, passes, constants);
    let path = entry_path(root, &key);

    // Check in-memory pending writes first (lock-free when nothing is queued)
    // to avoid a wasted disk read on recently translated shaders, then check
    // the persistent on-disk cache.
    if let Some(library) = pending_entry(&path, &key) {
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(library);
    }
    if let Some(library) = read_entry(&path, &key) {
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(library);
    }

    let map_key = (path.clone(), key);
    loop {
        let leader_or_waiter = {
            let mut map = in_flight_map()
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(existing) = map.get(&map_key) {
                Err(Arc::clone(existing))
            } else {
                // Claim leadership; pending/disk are rechecked below once the
                // map lock is released.
                let entry = Arc::new(InFlightEntry {
                    state: Mutex::new(InFlightState::Pending),
                    done: Condvar::new(),
                });
                map.insert(map_key.clone(), Arc::clone(&entry));
                Ok(entry)
            }
        };

        match leader_or_waiter {
            Err(existing) => {
                // Clone only the lightweight Arc/Error while holding the state
                // mutex, then deep-clone the library outside the lock.
                let outcome = {
                    let mut state = existing
                        .state
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    while matches!(*state, InFlightState::Pending) {
                        state = existing
                            .done
                            .wait(state)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    match &*state {
                        InFlightState::Finished(Ok(library)) => Some(Ok(Arc::clone(library))),
                        InFlightState::Finished(Err(error)) => Some(Err(error.clone())),
                        InFlightState::Abandoned => None,
                        InFlightState::Pending => unreachable!(),
                    }
                };
                match outcome {
                    Some(Ok(library)) => {
                        HITS.fetch_add(1, Ordering::Relaxed);
                        return Ok((*library).clone());
                    }
                    Some(Err(error)) => return Err(error),
                    // Leader panicked before publishing a result; retry.
                    None => continue,
                }
            }
            Ok(entry) => {
                let guard = InFlightGuard {
                    map_key,
                    entry,
                    completed: false,
                };
                // Re-check pending/disk once after acquiring leadership to close
                // the race with a just-finished writer.
                if let Some(library) = pending_entry(&path, &key) {
                    HITS.fetch_add(1, Ordering::Relaxed);
                    guard.finish(Ok(Arc::new(library.clone())));
                    return Ok(library);
                }
                if let Some(library) = read_entry(&path, &key) {
                    HITS.fetch_add(1, Ordering::Relaxed);
                    guard.finish(Ok(Arc::new(library.clone())));
                    return Ok(library);
                }
                MISSES.fetch_add(1, Ordering::Relaxed);

                match translate() {
                    Ok(library) => {
                        queue_entry(path, key, &library);
                        let shared = Arc::new(library);
                        guard.finish(Ok(Arc::clone(&shared)));
                        return Ok(Arc::try_unwrap(shared).unwrap_or_else(|arc| (*arc).clone()));
                    }
                    Err(error) => {
                        guard.finish(Err(error.clone()));
                        return Err(error);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
fn key(
    frontend: Frontend,
    bytes: &[u8],
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
) -> [u8; 32] {
    key_from_digest(
        frontend,
        &raw_input_digest(bytes),
        target,
        passes,
        constants,
    )
}

/// The key naming this input, this target, the IR passes the translation
/// runs, and this build of the translator.
///
/// The build covers what each pass does; the pipeline covers which of them a
/// process chose to run, which `ROSEMARY_METAL_PASSES` changes without a
/// rebuild. An entry made without a pass is not what a run with it emits.
fn key_from_digest(
    frontend: Frontend,
    input_digest: &[u8; 32],
    target: &TargetProfile,
    passes: &PassPipeline,
    constants: &FunctionConstantValues,
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update_field(MAGIC);
    hasher.update_field(CACHE_VERSION.as_bytes());
    hasher.update(&[frontend.tag()]);
    hasher.update_field(&encode_target(target));
    hasher.update_field(&passes.fingerprint());
    hasher.update_field(&constants.fingerprint());
    hasher.update_field(input_digest);
    hasher.finish()
}

/// The target profile as the key sees it.
///
/// Every field is included, because emission reads every field: a module
/// emitted for an adapter without `variablePointers` is not the module the
/// same source emits for one with it.
fn encode_target(target: &TargetProfile) -> [u8; 38] {
    let TargetProfile {
        vulkan_version,
        spirv_version,
        max_bound_descriptor_sets,
        shader,
        shader_int8,
        shader_int16,
        shader_int64,
        shader_float16,
        storage_buffer8_bit_access,
        uniform_and_storage_buffer8_bit_access,
        storage_push_constant8,
        storage_buffer16_bit_access,
        uniform_and_storage_buffer16_bit_access,
        storage_push_constant16,
        storage_input_output16,
        shader_image_gather_extended,
        shader_storage_image_multisample,
        image_cube_array,
        shader_storage_image_read_without_format,
        shader_storage_image_write_without_format,
        shader_clip_distance,
        shader_draw_parameters,
        sample_rate_shading,
        geometry_shader,
        multi_viewport,
        shader_output_viewport_index,
        demote_to_helper_invocation,
        group_non_uniform,
        image_1d,
        image_query,
        variable_pointers_storage_buffer,
        variable_pointers,
        fmix_is_metal_mix,
    } = target;

    let max_sets = max_bound_descriptor_sets.to_le_bytes();
    [
        vulkan_version.0,
        vulkan_version.1,
        spirv_version.0,
        spirv_version.1,
        max_sets[0],
        max_sets[1],
        max_sets[2],
        max_sets[3],
        u8::from(*shader),
        u8::from(*shader_int8),
        u8::from(*shader_int16),
        u8::from(*shader_int64),
        u8::from(*shader_float16),
        u8::from(*storage_buffer8_bit_access),
        u8::from(*uniform_and_storage_buffer8_bit_access),
        u8::from(*storage_push_constant8),
        u8::from(*storage_buffer16_bit_access),
        u8::from(*uniform_and_storage_buffer16_bit_access),
        u8::from(*storage_push_constant16),
        u8::from(*storage_input_output16),
        u8::from(*shader_image_gather_extended),
        u8::from(*shader_storage_image_multisample),
        u8::from(*image_cube_array),
        u8::from(*shader_storage_image_read_without_format),
        u8::from(*shader_storage_image_write_without_format),
        u8::from(*shader_clip_distance),
        u8::from(*shader_draw_parameters),
        u8::from(*sample_rate_shading),
        u8::from(*geometry_shader),
        u8::from(*multi_viewport),
        u8::from(*shader_output_viewport_index),
        u8::from(*demote_to_helper_invocation),
        u8::from(*group_non_uniform),
        u8::from(*image_1d),
        u8::from(*image_query),
        u8::from(*variable_pointers_storage_buffer),
        u8::from(*variable_pointers),
        u8::from(*fmix_is_metal_mix),
    ]
}

// The tags below are the file format rather than the IR, so each is written
// out: a variant added to the IR must be given a tag here, and reordering the
// IR must not silently reinterpret entries already on disk.
