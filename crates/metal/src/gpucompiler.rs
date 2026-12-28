//! Opt-in Apple `GPUCompiler.framework` (`libGPUCompilerImplLazy.dylib`)
//! MSL -> AIR fallback backend with content-addressed on-disk AIR/SPIR-V caching.
//!
//! # Architecture
//!
//! Rosemary keeps its fast native Rust MSL frontend ([`MslFrontend::FastRustMsl`])
//! as the zero-overhead primary compilation path for `-[MTLDevice newLibraryWithSource:options:error:]`.
//! When a shader uses Metal language features beyond the native Rust parser (or
//! when explicitly requested via `ROSEMARY_GPUCOMPILER=force`), the fallback
//! router consults:
//!
//! 1. [`MslFrontend::FastRustMsl`] — `metal_translate::MslSource` (zero overhead)
//! 2. [`MslFrontend::ClangMsl`] — Clang SPIR-64 -> `metal_translate::llvm_psb` (BDA compute)
//! 3. [`MslFrontend::AppleGpuCompiler`] — Apple `libGPUCompilerImplLazy.dylib`
//!    (MSL -> AIR bitcode -> `metal_translate::air` -> Vulkan SPIR-V)
//!
//! # Verified macOS 27.2 `GPUCompiler.framework` Layout
//!
//! Observed on a real macOS 27.2 system volume:
//! - Framework root: `/System/Library/PrivateFrameworks/GPUCompiler.framework`
//! - Active version symlink: `Versions/Current -> 32023`
//! - Primary lazy MSL compiler dylib:
//!   `Versions/Current/Libraries/libGPUCompilerImplLazy.dylib`
//!   (~76.87 MB universal Mach-O binary containing `x86_64`, `arm64e`, and
//!   `arm64e_x1` slices)
//! - Legacy OpenCL/LLVM CLI tools under `Versions/A/Libraries/`:
//!   `openclc`, `cl-llvm-link`, `cl-llvm-as`
//!
//! # ARM64 Mach-O / DSC Invocation Contract
//!
//! Because `libGPUCompilerImplLazy.dylib` is a Darwin Mach-O binary (universal
//! `x86_64`/`arm64e`/`arm64e_x1`), Linux hosts cannot `dlopen` it directly.
//! Instead, Rosemary's native ARM64 Mach-O / dyld shared cache (DSC) loader
//! maps the matching slice (`arm64e` / `arm64e_x1` on Apple Silicon, `x86_64`
//! under x86-64 emulation), resolves its `MTLCodeGenService` / compiler C-ABI
//! entry points (`MTLCodeGenServiceCreate`, `MTLCodeGenServiceBuildRequestWithSource`,
//! `MTLCodeGenServiceDestroy` / `MTLCompileFromSource` from the dylib's export
//! trie), and registers a [`GpuCompilerInvoker`] via [`register_macho_invoker`].
//!
//! Once invoked, the Apple frontend returns either a raw LLVM AIR bitcode
//! payload (`BC\xc0\xde`) or a MetalLib container (`MTLB`). That payload is:
//! 1. Stored in [`ShaderDiskCache`] keyed by
//!    `(msl_source_hash, compile_options_hash, compiler_backend, dylib_fingerprint)`.
//! 2. Passed directly into `metal_translate::translate_cached` (or
//!    `metallib_airs` -> `translate_cached`), which translates AIR -> Vulkan
//!    SPIR-V and persists the compiled SPIR-V in `metal_translate::cache`.
//!
//! On subsequent app launches, the warm disk cache supplies the AIR/SPIR-V in
//! microseconds without loading or executing `libGPUCompilerImplLazy.dylib`.

use std::ffi::OsString;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use sha2::{Digest, Sha256};

/// Environment variable controlling the Apple `GPUCompiler.framework` fallback:
/// `auto` (default), `off`, or `force`.
pub const ENV_POLICY: &str = "ROSEMARY_GPUCOMPILER";

/// Environment variable overriding the exact path to `libGPUCompilerImplLazy.dylib`.
pub const ENV_DYLIB_OVERRIDE: &str = "ROSEMARY_GPUCOMPILER_DYLIB";

/// Optional environment variable pointing to a mounted macOS system root.
pub const ENV_MACOS_SYSROOT: &str = "ROSEMARY_MACOS_SYSROOT";

/// Guest path of Apple's lazy MSL compiler library inside macOS.
pub const GUEST_GPUCOMPILER_DYLIB_PATH: &str =
    "/System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/Current/Libraries/libGPUCompilerImplLazy.dylib";

/// Relative path under a mounted macOS system root.
const RELATIVE_GPUCOMPILER_DYLIB_PATH: &str =
    "System/Library/PrivateFrameworks/GPUCompiler.framework/Versions/Current/Libraries/libGPUCompilerImplLazy.dylib";

/// Fallback relative path via the framework's top-level `Libraries` symlink.
const RELATIVE_GPUCOMPILER_DYLIB_SYMLINK_PATH: &str =
    "System/Library/PrivateFrameworks/GPUCompiler.framework/Libraries/libGPUCompilerImplLazy.dylib";

/// Well-known read-only macOS system root mount on Aurora Linux hosts.
const DEFAULT_MACOS_SYSROOT: &str = "/mnt/macos-sys-ro/root";

/// Subdirectory under `metal_translate::cache::directory()` storing cached AIR payloads.
const DISK_CACHE_SUBDIR: &str = "gpucompiler-air";

/// Self-verifying on-disk cache container magic (`RMGPUC01`).
const CACHE_MAGIC: &[u8; 8] = b"RMGPUC01";

/// Supported Mach-O / Fat (Universal) magic numbers in raw big/little-endian bytes.
const MACHO_MAGICS: [[u8; 4]; 6] = [
    0xFEED_FACF_u32.to_le_bytes(), // MH_MAGIC_64 (little-endian)
    0xFEED_FACF_u32.to_be_bytes(), // MH_CIGAM_64
    0xCAFE_BABE_u32.to_be_bytes(), // FAT_MAGIC (universal binary, big-endian)
    0xCAFE_BABE_u32.to_le_bytes(), // FAT_CIGAM
    0xCAFE_BABF_u32.to_be_bytes(), // FAT_MAGIC_64
    0xCAFE_BABF_u32.to_le_bytes(), // FAT_CIGAM_64
];

/// Compiler-backend policy parsed from [`ENV_POLICY`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GpuCompilerPolicy {
    /// Zero-overhead `FastRustMsl` primary path; fall back to `ClangMsl` (PSB)
    /// and then `AppleGpuCompiler` only when earlier frontends cannot compile
    /// the shader and the Apple dylib/invoker is available.
    #[default]
    Auto,
    /// Never probe or invoke `AppleGpuCompiler`.
    Off,
    /// Bypass `FastRustMsl`/`ClangMsl` and require `AppleGpuCompiler` directly
    /// (still benefiting from the on-disk AIR/SPIR-V shader cache).
    Force,
}

impl GpuCompilerPolicy {
    /// Parse a policy string from `ROSEMARY_GPUCOMPILER`.
    pub fn parse(value: Option<&str>) -> Self {
        let Some(raw) = value.map(str::trim) else {
            return Self::Auto;
        };
        if raw.eq_ignore_ascii_case("off")
            || raw == "0"
            || raw.eq_ignore_ascii_case("false")
            || raw.eq_ignore_ascii_case("disable")
        {
            Self::Off
        } else if raw.eq_ignore_ascii_case("force") || raw.eq_ignore_ascii_case("only") {
            Self::Force
        } else {
            Self::Auto
        }
    }

    /// Read the active policy from the process environment.
    pub fn from_env() -> Self {
        let value = std::env::var(ENV_POLICY).ok();
        Self::parse(value.as_deref())
    }
}

/// Ordered MSL compiler frontends in Rosemary's shader compilation pipeline.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum MslFrontend {
    /// Rosemary's native Rust MSL parser (`metal_translate::MslSource`).
    FastRustMsl,
    /// Clang SPIR-64 + LLVM 22 PhysicalStorageBuffer64 backend (`metal_translate::llvm_psb`).
    ClangMsl,
    /// Apple's `GPUCompiler.framework` (`libGPUCompilerImplLazy.dylib`) -> AIR -> SPIR-V.
    AppleGpuCompiler,
}

impl MslFrontend {
    /// Stable tag included in cache keys and diagnostics.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::FastRustMsl => "fast-rust-msl",
            Self::ClangMsl => "clang-msl",
            Self::AppleGpuCompiler => "apple-gpucompiler",
        }
    }
}

/// Deterministic fallback planner deciding which MSL frontends to attempt and
/// in what order.
pub struct FallbackRouter;

impl FallbackRouter {
    /// Compute the ordered list of frontends to try for one `newLibraryWithSource:` call.
    pub fn plan(
        policy: GpuCompilerPolicy,
        gpu_supports_bda: bool,
        gpucompiler_available: bool,
    ) -> Vec<MslFrontend> {
        match policy {
            GpuCompilerPolicy::Force => vec![MslFrontend::AppleGpuCompiler],
            GpuCompilerPolicy::Off => {
                let mut chain = vec![MslFrontend::FastRustMsl];
                if gpu_supports_bda {
                    chain.push(MslFrontend::ClangMsl);
                }
                chain
            }
            GpuCompilerPolicy::Auto => {
                let mut chain = vec![MslFrontend::FastRustMsl];
                if gpu_supports_bda {
                    chain.push(MslFrontend::ClangMsl);
                }
                if gpucompiler_available {
                    chain.push(MslFrontend::AppleGpuCompiler);
                }
                chain
            }
        }
    }
}

/// Immutable snapshot of `MTLCompileOptions` captured at library-creation time
/// so both cache hashing and async `completionHandler:` compilation see an
/// identical set of options.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CompileOptionsSnapshot {
    pub macros: Vec<(String, String)>,
    pub math_mode: Option<u64>,
    pub math_functions: Option<u64>,
    pub preserve_invariance: Option<bool>,
    pub language_version: Option<u64>,
    pub optimization_level: u64,
    pub library_type: u64,
}

impl CompileOptionsSnapshot {
    pub fn from_macros(macros: &[(String, String)]) -> Self {
        let mut sorted = macros.to_vec();
        sorted.sort();
        Self {
            macros: sorted,
            ..Self::default()
        }
    }

    pub(crate) fn from_compile_options(options: &crate::pipeline::CompileOptions) -> Self {
        let mut macros = options.macros.clone();
        macros.sort();
        Self {
            macros,
            math_mode: options.math_mode,
            math_functions: options.math_functions,
            preserve_invariance: options.preserve_invariance,
            language_version: options.language_version,
            optimization_level: options.optimization_level,
            library_type: options.library_type,
        }
    }

    /// SHA-256 digest covering every option that can affect generated AIR/SPIR-V.
    pub fn options_hash(&self) -> [u8; 32] {
        let mut sorted = self.macros.clone();
        sorted.sort();
        let mut hasher = Sha256::new();
        hasher.update(b"rosemary-mtl-compile-options-v1");
        hasher.update((sorted.len() as u64).to_le_bytes());
        for (k, v) in &sorted {
            hasher.update((k.len() as u64).to_le_bytes());
            hasher.update(k.as_bytes());
            hasher.update((v.len() as u64).to_le_bytes());
            hasher.update(v.as_bytes());
        }
        hash_opt_u64(&mut hasher, self.math_mode);
        hash_opt_u64(&mut hasher, self.math_functions);
        hash_opt_bool(&mut hasher, self.preserve_invariance);
        hash_opt_u64(&mut hasher, self.language_version);
        hasher.update(self.optimization_level.to_le_bytes());
        hasher.update(self.library_type.to_le_bytes());
        hasher.finalize().into()
    }
}

fn hash_opt_u64(hasher: &mut Sha256, value: Option<u64>) {
    match value {
        Some(v) => {
            hasher.update([1u8]);
            hasher.update(v.to_le_bytes());
        }
        None => hasher.update([0u8]),
    }
}

fn hash_opt_bool(hasher: &mut Sha256, value: Option<bool>) {
    match value {
        Some(v) => {
            hasher.update([1u8, u8::from(v)]);
        }
        None => hasher.update([0u8]),
    }
}

/// Discovered `libGPUCompilerImplLazy.dylib` metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DiscoveredDylib {
    pub path: PathBuf,
    pub byte_len: u64,
    pub is_universal_macho: bool,
    /// Stable cache fingerprint derived from path, file size, and mtime.
    pub fingerprint: [u8; 32],
}

/// Discover `libGPUCompilerImplLazy.dylib` from the active process environment.
pub fn discover_gpucompiler_dylib() -> Option<DiscoveredDylib> {
    let prefix_candidate = prefix::ns::existing_host_path(GUEST_GPUCOMPILER_DYLIB_PATH);
    discover_dylib_in(
        std::env::var_os(ENV_DYLIB_OVERRIDE),
        std::env::var_os(ENV_MACOS_SYSROOT),
        Some(prefix_candidate),
        Some(PathBuf::from(DEFAULT_MACOS_SYSROOT)),
    )
}

/// Testable dylib discovery with explicit search roots.
pub fn discover_dylib_in(
    explicit_dylib: Option<OsString>,
    macos_sysroot: Option<OsString>,
    prefix_host_path: Option<PathBuf>,
    default_sysroot: Option<PathBuf>,
) -> Option<DiscoveredDylib> {
    let mut candidates = Vec::new();
    if let Some(explicit) = explicit_dylib.filter(|v| !v.is_empty()) {
        candidates.push(PathBuf::from(explicit));
    }
    if let Some(sysroot) = macos_sysroot.filter(|v| !v.is_empty()) {
        let root = PathBuf::from(sysroot);
        candidates.push(root.join(RELATIVE_GPUCOMPILER_DYLIB_PATH));
        candidates.push(root.join(RELATIVE_GPUCOMPILER_DYLIB_SYMLINK_PATH));
    }
    if let Some(prefix_path) = prefix_host_path {
        candidates.push(prefix_path);
    }
    if let Some(default_root) = default_sysroot {
        candidates.push(default_root.join(RELATIVE_GPUCOMPILER_DYLIB_PATH));
        candidates.push(default_root.join(RELATIVE_GPUCOMPILER_DYLIB_SYMLINK_PATH));
    }
    candidates.into_iter().find_map(|path| probe_dylib(&path))
}

/// Verify that `path` exists, is a regular file, and begins with a Mach-O or
/// Fat/Universal Mach-O header.
pub fn probe_dylib(path: &Path) -> Option<DiscoveredDylib> {
    let meta = fs::metadata(path).ok()?;
    if !meta.is_file() || meta.len() < 4 {
        return None;
    }
    let mut file = fs::File::open(path).ok()?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).ok()?;
    if !MACHO_MAGICS.contains(&magic) {
        return None;
    }
    let is_universal_macho = matches!(
        magic,
        [0xCA, 0xFE, 0xBA, 0xBE]
            | [0xBE, 0xBA, 0xFE, 0xCA]
            | [0xCA, 0xFE, 0xBA, 0xBF]
            | [0xBF, 0xBA, 0xFE, 0xCA]
    );
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let mut hasher = Sha256::new();
    hasher.update(b"rosemary-gpucompiler-dylib-v1");
    hasher.update(path.as_os_str().as_encoded_bytes());
    hasher.update(meta.len().to_le_bytes());
    hasher.update(mtime_nanos.to_le_bytes());
    hasher.update(magic);
    Some(DiscoveredDylib {
        path: path.to_path_buf(),
        byte_len: meta.len(),
        is_universal_macho,
        fingerprint: hasher.finalize().into(),
    })
}

/// Content-addressed key for an on-disk AIR/SPIR-V shader cache entry.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct ShaderCacheKey {
    pub digest: [u8; 32],
}

impl ShaderCacheKey {
    /// Compute the cache key from `(msl_source_hash, compile_options_hash, compiler_backend)`.
    pub fn compute(
        msl_source: &str,
        options: &CompileOptionsSnapshot,
        backend: MslFrontend,
        dylib_fingerprint: Option<&[u8; 32]>,
    ) -> Self {
        let source_hash: [u8; 32] = Sha256::digest(msl_source.as_bytes()).into();
        let options_hash = options.options_hash();
        let mut hasher = Sha256::new();
        hasher.update(CACHE_MAGIC);
        hasher.update(metal_translate::CACHE_VERSION.as_bytes());
        hasher.update(source_hash);
        hasher.update(options_hash);
        hasher.update((backend.tag().len() as u64).to_le_bytes());
        hasher.update(backend.tag().as_bytes());
        match dylib_fingerprint {
            Some(fp) => {
                hasher.update([1u8]);
                hasher.update(fp);
            }
            None => hasher.update([0u8]),
        }
        Self {
            digest: hasher.finalize().into(),
        }
    }

    /// Lowercase hexadecimal representation of the 32-byte key.
    pub fn hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.digest {
            use std::fmt::Write;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }
}

/// Counters tracking on-disk fallback shader cache behavior.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct DiskCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub errors: u64,
}

/// Persistent content-addressed disk cache storing compiled AIR bitcode /
/// MetalLib payloads produced by fallback MSL frontends.
pub struct ShaderDiskCache {
    root: Option<PathBuf>,
    hits: AtomicU64,
    misses: AtomicU64,
    writes: AtomicU64,
    errors: AtomicU64,
}

impl ShaderDiskCache {
    /// Open a disk cache rooted at `root` (`None` disables persistence).
    pub fn new(root: Option<PathBuf>) -> Self {
        Self {
            root,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            writes: AtomicU64::new(0),
            errors: AtomicU64::new(0),
        }
    }

    /// Process-wide cache rooted alongside `metal_translate::cache::directory()`.
    pub fn global() -> &'static Self {
        static GLOBAL: OnceLock<ShaderDiskCache> = OnceLock::new();
        GLOBAL.get_or_init(|| {
            let root = metal_translate::cache::directory().map(|dir| dir.join(DISK_CACHE_SUBDIR));
            Self::new(root)
        })
    }

    pub fn stats(&self) -> DiskCacheStats {
        DiskCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            writes: self.writes.load(Ordering::Relaxed),
            errors: self.errors.load(Ordering::Relaxed),
        }
    }

    pub fn entry_path(&self, key: &ShaderCacheKey) -> Option<PathBuf> {
        let root = self.root.as_ref()?;
        let hex = key.hex();
        Some(root.join(&hex[..2]).join(format!("{hex}.air")))
    }

    /// Look up a cached AIR/MTLB payload and verify its integrity envelope.
    pub fn get(&self, key: &ShaderCacheKey) -> Option<Vec<u8>> {
        let path = self.entry_path(key)?;
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            Err(_) => {
                self.errors.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        match decode_cache_entry(&bytes, key) {
            Some(payload) => {
                self.hits.fetch_add(1, Ordering::Relaxed);
                Some(payload)
            }
            None => {
                self.errors.fetch_add(1, Ordering::Relaxed);
                None
            }
        }
    }

    /// Atomically persist an AIR/MTLB payload to disk under `key`.
    pub fn put(&self, key: &ShaderCacheKey, payload: &[u8]) -> bool {
        let Some(path) = self.entry_path(key) else {
            return false;
        };
        let Some(parent) = path.parent() else {
            return false;
        };
        if fs::create_dir_all(parent).is_err() {
            self.errors.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        let encoded = encode_cache_entry(key, payload);
        static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);
        let nonce = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(".tmp-{}-{nonce}.air", std::process::id()));
        if fs::write(&tmp, &encoded).is_err() {
            let _ = fs::remove_file(&tmp);
            self.errors.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        if fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
            self.errors.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        self.writes.fetch_add(1, Ordering::Relaxed);
        true
    }
}

fn encode_cache_entry(key: &ShaderCacheKey, payload: &[u8]) -> Vec<u8> {
    let payload_sha: [u8; 32] = Sha256::digest(payload).into();
    let mut out = Vec::with_capacity(8 + 32 + 8 + 32 + payload.len());
    out.extend_from_slice(CACHE_MAGIC);
    out.extend_from_slice(&key.digest);
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload_sha);
    out.extend_from_slice(payload);
    out
}

fn decode_cache_entry(bytes: &[u8], expected_key: &ShaderCacheKey) -> Option<Vec<u8>> {
    const HEADER_LEN: usize = 8 + 32 + 8 + 32;
    if bytes.len() < HEADER_LEN || &bytes[..8] != CACHE_MAGIC {
        return None;
    }
    if &bytes[8..40] != expected_key.digest.as_slice() {
        return None;
    }
    let len = u64::from_le_bytes(bytes[40..48].try_into().ok()?) as usize;
    let payload = bytes.get(HEADER_LEN..HEADER_LEN.checked_add(len)?)?;
    if HEADER_LEN + len != bytes.len() {
        return None;
    }
    let expected_sha = &bytes[48..80];
    let actual_sha: [u8; 32] = Sha256::digest(payload).into();
    if actual_sha.as_slice() != expected_sha {
        return None;
    }
    Some(payload.to_vec())
}

/// Request handed to Apple's `GPUCompiler.framework` Mach-O runtime invoker.
#[derive(Clone, Debug)]
pub struct AppleGpuCompilerRequest<'a> {
    pub dylib_path: &'a Path,
    pub source: &'a str,
    pub options: &'a CompileOptionsSnapshot,
    /// Target AIR triple (e.g. `air64-apple-macosx27.2.0`).
    pub target_triple: &'a str,
}

/// Compiled AIR payload returned by `libGPUCompilerImplLazy.dylib`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CompiledAirPayload {
    /// Raw LLVM bitcode module (`BC\xc0\xde`).
    RawBitcode(Vec<u8>),
    /// Packed Metal library container (`MTLB`).
    MetalLib(Vec<u8>),
}

impl CompiledAirPayload {
    /// Classify raw bytes returned by Apple's compiler or read from disk cache.
    pub fn classify(bytes: Vec<u8>) -> Result<Self, String> {
        if bytes.starts_with(b"MTLB") {
            Ok(Self::MetalLib(bytes))
        } else if bytes.starts_with(&[b'B', b'C', 0xC0, 0xDE]) {
            Ok(Self::RawBitcode(bytes))
        } else {
            Err(format!(
                "Apple GPUCompiler returned neither MTLB container nor LLVM bitcode ({} bytes)",
                bytes.len()
            ))
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        match self {
            Self::RawBitcode(b) | Self::MetalLib(b) => b,
        }
    }
}

/// Invocation contract implemented by Rosemary's ARM64 Mach-O / DSC loader once
/// `libGPUCompilerImplLazy.dylib` is mapped into the guest address space.
///
/// Expected Darwin C-ABI entry points inside `libGPUCompilerImplLazy.dylib`:
/// - `MTLCodeGenServiceCreate` / `MTLCodeGenServiceBuildRequestWithSource` /
///   `MTLCodeGenServiceDestroy` (or `MTLCompileFromSource`), receiving the UTF-8
///   MSL source, serialized `MTLCompileOptions` flags/macros, and target triple,
///   and returning a MetalLib (`MTLB`) or raw AIR bitcode (`BC\xc0\xde`) buffer.
pub trait GpuCompilerInvoker: Send + Sync {
    fn compile_msl_to_air(&self, request: &AppleGpuCompilerRequest<'_>) -> Result<Vec<u8>, String>;
}

static REGISTERED_INVOKER: RwLock<Option<Arc<dyn GpuCompilerInvoker>>> = RwLock::new(None);

/// Register the process-wide ARM64 Mach-O/DSC invoker for `libGPUCompilerImplLazy.dylib`.
pub fn register_macho_invoker(invoker: Arc<dyn GpuCompilerInvoker>) {
    *REGISTERED_INVOKER
        .write()
        .unwrap_or_else(|e| e.into_inner()) = Some(invoker);
}

fn current_invoker() -> Option<Arc<dyn GpuCompilerInvoker>> {
    REGISTERED_INVOKER
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Default macOS 27.2 AIR target triple used when invoking `GPUCompiler.framework`.
pub const DEFAULT_AIR_TARGET_TRIPLE: &str = "air64-apple-macosx27.2.0";

/// Returns `true` when `AppleGpuCompiler` has both a discovered Mach-O dylib
/// and a registered Mach-O/DSC invoker (so `Auto` policy can attempt it).
pub fn is_runtime_available() -> bool {
    current_invoker().is_some() && discover_gpucompiler_dylib().is_some()
}

/// Compile `source` through `invoker` with content-addressed on-disk caching.
///
/// Warm launches hit `cache` and return the cached AIR/MTLB payload in
/// microseconds without calling `invoker`.
pub fn compile_air_with_cache(
    cache: &ShaderDiskCache,
    dylib: &DiscoveredDylib,
    invoker: &dyn GpuCompilerInvoker,
    source: &str,
    options: &CompileOptionsSnapshot,
) -> Result<CompiledAirPayload, String> {
    let key = ShaderCacheKey::compute(
        source,
        options,
        MslFrontend::AppleGpuCompiler,
        Some(&dylib.fingerprint),
    );
    if let Some(cached) = cache.get(&key) {
        return CompiledAirPayload::classify(cached);
    }
    let request = AppleGpuCompilerRequest {
        dylib_path: &dylib.path,
        source,
        options,
        target_triple: DEFAULT_AIR_TARGET_TRIPLE,
    };
    let raw = invoker.compile_msl_to_air(&request)?;
    let payload = CompiledAirPayload::classify(raw)?;
    let _ = cache.put(&key, payload.as_bytes());
    Ok(payload)
}

/// Result of compiling MSL through Apple's `GPUCompiler.framework` and
/// translating its AIR/MTLB output to Vulkan SPIR-V.
pub struct TranslatedAppleLibrary {
    pub translated: metal_translate::TranslatedLibrary,
    pub modules: Vec<Vec<u8>>,
    pub entry_modules: Vec<usize>,
}

/// Attempt to compile `source` through the registered Apple `GPUCompiler.framework`
/// backend and translate the resulting AIR bitcode / MetalLib into a Vulkan
/// [`metal_translate::TranslatedLibrary`] via `metal_translate::air` (hitting
/// both the AIR disk cache and `metal_translate`'s SPIR-V disk cache on warm runs).
pub fn compile_msl_via_apple_gpucompiler(
    source: &str,
    options: &CompileOptionsSnapshot,
    target: &metal_translate::TargetProfile,
) -> Result<TranslatedAppleLibrary, String> {
    let dylib = discover_gpucompiler_dylib().ok_or_else(|| {
        format!(
            "Apple GPUCompiler.framework not found (checked {ENV_DYLIB_OVERRIDE}, {ENV_MACOS_SYSROOT}, prefix, and {DEFAULT_MACOS_SYSROOT})"
        )
    })?;
    let invoker = current_invoker().ok_or_else(|| {
        format!(
            "Apple GPUCompiler dylib found at {} ({} bytes), but no ARM64 Mach-O/DSC invoker is registered",
            dylib.path.display(),
            dylib.byte_len
        )
    })?;
    let payload = compile_air_with_cache(
        ShaderDiskCache::global(),
        &dylib,
        invoker.as_ref(),
        source,
        options,
    )?;
    translate_compiled_air(payload, target)
}

/// Flow an AIR bitcode or MetalLib payload from `libGPUCompilerImplLazy.dylib`
/// straight into `metal_translate::translate_cached` -> Vulkan SPIR-V.
pub fn translate_compiled_air(
    payload: CompiledAirPayload,
    target: &metal_translate::TargetProfile,
) -> Result<TranslatedAppleLibrary, String> {
    match payload {
        CompiledAirPayload::RawBitcode(bc) => {
            let translated = metal_translate::translate_cached(
                metal_translate::AirInput::Bitcode(&bc),
                target,
            )
            .map_err(|e| e.to_string())?;
            let entry_modules = vec![0; translated.entries.len()];
            Ok(TranslatedAppleLibrary {
                translated,
                modules: vec![bc],
                entry_modules,
            })
        }
        CompiledAirPayload::MetalLib(mtlb) => {
            let modules = metal_translate::metallib_airs(&mtlb).map_err(|e| e.to_string())?;
            let module_functions = metal_translate::metallib_module_functions(&mtlb).ok();
            let mut entries = Vec::new();
            let mut function_constants = Vec::new();
            let mut function_reflection = Vec::new();
            let mut rejected = Vec::new();
            let mut entry_modules = Vec::new();
            for (module_idx, air) in modules.iter().enumerate() {
                let translated = match metal_translate::translate_cached(
                    metal_translate::AirInput::Bitcode(air),
                    target,
                ) {
                    Ok(translated) => translated,
                    Err(error) => match module_functions.as_ref().map(|names| &names[module_idx]) {
                        Some(names) if !names.is_empty() => {
                            rejected.extend(names.iter().map(|name| {
                                metal_translate::RejectedEntry {
                                    name: name.clone(),
                                    reason: error.to_string(),
                                }
                            }));
                            continue;
                        }
                        _ => return Err(error.to_string()),
                    },
                };
                let offset = entries.len();
                function_reflection.extend(translated.function_reflection.into_iter().map(
                    |mut function| {
                        function.entry = function.entry.map(|entry| offset + entry);
                        function
                    },
                ));
                entry_modules.extend(std::iter::repeat_n(module_idx, translated.entries.len()));
                entries.extend(translated.entries);
                function_constants.extend(translated.function_constants);
                rejected.extend(translated.rejected);
            }
            let owned_modules = modules.into_iter().map(<[u8]>::to_vec).collect();
            Ok(TranslatedAppleLibrary {
                translated: metal_translate::TranslatedLibrary {
                    entries,
                    function_constants,
                    function_reflection,
                    rejected,
                },
                modules: owned_modules,
                entry_modules,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rosemary-gpucompiler-test-{label}-{}-{n}",
                std::process::id()
            ));
            fs::create_dir_all(&dir).expect("create temp test dir");
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    struct CountingInvoker {
        calls: AtomicUsize,
        payload: Vec<u8>,
    }

    impl GpuCompilerInvoker for CountingInvoker {
        fn compile_msl_to_air(
            &self,
            _request: &AppleGpuCompilerRequest<'_>,
        ) -> Result<Vec<u8>, String> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Ok(self.payload.clone())
        }
    }

    #[test]
    fn policy_parses_env_values() {
        assert_eq!(GpuCompilerPolicy::parse(None), GpuCompilerPolicy::Auto);
        assert_eq!(
            GpuCompilerPolicy::parse(Some("auto")),
            GpuCompilerPolicy::Auto
        );
        assert_eq!(
            GpuCompilerPolicy::parse(Some("AUTO")),
            GpuCompilerPolicy::Auto
        );
        assert_eq!(
            GpuCompilerPolicy::parse(Some("off")),
            GpuCompilerPolicy::Off
        );
        assert_eq!(GpuCompilerPolicy::parse(Some("0")), GpuCompilerPolicy::Off);
        assert_eq!(
            GpuCompilerPolicy::parse(Some("false")),
            GpuCompilerPolicy::Off
        );
        assert_eq!(
            GpuCompilerPolicy::parse(Some("force")),
            GpuCompilerPolicy::Force
        );
        assert_eq!(
            GpuCompilerPolicy::parse(Some("FORCE")),
            GpuCompilerPolicy::Force
        );
        assert_eq!(
            GpuCompilerPolicy::parse(Some("unknown")),
            GpuCompilerPolicy::Auto
        );
    }

    #[test]
    fn fallback_router_orders_frontends_by_policy_and_capabilities() {
        // Default Auto: FastRustMsl first, then ClangMsl (if BDA), then AppleGpuCompiler (if available).
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Auto, true, true),
            vec![
                MslFrontend::FastRustMsl,
                MslFrontend::ClangMsl,
                MslFrontend::AppleGpuCompiler,
            ]
        );
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Auto, false, true),
            vec![MslFrontend::FastRustMsl, MslFrontend::AppleGpuCompiler]
        );
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Auto, true, false),
            vec![MslFrontend::FastRustMsl, MslFrontend::ClangMsl]
        );
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Auto, false, false),
            vec![MslFrontend::FastRustMsl]
        );

        // Off never includes AppleGpuCompiler even if available.
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Off, true, true),
            vec![MslFrontend::FastRustMsl, MslFrontend::ClangMsl]
        );
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Off, false, true),
            vec![MslFrontend::FastRustMsl]
        );

        // Force selects AppleGpuCompiler directly.
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Force, true, true),
            vec![MslFrontend::AppleGpuCompiler]
        );
        assert_eq!(
            FallbackRouter::plan(GpuCompilerPolicy::Force, false, false),
            vec![MslFrontend::AppleGpuCompiler]
        );
    }

    #[test]
    fn cache_key_hashes_source_options_and_backend_deterministically() {
        let src_a = "kernel void k(device float* a [[buffer(0)]]) { a[0] = 1.0; }";
        let src_b = "kernel void k(device float* a [[buffer(0)]]) { a[0] = 2.0; }";

        // Macro order does not change the cache key.
        let opts_order_1 = CompileOptionsSnapshot {
            macros: vec![
                ("B".into(), "2".into()),
                ("A".into(), "1".into()),
            ],
            math_mode: Some(0),
            language_version: Some(3 << 16 | 2),
            ..CompileOptionsSnapshot::default()
        };
        let opts_order_2 = CompileOptionsSnapshot {
            macros: vec![
                ("A".into(), "1".into()),
                ("B".into(), "2".into()),
            ],
            math_mode: Some(0),
            language_version: Some(3 << 16 | 2),
            ..CompileOptionsSnapshot::default()
        };
        let fp_a = [0xAA; 32];
        let fp_b = [0xBB; 32];

        let k1 = ShaderCacheKey::compute(
            src_a,
            &opts_order_1,
            MslFrontend::AppleGpuCompiler,
            Some(&fp_a),
        );
        let k2 = ShaderCacheKey::compute(
            src_a,
            &opts_order_2,
            MslFrontend::AppleGpuCompiler,
            Some(&fp_a),
        );
        assert_eq!(k1, k2);
        assert_eq!(k1.hex().len(), 64);

        // Changing source, options, backend, or dylib fingerprint changes the key.
        let k_src = ShaderCacheKey::compute(
            src_b,
            &opts_order_1,
            MslFrontend::AppleGpuCompiler,
            Some(&fp_a),
        );
        assert_ne!(k1, k_src);

        let mut opts_diff = opts_order_1.clone();
        opts_diff.preserve_invariance = Some(true);
        let k_opt = ShaderCacheKey::compute(
            src_a,
            &opts_diff,
            MslFrontend::AppleGpuCompiler,
            Some(&fp_a),
        );
        assert_ne!(k1, k_opt);

        let k_backend =
            ShaderCacheKey::compute(src_a, &opts_order_1, MslFrontend::FastRustMsl, Some(&fp_a));
        assert_ne!(k1, k_backend);

        let k_fp = ShaderCacheKey::compute(
            src_a,
            &opts_order_1,
            MslFrontend::AppleGpuCompiler,
            Some(&fp_b),
        );
        assert_ne!(k1, k_fp);
    }

    #[test]
    fn disk_cache_round_trip_and_corruption_rejection() {
        let dir = TempDir::new("disk-cache");
        let cache = ShaderDiskCache::new(Some(dir.0.clone()));
        let opts = CompileOptionsSnapshot::from_macros(&[("USE_FAST".into(), "1".into())]);
        let key = ShaderCacheKey::compute(
            "fragment float4 fs() { return float4(1.0); }",
            &opts,
            MslFrontend::AppleGpuCompiler,
            None,
        );
        let payload = vec![b'B', b'C', 0xC0, 0xDE, 1, 2, 3, 4, 5, 6];

        // Cold miss -> write -> warm hit.
        assert_eq!(cache.get(&key), None);
        assert_eq!(cache.stats().misses, 1);
        assert!(cache.put(&key, &payload));
        assert_eq!(cache.stats().writes, 1);
        assert_eq!(cache.get(&key), Some(payload.clone()));
        assert_eq!(cache.stats().hits, 1);

        // Corrupting a byte inside the cached payload is detected via SHA-256.
        let entry_path = cache.entry_path(&key).unwrap();
        let mut damaged = fs::read(&entry_path).unwrap();
        let last = damaged.len() - 1;
        damaged[last] ^= 0xFF;
        fs::write(&entry_path, damaged).unwrap();
        assert_eq!(cache.get(&key), None);
        assert_eq!(cache.stats().errors, 1);
    }

    #[test]
    fn dylib_discovery_respects_override_sysroot_and_macho_header() {
        let dir = TempDir::new("discover");

        // Create a fake universal Mach-O dylib under a mock macOS sysroot.
        let sysroot_dylib = dir.0.join(RELATIVE_GPUCOMPILER_DYLIB_PATH);
        fs::create_dir_all(sysroot_dylib.parent().unwrap()).unwrap();
        fs::write(&sysroot_dylib, [0xCA, 0xFE, 0xBA, 0xBE, 0, 0, 0, 3]).unwrap();

        let found = discover_dylib_in(None, Some(dir.0.as_os_str().to_os_string()), None, None)
            .expect("should discover universal Mach-O in sysroot");
        assert_eq!(found.path, sysroot_dylib);
        assert!(found.is_universal_macho);
        assert_eq!(found.byte_len, 8);

        // Explicit override takes priority over sysroot.
        let override_dylib = dir.0.join("custom-libGPUCompilerImplLazy.dylib");
        fs::write(&override_dylib, [0xCF, 0xFA, 0xED, 0xFE, 0, 0, 0, 0]).unwrap();
        let overridden = discover_dylib_in(
            Some(override_dylib.as_os_str().to_os_string()),
            Some(dir.0.as_os_str().to_os_string()),
            None,
            None,
        )
        .expect("override dylib should win");
        assert_eq!(overridden.path, override_dylib);
        assert!(!overridden.is_universal_macho);

        // Non-Mach-O file is rejected cleanly.
        let bogus = dir.0.join("not-a-macho.dylib");
        fs::write(&bogus, b"ELF!not-macho").unwrap();
        assert!(probe_dylib(&bogus).is_none());
    }

    #[test]
    fn compile_air_with_cache_skips_invoker_on_warm_run() {
        let dir = TempDir::new("warm-cache");
        let cache = ShaderDiskCache::new(Some(dir.0.join("cache")));
        let dylib_path = dir.0.join("libGPUCompilerImplLazy.dylib");
        fs::write(&dylib_path, [0xCA, 0xFE, 0xBA, 0xBE, 0, 0, 0, 2]).unwrap();
        let dylib = probe_dylib(&dylib_path).unwrap();

        let bitcode = vec![b'B', b'C', 0xC0, 0xDE, 0x21, 0x0C, 0x00, 0x00];
        let invoker = CountingInvoker {
            calls: AtomicUsize::new(0),
            payload: bitcode.clone(),
        };
        let opts = CompileOptionsSnapshot::default();
        let src = "kernel void complex_shader() {}";

        // Cold run invokes backend once and populates disk cache.
        let first = compile_air_with_cache(&cache, &dylib, &invoker, src, &opts)
            .expect("cold compile succeeds");
        assert_eq!(first, CompiledAirPayload::RawBitcode(bitcode.clone()));
        assert_eq!(invoker.calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().writes, 1);

        // Warm run hits disk cache directly without invoking backend again.
        let second = compile_air_with_cache(&cache, &dylib, &invoker, src, &opts)
            .expect("warm compile hits disk cache");
        assert_eq!(second, CompiledAirPayload::RawBitcode(bitcode));
        assert_eq!(invoker.calls.load(Ordering::SeqCst), 1);
        assert_eq!(cache.stats().hits, 1);
    }
}
