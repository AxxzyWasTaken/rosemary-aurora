//! On-disk SPIR-V cache for lazily emitted `PhysicalStorageBuffer64` kernels.
//!
//! Entries live under `<metal_translate::cache::directory()>/psb-spv/<xx>/<sha256>.psb-spv`
//! (automatically version-scoped by `CACHE_VERSION`, pruned alongside Metal 2
//! shader cache entries, and disabled whenever `ROSEMARY_SHADER_CACHE=0|off`).

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use super::spirv::PsbKernelArtifact;
use crate::sha256::{self, Sha256};
use crate::{CACHE_VERSION, FunctionConstantValues, TranslateError};

const PSB_CACHE_MAGIC: &[u8; 8] = b"RMPSBV03";

static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static WRITES: AtomicU64 = AtomicU64::new(0);
static ERRORS: AtomicU64 = AtomicU64::new(0);
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Counters for the on-disk PSB SPIR-V kernel cache.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PsbCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub writes: u64,
    pub errors: u64,
}

pub fn psb_cache_stats() -> PsbCacheStats {
    PsbCacheStats {
        hits: HITS.load(Ordering::Relaxed),
        misses: MISSES.load(Ordering::Relaxed),
        writes: WRITES.load(Ordering::Relaxed),
        errors: ERRORS.load(Ordering::Relaxed),
    }
}

pub(crate) fn cache_dir() -> Option<PathBuf> {
    crate::cache::directory().map(|dir| dir.join("psb-spv"))
}

pub(crate) fn compute_key(
    bc_digest: &[u8; 32],
    kernel_name: &str,
    constants: &FunctionConstantValues,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update_field(PSB_CACHE_MAGIC);
    h.update_field(CACHE_VERSION.as_bytes());
    h.update_field(bc_digest);
    h.update_field(kernel_name.as_bytes());
    h.update_field(&constants.fingerprint());
    h.finish()
}

fn entry_path(root: &Path, key: &[u8; 32]) -> PathBuf {
    let hex = sha256::hex(key);
    root.join(&hex[..2]).join(format!("{hex}.psb-spv"))
}

/// Fetch a cached [`PsbKernelArtifact`] from disk or invoke `emit` on a miss
/// and atomically persist the result.
pub(crate) fn get_or_emit(
    bc_digest: &[u8; 32],
    kernel_name: &str,
    constants: &FunctionConstantValues,
    emit: impl FnOnce() -> Result<PsbKernelArtifact, TranslateError>,
) -> Result<PsbKernelArtifact, TranslateError> {
    let Some(root) = cache_dir() else {
        return emit();
    };
    let key = compute_key(bc_digest, kernel_name, constants);
    let path = entry_path(&root, &key);
    if let Some(artifact) = read_entry(&path, &key) {
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(artifact);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    let artifact = emit()?;
    if write_entry(&path, &key, &artifact).is_some() {
        WRITES.fetch_add(1, Ordering::Relaxed);
    } else {
        ERRORS.fetch_add(1, Ordering::Relaxed);
    }
    Ok(artifact)
}

fn encode(key: &[u8; 32], artifact: &PsbKernelArtifact) -> Vec<u8> {
    let mut payload = Vec::with_capacity(16 + artifact.name.len() + artifact.words.len() * 4);
    let flags = u8::from(artifact.uses_workgroup_mem)
        | (u8::from(artifact.uses_bindless_textures) << 1)
        | (u8::from(artifact.uses_atomic_float_add) << 2)
        | (u8::from(artifact.uses_subgroups) << 3)
        | (u8::from(artifact.uses_ray_query) << 4);
    payload.push(flags);
    payload.extend_from_slice(&artifact.scratch_bytes.to_le_bytes());
    payload.extend_from_slice(&artifact.const_bytes.to_le_bytes());
    payload.extend_from_slice(&(artifact.name.len() as u32).to_le_bytes());
    payload.extend_from_slice(artifact.name.as_bytes());
    payload.extend_from_slice(&(artifact.words.len() as u32).to_le_bytes());
    for &w in &artifact.words {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    let digest = sha256::digest(&payload);

    let mut out = Vec::with_capacity(8 + 32 + 32 + payload.len());
    out.extend_from_slice(PSB_CACHE_MAGIC);
    out.extend_from_slice(key);
    out.extend_from_slice(&digest);
    out.extend_from_slice(&payload);
    out
}

fn decode(bytes: &[u8], expected_key: &[u8; 32]) -> Option<PsbKernelArtifact> {
    if bytes.len() < 8 + 32 + 32 + 17 {
        return None;
    }
    if &bytes[..8] != PSB_CACHE_MAGIC {
        return None;
    }
    if &bytes[8..40] != expected_key {
        return None;
    }
    let stored_digest = &bytes[40..72];
    let payload = &bytes[72..];
    if sha256::digest(payload) != stored_digest {
        return None;
    }

    let mut cur = 0usize;
    let take = |cur: &mut usize, n: usize| -> Option<&[u8]> {
        let end = cur.checked_add(n)?;
        let slice = payload.get(*cur..end)?;
        *cur = end;
        Some(slice)
    };
    let flags = take(&mut cur, 1)?[0];
    let scratch_bytes = u32::from_le_bytes(take(&mut cur, 4)?.try_into().ok()?);
    let const_bytes = u32::from_le_bytes(take(&mut cur, 4)?.try_into().ok()?);
    let name_len = u32::from_le_bytes(take(&mut cur, 4)?.try_into().ok()?) as usize;
    let name = std::str::from_utf8(take(&mut cur, name_len)?).ok()?.to_owned();
    let word_count = u32::from_le_bytes(take(&mut cur, 4)?.try_into().ok()?) as usize;
    let word_bytes = take(&mut cur, word_count.checked_mul(4)?)?;
    if cur != payload.len() {
        return None;
    }
    let words: Vec<u32> = word_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();

    Some(PsbKernelArtifact {
        name,
        words,
        uses_workgroup_mem: (flags & 1) != 0,
        uses_bindless_textures: (flags & 2) != 0,
        uses_atomic_float_add: (flags & 4) != 0,
        uses_subgroups: (flags & 8) != 0,
        uses_ray_query: (flags & 16) != 0,
        scratch_bytes,
        const_bytes,
    })
}

fn read_entry(path: &Path, key: &[u8; 32]) -> Option<PsbKernelArtifact> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(_) => {
            ERRORS.fetch_add(1, Ordering::Relaxed);
            return None;
        }
    };
    match decode(&bytes, key) {
        Some(a) => Some(a),
        None => {
            ERRORS.fetch_add(1, Ordering::Relaxed);
            None
        }
    }
}

fn write_entry(path: &Path, key: &[u8; 32], artifact: &PsbKernelArtifact) -> Option<()> {
    let dir = path.parent()?;
    fs::create_dir_all(dir).ok()?;
    let encoded = encode(key, artifact);
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{}.{seq}.tmp", std::process::id()));
    {
        let mut f = fs::File::create(&tmp).ok()?;
        if f.write_all(&encoded).is_err() {
            drop(f);
            let _ = fs::remove_file(&tmp);
            return None;
        }
    }
    if fs::rename(&tmp, path).is_err() {
        let _ = fs::remove_file(&tmp);
        return None;
    }
    Some(())
}
