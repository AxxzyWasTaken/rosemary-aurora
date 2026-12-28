//! Clang C++17 SPIR-64 frontend for Metal Shading Language sources.
//!
//! Preprocesses MSL into C++17, extracts the embedded `<metal_stdlib>` shim
//! headers into a content-hashed directory, invokes `clang++` to emit LLVM
//! bitcode for `spir64-unknown-unknown`, and caches the resulting `.bc` by
//! SHA-256 of `(source, macros, shim_version)`.

pub mod graphics;
pub mod preprocess;

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::sha256::{self, Sha256};
use crate::{Diagnostic, Phase, TranslateError};

const SHIM_METAL_STDLIB: &str = include_str!("shim/metal_stdlib");
const SHIM_METAL_ATOMIC: &str = include_str!("shim/metal_atomic");
const SHIM_METAL_PACK: &str = include_str!("shim/metal_pack");
const SHIM_METAL_RAYTRACING: &str = include_str!("shim/metal_raytracing");
const SHIM_SIMD_H: &str = include_str!("shim/simd/simd.h");
const SHIM_METAL_GRAPHICS: &str = include_str!("shim/metal_graphics");

/// Bump whenever preprocessing or Clang invocation flags change.
const FRONTEND_VERSION: &str = "rosemary-clang-msl-v6";
/// Separate version for the graphics MSL Clang frontend so compute bitcode
/// cache keys remain completely independent.
const GRAPHICS_FRONTEND_VERSION: &str = "rosemary-clang-msl-graphics-v3";

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn shim_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut h = Sha256::new();
        h.update_field(FRONTEND_VERSION.as_bytes());
        h.update_field(SHIM_METAL_STDLIB.as_bytes());
        h.update_field(SHIM_METAL_ATOMIC.as_bytes());
        h.update_field(SHIM_METAL_PACK.as_bytes());
        h.update_field(SHIM_METAL_RAYTRACING.as_bytes());
        h.update_field(SHIM_SIMD_H.as_bytes());
        sha256::hex(&h.finish())
    })
}

fn cache_base_dir() -> PathBuf {
    if let Some(dir) = crate::cache::directory() {
        return dir.join("clang_msl");
    }
    std::env::temp_dir().join("rosemary-clang-msl")
}

/// Ensure the embedded shim headers exist on disk in a content-hashed
/// directory and return its path.
pub fn ensure_shim_dir() -> Result<PathBuf, TranslateError> {
    let digest = shim_digest();
    let dir = cache_base_dir().join(format!("shim-{}", &digest[..16]));
    let simd_dir = dir.join("simd");
    fs::create_dir_all(&simd_dir).map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("cannot create clang_msl shim dir {}: {e}", dir.display()),
        ))
    })?;

    let files: &[(&str, &str)] = &[
        ("metal_stdlib", SHIM_METAL_STDLIB),
        ("metal_atomic", SHIM_METAL_ATOMIC),
        ("metal_pack", SHIM_METAL_PACK),
        ("metal_raytracing", SHIM_METAL_RAYTRACING),
        ("simd/simd.h", SHIM_SIMD_H),
    ];
    for (rel, contents) in files {
        let path = dir.join(rel);
        let needs_write = match fs::read(&path) {
            Ok(existing) => existing.as_slice() != contents.as_bytes(),
            Err(_) => true,
        };
        if needs_write {
            write_atomic(&path, contents.as_bytes()).map_err(|e| {
                TranslateError::one(Diagnostic::new(
                    Phase::AirContainer,
                    format!("cannot write shim header {}: {e}", path.display()),
                ))
            })?;
        }
    }
    Ok(dir)
}

fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp = path.with_extension(format!("tmp.{pid}.{seq}"));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_data()?;
    }
    fs::rename(&tmp, path)
}

/// Locate a usable `clang++` binary.
///
/// Search order:
/// 1. `ROSEMARY_CLANG` environment variable
/// 2. `clang++-22` on `PATH`
/// 3. `$HOME/aurora/toolchain/llvm-22.1.8/bin/clang++`
/// 4. `clang++` on `PATH`
pub fn find_clang() -> Result<PathBuf, TranslateError> {
    if let Ok(env_path) = std::env::var("ROSEMARY_CLANG") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            let p = PathBuf::from(trimmed);
            if p.is_file() || which_in_path(trimmed).is_some() {
                return Ok(p);
            }
            return Err(TranslateError::one(Diagnostic::new(
                Phase::AirContainer,
                format!("ROSEMARY_CLANG points to missing binary: {trimmed}"),
            )));
        }
    }

    if let Some(p) = which_in_path("clang++-22") {
        return Ok(p);
    }

    if let Ok(home) = std::env::var("HOME") {
        let candidate = PathBuf::from(home).join("aurora/toolchain/llvm-22.1.8/bin/clang++");
        if candidate.is_file() {
            return Ok(candidate);
        }
    }

    if let Some(p) = which_in_path("clang++") {
        return Ok(p);
    }

    Err(TranslateError::one(Diagnostic::new(
        Phase::AirContainer,
        "could not locate clang++ (tried ROSEMARY_CLANG, clang++-22, ~/aurora/toolchain/llvm-22.1.8/bin/clang++, clang++)",
    )))
}

fn which_in_path(name: &str) -> Option<PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn bc_cache_key(clang: &Path, source: &str, macros: &[(String, String)]) -> String {
    let mut h = Sha256::new();
    h.update_field(FRONTEND_VERSION.as_bytes());
    h.update_field(shim_digest().as_bytes());
    h.update_field(clang.to_string_lossy().as_bytes());
    h.update(&(macros.len() as u64).to_le_bytes());
    for (k, v) in macros {
        h.update_field(k.as_bytes());
        h.update_field(v.as_bytes());
    }
    h.update_field(source.as_bytes());
    sha256::hex(&h.finish())
}

/// Compile Metal Shading Language source to LLVM bitcode targeting
/// `spir64-unknown-unknown` using Clang in C++17 mode with the embedded
/// `<metal_stdlib>` shims.
///
/// Preserves IEEE `isfinite` / NaN semantics (never passes `-ffast-math` or
/// `-ffinite-math-only`). Caches compiled bitcode on disk by SHA-256 of
/// `(source, macros, shim_version)`.
pub fn compile_msl_to_bc(
    source: &str,
    macros: &[(String, String)],
) -> Result<Vec<u8>, TranslateError> {
    let clang = find_clang()?;
    let shim_dir = ensure_shim_dir()?;

    let key = bc_cache_key(&clang, source, macros);
    let bc_cache_dir = cache_base_dir().join("bc");
    let bc_cache_path = bc_cache_dir.join(format!("{key}.bc"));
    if let Ok(cached) = fs::read(&bc_cache_path)
        && cached.starts_with(&[b'B', b'C', 0xc0, 0xde])
    {
        return Ok(cached);
    }

    let preprocessed = preprocess::preprocess_msl(source);

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let scratch_dir = cache_base_dir().join("tmp");
    fs::create_dir_all(&scratch_dir).map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("cannot create clang_msl tmp dir: {e}"),
        ))
    })?;
    let out_bc = scratch_dir.join(format!("out-{pid}-{seq}.bc"));

    let mut cmd = Command::new(&clang);
    cmd.args([
        "-x",
        "c++",
        "-std=c++17",
        "--target=spir64-unknown-unknown",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-vectorize",
        "-fno-slp-vectorize",
        "-fno-builtin",
        "-ffp-contract=fast",
        "-fno-signed-zeros",
        "-fno-trapping-math",
        "-O2",
        "-emit-llvm",
        "-c",
        "-Wno-unknown-attributes",
        "-Wno-ignored-attributes",
        "-Wno-gnu-anonymous-struct",
        "-Wno-nested-anon-types",
        "-I",
    ]);
    cmd.arg(&shim_dir);
    for (k, v) in macros {
        if v.is_empty() {
            cmd.arg(format!("-D{k}"));
        } else {
            cmd.arg(format!("-D{k}={v}"));
        }
    }
    cmd.arg("-");
    cmd.arg("-o");
    cmd.arg(&out_bc);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("failed to invoke {}: {e}", clang.display()),
        ))
    })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(preprocessed.as_bytes()).map_err(|e| {
            TranslateError::one(Diagnostic::new(
                Phase::AirContainer,
                format!("failed writing preprocessed MSL to clang stdin: {e}"),
            ))
        })?;
    }

    let output = child.wait_with_output().map_err(|e| {
        let _ = fs::remove_file(&out_bc);
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("failed waiting on clang: {e}"),
        ))
    })?;

    if !output.status.success() {
        let _ = fs::remove_file(&out_bc);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let truncated: String = stderr.chars().take(4000).collect();
        return Err(TranslateError::one(Diagnostic::new(
            Phase::AirSyntax,
            format!("clang++ failed (status {}):\n{truncated}", output.status),
        )));
    }

    let bc_bytes = fs::read(&out_bc).map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("cannot read compiled bitcode {}: {e}", out_bc.display()),
        ))
    })?;
    let _ = fs::remove_file(&out_bc);

    if !bc_bytes.starts_with(&[b'B', b'C', 0xc0, 0xde]) {
        return Err(TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            "clang++ output does not start with LLVM bitcode magic",
        )));
    }

    if fs::create_dir_all(&bc_cache_dir).is_ok() {
        let _ = write_atomic(&bc_cache_path, &bc_bytes);
    }

    Ok(bc_bytes)
}

fn graphics_shim_digest() -> &'static str {
    static DIGEST: OnceLock<String> = OnceLock::new();
    DIGEST.get_or_init(|| {
        let mut h = Sha256::new();
        h.update_field(GRAPHICS_FRONTEND_VERSION.as_bytes());
        h.update_field(SHIM_METAL_GRAPHICS.as_bytes());
        sha256::hex(&h.finish())
    })
}

/// Ensure the embedded graphics MSL shim header exists on disk in a
/// content-hashed directory and return its path.
pub fn ensure_graphics_shim_dir() -> Result<PathBuf, TranslateError> {
    let digest = graphics_shim_digest();
    let dir = cache_base_dir().join(format!("shim-gfx-{}", &digest[..16]));
    let simd_dir = dir.join("simd");
    fs::create_dir_all(&simd_dir).map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("cannot create clang_msl graphics shim dir {}: {e}", dir.display()),
        ))
    })?;

    let stub_stdlib = "#pragma once\n#include \"metal_graphics\"\n";
    let stub_empty = "#pragma once\n";
    let files: &[(&str, &str)] = &[
        ("metal_graphics", SHIM_METAL_GRAPHICS),
        ("metal_stdlib", stub_stdlib),
        ("metal_atomic", stub_empty),
        ("metal_pack", stub_empty),
        ("metal_math", stub_empty),
        ("metal_matrix", stub_empty),
        ("metal_texture", stub_empty),
        ("simd/simd.h", stub_empty),
    ];
    for (rel, contents) in files {
        let path = dir.join(rel);
        let needs_write = match fs::read(&path) {
            Ok(existing) => existing.as_slice() != contents.as_bytes(),
            Err(_) => true,
        };
        if needs_write {
            write_atomic(&path, contents.as_bytes()).map_err(|e| {
                TranslateError::one(Diagnostic::new(
                    Phase::AirContainer,
                    format!("cannot write graphics shim header {}: {e}", path.display()),
                ))
            })?;
        }
    }
    Ok(dir)
}

fn graphics_bc_cache_key(clang: &Path, prepared_source: &str, macros: &[(String, String)]) -> String {
    let mut h = Sha256::new();
    h.update_field(GRAPHICS_FRONTEND_VERSION.as_bytes());
    h.update_field(graphics_shim_digest().as_bytes());
    h.update_field(clang.to_string_lossy().as_bytes());
    h.update(&(macros.len() as u64).to_le_bytes());
    for (k, v) in macros {
        h.update_field(k.as_bytes());
        h.update_field(v.as_bytes());
    }
    h.update_field(prepared_source.as_bytes());
    sha256::hex(&h.finish())
}

/// Compile already-prepared graphics MSL (with `extern "C"` entry wrappers)
/// to LLVM bitcode targeting `spir64-unknown-unknown` using Clang in C++17
/// mode with `-include metal_graphics`.
pub fn compile_msl_graphics_to_bc(
    prepared_source: &str,
    macros: &[(String, String)],
) -> Result<Vec<u8>, TranslateError> {
    let clang = find_clang()?;
    let shim_dir = ensure_graphics_shim_dir()?;

    let key = graphics_bc_cache_key(&clang, prepared_source, macros);
    let bc_cache_dir = cache_base_dir().join("bc");
    let bc_cache_path = bc_cache_dir.join(format!("gfx-{key}.bc"));
    if let Ok(cached) = fs::read(&bc_cache_path)
        && cached.starts_with(&[b'B', b'C', 0xc0, 0xde])
    {
        return Ok(cached);
    }

    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let scratch_dir = cache_base_dir().join("tmp");
    fs::create_dir_all(&scratch_dir).map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("cannot create clang_msl tmp dir: {e}"),
        ))
    })?;
    let out_bc = scratch_dir.join(format!("gfx-{pid}-{seq}.bc"));
    let graphics_header = shim_dir.join("metal_graphics");

    let mut cmd = Command::new(&clang);
    cmd.args([
        "-x",
        "c++",
        "-std=c++17",
        "--target=spir64-unknown-unknown",
        "-fno-exceptions",
        "-fno-rtti",
        "-fno-vectorize",
        "-fno-slp-vectorize",
        "-fno-builtin",
        "-ffp-contract=fast",
        "-fno-signed-zeros",
        "-fno-trapping-math",
        "-O2",
        "-ftrivial-auto-var-init=zero",
        "-mllvm",
        "-inline-threshold=100000",
        "-emit-llvm",
        "-c",
        "-Wno-unknown-attributes",
        "-Wno-ignored-attributes",
        "-Wno-gnu-anonymous-struct",
        "-Wno-nested-anon-types",
        "-Wno-c++11-narrowing",
        "-include",
    ]);
    cmd.arg(&graphics_header);
    cmd.arg("-I");
    cmd.arg(&shim_dir);
    for (k, v) in macros {
        if v.is_empty() {
            cmd.arg(format!("-D{k}"));
        } else {
            cmd.arg(format!("-D{k}={v}"));
        }
    }
    cmd.arg("-");
    cmd.arg("-o");
    cmd.arg(&out_bc);
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("failed to invoke {}: {e}", clang.display()),
        ))
    })?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(prepared_source.as_bytes()).map_err(|e| {
            TranslateError::one(Diagnostic::new(
                Phase::AirContainer,
                format!("failed writing graphics MSL to clang stdin: {e}"),
            ))
        })?;
    }

    let output = child.wait_with_output().map_err(|e| {
        let _ = fs::remove_file(&out_bc);
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("failed waiting on clang: {e}"),
        ))
    })?;

    if !output.status.success() {
        let _ = fs::remove_file(&out_bc);
        let stderr = String::from_utf8_lossy(&output.stderr);
        let truncated: String = stderr.chars().take(4000).collect();
        return Err(TranslateError::one(Diagnostic::new(
            Phase::AirSyntax,
            format!("clang++ graphics failed (status {}):\n{truncated}", output.status),
        )));
    }

    let bc_bytes = fs::read(&out_bc).map_err(|e| {
        TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            format!("cannot read compiled graphics bitcode {}: {e}", out_bc.display()),
        ))
    })?;
    let _ = fs::remove_file(&out_bc);

    if !bc_bytes.starts_with(&[b'B', b'C', 0xc0, 0xde]) {
        return Err(TranslateError::one(Diagnostic::new(
            Phase::AirContainer,
            "clang++ graphics output does not start with LLVM bitcode magic",
        )));
    }

    if fs::create_dir_all(&bc_cache_dir).is_ok() {
        let _ = write_atomic(&bc_cache_path, &bc_bytes);
    }

    Ok(bc_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiles_minimal_msl_kernel_to_bitcode() {
        let msl = r#"
#include <metal_stdlib>
using namespace metal;

kernel void add_one(device float *buf [[buffer(0)]],
                    threadgroup int *tg [[threadgroup(0)]]) {
    float3 v = float3(buf[0], buf[1], buf[2]);
    if (metal::isfinite(v.x)) {
        buf[0] = v.x + v.y + v.z;
    }
}
"#;
        let bc = compile_msl_to_bc(msl, &[("TEST_MACRO".into(), "1".into())])
            .expect("minimal MSL should compile to LLVM bitcode");
        assert!(bc.starts_with(&[b'B', b'C', 0xc0, 0xde]));
        assert!(bc.len() > 64);
    }
}
