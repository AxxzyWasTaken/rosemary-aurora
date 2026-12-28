//! Graphics (`vertex` / `fragment`) MSL compilation through Clang C++17 ->
//! LLVM bitcode -> common [`crate::ir::Module`].
//!
//! Handles full C++17 Metal 3 graphics shaders (templates, classes, member
//! functions, overloaded operators, `using namespace metal;` without
//! `#include <metal_stdlib>`) that exceed the native source parser, while
//! emitting standard [`crate::ir::Module`] so all existing specialization,
//! optimization, SPIR-V emission, reflection, and varying-linking code applies
//! unchanged.

mod intrinsics;
mod lower;
mod parse;

use crate::ir::{Access, Builtin, Stage, StageBinding, TextureType, Type};
use crate::llvm_psb::decode::decode_bitcode;
use crate::{Diagnostic, Phase, TranslateError};

pub use parse::has_graphics_entry_points;

/// Describes one parsed graphics (`vertex` or `fragment`) entry point and the
/// flat `extern "C"` wrapper signature generated for Clang.
#[derive(Clone, Debug)]
pub(super) struct GraphicsEntryDesc {
    pub name: String,
    pub stage: Stage,
    pub early_fragment_tests: bool,
    pub wrapper_params: Vec<WrapperParamDesc>,
    pub outputs: Vec<GraphicsOutputDesc>,
    /// `true` when the original entry point returned a struct (even with 1 field),
    /// `false` when it returned a bare scalar/vector or `void`.
    pub returns_struct: bool,
}

#[derive(Clone, Debug)]
pub(super) enum WrapperParamDesc {
    StageInput {
        name: String,
        /// Interface type declared on the Vulkan stage input (widened to 32-bit).
        ir_ty: Type,
        /// Whether the Metal source declared a signed integer attribute.
        signed: bool,
        binding: StageBinding,
    },
    Buffer {
        name: String,
        metal_index: u32,
        access: Access,
    },
    Texture {
        name: String,
        metal_index: u32,
        tex_type: TextureType,
    },
    Sampler {
        name: String,
        metal_index: u32,
    },
}

#[derive(Clone, Debug)]
pub(super) struct GraphicsOutputDesc {
    pub field_name: Option<String>,
    pub link_name: Option<String>,
    pub ir_ty: Type,
    pub binding: StageBinding,
    pub invariant: bool,
}

#[allow(dead_code)]
pub(super) fn builtin_ir_ty(builtin: Builtin) -> Type {
    match builtin {
        Builtin::Position => Type::Vector {
            element: Box::new(Type::Float { bits: 32 }),
            lanes: 4,
        },
        Builtin::PointSize | Builtin::Depth => Type::Float { bits: 32 },
        Builtin::PointCoord => Type::Vector {
            element: Box::new(Type::Float { bits: 32 }),
            lanes: 2,
        },
        Builtin::FrontFacing => Type::Bool,
        Builtin::ThreadPositionInGrid
        | Builtin::ThreadPositionInThreadgroup
        | Builtin::ThreadgroupPositionInGrid
        | Builtin::ThreadgroupsPerGrid
        | Builtin::ThreadsPerThreadgroup => Type::Vector {
            element: Box::new(Type::u32()),
            lanes: 3,
        },
        _ => Type::u32(),
    }
}

/// Compile a graphics MSL source (containing `vertex` and/or `fragment` entry
/// points) through Clang C++17 into a verified [`crate::ir::Module`].
pub fn parse_msl_graphics(
    source: &str,
    macros: &[(String, String)],
) -> Result<crate::ir::Module, TranslateError> {
    let (prepared, entries) = parse::prepare_graphics_msl(source)?;
    if entries.is_empty() {
        return Err(TranslateError::one(Diagnostic::new(
            Phase::AirSyntax,
            "no vertex or fragment entry points found in graphics MSL source",
        )));
    }
    let bc = super::compile_msl_graphics_to_bc(&prepared, macros)?;
    let psb = decode_bitcode(&bc)?;
    let module = lower::lower_psb_graphics_to_ir(&psb, &entries)?;
    module.verify()?;
    Ok(module)
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::process::Command;

    use crate::{TargetProfile, translate_msl};

    fn spirv_val(words: &[u32], label: &str) {
        let spirv_val_bin = Path::new("/usr/bin/spirv-val");
        if !spirv_val_bin.is_file() {
            return;
        }
        let dir = std::env::temp_dir().join("rosemary-gfx-spirv-val");
        let _ = std::fs::create_dir_all(&dir);
        let pid = std::process::id();
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = dir.join(format!("{label}-{pid}-{n}.spv"));
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(&path, &bytes).expect("write temp spv");
        let out = Command::new(spirv_val_bin)
            .args(["--target-env", "vulkan1.3"])
            .arg(&path)
            .output()
            .expect("run spirv-val");
        let _ = std::fs::remove_file(&path);
        assert!(
            out.status.success(),
            "spirv-val failed for {label}:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    #[test]
    fn compiles_cpp17_template_class_vertex_and_fragment_to_valid_spirv() {
        let msl = r#"
using namespace metal;

template<typename T>
inline T add_scaled(T a, T b, float s) {
    return a + b * s;
}

constant float MTL_global_pointsize [[function_constant(1)]];

struct mtl_Vert {
    struct PushConstantBlock {
        float4x4 mvp;
        float4 tint;
    };
    struct mtl_VertIn {
        float3 pos [[attribute(0)]];
        float2 uv [[attribute(1)]];
    };
    struct mtl_VertOut {
        float4 gl_Position [[position]] [[invariant]];
        float2 out_uv [[center_no_perspective]];
        int out_id [[flat]];
    };
    const constant PushConstantBlock &pc;
    float3 pos;
    float2 uv;
    float4 gl_Position;
    float2 out_uv;
    int out_id;
    uint gl_VertexID;

    mtl_Vert(const constant PushConstantBlock &pc_, mtl_VertIn in_, uint vid)
        : pc(pc_), pos(in_.pos), uv(in_.uv), gl_VertexID(vid) {}

    void main() {
        float4 p = float4(pos, 1.0f);
        gl_Position = pc.mvp * p;
        out_uv = add_scaled(uv, float2(0.5f, 0.5f), 0.25f);
        out_id = int(gl_VertexID);
    }
};

vertex mtl_Vert::mtl_VertOut test_vert(
    uint gl_VertexID [[vertex_id]],
    mtl_Vert::mtl_VertIn mtl_vert_in [[stage_in]],
    constant mtl_Vert::PushConstantBlock *mtl_pc [[buffer(29)]]
) {
    mtl_Vert impl(*mtl_pc, mtl_vert_in, gl_VertexID);
    impl.main();
    mtl_Vert::mtl_VertOut out;
    out.gl_Position = impl.gl_Position;
    out.out_uv = impl.out_uv;
    out.out_id = impl.out_id;
    return out;
}

struct mtl_Frag {
    struct mtl_VertOut {
        float4 gl_FragCoord [[position]] [[invariant]];
        float2 out_uv [[center_no_perspective]];
        int out_id [[flat]];
    };
    struct mtl_FragOut {
        float4 color [[color(0)]];
    };
};

fragment mtl_Frag::mtl_FragOut test_frag(
    const mtl_Frag::mtl_VertOut mtl_frag_in [[stage_in]],
    texture2d<float, access::sample> tex [[texture(8)]],
    sampler samp [[sampler(0)]],
    const constant float (&weights [[buffer(0)]])[]
) {
    float w = weights[mtl_frag_in.out_id & 3];
    float2 d = fwidth(mtl_frag_in.out_uv);
    if (d.x < 0.0f) {
        discard_fragment();
    }
    constexpr sampler fetch_samp(address::clamp_to_zero, filter::nearest, coord::pixel);
    float4 t0 = tex.sample(samp, mtl_frag_in.out_uv);
    float4 t1 = tex.sample(fetch_samp, float2(int2(mtl_frag_in.gl_FragCoord.xy)), level(0), int2(0));
    mtl_Frag::mtl_FragOut out;
    out.color = (t0 + t1) * w;
    return out;
}
"#;
        let _ir = super::parse_msl_graphics(msl, &[])
            .expect("parse_msl_graphics should succeed on C++17 template/class shader");
        let target = TargetProfile {
            shader_draw_parameters: true,
            demote_to_helper_invocation: true,
            ..TargetProfile::vulkan_1_3()
        };
        let lib = translate_msl(msl, &target)
            .expect("C++17 template/class vertex+fragment MSL should translate");
        assert_eq!(lib.entries.len(), 2);
        assert_eq!(lib.entries[0].name, "test_vert");
        assert_eq!(lib.entries[1].name, "test_frag");
        for entry in &lib.entries {
            spirv_val(&entry.words, &entry.name);
        }
        // Verify varying link names match between vertex output and fragment input.
        let v_names: Vec<_> = lib.entries[0]
            .varyings
            .iter()
            .map(|v| v.name.as_str())
            .collect();
        let f_names: Vec<_> = lib.entries[1]
            .varyings
            .iter()
            .map(|v| v.name.as_str())
            .collect();
        assert_eq!(v_names, vec!["user(out_uv)", "user(out_id)"]);
        assert_eq!(f_names, vec!["user(out_uv)", "user(out_id)"]);
    }

    #[test]
    fn captured_blender_gui_shaders_compile_to_valid_spirv() {
        let dir = Path::new("/home/gast/.cache/agent-tmp/blender-msl");
        if !dir.is_dir() {
            return;
        }
        let mut files: Vec<_> = std::fs::read_dir(dir)
            .expect("read blender-msl dir")
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("metal"))
            .collect();
        files.sort();
        assert!(!files.is_empty(), "expected captured .metal files");

        // Match `crates/metal/src/vulkan.rs` on Vulkan 1.3 devices, which probes
        // and enables `shader_draw_parameters` (`[[base_instance]]`) and
        // `demote_to_helper_invocation` (`discard_fragment()`).
        let target = TargetProfile {
            shader_draw_parameters: true,
            demote_to_helper_invocation: true,
            ..TargetProfile::vulkan_1_3()
        };
        let mut ok_count = 0usize;
        let mut failures = Vec::new();
        let mut verts: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        let mut frags: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for path in &files {
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let src = std::fs::read_to_string(path).expect("read metal file");
            match translate_msl(&src, &target) {
                Ok(lib) => {
                    assert!(
                        !lib.entries.is_empty(),
                        "{name}: translated with 0 entries"
                    );
                    assert!(
                        lib.rejected.is_empty(),
                        "{name}: had rejected entries: {:?}",
                        lib.rejected
                    );
                    for entry in &lib.entries {
                        spirv_val(&entry.words, &format!("{name}_{}", entry.name));
                        let vnames: Vec<String> =
                            entry.varyings.iter().map(|v| v.name.clone()).collect();
                        if let Some(stem) = entry.name.strip_suffix("_vert") {
                            verts.insert(stem.to_string(), vnames);
                        } else if let Some(stem) = entry.name.strip_suffix("_frag") {
                            frags.insert(stem.to_string(), vnames);
                        }
                    }
                    ok_count += 1;
                }
                Err(err) => {
                    let gfx_err = super::parse_msl_graphics(&src, &[])
                        .err()
                        .map(|e| format!("{e}"))
                        .unwrap_or_else(|| "parse_msl_graphics succeeded; spirv/pass failed".into());
                    failures.push(format!("{name}: {err}\n  [graphics err]: {gfx_err}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "Blender GUI shaders failed ({ok_count}/{} passed):\n{}",
            files.len(),
            failures.join("\n---\n")
        );
        // Verify matched vertex/fragment pairs expose identical varying link names.
        let mut matched_pairs = 0usize;
        for (stem, f_vars) in &frags {
            if let Some(v_vars) = verts.get(stem) {
                matched_pairs += 1;
                for fv in f_vars {
                    assert!(
                        v_vars.contains(fv),
                        "shader `{stem}`: fragment varying `{fv}` missing from vertex outputs {v_vars:?}"
                    );
                }
            }
        }
        eprintln!(
            "Blender GUI MSL: {ok_count}/{} spirv-val clean, {matched_pairs} matched vert/frag varying pairs verified",
            files.len()
        );
    }
}
