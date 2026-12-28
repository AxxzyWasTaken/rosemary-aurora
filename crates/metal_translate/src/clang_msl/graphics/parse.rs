//! Source-level parser and C++17 wrapper generator for graphics (`vertex` /
//! `fragment`) MSL shaders.

use std::collections::HashMap;

use super::{GraphicsEntryDesc, GraphicsOutputDesc, WrapperParamDesc};
use crate::ir::{
    Access, Builtin, Interpolation, Sampling, Stage, StageBinding, TextureDimension, TextureType,
    Type,
};
use crate::{Diagnostic, Phase, TranslateError};

const VEC_CTOR_TYPES: &[&str] = &[
    "float2", "float3", "float4", "int2", "int3", "int4", "uint2", "uint3", "uint4", "short2",
    "short3", "short4", "ushort2", "ushort3", "ushort4", "char2", "char3", "char4", "uchar2",
    "uchar3", "uchar4", "half2", "half3", "half4", "bool2", "bool3", "bool4", "vec2", "vec3",
    "vec4", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4", "bvec2", "bvec3", "bvec4",
];

#[derive(Clone, Debug)]
struct RawAttr {
    name: String,
    arg: Option<String>,
}

#[derive(Clone, Debug)]
struct RawStructField {
    raw_ty: String,
    name: String,
    attrs: Vec<RawAttr>,
}

fn syntax_err(msg: impl Into<String>) -> TranslateError {
    TranslateError::one(Diagnostic::new(Phase::AirSyntax, msg))
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

fn is_ident_cont(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Skip whitespace, line/block comments starting at `i`.
fn skip_ws_and_comments(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            break;
        }
    }
    i
}

fn skip_string(bytes: &[u8], mut i: usize) -> usize {
    let quote = bytes[i];
    i += 1;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == quote {
            return i + 1;
        }
        i += 1;
    }
    bytes.len()
}

fn find_matching_delim(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = open_idx;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            i = skip_string(bytes, i);
            continue;
        }
        if bytes[i] == open {
            depth += 1;
        } else if bytes[i] == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// Fast comment/string-aware check for top-level `vertex` or `fragment`
/// function definitions.
pub fn has_graphics_entry_points(source: &str) -> bool {
    find_entry_spans(source).is_ok_and(|entries| !entries.is_empty())
}

#[derive(Clone, Debug)]
struct EntrySpan {
    /// Byte start of the declaration (including leading `[[early_fragment_tests]]`
    /// if present, otherwise start of `vertex`/`fragment`).
    decl_start: usize,
    /// Byte index of `{` starting the function body.
    body_open: usize,
    stage: Stage,
    early_fragment_tests: bool,
    ret_type: String,
    name: String,
    params_raw: String,
}

fn find_entry_spans(source: &str) -> Result<Vec<EntrySpan>, TranslateError> {
    let bytes = source.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut pending_early_ft: Option<usize> = None;

    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            i = skip_string(bytes, i);
            continue;
        }
        if bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    i += 2;
                    continue;
                }
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
            pending_early_ft = None;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            pending_early_ft = None;
            i += 1;
            continue;
        }
        if brace_depth == 0 && i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(close_rel) = source[i + 2..].find("]]") {
                let inner = source[i + 2..i + 2 + close_rel].trim();
                if inner == "early_fragment_tests" {
                    pending_early_ft = Some(i);
                }
                i = i + 2 + close_rel + 2;
                continue;
            }
        }
        if brace_depth == 0 && is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &source[start..i];
            if ident == "vertex" || ident == "fragment" {
                let stage = if ident == "vertex" {
                    Stage::Vertex
                } else {
                    Stage::Fragment
                };
                if let Some(span) = try_parse_entry_header(
                    source,
                    pending_early_ft.unwrap_or(start),
                    i,
                    stage,
                    pending_early_ft.is_some(),
                ) {
                    let next = span.body_open;
                    out.push(span);
                    pending_early_ft = None;
                    i = next;
                    continue;
                }
            }
            pending_early_ft = None;
            continue;
        }
        if !bytes[i].is_ascii_whitespace() {
            pending_early_ft = None;
        }
        i += 1;
    }
    Ok(out)
}

fn try_parse_entry_header(
    source: &str,
    decl_start: usize,
    after_stage_kw: usize,
    stage: Stage,
    mut early_fragment_tests: bool,
) -> Option<EntrySpan> {
    let bytes = source.as_bytes();
    let mut pos = skip_ws_and_comments(bytes, after_stage_kw);
    // Allow optional `[[early_fragment_tests]]` after `fragment`.
    if pos + 1 < bytes.len() && bytes[pos] == b'[' && bytes[pos + 1] == b'[' {
        let close_rel = source[pos + 2..].find("]]")?;
        let inner = source[pos + 2..pos + 2 + close_rel].trim();
        if inner == "early_fragment_tests" {
            early_fragment_tests = true;
        }
        pos = skip_ws_and_comments(bytes, pos + 2 + close_rel + 2);
    }

    // Scan forward until `(` at angle-bracket depth 0 (stop on `;` or `{` or `}`).
    let sig_start = pos;
    let mut angle = 0usize;
    let mut open_paren = None;
    let mut j = pos;
    while j < bytes.len() {
        j = skip_ws_and_comments(bytes, j);
        if j >= bytes.len() {
            break;
        }
        match bytes[j] {
            b'<' => {
                angle += 1;
                j += 1;
            }
            b'>' => {
                angle = angle.saturating_sub(1);
                j += 1;
            }
            b'(' if angle == 0 => {
                open_paren = Some(j);
                break;
            }
            b';' | b'{' | b'}' => return None,
            _ => j += 1,
        }
    }
    let open_paren = open_paren?;
    let close_paren = find_matching_delim(bytes, open_paren, b'(', b')')?;
    let after_paren = skip_ws_and_comments(bytes, close_paren + 1);
    if after_paren >= bytes.len() || bytes[after_paren] != b'{' {
        return None;
    }

    let before_paren = source[sig_start..open_paren].trim();
    // Split `<ret_type> <name>` where `<name>` is the trailing identifier.
    let name_end = before_paren.len();
    let bp = before_paren.as_bytes();
    let mut name_start = name_end;
    while name_start > 0 && is_ident_cont(bp[name_start - 1]) {
        name_start -= 1;
    }
    if name_start == name_end || !is_ident_start(bp[name_start]) {
        return None;
    }
    let name = before_paren[name_start..name_end].to_string();
    let ret_type = before_paren[..name_start].trim().to_string();
    if ret_type.is_empty() {
        return None;
    }
    let params_raw = source[open_paren + 1..close_paren].to_string();

    Some(EntrySpan {
        decl_start,
        body_open: after_paren,
        stage,
        early_fragment_tests,
        ret_type,
        name,
        params_raw,
    })
}

/// Collect all `struct` / `class` definitions (including nested ones like
/// `mtl_Vert::mtl_VertIn` / `mtl_Vert::mtl_VertOut`) and their direct fields.
fn collect_structs(source: &str) -> HashMap<String, Vec<RawStructField>> {
    let bytes = source.as_bytes();
    let mut structs: HashMap<String, Vec<RawStructField>> = HashMap::new();
    let mut i = 0usize;
    let mut scope_stack: Vec<Option<String>> = Vec::new();
    let mut pending_struct: Option<String> = None;

    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            i = skip_string(bytes, i);
            continue;
        }
        if bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &source[start..i];
            if ident == "struct" || ident == "class" {
                let mut p = skip_ws_and_comments(bytes, i);
                // Skip optional attributes before struct name
                while p + 1 < bytes.len() && bytes[p] == b'[' && bytes[p + 1] == b'[' {
                    if let Some(rel) = source[p + 2..].find("]]") {
                        p = skip_ws_and_comments(bytes, p + 2 + rel + 2);
                    } else {
                        break;
                    }
                }
                if p < bytes.len() && is_ident_start(bytes[p]) {
                    let ns = p;
                    while p < bytes.len() && is_ident_cont(bytes[p]) {
                        p += 1;
                    }
                    let sname = source[ns..p].to_string();
                    let after = skip_ws_and_comments(bytes, p);
                    // Only treat as struct definition if `{` or `:` follows (not forward decl or field type)
                    if after < bytes.len() && (bytes[after] == b'{' || bytes[after] == b':') {
                        pending_struct = Some(sname);
                        i = p;
                        continue;
                    }
                }
            }
            continue;
        }
        if bytes[i] == b'{' {
            if let Some(sname) = pending_struct.take() {
                scope_stack.push(Some(sname.clone()));
                if let Some(close) = find_matching_delim(bytes, i, b'{', b'}') {
                    let qualified: Vec<&str> = scope_stack
                        .iter()
                        .filter_map(|s| s.as_deref())
                        .collect();
                    let full_name = qualified.join("::");
                    let fields = parse_struct_fields(&source[i + 1..close]);
                    structs.insert(full_name, fields.clone());
                    // Also record unqualified name if not already present.
                    structs.entry(sname).or_insert(fields);
                }
            } else {
                scope_stack.push(None);
            }
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            scope_stack.pop();
            pending_struct = None;
            i += 1;
            continue;
        }
        if bytes[i] == b';' {
            pending_struct = None;
        }
        i += 1;
    }
    structs
}

/// Parse direct field declarations inside a struct body (skipping nested blocks
/// and member functions).
fn parse_struct_fields(body: &str) -> Vec<RawStructField> {
    let bytes = body.as_bytes();
    let mut fields = Vec::new();
    let mut i = 0usize;
    let mut stmt_start = 0usize;
    let mut paren_depth = 0usize;

    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            i = skip_string(bytes, i);
            continue;
        }
        if bytes[i] == b'(' {
            paren_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b')' {
            paren_depth = paren_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        if bytes[i] == b'{' {
            if let Some(close) = find_matching_delim(bytes, i, b'{', b'}') {
                i = close + 1;
                // Skip optional trailing `;` after nested struct / method body.
                let next = skip_ws_and_comments(bytes, i);
                if next < bytes.len() && bytes[next] == b';' {
                    i = next + 1;
                }
                stmt_start = i;
                continue;
            }
        }
        if bytes[i] == b';' && paren_depth == 0 {
            let stmt = body[stmt_start..i].trim();
            if let Some(field) = parse_single_struct_field(stmt) {
                fields.push(field);
            }
            i += 1;
            stmt_start = i;
            continue;
        }
        i += 1;
    }
    fields
}

fn parse_single_struct_field(stmt: &str) -> Option<RawStructField> {
    let cleaned_comments = strip_comments(stmt);
    let s = cleaned_comments.trim();
    if s.is_empty() {
        return None;
    }
    // Strip leading access specifiers (`public:`, `private:`, `protected:`)
    let s = s
        .strip_prefix("public:")
        .or_else(|| s.strip_prefix("private:"))
        .or_else(|| s.strip_prefix("protected:"))
        .unwrap_or(s)
        .trim();
    // Skip non-field statements
    if s.starts_with("using ")
        || s.starts_with("typedef ")
        || s.starts_with("static ")
        || s.starts_with("constexpr ")
        || s.starts_with("struct ")
        || s.starts_with("class ")
        || s.starts_with("enum ")
        || s.starts_with("template")
        || s.starts_with('#')
    {
        return None;
    }
    let (stripped, attrs) = extract_all_attrs(s);
    let decl = stripped.trim();
    // Skip function prototypes / constructors / fields with `(` or `=` or `&` or `*`
    if decl.contains('(') || decl.contains(')') || decl.contains('=') || decl.contains('&') || decl.contains('*') {
        return None;
    }
    // Split `<type> <name>`
    let bytes = decl.as_bytes();
    let mut name_end = decl.len();
    // Ignore trailing array suffix if any (not a scalar/vector stage field)
    if decl.ends_with(']') {
        return None;
    }
    while name_end > 0 && bytes[name_end - 1].is_ascii_whitespace() {
        name_end -= 1;
    }
    let mut name_start = name_end;
    while name_start > 0 && is_ident_cont(bytes[name_start - 1]) {
        name_start -= 1;
    }
    if name_start == name_end || !is_ident_start(bytes[name_start]) {
        return None;
    }
    let name = decl[name_start..name_end].to_string();
    let raw_ty = decl[..name_start].trim().to_string();
    if raw_ty.is_empty() {
        return None;
    }
    Some(RawStructField { raw_ty, name, attrs })
}

fn strip_comments(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push(' ');
            continue;
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Extract all `[[...]]` attribute blocks from `s`, returning `(s_without_attrs, attrs)`.
fn extract_all_attrs(s: &str) -> (String, Vec<RawAttr>) {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut attrs = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(rel) = s[i + 2..].find("]]") {
                let inner = s[i + 2..i + 2 + rel].trim();
                for part in split_top_level(inner, b',') {
                    let p = part.trim();
                    if p.is_empty() {
                        continue;
                    }
                    if let Some(open) = p.find('(') {
                        if let Some(close) = p.rfind(')') {
                            let name = p[..open].trim().to_string();
                            let arg = p[open + 1..close].trim().to_string();
                            attrs.push(RawAttr {
                                name,
                                arg: Some(arg),
                            });
                            continue;
                        }
                    }
                    attrs.push(RawAttr {
                        name: p.to_string(),
                        arg: None,
                    });
                }
                i = i + 2 + rel + 2;
                out.push(' ');
                continue;
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    (out, attrs)
}

fn split_top_level(s: &str, sep: u8) -> Vec<String> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut paren = 0usize;
    let mut angle = 0usize;
    let mut bracket = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        match bytes[i] {
            b'(' => paren += 1,
            b')' => paren = paren.saturating_sub(1),
            b'<' => angle += 1,
            b'>' => angle = angle.saturating_sub(1),
            b'[' => bracket += 1,
            b']' => bracket = bracket.saturating_sub(1),
            c if c == sep && paren == 0 && angle == 0 && bracket == 0 => {
                parts.push(s[start..i].to_string());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < s.len() || !parts.is_empty() {
        let tail = s[start..].trim();
        if !tail.is_empty() {
            parts.push(s[start..].to_string());
        }
    }
    parts
}

/// Parse a Metal scalar/vector type name into `(ir::Type, signed)`.
fn parse_msl_value_type(raw: &str) -> Option<(Type, bool)> {
    let cleaned = raw
        .split_whitespace()
        .filter(|tok| !matches!(*tok, "const" | "thread" | "constant" | "device"))
        .collect::<Vec<_>>()
        .join(" ");
    let t = cleaned.trim().strip_prefix("metal::").unwrap_or(cleaned.trim());
    let make_vec = |elem: Type, lanes: u8, signed: bool| {
        Some((
            Type::Vector {
                element: Box::new(elem),
                lanes,
            },
            signed,
        ))
    };
    match t {
        "float" => Some((Type::Float { bits: 32 }, false)),
        "float2" | "vec2" => make_vec(Type::Float { bits: 32 }, 2, false),
        "float3" | "vec3" | "packed_float3" => make_vec(Type::Float { bits: 32 }, 3, false),
        "float4" | "vec4" => make_vec(Type::Float { bits: 32 }, 4, false),
        "half" => Some((Type::Float { bits: 16 }, false)),
        "half2" => make_vec(Type::Float { bits: 16 }, 2, false),
        "half3" | "packed_half3" => make_vec(Type::Float { bits: 16 }, 3, false),
        "half4" => make_vec(Type::Float { bits: 16 }, 4, false),
        "int" | "int32_t" => Some((Type::u32(), true)),
        "int2" | "ivec2" => make_vec(Type::u32(), 2, true),
        "int3" | "ivec3" | "packed_int3" => make_vec(Type::u32(), 3, true),
        "int4" | "ivec4" => make_vec(Type::u32(), 4, true),
        "uint" | "uint32_t" | "unsigned int" | "unsigned" => Some((Type::u32(), false)),
        "uint2" | "uvec2" => make_vec(Type::u32(), 2, false),
        "uint3" | "uvec3" | "packed_uint3" => make_vec(Type::u32(), 3, false),
        "uint4" | "uvec4" => make_vec(Type::u32(), 4, false),
        "short" | "int16_t" => Some((Type::Int { bits: 16, signed: false }, true)),
        "short2" => make_vec(Type::Int { bits: 16, signed: false }, 2, true),
        "short3" => make_vec(Type::Int { bits: 16, signed: false }, 3, true),
        "short4" => make_vec(Type::Int { bits: 16, signed: false }, 4, true),
        "ushort" | "uint16_t" => Some((Type::Int { bits: 16, signed: false }, false)),
        "ushort2" => make_vec(Type::Int { bits: 16, signed: false }, 2, false),
        "ushort3" => make_vec(Type::Int { bits: 16, signed: false }, 3, false),
        "ushort4" => make_vec(Type::Int { bits: 16, signed: false }, 4, false),
        "char" | "signed char" | "int8_t" => Some((Type::Int { bits: 8, signed: false }, true)),
        "char2" => make_vec(Type::Int { bits: 8, signed: false }, 2, true),
        "char3" => make_vec(Type::Int { bits: 8, signed: false }, 3, true),
        "char4" => make_vec(Type::Int { bits: 8, signed: false }, 4, true),
        "uchar" | "unsigned char" | "uint8_t" => {
            Some((Type::Int { bits: 8, signed: false }, false))
        }
        "uchar2" => make_vec(Type::Int { bits: 8, signed: false }, 2, false),
        "uchar3" => make_vec(Type::Int { bits: 8, signed: false }, 3, false),
        "uchar4" => make_vec(Type::Int { bits: 8, signed: false }, 4, false),
        "bool" => Some((Type::Bool, false)),
        "bool2" | "bvec2" => make_vec(Type::Bool, 2, false),
        "bool3" | "bvec3" => make_vec(Type::Bool, 3, false),
        "bool4" | "bvec4" => make_vec(Type::Bool, 4, false),
        _ => None,
    }
}

/// Widen narrow scalar/vector types to 32-bit for Vulkan stage interfaces
/// (matching `msl/lower/mod.rs::interface_ty`).
fn stage_interface_ty(ty: &Type, binding: StageBinding) -> Type {
    let is_half = match ty {
        Type::Float { bits: 16 } => true,
        Type::Vector { element, .. } => matches!(**element, Type::Float { bits: 16 }),
        _ => false,
    };
    if matches!(binding, StageBinding::RenderTarget { .. }) && is_half {
        return ty.clone();
    }
    let widen_scalar = |t: &Type| match t {
        Type::Float { .. } => Type::Float { bits: 32 },
        Type::Int { .. } => Type::u32(),
        Type::Bool => Type::Bool,
        other => other.clone(),
    };
    match ty {
        Type::Vector { element, lanes } => Type::Vector {
            element: Box::new(widen_scalar(element)),
            lanes: *lanes,
        },
        other => widen_scalar(other),
    }
}

fn builtin_from_attr(name: &str, stage: Stage) -> Option<Builtin> {
    Some(match (name, stage) {
        ("position", Stage::Vertex | Stage::Fragment) => Builtin::Position,
        ("point_size", Stage::Vertex) => Builtin::PointSize,
        ("vertex_id", Stage::Vertex) => Builtin::VertexId,
        ("instance_id", Stage::Vertex) => Builtin::InstanceId,
        ("base_vertex", Stage::Vertex) => Builtin::BaseVertex,
        ("base_instance", Stage::Vertex) => Builtin::BaseInstance,
        ("render_target_array_index", _) => Builtin::RenderTargetArrayIndex,
        ("viewport_array_index", _) => Builtin::ViewportArrayIndex,
        ("front_facing", Stage::Fragment) => Builtin::FrontFacing,
        ("point_coord", Stage::Fragment) => Builtin::PointCoord,
        ("sample_id", Stage::Fragment) => Builtin::SampleId,
        ("sample_mask", Stage::Fragment) => Builtin::SampleMask,
        ("depth", Stage::Fragment) => Builtin::Depth,
        _ => return None,
    })
}

fn builtin_cpp_type(b: Builtin) -> &'static str {
    match b {
        Builtin::Position => "float4",
        Builtin::PointSize | Builtin::Depth => "float",
        Builtin::PointCoord => "float2",
        Builtin::FrontFacing => "bool",
        _ => "uint32_t",
    }
}

fn parse_texture_type(raw_decl: &str) -> Result<(TextureType, String), TranslateError> {
    let cleaned = raw_decl.trim();
    // Strip trailing parameter identifier (after `>` or whitespace).
    let ty_part = if let Some(gt) = cleaned.rfind('>') {
        cleaned[..=gt].trim()
    } else {
        cleaned
            .rsplit_once(char::is_whitespace)
            .map(|(l, _)| l.trim())
            .unwrap_or(cleaned)
    };
    let ty_no_const = ty_part
        .strip_prefix("const ")
        .unwrap_or(ty_part)
        .trim();
    let ty_no_ns = ty_no_const.strip_prefix("metal::").unwrap_or(ty_no_const);

    let (base, args_str) = if let Some(lt) = ty_no_ns.find('<') {
        let gt = ty_no_ns.rfind('>').unwrap_or(ty_no_ns.len());
        (ty_no_ns[..lt].trim(), &ty_no_ns[lt + 1..gt])
    } else {
        (ty_no_ns.trim(), "")
    };

    let (dimension, array, multisampled, depth) = match base {
        "texture1d" => (TextureDimension::D1, false, false, false),
        "texture1d_array" => (TextureDimension::D1, true, false, false),
        "texture2d" => (TextureDimension::D2, false, false, false),
        "texture2d_array" => (TextureDimension::D2, true, false, false),
        "texture2d_ms" => (TextureDimension::D2, false, true, false),
        "texture2d_ms_array" => (TextureDimension::D2, true, true, false),
        "texture3d" => (TextureDimension::D3, false, false, false),
        "texturecube" => (TextureDimension::Cube, false, false, false),
        "texturecube_array" => (TextureDimension::Cube, true, false, false),
        "texture_buffer" => (TextureDimension::Buffer, false, false, false),
        "depth2d" => (TextureDimension::D2, false, false, true),
        "depth2d_array" => (TextureDimension::D2, true, false, true),
        "depth2d_ms" => (TextureDimension::D2, false, true, true),
        "depth2d_ms_array" => (TextureDimension::D2, true, true, true),
        "depthcube" => (TextureDimension::Cube, false, false, true),
        "depthcube_array" => (TextureDimension::Cube, true, false, true),
        other => {
            return Err(syntax_err(format!(
                "unsupported Metal texture type `{other}`"
            )));
        }
    };

    let args: Vec<String> = split_top_level(args_str, b',')
        .into_iter()
        .map(|a| a.trim().to_string())
        .collect();
    let texel_name = args.first().map(String::as_str).unwrap_or("float");
    let (texel, signed) = match texel_name {
        "float" => (Type::Float { bits: 32 }, false),
        "half" => (Type::Float { bits: 16 }, false),
        "int" | "int32_t" => (Type::u32(), true),
        "uint" | "uint32_t" => (Type::u32(), false),
        "short" | "int16_t" => (Type::Int { bits: 16, signed: false }, true),
        "ushort" | "uint16_t" => (Type::Int { bits: 16, signed: false }, false),
        _ => (Type::Float { bits: 32 }, false),
    };
    let access_name = args.get(1).map(String::as_str).unwrap_or(if dimension == TextureDimension::Buffer {
        "access::read"
    } else {
        "access::sample"
    });
    let access = match access_name.strip_prefix("metal::").unwrap_or(access_name) {
        "access::sample" | "sample" => Access::Sample,
        "access::read" | "read" => Access::Read,
        "access::write" | "write" => Access::Write,
        "access::read_write" | "read_write" => Access::ReadWrite,
        _ => Access::Sample,
    };

    Ok((
        TextureType {
            dimension,
            array,
            multisampled,
            depth,
            texel: Box::new(texel),
            signed,
            access,
        },
        ty_no_const.to_string(),
    ))
}

fn parse_stage_in_field(
    field: &RawStructField,
    stage: Stage,
    next_location: &mut u32,
) -> Result<(StageBinding, String), TranslateError> {
    let mut binding: Option<(StageBinding, String)> = None;
    let mut interp: Option<(Sampling, bool, bool)> = None;
    for attr in &field.attrs {
        match attr.name.as_str() {
            "attribute" => {
                let idx: u32 = attr
                    .arg
                    .as_deref()
                    .ok_or_else(|| syntax_err("attribute() requires an index"))?
                    .parse()
                    .map_err(|_| syntax_err("attribute() index must be an integer"))?;
                binding = Some((
                    StageBinding::Location {
                        location: idx,
                        interpolation: None,
                    },
                    field.name.clone(),
                ));
            }
            "user" => {
                let uname = attr
                    .arg
                    .as_deref()
                    .ok_or_else(|| syntax_err("user() requires a name"))?;
                let loc = *next_location;
                *next_location += 1;
                binding = Some((
                    StageBinding::Location {
                        location: loc,
                        interpolation: None,
                    },
                    format!("user({uname})"),
                ));
            }
            "flat" => interp = Some((Sampling::Center, false, true)),
            "center_perspective" => interp = Some((Sampling::Center, true, false)),
            "center_no_perspective" => interp = Some((Sampling::Center, false, false)),
            "centroid_perspective" => interp = Some((Sampling::Centroid, true, false)),
            "centroid_no_perspective" => interp = Some((Sampling::Centroid, false, false)),
            "sample_perspective" => interp = Some((Sampling::Sample, true, false)),
            "sample_no_perspective" => interp = Some((Sampling::Sample, false, false)),
            "invariant" | "maybe_unused" => {}
            other => {
                let b = builtin_from_attr(other, stage).ok_or_else(|| {
                    syntax_err(format!("unsupported stage_in field attribute [[{other}]]"))
                })?;
                binding = Some((StageBinding::Builtin(b), field.name.clone()));
            }
        }
    }
    let (binding, name) = match binding {
        Some(found) => found,
        None if stage == Stage::Fragment => {
            let loc = *next_location;
            *next_location += 1;
            (
                StageBinding::Location {
                    location: loc,
                    interpolation: None,
                },
                format!("user({})", field.name),
            )
        }
        None => {
            return Err(syntax_err(format!(
                "vertex stage_in field `{}` has no [[attribute(N)]] binding",
                field.name
            )));
        }
    };
    let binding = match (binding, interp) {
        (StageBinding::Location { location, .. }, Some((sampling, perspective, flat)))
            if stage == Stage::Fragment =>
        {
            StageBinding::Location {
                location,
                interpolation: Some(Interpolation {
                    sampling,
                    perspective,
                    flat,
                }),
            }
        }
        (b, _) => b,
    };
    Ok((binding, name))
}

fn parse_stage_out_field(
    field: &RawStructField,
    stage: Stage,
    next_location: &mut u32,
) -> Result<(StageBinding, String, bool), TranslateError> {
    let mut found: Option<(StageBinding, String)> = None;
    let mut invariant = false;
    for attr in &field.attrs {
        match attr.name.as_str() {
            "invariant" => invariant = true,
            "user" if stage == Stage::Vertex => {
                let uname = attr
                    .arg
                    .as_deref()
                    .ok_or_else(|| syntax_err("user() requires a name"))?;
                let loc = *next_location;
                *next_location += 1;
                found = Some((
                    StageBinding::Location {
                        location: loc,
                        interpolation: None,
                    },
                    format!("user({uname})"),
                ));
            }
            "color" if stage == Stage::Fragment => {
                let idx: u32 = attr
                    .arg
                    .as_deref()
                    .ok_or_else(|| syntax_err("color() requires an index"))?
                    .parse()
                    .map_err(|_| syntax_err("color() index must be an integer"))?;
                found = Some((
                    StageBinding::RenderTarget { index: idx },
                    field.name.clone(),
                ));
            }
            "flat"
            | "center_perspective"
            | "center_no_perspective"
            | "centroid_perspective"
            | "centroid_no_perspective"
            | "sample_perspective"
            | "sample_no_perspective"
            | "attribute"
            | "maybe_unused"
                if stage == Stage::Vertex => {}
            other => {
                let b = builtin_from_attr(other, stage).ok_or_else(|| {
                    syntax_err(format!("unsupported stage output attribute [[{other}]]"))
                })?;
                found = Some((StageBinding::Builtin(b), field.name.clone()));
            }
        }
    }
    match found {
        Some((binding, name)) => Ok((binding, name, invariant)),
        None if stage == Stage::Vertex => {
            let loc = *next_location;
            *next_location += 1;
            Ok((
                StageBinding::Location {
                    location: loc,
                    interpolation: None,
                },
                format!("user({})", field.name),
                invariant,
            ))
        }
        None => Err(syntax_err(format!(
            "stage output field `{}` has no attribute",
            field.name
        ))),
    }
}

/// Extract parameter name and cleaned type from a stripped C++ parameter
/// declaration, handling pointer, reference, by-value, and unsized array
/// reference (`const constant T (&name)[]`) forms.
enum BufferPassing {
    Pointer { is_const: bool, pointee_ty: String },
    ArrayRef { is_const: bool, elem_ty: String },
    RefOrValue { is_const: bool, ty: String },
}

fn parse_buffer_passing(stripped_param: &str) -> Result<(String, Access, BufferPassing), TranslateError> {
    let s = stripped_param.trim();
    let is_const = s.split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| w == "constant" || w == "const");
    let access = if is_const {
        Access::Read
    } else {
        Access::ReadWrite
    };

    // Unsized array reference: `[const] [constant|device] <ElemTy> (&<name>)[]`
    if let Some(open) = s.find("(&") {
        if let Some(close) = s[open..].find(')') {
            let after = s[open + close + 1..].trim();
            if after.starts_with('[') && after.ends_with(']') {
                let name = s[open + 2..open + close].trim().to_string();
                let elem_raw = strip_addr_space_and_const(s[..open].trim());
                return Ok((
                    name,
                    access,
                    BufferPassing::ArrayRef {
                        is_const,
                        elem_ty: elem_raw,
                    },
                ));
            }
        }
    }

    // Pointer: `[const] [constant|device] <PointeeTy> * <name>`
    if let Some(star) = s.rfind('*') {
        let name = s[star + 1..].trim().to_string();
        let pointee = strip_addr_space_and_const(s[..star].trim());
        return Ok((
            name,
            access,
            BufferPassing::Pointer {
                is_const,
                pointee_ty: pointee,
            },
        ));
    }

    // Reference: `[const] [constant|device] <Ty> & <name>`
    if let Some(amp) = s.rfind('&') {
        let name = s[amp + 1..].trim().to_string();
        let ty = strip_addr_space_and_const(s[..amp].trim());
        return Ok((name, access, BufferPassing::RefOrValue { is_const, ty }));
    }

    // By-value: `[const] [constant|device] <Ty> <name>`
    let (ty_part, name) = split_type_and_name(s);
    let ty = strip_addr_space_and_const(ty_part);
    Ok((name, access, BufferPassing::RefOrValue { is_const, ty }))
}

fn strip_addr_space_and_const(s: &str) -> String {
    s.split_whitespace()
        .filter(|tok| !matches!(*tok, "const" | "constant" | "device" | "thread" | "threadgroup"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn split_type_and_name(s: &str) -> (&str, String) {
    let trimmed = s.trim();
    let bytes = trimmed.as_bytes();
    let mut end = trimmed.len();
    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let mut start = end;
    while start > 0 && is_ident_cont(bytes[start - 1]) {
        start -= 1;
    }
    if start < end && is_ident_start(bytes[start]) {
        (trimmed[..start].trim(), trimmed[start..end].to_string())
    } else {
        (trimmed, String::new())
    }
}

/// Prepare graphics MSL for Clang C++17 compilation:
/// - adds `extern` to `[[function_constant(N)]]` globals and converts them to
///   `__attribute__((annotate("metal_fc:N")))`
/// - rewrites vector constructors `float4(...)` -> `__rosemary_vec_ctor<float4>(...)`
/// - rewrites each `vertex`/`fragment` entry into `static inline __attribute__((always_inline)) __rosemary_orig_<name>(...)`
/// - appends an `extern "C" __attribute__((used))` wrapper per entry point with
///   flat scalar/vector/handle parameters and `__rosemary_emit_out(...)` calls.
pub(super) fn prepare_graphics_msl(
    source: &str,
) -> Result<(String, Vec<GraphicsEntryDesc>), TranslateError> {
    let structs = collect_structs(source);
    let spans = find_entry_spans(source)?;
    if spans.is_empty() {
        return Ok((source.to_string(), Vec::new()));
    }

    let mut rewritten = String::with_capacity(source.len() + 2048);
    let mut wrappers = String::new();
    let mut entries = Vec::with_capacity(spans.len());
    let mut cursor = 0usize;

    for span in &spans {
        // Emit source before this entry point.
        rewritten.push_str(&source[cursor..span.decl_start]);

        // Parse parameters and build wrapper signature + call args.
        let params_clean_list = split_top_level(&span.params_raw, b',');
        let mut orig_params = Vec::new();
        let mut wrapper_sig_params = Vec::new();
        let mut wrapper_body_prefix = String::new();
        let mut call_args = Vec::new();
        let mut wrapper_param_descs = Vec::new();
        let mut next_varying_loc = 0u32;

        for (p_idx, raw_param) in params_clean_list.iter().enumerate() {
            let no_comments = strip_comments(raw_param);
            let (stripped, attrs) = extract_all_attrs(&no_comments);
            let stripped_trim = stripped.trim();
            if stripped_trim.is_empty() {
                continue;
            }
            orig_params.push(stripped_trim.to_string());

            let has_attr = |k: &str| attrs.iter().find(|a| a.name == k);
            if has_attr("stage_in").is_some() {
                let (ty_part, _pname) = split_type_and_name(stripped_trim);
                let struct_name = strip_addr_space_and_const(ty_part)
                    .trim_end_matches(&['&', '*', ' '][..])
                    .trim()
                    .to_string();
                let fields = structs.get(&struct_name).ok_or_else(|| {
                    syntax_err(format!(
                        "stage_in parameter in `{}` references unknown struct `{struct_name}`",
                        span.name
                    ))
                })?;
                let local_var = format!("__rm_si_{p_idx}");
                wrapper_body_prefix.push_str(&format!("  {struct_name} {local_var}{{}};\n"));
                for (f_idx, field) in fields.iter().enumerate() {
                    let (val_ty, signed) = parse_msl_value_type(&field.raw_ty).ok_or_else(|| {
                        syntax_err(format!(
                            "unsupported stage_in field type `{}` on `{}`",
                            field.raw_ty, field.name
                        ))
                    })?;
                    let (binding, link_name) =
                        parse_stage_in_field(field, span.stage, &mut next_varying_loc)?;
                    let ir_ty = stage_interface_ty(&val_ty, binding);
                    let wname = format!("__rm_in_{p_idx}_{f_idx}");
                    wrapper_sig_params.push(format!("{} {wname}", field.raw_ty));
                    wrapper_body_prefix
                        .push_str(&format!("  {local_var}.{} = {wname};\n", field.name));
                    wrapper_param_descs.push(WrapperParamDesc::StageInput {
                        name: link_name,
                        ir_ty,
                        signed,
                        binding,
                    });
                }
                call_args.push(local_var);
            } else if let Some(buf_attr) = has_attr("buffer") {
                let metal_index: u32 = buf_attr
                    .arg
                    .as_deref()
                    .ok_or_else(|| syntax_err("buffer() requires an index"))?
                    .parse()
                    .map_err(|_| syntax_err("buffer() index must be an integer"))?;
                let (pname, access, passing) = parse_buffer_passing(stripped_trim)?;
                let wname = format!("__rm_buf_{p_idx}");
                if access == Access::Read {
                    wrapper_sig_params.push(format!("const void *{wname}"));
                } else {
                    wrapper_sig_params.push(format!("void *{wname}"));
                }
                let expr = match passing {
                    BufferPassing::Pointer {
                        is_const,
                        pointee_ty,
                    } => {
                        if is_const {
                            format!("reinterpret_cast<const {pointee_ty} *>({wname})")
                        } else {
                            format!("reinterpret_cast<{pointee_ty} *>({wname})")
                        }
                    }
                    BufferPassing::ArrayRef { is_const, elem_ty } => {
                        if is_const {
                            format!("*reinterpret_cast<const {elem_ty} (*)[]>({wname})")
                        } else {
                            format!("*reinterpret_cast<{elem_ty} (*)[]>({wname})")
                        }
                    }
                    BufferPassing::RefOrValue { is_const, ty } => {
                        if is_const {
                            format!("*reinterpret_cast<const {ty} *>({wname})")
                        } else {
                            format!("*reinterpret_cast<{ty} *>({wname})")
                        }
                    }
                };
                call_args.push(expr);
                wrapper_param_descs.push(WrapperParamDesc::Buffer {
                    name: pname,
                    metal_index,
                    access,
                });
            } else if let Some(tex_attr) = has_attr("texture") {
                let metal_index: u32 = tex_attr
                    .arg
                    .as_deref()
                    .ok_or_else(|| syntax_err("texture() requires an index"))?
                    .parse()
                    .map_err(|_| syntax_err("texture() index must be an integer"))?;
                let (tex_type, cpp_ty) = parse_texture_type(stripped_trim)?;
                let (_, pname) = split_type_and_name(stripped_trim);
                let wname = format!("__rm_tex_{p_idx}");
                wrapper_sig_params.push(format!("uint32_t {wname}"));
                call_args.push(format!("{cpp_ty}({wname})"));
                wrapper_param_descs.push(WrapperParamDesc::Texture {
                    name: pname,
                    metal_index,
                    tex_type,
                });
            } else if let Some(samp_attr) = has_attr("sampler") {
                let metal_index: u32 = samp_attr
                    .arg
                    .as_deref()
                    .ok_or_else(|| syntax_err("sampler() requires an index"))?
                    .parse()
                    .map_err(|_| syntax_err("sampler() index must be an integer"))?;
                let (_, pname) = split_type_and_name(stripped_trim);
                let wname = format!("__rm_samp_{p_idx}");
                wrapper_sig_params.push(format!("uint32_t {wname}"));
                call_args.push(format!("metal::sampler({wname})"));
                wrapper_param_descs.push(WrapperParamDesc::Sampler {
                    name: pname,
                    metal_index,
                });
            } else {
                // Builtin parameter (e.g. `[[vertex_id]]`, `[[instance_id]]`, `[[base_instance]]`).
                let mut found_builtin = None;
                for attr in &attrs {
                    if let Some(b) = builtin_from_attr(&attr.name, span.stage) {
                        found_builtin = Some(b);
                        break;
                    }
                }
                let builtin = found_builtin.ok_or_else(|| {
                    syntax_err(format!(
                        "unsupported parameter `{raw_param}` in entry `{}`",
                        span.name
                    ))
                })?;
                let (ty_part, pname) = split_type_and_name(stripped_trim);
                let param_cpp_ty = strip_addr_space_and_const(ty_part);
                let wname = format!("__rm_bi_{p_idx}");
                wrapper_sig_params.push(format!("{} {wname}", builtin_cpp_type(builtin)));
                call_args.push(format!("static_cast<{param_cpp_ty}>({wname})"));
                wrapper_param_descs.push(WrapperParamDesc::StageInput {
                    name: pname,
                    ir_ty: super::builtin_ir_ty(builtin),
                    signed: false,
                    binding: StageBinding::Builtin(builtin),
                });
            }
        }

        // Parse return type and build outputs.
        let ret_clean = strip_addr_space_and_const(&span.ret_type);
        let mut outputs = Vec::new();
        let mut returns_struct = false;
        let mut emit_out_stmts = String::new();
        if ret_clean == "void" {
            emit_out_stmts.push_str(&format!(
                "  __rosemary_orig_{}({});\n",
                span.name,
                call_args.join(", ")
            ));
        } else if let Some(fields) = structs.get(&ret_clean) {
            returns_struct = true;
            let mut next_out_loc = 0u32;
            emit_out_stmts.push_str(&format!(
                "  auto __rm_ret = __rosemary_orig_{}({});\n",
                span.name,
                call_args.join(", ")
            ));
            for (f_idx, field) in fields.iter().enumerate() {
                let (val_ty, _signed) = parse_msl_value_type(&field.raw_ty).ok_or_else(|| {
                    syntax_err(format!(
                        "unsupported return struct field type `{}` on `{}`",
                        field.raw_ty, field.name
                    ))
                })?;
                let (binding, link_name, invariant) =
                    parse_stage_out_field(field, span.stage, &mut next_out_loc)?;
                let ir_ty = stage_interface_ty(&val_ty, binding);
                outputs.push(GraphicsOutputDesc {
                    field_name: Some(field.name.clone()),
                    link_name: Some(link_name),
                    ir_ty,
                    binding,
                    invariant,
                });
                emit_out_stmts.push_str(&format!(
                    "  __rosemary_emit_out({f_idx}u, __rm_ret.{});\n",
                    field.name
                ));
            }
        } else if let Some((val_ty, _signed)) = parse_msl_value_type(&ret_clean) {
            let binding = match span.stage {
                Stage::Vertex => StageBinding::Builtin(Builtin::Position),
                _ => StageBinding::RenderTarget { index: 0 },
            };
            let ir_ty = stage_interface_ty(&val_ty, binding);
            outputs.push(GraphicsOutputDesc {
                field_name: None,
                link_name: None,
                ir_ty,
                binding,
                invariant: false,
            });
            emit_out_stmts.push_str(&format!(
                "  auto __rm_ret = __rosemary_orig_{}({});\n",
                span.name,
                call_args.join(", ")
            ));
            emit_out_stmts.push_str("  __rosemary_emit_out(0u, __rm_ret);\n");
        } else {
            return Err(syntax_err(format!(
                "unsupported entry point return type `{ret_clean}` on `{}`",
                span.name
            )));
        }

        // Rewrite the original entry point header in-place.
        rewritten.push_str(&format!(
            "static inline __attribute__((always_inline)) {} __rosemary_orig_{}({}) ",
            span.ret_type,
            span.name,
            orig_params.join(", ")
        ));
        cursor = span.body_open;

        // Append the `extern "C"` wrapper at EOF.
        wrappers.push_str(&format!(
            "\nextern \"C\" __attribute__((used)) void {}({}) {{\n{}{}}}\n",
            span.name,
            wrapper_sig_params.join(", "),
            wrapper_body_prefix,
            emit_out_stmts
        ));

        entries.push(GraphicsEntryDesc {
            name: span.name.clone(),
            stage: span.stage,
            early_fragment_tests: span.early_fragment_tests,
            wrapper_params: wrapper_param_descs,
            outputs,
            returns_struct,
        });
    }
    rewritten.push_str(&source[cursor..]);

    // Apply C++17 MSL compatibility rewrites to the original source (not the wrapper).
    let with_externs = super::super::preprocess::add_extern_to_global_decls(&rewritten);
    let with_fc = rewrite_function_constant_attrs(&with_externs);
    let mut final_src = rewrite_graphics_vec_ctors(&with_fc);
    final_src.push_str(&wrappers);

    Ok((final_src, entries))
}

/// Rewrite `[[function_constant(N)]]` to `__attribute__((annotate("metal_fc:N")))`
/// while preserving line numbers.
fn rewrite_function_constant_attrs(source: &str) -> String {
    if !source.contains("function_constant(") {
        return source.to_string();
    }
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push_str(&source[start..i]);
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let start = i;
            i = skip_string(bytes, i);
            out.push_str(&source[start..i]);
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'[' {
            if let Some(rel) = source[i + 2..].find("]]") {
                let inner = source[i + 2..i + 2 + rel].trim();
                if let Some(rest) = inner.strip_prefix("function_constant(") {
                    if let Some(arg) = rest.strip_suffix(')') {
                        out.push_str(&format!(
                            "__attribute__((annotate(\"metal_fc:{}\")))",
                            arg.trim()
                        ));
                        i = i + 2 + rel + 2;
                        continue;
                    }
                }
            }
        }
        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Rewrite MSL vector constructors `VecType(args...)` ->
/// `__rosemary_vec_ctor<VecType>(args...)` (and `VecType()` -> `VecType{}`),
/// enabling sub-vector flattening (`float4(v3, 1.0f)`), vector type conversions
/// (`float2(half2_val)`), and mixed-sign construction (`int2(u, v)`) in Clang.
fn rewrite_graphics_vec_ctors(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 256);
    let mut i = 0usize;

    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            out.push_str(&source[start..i]);
            continue;
        }
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let start = i;
            i = skip_string(bytes, i);
            out.push_str(&source[start..i]);
            continue;
        }
        if is_ident_start(bytes[i]) {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_cont(bytes[i]) {
                i += 1;
            }
            let ident = &source[start..i];
            if VEC_CTOR_TYPES.contains(&ident)
                && i < bytes.len()
                && bytes[i] == b'('
                && !preceded_by_non_ctor_context(&out)
            {
                if let Some(close) = find_matching_delim(bytes, i, b'(', b')') {
                    let inner_raw = &source[i + 1..close];
                    let inner_trim = inner_raw.trim();
                    // Skip C declarators like `float4 (*p)[]` or `float4 (&a)[]`.
                    if !inner_trim.starts_with('*') && !inner_trim.starts_with('&') {
                        if inner_trim.is_empty() {
                            out.push_str(ident);
                            out.push_str("{}");
                        } else {
                            let inner = rewrite_graphics_vec_ctors(inner_raw);
                            out.push_str("__rosemary_vec_ctor<");
                            out.push_str(ident);
                            out.push_str(">(");
                            out.push_str(&inner);
                            out.push(')');
                        }
                        i = close + 1;
                        continue;
                    }
                }
            }
            out.push_str(ident);
            continue;
        }
        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn preceded_by_non_ctor_context(preceding: &str) -> bool {
    let trimmed = preceding.trim_end();
    if trimmed.ends_with('.') || trimmed.ends_with("->") || trimmed.ends_with("::") {
        return true;
    }
    for kw in ["operator", "using", "typedef", "struct", "class"] {
        if let Some(rest) = trimmed.strip_suffix(kw) {
            if rest
                .bytes()
                .last()
                .is_none_or(|b| !is_ident_cont(b))
            {
                return true;
            }
        }
    }
    false
}
