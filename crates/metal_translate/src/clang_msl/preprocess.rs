//! Deterministic MSL-to-C++17 source pre-pass for the Clang SPIR-64 frontend.
//!
//! Preserves 1-to-1 line numbering so Clang diagnostics map straight back to
//! original MSL lines.

const METAL_BUILTIN_ATTRS: &[&str] = &[
    "thread_position_in_grid",
    "thread_position_in_threadgroup",
    "threads_per_threadgroup",
    "threadgroup_position_in_grid",
    "threads_per_simdgroup",
    "thread_index_in_simdgroup",
    "simdgroup_index_in_threadgroup",
    "simdgroups_per_threadgroup",
    "threads_per_grid",
    "threadgroups_per_grid",
];

const VECTOR_TYPES: &[&str] = &[
    "float2", "float3", "float4", "int2", "int3", "int4", "uint2", "uint3", "uint4", "uchar2",
    "uchar3", "uchar4", "ushort2", "ushort3", "ushort4", "half2", "half3", "half4",
];

/// Rewrite MSL-only syntax into standard C++17 accepted by Clang with the
/// embedded `<metal_stdlib>` shim headers.
pub fn preprocess_msl(source: &str) -> String {
    let deduped = dedup_address_space_overloads(source);
    let with_externs = add_extern_to_global_decls(&deduped);
    let with_attrs = rewrite_msl_attributes(&with_externs);
    rewrite_vector_constructors(&with_attrs)
}

/// Normalize a declaration/signature fragment by stripping address-space
/// qualifiers (`device`, `thread`, `ccl_global`, `ccl_private`) and collapsing
/// whitespace so duplicate overloads that collide under flat C++17 can be
/// identified.
fn normalize_signature(text: &str) -> (String, bool, bool) {
    let mut out = String::with_capacity(text.len());
    let mut has_global = false;
    let mut has_private = false;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &text[start..i];
            match ident {
                "device" | "ccl_global" => {
                    has_global = true;
                }
                "thread" | "ccl_private" => {
                    has_private = true;
                }
                _ => {
                    if !out.is_empty() && !out.ends_with(' ') {
                        out.push(' ');
                    }
                    out.push_str(ident);
                }
            }
        } else if b.is_ascii_whitespace() {
            i += 1;
        } else {
            out.push(b as char);
            i += 1;
        }
    }
    (out, has_global, has_private)
}

fn is_control_flow_header(header: &str) -> bool {
    let first = header
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .find(|s| !s.is_empty());
    matches!(first, Some("if" | "for" | "while" | "switch" | "catch"))
}

/// Extract function/method signature headers (normalized, with global/private
/// flags) from a slice of source lines.
fn extract_block_signatures(lines: &[&str]) -> Vec<(String, bool, bool)> {
    let mut sigs = Vec::new();
    let mut i = 0;
    let mut fn_brace_depth: usize = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
        {
            i += 1;
            continue;
        }
        if fn_brace_depth == 0 {
            // Accumulate a potential function/method header up to `{` or `;`.
            let mut header = String::new();
            let mut j = i;
            let mut found_open_brace = false;
            let mut open_line_rest = "";
            while j < lines.len() {
                let line = lines[j].trim();
                if line.starts_with('#') || line.starts_with("//") {
                    j += 1;
                    continue;
                }
                if let Some(pos) = line.find('{') {
                    header.push(' ');
                    header.push_str(&line[..pos]);
                    found_open_brace = true;
                    open_line_rest = &line[pos..];
                    j += 1;
                    break;
                }
                if line.contains(';') {
                    j += 1;
                    break;
                }
                header.push(' ');
                header.push_str(line);
                j += 1;
            }
            if found_open_brace
                && header.contains('(')
                && header.contains(')')
                && !is_control_flow_header(&header)
            {
                // Only enter `fn_brace_depth` for actual function/method bodies,
                // NOT `struct Foo {` or `namespace {`, so methods inside structs
                // are extracted properly.
                for ch in open_line_rest.chars() {
                    match ch {
                        '{' => fn_brace_depth += 1,
                        '}' => fn_brace_depth = fn_brace_depth.saturating_sub(1),
                        _ => {}
                    }
                }
                let (norm, g, p) = normalize_signature(&header);
                if g || p {
                    sigs.push((norm, g, p));
                }
            }
            i = j;
        } else {
            for ch in trimmed.chars() {
                match ch {
                    '{' => fn_brace_depth += 1,
                    '}' => fn_brace_depth = fn_brace_depth.saturating_sub(1),
                    _ => {}
                }
            }
            i += 1;
        }
    }
    sigs
}

/// Comment out `#ifdef __KERNEL_METAL__` overload blocks (and consecutive
/// plain-MSL sibling overloads) that duplicate a sibling definition differing
/// only in `device`/`thread` (`ccl_global`/`ccl_private`).
fn dedup_address_space_overloads(source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let trailing_newline = source.ends_with('\n');
    let mut comment_out = vec![false; lines.len()];

    // Pass 1: `#ifdef __KERNEL_METAL__` ... `#endif` blocks whose definitions
    // all match a sibling definition with the opposite address-space qualifier
    // within a local window.
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();
        if trimmed == "#ifdef __KERNEL_METAL__" || trimmed == "#if defined(__KERNEL_METAL__)" {
            let mut depth = 1usize;
            let mut end = i + 1;
            let mut has_else = false;
            while end < lines.len() && depth > 0 {
                let t = lines[end].trim();
                if let Some(rest) = t.strip_prefix('#') {
                    let kw = rest.trim_start();
                    if kw.starts_with("if") {
                        depth += 1;
                    } else if kw.starts_with("endif") {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    } else if depth == 1 && (kw.starts_with("else") || kw.starts_with("elif")) {
                        has_else = true;
                    }
                }
                end += 1;
            }
            if depth == 0 && !has_else && end < lines.len() {
                let inner = &lines[i + 1..end];
                let inner_sigs = extract_block_signatures(inner);
                if !inner_sigs.is_empty() {
                    let before_start = i.saturating_sub(80);
                    let after_end = (end + 1 + 40).min(lines.len());
                    let mut sibling_sigs = extract_block_signatures(&lines[before_start..i]);
                    sibling_sigs.extend(extract_block_signatures(&lines[end + 1..after_end]));

                    let all_duplicated = inner_sigs.iter().all(|(norm, g, p)| {
                        sibling_sigs.iter().any(|(snorm, sg, sp)| {
                            snorm == norm && ((*g && *sp) || (*p && *sg))
                        })
                    });
                    if all_duplicated {
                        for flag in &mut comment_out[i..=end] {
                            *flag = true;
                        }
                        i = end + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }

    // Pass 2: plain-MSL top-level consecutive overloads differing only in
    // `device`/`thread` (`ccl_global`/`ccl_private`).
    let mut seen_top_level: Vec<(String, bool, bool)> = Vec::new();
    let mut brace_depth: usize = 0;
    let mut idx = 0;
    while idx < lines.len() {
        if comment_out[idx] {
            idx += 1;
            continue;
        }
        let trimmed = lines[idx].trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("//")
            || trimmed.starts_with("/*")
            || trimmed.starts_with('*')
        {
            if trimmed.starts_with('#') && (trimmed.contains("endif") || trimmed.contains("else")) {
                // Reset on conditional boundaries to avoid false positives across
                // mutually exclusive `#if`/`#else` branches.
                seen_top_level.clear();
            }
            idx += 1;
            continue;
        }
        if brace_depth == 0 {
            let start = idx;
            let mut header = String::new();
            let mut j = idx;
            let mut found_open = false;
            while j < lines.len() && !comment_out[j] {
                let l = lines[j].trim();
                if l.starts_with('#') || l.starts_with("//") {
                    break;
                }
                if let Some(pos) = l.find('{') {
                    header.push(' ');
                    header.push_str(&l[..pos]);
                    found_open = true;
                    break;
                }
                if l.contains(';') {
                    break;
                }
                header.push(' ');
                header.push_str(l);
                j += 1;
            }
            if found_open && header.contains('(') && header.contains(')') {
                let (norm, g, p) = normalize_signature(&header);
                if g || p {
                    let is_dup = seen_top_level
                        .iter()
                        .any(|(snorm, sg, sp)| *snorm == norm && ((g && *sp) || (p && *sg)));
                    if is_dup {
                        // Find closing brace of this definition.
                        let mut d = 0usize;
                        let mut k = j;
                        let mut started = false;
                        while k < lines.len() {
                            for ch in lines[k].chars() {
                                if ch == '{' {
                                    d += 1;
                                    started = true;
                                } else if ch == '}' {
                                    d = d.saturating_sub(1);
                                }
                            }
                            if started && d == 0 {
                                break;
                            }
                            k += 1;
                        }
                        if started && d == 0 && k < lines.len() {
                            for flag in &mut comment_out[start..=k] {
                                *flag = true;
                            }
                            idx = k + 1;
                            continue;
                        }
                    } else {
                        seen_top_level.push((norm, g, p));
                    }
                }
            }
        }
        for ch in trimmed.chars() {
            match ch {
                '{' => brace_depth += 1,
                '}' => brace_depth = brace_depth.saturating_sub(1),
                _ => {}
            }
        }
        idx += 1;
    }

    let mut out = String::with_capacity(source.len() + 256);
    for (line_idx, line) in lines.iter().enumerate() {
        if comment_out[line_idx] {
            out.push_str("// [msl-dedup] ");
        }
        out.push_str(line);
        if line_idx + 1 < lines.len() || trailing_newline {
            out.push('\n');
        }
    }
    out
}

/// Prepend `extern ` to uninitialized file-scope declarations of Metal
/// `[[function_constant(...)]]` variables and global Metal builtin variables.
fn add_extern_to_global_decls(source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let trailing_newline = source.ends_with('\n');
    let mut out = String::with_capacity(source.len() + 256);

    for (idx, line) in lines.iter().enumerate() {
        let trimmed = line.trim_start();
        let leading_ws = &line[..line.len() - trimmed.len()];

        let already_extern = trimmed.starts_with("extern ");
        let (has_static, after_static) = match trimmed.strip_prefix("static ") {
            Some(rest) => (true, rest.trim_start()),
            None => (false, trimmed),
        };
        let starts_const =
            after_static.starts_with("const ") || after_static.starts_with("constant ");
        let code_part = after_static
            .split_once("//")
            .map_or(after_static, |(before, _)| before);

        let needs_extern = if !already_extern && starts_const && !code_part.contains('=') {
            let trimmed_end = code_part.trim_end();
            // Case 1: Single-line declaration ending with `;` containing a
            // function_constant or global Metal builtin attribute.
            if trimmed_end.ends_with(';') {
                contains_fc_or_builtin_attr(code_part)
            } else if trimmed_end.ends_with('\\') {
                // Case 2: Macro continuation line whose next line carries
                // `[[function_constant(...)]];` (e.g. Cycles's KERNEL_STRUCT_MEMBER).
                lines
                    .get(idx + 1)
                    .is_some_and(|next| next.contains("function_constant(") && next.contains(';'))
            } else {
                false
            }
        } else {
            false
        };

        if needs_extern {
            out.push_str(leading_ws);
            out.push_str("extern ");
            out.push_str(if has_static { after_static } else { trimmed });
        } else {
            out.push_str(line);
        }
        if idx + 1 < lines.len() || trailing_newline {
            out.push('\n');
        }
    }
    out
}

fn contains_fc_or_builtin_attr(line: &str) -> bool {
    if line.contains("function_constant(") {
        return true;
    }
    if !line.contains("[[") {
        return false;
    }
    METAL_BUILTIN_ATTRS
        .iter()
        .any(|attr| line.contains(attr))
}

/// Rewrite `[[threadgroup(N)]]`, `[[buffer(N)]]`, and `[[function_constant(...)]]`
/// into `[[clang::annotate(...)]]` attributes while skipping comments and
/// string literals.
fn rewrite_msl_attributes(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 256);
    let mut i = 0;
    while i < bytes.len() {
        // Line comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }
        // Block comment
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
        // String or char literal
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }
        // Potential `[[ ... ]]` attribute
        if i + 1 < bytes.len() && bytes[i] == b'[' && bytes[i + 1] == b'['
            && let Some(close_rel) = source[i + 2..].find("]]") {
                let inner = source[i + 2..i + 2 + close_rel].trim();
                if let Some(replacement) = rewrite_single_attribute(inner) {
                    out.push_str(&replacement);
                    i = i + 2 + close_rel + 2;
                    continue;
                }
            }
        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn rewrite_single_attribute(inner: &str) -> Option<String> {
    if let Some(arg) = strip_attr_call(inner, "threadgroup") {
        return Some(format!("[[clang::annotate(\"msl:threadgroup:{arg}\")]]"));
    }
    if let Some(arg) = strip_attr_call(inner, "buffer") {
        return Some(format!("[[clang::annotate(\"msl:buffer:{arg}\")]]"));
    }
    if let Some(arg) = strip_attr_call(inner, "function_constant") {
        // Emit a weak zero-initialized definition annotated with the exact
        // evaluated constant index (`(unsigned)(arg)`). Weak linkage prevents
        // Clang from constant-folding reads to 0 while ensuring Clang emits
        // `@llvm.global.annotations` even for macro-expanded enum indices such
        // as Cycles's `KernelData_##parent##_##name`.
        return Some(format!(
            "[[clang::annotate(\"msl:fc\", (unsigned)({arg}))]] __attribute__((weak)) = {{}}"
        ));
    }
    if METAL_BUILTIN_ATTRS.contains(&inner) {
        return Some(format!("[[clang::annotate(\"msl:builtin:{inner}\")]]"));
    }
    None
}

fn strip_attr_call<'a>(inner: &'a str, name: &str) -> Option<&'a str> {
    let rest = inner.strip_prefix(name)?.trim_start();
    let rest = rest.strip_prefix('(')?;
    let rest = rest.strip_suffix(')')?;
    Some(rest.trim())
}

/// Rewrite multi-argument MSL vector constructors like `float3(x, y, z)` into
/// C++17 brace initialization `float3{x, y, z}` while skipping comments,
/// strings, single-argument splat casts, and member/operator references.
fn rewrite_vector_constructors(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;

    while i < bytes.len() {
        // Line comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }
        // Block comment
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
        // String or char literal
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
            let start = i;
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 2;
                    continue;
                }
                if bytes[i] == quote {
                    i += 1;
                    break;
                }
                i += 1;
            }
            out.push_str(&source[start..i]);
            continue;
        }
        // Identifier
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &source[start..i];
            if VECTOR_TYPES.contains(&ident)
                && i < bytes.len()
                && bytes[i] == b'('
                && !preceded_by_member_or_operator(&out)
                && let Some((close_idx, has_top_level_comma)) = find_matching_paren(bytes, i)
                    && has_top_level_comma {
                        // Recursively rewrite inner arguments too.
                        let inner = rewrite_vector_constructors(&source[i + 1..close_idx]);
                        out.push_str(ident);
                        out.push('{');
                        out.push_str(&inner);
                        out.push('}');
                        i = close_idx + 1;
                        continue;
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

fn preceded_by_member_or_operator(preceding: &str) -> bool {
    let trimmed = preceding.trim_end();
    if trimmed.ends_with('.') || trimmed.ends_with("->") || trimmed.ends_with("::") {
        return true;
    }
    if let Some(rest) = trimmed.strip_suffix("operator") {
        return rest
            .bytes()
            .last()
            .is_none_or(|b| !(b.is_ascii_alphanumeric() || b == b'_'));
    }
    false
}

/// Starting at `bytes[open_idx] == b'('`, find the matching `')'` and report
/// whether there was at least one top-level comma (depth == 1) inside.
fn find_matching_paren(bytes: &[u8], open_idx: usize) -> Option<(usize, bool)> {
    let mut depth = 0usize;
    let mut has_comma = false;
    let mut i = open_idx;
    while i < bytes.len() {
        match bytes[i] {
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'/' => {
                i += 2;
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if i + 1 < bytes.len() && bytes[i + 1] == b'*' => {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            }
            b'"' | b'\'' => {
                let q = bytes[i];
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == q {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
            }
            b'(' => {
                depth += 1;
                i += 1;
            }
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return Some((i, has_comma));
                }
                i += 1;
            }
            b',' if depth == 1 => {
                has_comma = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_attributes_and_preserves_lines() {
        let src = "\
kernel void k(device float *a [[buffer(0)]],
              threadgroup int *tg [[ threadgroup(0) ]]) {}
constant int fc [[function_constant(7)]];
const uint gid [[thread_position_in_grid]];
";
        let out = preprocess_msl(src);
        assert_eq!(out.lines().count(), src.lines().count());
        assert!(out.contains(r#"[[clang::annotate("msl:buffer:0")]]"#));
        assert!(out.contains(r#"[[clang::annotate("msl:threadgroup:0")]]"#));
        assert!(out.contains(
            r#"extern constant int fc [[clang::annotate("msl:fc", (unsigned)(7))]] __attribute__((weak)) = {};"#
        ));
        assert!(out.contains(
            r#"extern const uint gid [[clang::annotate("msl:builtin:thread_position_in_grid")]];"#
        ));
    }

    #[test]
    fn rewrites_nested_vector_constructors_but_not_splats_or_comments() {
        let src = "\
// float3(1, 2, 3) in comment stays
float3 a = float3(1.0f);
float4 b = float4(float2(x, y), z, w);
";
        let out = preprocess_msl(src);
        assert!(out.contains("// float3(1, 2, 3) in comment stays"));
        assert!(out.contains("float3 a = float3(1.0f);"));
        assert!(out.contains("float4 b = float4{float2{x, y}, z, w};"));
    }

    #[test]
    fn dedups_device_and_thread_overloads() {
        let src = "\
inline float foo(device float *p) { return *p; }
inline float foo(thread float *p) { return *p; }
";
        let out = preprocess_msl(src);
        assert!(out.contains("inline float foo(device float *p)"));
        assert!(out.contains("// [msl-dedup] inline float foo(thread float *p)"));
    }
}
