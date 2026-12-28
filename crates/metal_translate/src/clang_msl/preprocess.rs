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

/// Deterministic non-zero 32-bit FNV-1a ID for a Metal `[[intersection(...)]]`
/// function name. Guaranteed `>= 0x100` so it never collides with `0` (empty
/// slot) or 1-based declaration indices `1..=255`.
pub fn intersection_fn_id(name: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in name.as_bytes() {
        hash ^= u32::from(b);
        hash = hash.wrapping_mul(0x0100_0193);
    }
    if hash < 0x100 {
        hash | 0x100
    } else {
        hash
    }
}

/// Rewrite MSL-only syntax into standard C++17 accepted by Clang with the
/// embedded `<metal_stdlib>` shim headers.
pub fn preprocess_msl(source: &str) -> String {
    let deduped = dedup_address_space_overloads(source);
    let with_externs = add_extern_to_global_decls(&deduped);
    let with_rt = lower_metalrt_intersections(&with_externs);
    let with_restrict = add_restrict_to_constant_kernel_params(&with_rt);
    let with_attrs = rewrite_msl_attributes(&with_restrict);
    rewrite_vector_constructors(&with_attrs)
}

/// Extract all `[[intersection(...)]]` function names declared in `source`,
/// preserving source order without duplicates.
pub fn extract_intersection_function_names(source: &str) -> Vec<String> {
    if !source.contains("intersection(") {
        return Vec::new();
    }
    let bytes = source.as_bytes();
    let mut names = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        // Line comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // String or char literal
        if bytes[i] == b'"' || bytes[i] == b'\'' {
            let quote = bytes[i];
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
            continue;
        }
        if i + 1 < bytes.len()
            && bytes[i] == b'['
            && bytes[i + 1] == b'['
            && let Some(close_rel) = source[i + 2..].find("]]")
        {
            let attr_end = i + 2 + close_rel + 2;
            let inner = source[i + 2..i + 2 + close_rel].trim();
            if strip_attr_call(inner, "intersection").is_some()
                && let Some((fn_name, _open_paren, close_paren)) =
                    find_intersection_fn_signature(source, attr_end)
            {
                if !names.contains(&fn_name) {
                    names.push(fn_name);
                }
                i = close_paren + 1;
                continue;
            }
        }
        let ch = source[i..].chars().next().unwrap();
        i += ch.len_utf8();
    }
    names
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
pub(crate) fn add_extern_to_global_decls(source: &str) -> String {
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

/// Add `__restrict__` to Metal `constant` (and `ccl_constant`) pointer and
/// reference parameters on `kernel void ...(...)` definitions so Clang emits
/// LLVM `noalias` without altering C++ overload/template compatibility.
/// Preserves 1-to-1 line numbering.
fn add_restrict_to_constant_kernel_params(source: &str) -> String {
    if !source.contains("kernel") {
        return source.to_string();
    }
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 256);
    let mut i = 0usize;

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

        // Look for standalone `kernel` keyword.
        let at_word_start = i == 0 || !is_ident_char(bytes[i - 1]);
        if at_word_start
            && source[i..].starts_with("kernel")
            && (i + 6 >= bytes.len() || !is_ident_char(bytes[i + 6]))
        {
            if let Some((open_paren, close_paren)) = find_kernel_param_list(source, i + 6) {
                out.push_str(&source[i..=open_paren]);
                let params = &source[open_paren + 1..close_paren];
                out.push_str(&annotate_constant_params(params));
                out.push(')');
                i = close_paren + 1;
                continue;
            }
        }

        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_ws_and_continuations(bytes: &[u8], mut i: usize) -> usize {
    loop {
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i + 1 < bytes.len() && bytes[i] == b'\\' && bytes[i + 1] == b'\n' {
            i += 2;
            continue;
        }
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
        break;
    }
    i
}

/// Starting immediately after `kernel`, match `void <name> ( ... )` (allowing
/// macro token-pasting `##` in the name) and return `(open_paren, close_paren)`.
fn find_kernel_param_list(source: &str, start: usize) -> Option<(usize, usize)> {
    let bytes = source.as_bytes();
    let mut i = skip_ws_and_continuations(bytes, start);
    if !source[i..].starts_with("void") || (i + 4 < bytes.len() && is_ident_char(bytes[i + 4])) {
        return None;
    }
    i = skip_ws_and_continuations(bytes, i + 4);

    // Expect at least one identifier token for the kernel name (allowing `##`).
    let mut saw_ident = false;
    while i < bytes.len() {
        if bytes[i] == b'(' {
            if !saw_ident {
                return None;
            }
            let open_paren = i;
            let mut depth = 1usize;
            i += 1;
            while i < bytes.len() && depth > 0 {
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
                    continue;
                }
                match bytes[i] {
                    b'(' => depth += 1,
                    b')' => {
                        depth -= 1;
                        if depth == 0 {
                            return Some((open_paren, i));
                        }
                    }
                    _ => {}
                }
                i += 1;
            }
            return None;
        } else if is_ident_char(bytes[i]) {
            saw_ident = true;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            i = skip_ws_and_continuations(bytes, i);
        } else if i + 1 < bytes.len() && bytes[i] == b'#' && bytes[i + 1] == b'#' {
            i = skip_ws_and_continuations(bytes, i + 2);
        } else {
            return None;
        }
    }
    None
}

fn annotate_constant_params(params: &str) -> String {
    let bytes = params.as_bytes();
    let mut out = String::with_capacity(params.len() + 64);
    let mut start = 0usize;
    let mut paren_d = 0usize;
    let mut angle_d = 0usize;
    let mut bracket_d = 0usize;
    let mut i = 0usize;

    while i <= bytes.len() {
        let is_sep = i == bytes.len()
            || (bytes[i] == b',' && paren_d == 0 && angle_d == 0 && bracket_d == 0);
        if is_sep {
            out.push_str(&annotate_single_constant_param(&params[start..i]));
            if i < bytes.len() {
                out.push(',');
            }
            start = i + 1;
            i += 1;
            continue;
        }
        match bytes[i] {
            b'(' => paren_d += 1,
            b')' => paren_d = paren_d.saturating_sub(1),
            b'<' => angle_d += 1,
            b'>' => angle_d = angle_d.saturating_sub(1),
            b'[' => bracket_d += 1,
            b']' => bracket_d = bracket_d.saturating_sub(1),
            _ => {}
        }
        i += 1;
    }
    out
}

fn annotate_single_constant_param(param: &str) -> String {
    let bytes = param.as_bytes();
    let mut has_constant = false;
    let mut has_restrict = false;
    let mut last_ptr_or_ref: Option<usize> = None;
    let mut paren_d = 0usize;
    let mut angle_d = 0usize;
    let mut bracket_d = 0usize;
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
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_char(bytes[i]) {
                i += 1;
            }
            if paren_d == 0 && angle_d == 0 && bracket_d == 0 {
                match &param[start..i] {
                    "constant" | "ccl_constant" => has_constant = true,
                    "restrict" | "__restrict" | "__restrict__" | "ccl_restrict" => {
                        has_restrict = true;
                    }
                    _ => {}
                }
            }
            continue;
        }
        match bytes[i] {
            b'(' => paren_d += 1,
            b')' => paren_d = paren_d.saturating_sub(1),
            b'<' => angle_d += 1,
            b'>' => angle_d = angle_d.saturating_sub(1),
            b'[' => bracket_d += 1,
            b']' => bracket_d = bracket_d.saturating_sub(1),
            b'*' if paren_d == 0 && angle_d == 0 && bracket_d == 0 => {
                last_ptr_or_ref = Some(i);
            }
            b'&' if paren_d == 0 && angle_d == 0 && bracket_d == 0 => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'&' {
                    i += 2;
                    continue;
                }
                last_ptr_or_ref = Some(i);
            }
            _ => {}
        }
        i += 1;
    }

    if !has_constant || has_restrict {
        return param.to_string();
    }
    let Some(pos) = last_ptr_or_ref else {
        return param.to_string();
    };
    let mut out = String::with_capacity(param.len() + 14);
    out.push_str(&param[..=pos]);
    out.push_str("__restrict__ ");
    out.push_str(&param[pos + 1..]);
    out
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum IntersectionKind {
    Triangle,
    BoundingBox,
    Curve,
}

#[derive(Clone, Debug)]
struct IntersectionHandler {
    kind: IntersectionKind,
    name: String,
    decl_index: u32,
    hash_id: u32,
    payload_type: Option<String>,
    call_args: String,
    pp_guard: Option<String>,
}

/// Active `#if`/`#ifdef`/`#ifndef`/`#elif`/`#else` condition stack frame.
#[derive(Clone, Debug)]
struct PpFrame {
    /// Condition expressions for previous branches of this `#if` chain.
    prev_conds: Vec<String>,
    /// Condition expression for the currently active branch.
    active_cond: String,
}

fn push_pp_directive(stack: &mut Vec<PpFrame>, line: &str) {
    let trimmed = line.trim();
    let Some(rest) = trimmed.strip_prefix('#') else {
        return;
    };
    let rest = rest.trim_start();
    // Strip trailing line comment from preprocessor expression.
    let rest = rest.split("//").next().unwrap_or(rest).trim();
    if let Some(sym) = rest.strip_prefix("ifdef").and_then(|s| s.strip_prefix(|c: char| c.is_ascii_whitespace())) {
        let sym = sym.trim();
        stack.push(PpFrame {
            prev_conds: Vec::new(),
            active_cond: format!("defined({sym})"),
        });
    } else if let Some(sym) = rest.strip_prefix("ifndef").and_then(|s| s.strip_prefix(|c: char| c.is_ascii_whitespace())) {
        let sym = sym.trim();
        stack.push(PpFrame {
            prev_conds: Vec::new(),
            active_cond: format!("!defined({sym})"),
        });
    } else if let Some(expr) = rest.strip_prefix("if").and_then(|s| s.strip_prefix(|c: char| c.is_ascii_whitespace() || c == '(')) {
        let expr = if rest.as_bytes().get(2) == Some(&b'(') {
            format!("({expr}")
        } else {
            expr.trim().to_string()
        };
        stack.push(PpFrame {
            prev_conds: Vec::new(),
            active_cond: format!("({expr})"),
        });
    } else if let Some(expr) = rest.strip_prefix("elif").and_then(|s| s.strip_prefix(|c: char| c.is_ascii_whitespace() || c == '(')) {
        let expr = if rest.as_bytes().get(4) == Some(&b'(') {
            format!("({expr}")
        } else {
            expr.trim().to_string()
        };
        if let Some(top) = stack.last_mut() {
            top.prev_conds.push(top.active_cond.clone());
            let mut negated = String::new();
            for prev in &top.prev_conds {
                if !negated.is_empty() {
                    negated.push_str(" && ");
                }
                negated.push_str("!(");
                negated.push_str(prev);
                negated.push(')');
            }
            top.active_cond = format!("({negated}) && ({expr})");
        }
    } else if rest.starts_with("else") {
        if let Some(top) = stack.last_mut() {
            top.prev_conds.push(top.active_cond.clone());
            let mut negated = String::new();
            for prev in &top.prev_conds {
                if !negated.is_empty() {
                    negated.push_str(" && ");
                }
                negated.push_str("!(");
                negated.push_str(prev);
                negated.push(')');
            }
            top.active_cond = format!("({negated})");
        }
    } else if rest.starts_with("endif") {
        stack.pop();
    }
}

fn current_pp_guard(stack: &[PpFrame]) -> Option<String> {
    if stack.is_empty() {
        return None;
    }
    let mut guard = String::new();
    for frame in stack {
        if !guard.is_empty() {
            guard.push_str(" && ");
        }
        guard.push('(');
        guard.push_str(&frame.active_cond);
        guard.push(')');
    }
    Some(guard)
}

fn preserve_newlines(text: &str) -> String {
    let nl_count = text.bytes().filter(|&b| b == b'\n').count();
    "\n".repeat(nl_count)
}

/// Lower MetalRT `[[intersection(...)]]` functions, struct result attributes
/// (`[[accept_intersection]]`, `[[continue_search]]`, `[[distance]]`), and
/// append EOF C++17 dispatch templates for `intersector::intersect(...)`.
fn lower_metalrt_intersections(source: &str) -> String {
    let mentions_rt = source.contains("raytracing")
        || source.contains("metal_raytracing")
        || source.contains("[[intersection(")
        || source.contains("[[ intersection(")
        || source.contains("[[accept_intersection]]")
        || source.contains("[[continue_search]]");
    if !mentions_rt {
        return source.to_string();
    }

    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len() + 1024);
    let mut handlers: Vec<IntersectionHandler> = Vec::new();
    let mut pp_stack: Vec<PpFrame> = Vec::new();
    let mut i = 0usize;
    let mut at_line_start = true;

    while i < bytes.len() {
        // Track file-level preprocessor directives for handler guards.
        if at_line_start {
            let mut ws = i;
            while ws < bytes.len() && (bytes[ws] == b' ' || bytes[ws] == b'\t') {
                ws += 1;
            }
            if ws < bytes.len() && bytes[ws] == b'#' {
                let mut end = ws;
                while end < bytes.len() {
                    if bytes[end] == b'\n' {
                        break;
                    }
                    // Handle line continuations (`\\\n`) inside `#if`.
                    if bytes[end] == b'\\' && end + 1 < bytes.len() && bytes[end + 1] == b'\n' {
                        end += 2;
                        continue;
                    }
                    end += 1;
                }
                let directive_line = source[ws..end].replace("\\\n", " ");
                push_pp_directive(&mut pp_stack, &directive_line);
                out.push_str(&source[i..end]);
                i = end;
                at_line_start = false;
                continue;
            }
        }

        // Line comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            let start = i;
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            out.push_str(&source[start..i]);
            at_line_start = false;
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
            at_line_start = false;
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
            at_line_start = false;
            continue;
        }

        // Metal `[[ ... ]]` attributes
        if i + 1 < bytes.len()
            && bytes[i] == b'['
            && bytes[i + 1] == b'['
            && let Some(close_rel) = source[i + 2..].find("]]")
        {
            let attr_end = i + 2 + close_rel + 2;
            let raw_attr = &source[i..attr_end];
            let inner = source[i + 2..i + 2 + close_rel].trim();

            // 1. Struct field result attributes:
            //    `bool accept [[accept_intersection]];` -> `bool accept = false;`
            //    `bool continue_search [[continue_search]];` -> `bool continue_search = true;`
            //    `float distance [[distance]];` -> `float distance ;`
            if inner == "accept_intersection" || inner == "continue_search" || inner == "distance" {
                let after = source[attr_end..].trim_start();
                let is_struct_member = after.starts_with(';');
                let line_before = out.rsplit('\n').next().unwrap_or("");
                let already_init = line_before.contains('=');
                if is_struct_member && !already_init && inner == "accept_intersection" {
                    out.push_str("= false");
                } else if is_struct_member && !already_init && inner == "continue_search" {
                    out.push_str("= true");
                }
                out.push_str(&preserve_newlines(raw_attr));
                i = attr_end;
                at_line_start = false;
                continue;
            }

            // 2. `[[intersection(triangle|bounding_box|curve, ...)]]` function header
            if let Some(arg) = strip_attr_call(inner, "intersection") {
                let kind_tok = arg
                    .split(|c: char| c == ',' || c.is_ascii_whitespace())
                    .find(|s| !s.is_empty())
                    .unwrap_or("triangle");
                let kind = match kind_tok {
                    "bounding_box" => IntersectionKind::BoundingBox,
                    "curve" => IntersectionKind::Curve,
                    _ => IntersectionKind::Triangle,
                };
                if let Some((fn_name, open_paren, close_paren)) =
                    find_intersection_fn_signature(source, attr_end)
                {
                    let (cleaned_params, call_args, payload_type) =
                        lower_intersection_params(&source[open_paren + 1..close_paren]);
                    let decl_index = (handlers.len() as u32) + 1;
                    let hash_id = intersection_fn_id(&fn_name);
                    handlers.push(IntersectionHandler {
                        kind,
                        name: fn_name,
                        decl_index,
                        hash_id,
                        payload_type,
                        call_args,
                        pp_guard: current_pp_guard(&pp_stack),
                    });

                    // Replace `[[intersection(...)]]` with `static inline ` preserving line count.
                    out.push_str(&preserve_newlines(raw_attr));
                    out.push_str("static inline ");
                    // Copy return type, function name, and `(`.
                    out.push_str(&source[attr_end..=open_paren]);
                    // Emit cleaned parameter list + `)`.
                    out.push_str(&cleaned_params);
                    out.push(')');
                    i = close_paren + 1;
                    at_line_start = false;
                    continue;
                }
            }
        }

        let ch = source[i..].chars().next().unwrap();
        out.push(ch);
        at_line_start = ch == '\n';
        i += ch.len_utf8();
    }

    // Append primary template definitions for `__rosemary_rt::dispatch_triangle`
    // and `__rosemary_rt::dispatch_aabb` at EOF (preserves 1-to-1 line numbers
    // for the entire original source).
    append_metalrt_dispatch_eof(&mut out, &handlers);
    out
}

/// Starting immediately after `[[intersection(...)]]`, locate the function name
/// and the `(open_paren, close_paren)` byte indices of its parameter list.
fn find_intersection_fn_signature(source: &str, start: usize) -> Option<(String, usize, usize)> {
    let bytes = source.as_bytes();
    let mut i = start;
    let mut last_ident: Option<String> = None;
    let mut angle_depth = 0usize;

    while i < bytes.len() {
        // Line comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            continue;
        }
        // Preprocessor line
        if bytes[i] == b'#' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        match bytes[i] {
            b'<' => {
                angle_depth += 1;
                i += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                i += 1;
            }
            b'(' if angle_depth == 0 => {
                let (close_paren, _) = find_matching_paren(bytes, i)?;
                let name = last_ident?;
                return Some((name, i, close_paren));
            }
            b'{' | b';' => return None,
            b if b.is_ascii_alphabetic() || b == b'_' => {
                let s = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                if angle_depth == 0 {
                    last_ident = Some(source[s..i].to_string());
                }
            }
            _ => i += 1,
        }
    }
    None
}

/// Rewrite an `[[intersection(...)]]` parameter list into:
/// - `cleaned_params`: valid C++17 parameter list with Metal attributes stripped (preserving newlines)
/// - `call_args`: lowered argument expressions for EOF dispatch (preserving `#if`/`#endif` & commas)
/// - `payload_type`: raw parameter type of the `[[payload]]` parameter, if any
fn lower_intersection_params(params: &str) -> (String, String, Option<String>) {
    let bytes = params.as_bytes();
    let mut cleaned = String::with_capacity(params.len());
    let mut call_args = String::with_capacity(params.len());
    let mut payload_type: Option<String> = None;

    let mut seg_start = 0usize;
    let mut i = 0usize;
    let mut paren_depth = 0usize;
    let mut angle_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut at_line_start = true;

    let flush_param = |raw_seg: &str,
                       cleaned: &mut String,
                       call_args: &mut String,
                       payload_type: &mut Option<String>| {
        if raw_seg.trim().is_empty() {
            cleaned.push_str(raw_seg);
            return;
        }
        let (clean_seg, lowered_expr, maybe_payload) = lower_single_intersection_param(raw_seg);
        cleaned.push_str(&clean_seg);
        if let Some(pt) = maybe_payload {
            *payload_type = Some(pt);
        }
        call_args.push_str(&lowered_expr);
    };

    while i < bytes.len() {
        // Preprocessor directive line inside parameter list (e.g. `#if defined(__METALRT_MOTION__)`).
        if at_line_start && paren_depth == 0 && bracket_depth == 0 {
            let mut ws = i;
            while ws < bytes.len() && (bytes[ws] == b' ' || bytes[ws] == b'\t') {
                ws += 1;
            }
            if ws < bytes.len() && bytes[ws] == b'#' {
                flush_param(&params[seg_start..i], &mut cleaned, &mut call_args, &mut payload_type);
                let mut end = ws;
                while end < bytes.len() && bytes[end] != b'\n' {
                    end += 1;
                }
                if end < bytes.len() && bytes[end] == b'\n' {
                    end += 1;
                }
                let dir_line = &params[i..end];
                cleaned.push_str(dir_line);
                if !call_args.is_empty() && !call_args.ends_with('\n') {
                    call_args.push('\n');
                }
                call_args.push_str(dir_line);
                i = end;
                seg_start = i;
                at_line_start = true;
                continue;
            }
        }

        // Line comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            at_line_start = false;
            continue;
        }
        // Block comment
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
            at_line_start = false;
            continue;
        }

        match bytes[i] {
            b'(' => {
                paren_depth += 1;
                at_line_start = false;
                i += 1;
            }
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                at_line_start = false;
                i += 1;
            }
            b'<' => {
                angle_depth += 1;
                at_line_start = false;
                i += 1;
            }
            b'>' => {
                angle_depth = angle_depth.saturating_sub(1);
                at_line_start = false;
                i += 1;
            }
            b'[' => {
                bracket_depth += 1;
                at_line_start = false;
                i += 1;
            }
            b']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                at_line_start = false;
                i += 1;
            }
            b',' if paren_depth == 0 && angle_depth == 0 && bracket_depth == 0 => {
                flush_param(&params[seg_start..i], &mut cleaned, &mut call_args, &mut payload_type);
                cleaned.push(',');
                call_args.push_str(", ");
                i += 1;
                seg_start = i;
                at_line_start = false;
            }
            b'\n' => {
                at_line_start = true;
                i += 1;
            }
            _ => {
                at_line_start = false;
                i += 1;
            }
        }
    }

    flush_param(&params[seg_start..], &mut cleaned, &mut call_args, &mut payload_type);
    (cleaned, call_args, payload_type)
}

fn lower_single_intersection_param(seg: &str) -> (String, String, Option<String>) {
    // Strip any `[[ ... ]]` attributes from `seg`, capturing the Metal attribute name.
    let mut clean = String::with_capacity(seg.len());
    let mut found_attr: Option<String> = None;
    let bytes = seg.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len()
            && bytes[i] == b'['
            && bytes[i + 1] == b'['
            && let Some(close_rel) = seg[i + 2..].find("]]")
        {
            let attr_end = i + 2 + close_rel + 2;
            let inner = seg[i + 2..i + 2 + close_rel].trim();
            found_attr = Some(inner.to_string());
            clean.push_str(&preserve_newlines(&seg[i..attr_end]));
            i = attr_end;
            continue;
        }
        let ch = seg[i..].chars().next().unwrap();
        clean.push(ch);
        i += ch.len_utf8();
    }

    let param_type = strip_param_name(&clean);
    let mut payload_type = None;

    let expr = match found_attr.as_deref() {
        Some("payload") => {
            payload_type = Some(param_type.clone());
            "payload".to_string()
        }
        Some(a) if strip_attr_call(a, "buffer").is_some() => {
            let slot = strip_attr_call(a, "buffer").unwrap();
            format!("__rosemary_rt::buf_arg<{param_type}>::from_bda(ift->buffers[{slot}])")
        }
        Some("instance_id") => "__rosemary_rq_inst_id(rq, 0u)".to_string(),
        Some("user_instance_id") => "__rosemary_rt::user_instance_id(rq, 0u)".to_string(),
        Some("primitive_id") => "__rosemary_rq_prim_id(rq, 0u)".to_string(),
        Some("geometry_id") => "__rosemary_rq_geom_id(rq, 0u)".to_string(),
        Some("barycentric_coord") => "__rosemary_rq_bary(rq, 0u)".to_string(),
        Some("front_facing") => "__rosemary_rq_front_facing(rq, 0u)".to_string(),
        Some("distance") => "__rosemary_rq_t(rq, 0u)".to_string(),
        Some("origin" | "ray_origin") => "origin".to_string(),
        Some("direction" | "ray_direction") => "direction".to_string(),
        Some("min_distance") => "tmin".to_string(),
        Some("max_distance") => "__rosemary_rq_t(rq, 1u)".to_string(),
        Some("curve_parameter") => "0.0f".to_string(),
        Some("time") => "time".to_string(),
        Some("object_to_world_transform") => "__rosemary_rt::load_obj_to_world(rq, 0u)".to_string(),
        Some("world_to_object_transform") => "__rosemary_rt::load_world_to_obj(rq, 0u)".to_string(),
        _ => format!("({param_type}){{}}"),
    };

    (clean, expr, payload_type)
}

/// Remove the trailing parameter identifier from a C++ parameter declaration
/// (e.g. `constant KernelParamsMetal &launch_params_metal` -> `constant KernelParamsMetal &`).
fn strip_param_name(decl: &str) -> String {
    // Strip comments first.
    let mut no_comments = String::with_capacity(decl.len());
    let bytes = decl.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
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
        let ch = decl[i..].chars().next().unwrap();
        no_comments.push(ch);
        i += ch.len_utf8();
    }

    let trimmed = no_comments.trim();
    // Strip any default initializer `= ...`.
    let trimmed = trimmed.split('=').next().unwrap_or(trimmed).trim_end();
    if trimmed.is_empty() {
        return String::new();
    }

    // Find trailing identifier.
    let tb = trimmed.as_bytes();
    let end = tb.len();
    if !(tb[end - 1].is_ascii_alphanumeric() || tb[end - 1] == b'_') {
        return trimmed.to_string();
    }
    let mut start = end;
    while start > 0 && (tb[start - 1].is_ascii_alphanumeric() || tb[start - 1] == b'_') {
        start -= 1;
    }
    let ident = &trimmed[start..end];
    let prefix = trimmed[..start].trim_end();
    if prefix.is_empty() {
        return trimmed.to_string();
    }

    const TYPE_KEYWORDS: &[&str] = &[
        "void", "bool", "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong",
        "half", "float", "double", "signed", "unsigned", "const", "volatile", "constant",
        "device", "thread", "ray_data", "float2", "float3", "float4", "int2", "int3", "int4",
        "uint2", "uint3", "uint4", "float4x3", "float3x3",
    ];
    if TYPE_KEYWORDS.contains(&ident) || prefix.ends_with("::") {
        return trimmed.to_string();
    }
    prefix.to_string()
}

fn append_metalrt_dispatch_eof(out: &mut String, handlers: &[IntersectionHandler]) {
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str("namespace __rosemary_rt {\n");

    let tri_handlers: Vec<&IntersectionHandler> = handlers
        .iter()
        .filter(|h| h.kind == IntersectionKind::Triangle)
        .collect();

    // --- Triangle candidate dispatcher (scalar uint32_t return, single handler copy) ---
    out.push_str(
        "template<typename PayloadT>\n\
         inline uint32_t dispatch_triangle(uint32_t rq, uint64_t ift_bda,\n\
                                           float3 origin, float3 direction,\n\
                                           float tmin, float tmax, float time,\n\
                                           PayloadT &payload) {\n\
           (void)rq; (void)ift_bda; (void)origin; (void)direction;\n\
           (void)tmin; (void)tmax; (void)time; (void)payload;\n\
           if (ift_bda == 0ull) { return k_tri_default; }\n\
           const __attribute__((address_space(2))) ift_data *ift =\n\
               (const __attribute__((address_space(2))) ift_data *)ift_bda;\n\
           uint32_t inst_off = instance_ift_offset(rq, 0u);\n\
           uint32_t geom_id = __rosemary_rq_geom_id(rq, 0u);\n\
           uint32_t fn_id = ift->fn_ids[(inst_off + geom_id) & 15u];\n\
           if (fn_id == 0u && geom_id != 0u) { fn_id = ift->fn_ids[inst_off & 15u]; }\n\
           if (fn_id == 0u) { return k_tri_default; }\n",
    );

    if !tri_handlers.is_empty() {
        out.push_str("  uint32_t exact = 0u;\n  uint32_t fallback = 0u;\n");
        for h in &tri_handlers {
            emit_handler_select(out, h, false);
        }
        out.push_str(
            "  uint32_t target = (exact != 0u) ? exact : fallback;\n\
               switch (target) {\n",
        );
        for h in &tri_handlers {
            emit_handler_switch_case(out, h, "to_tri_outcome");
        }
        out.push_str("    default: break;\n  }\n");
    }
    out.push_str("  return k_tri_default;\n}\n");

    let aabb_handlers: Vec<&IntersectionHandler> = handlers
        .iter()
        .filter(|h| h.kind == IntersectionKind::BoundingBox)
        .collect();

    // --- Bounding-box (procedural AABB) candidate dispatcher (scalar uint64_t return, single copy) ---
    out.push_str(
        "template<typename PayloadT>\n\
         inline uint64_t dispatch_aabb(uint32_t rq, uint64_t ift_bda,\n\
                                       float3 origin, float3 direction,\n\
                                       float tmin, float tmax, float time,\n\
                                       PayloadT &payload) {\n\
           (void)rq; (void)ift_bda; (void)origin; (void)direction;\n\
           (void)tmin; (void)tmax; (void)time; (void)payload;\n\
           if (ift_bda == 0ull) { return pack_aabb_outcome(false, true, tmax); }\n\
           const __attribute__((address_space(2))) ift_data *ift =\n\
               (const __attribute__((address_space(2))) ift_data *)ift_bda;\n\
           uint32_t inst_off = instance_ift_offset(rq, 0u);\n\
           uint32_t geom_id = __rosemary_rq_geom_id(rq, 0u);\n\
           uint32_t fn_id = ift->fn_ids[(inst_off + geom_id) & 15u];\n\
           uint32_t fn_id_alt = ift->fn_ids[(inst_off + 2u) & 15u];\n",
    );

    if !aabb_handlers.is_empty() {
        out.push_str(
            "  uint32_t exact = 0u;\n\
               uint32_t exact_alt = 0u;\n\
               uint32_t fallback = 0u;\n",
        );
        for h in &aabb_handlers {
            emit_handler_select(out, h, true);
        }
        out.push_str(
            "  uint32_t target = (exact != 0u) ? exact : exact_alt;\n\
               if (target == 0u && (fn_id_alt != 0u || (fn_id != 0u && fn_id < 0x100u))) {\n\
                 target = fallback;\n\
               }\n\
               switch (target) {\n",
        );
        for h in &aabb_handlers {
            emit_handler_switch_case(out, h, "to_aabb_outcome");
        }
        out.push_str("    default: break;\n  }\n");
    }
    out.push_str("  return pack_aabb_outcome(false, true, tmax);\n}\n");
    out.push_str("} // namespace __rosemary_rt\n");
}

fn emit_handler_select(out: &mut String, h: &IntersectionHandler, check_alt: bool) {
    if let Some(ref guard) = h.pp_guard {
        out.push_str("#if ");
        out.push_str(guard);
        out.push('\n');
    }
    if let Some(ref pty) = h.payload_type {
        out.push_str(&format!(
            "  if constexpr (metal::is_same<decay_t<PayloadT>, decay_t<{pty}>>::value) {{\n"
        ));
    }
    out.push_str(&format!(
        "    if (fallback == 0u) {{ fallback = {}u; }}\n",
        h.decl_index
    ));
    out.push_str(&format!(
        "    if (exact == 0u && (fn_id == {:#x}u || fn_id == {}u)) {{ exact = {}u; }}\n",
        h.hash_id, h.decl_index, h.decl_index
    ));
    if check_alt {
        out.push_str(&format!(
            "    if (exact_alt == 0u && (fn_id_alt == {:#x}u || fn_id_alt == {}u)) {{ exact_alt = {}u; }}\n",
            h.hash_id, h.decl_index, h.decl_index
        ));
    }
    if h.payload_type.is_some() {
        out.push_str("  }\n");
    }
    if h.pp_guard.is_some() {
        out.push_str("#endif\n");
    }
}

fn emit_handler_switch_case(out: &mut String, h: &IntersectionHandler, outcome_fn: &str) {
    if let Some(ref guard) = h.pp_guard {
        out.push_str("#if ");
        out.push_str(guard);
        out.push('\n');
    }
    out.push_str(&format!("    case {}u: {{\n", h.decl_index));
    if let Some(ref pty) = h.payload_type {
        out.push_str(&format!(
            "      if constexpr (metal::is_same<decay_t<PayloadT>, decay_t<{pty}>>::value) {{\n"
        ));
    }
    out.push_str(&format!(
        "        return __rosemary_rt::{outcome_fn}({}(\n{}\n        ));\n",
        h.name, h.call_args
    ));
    if h.payload_type.is_some() {
        out.push_str("      }\n");
    }
    out.push_str("      break;\n    }\n");
    if h.pp_guard.is_some() {
        out.push_str("#endif\n");
    }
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

    #[test]
    fn lowers_metalrt_intersection_functions_and_emits_dispatch() {
        let src = r#"
struct HitResult {
  bool accept [[accept_intersection]];
  bool cont [[continue_search]];
  float dist [[distance]];
};

[[intersection(triangle, triangle_data, instancing)]]
bool tri_filter(uint uid [[user_instance_id]],
                uint prim [[primitive_id]],
                device const float *data [[buffer(0)]],
                ray_data float &payload [[payload]]) {
  payload = data[uid + prim];
  return true;
}

[[intersection(bounding_box, triangle_data, instancing)]]
HitResult aabb_hit(float3 org [[origin]],
                   float3 dir [[direction]],
                   float tmin [[min_distance]],
                   float tmax [[max_distance]]) {
  HitResult r;
  r.accept = true;
  r.dist = tmin + 0.5f * (tmax - tmin);
  return r;
}
"#;
        let out = preprocess_msl(src);
        assert!(out.contains("bool accept = false;"));
        assert!(out.contains("bool cont = true;"));
        assert!(out.contains("float dist ;") || out.contains("float dist;"));
        assert!(out.contains("static inline \nbool tri_filter("));
        assert!(out.contains("static inline \nHitResult aabb_hit("));
        assert!(out.contains("inline uint32_t dispatch_triangle("));
        assert!(out.contains("inline uint64_t dispatch_aabb("));
        assert!(out.contains("const __attribute__((address_space(2))) ift_data *ift ="));
        assert!(out.contains(&format!("fn_id == {:#x}u", intersection_fn_id("tri_filter"))));
        assert!(out.contains(&format!("fn_id == {:#x}u", intersection_fn_id("aabb_hit"))));
        assert!(out.contains("__rosemary_rq_t(rq, 1u)"));
        // Each handler body must be invoked only ONCE inside the generated dispatch
        // (single switch; no Pass 1 / Pass 2 duplicate handler emission).
        let dispatch_section = out
            .split("namespace __rosemary_rt {")
            .nth(1)
            .expect("dispatch section");
        assert_eq!(
            dispatch_section.matches("tri_filter(").count(),
            1,
            "tri_filter must be emitted once in dispatch_triangle"
        );
        assert_eq!(
            dispatch_section.matches("aabb_hit(").count(),
            1,
            "aabb_hit must be emitted once in dispatch_aabb"
        );
    }
}
