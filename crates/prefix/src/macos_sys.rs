//! Read-only macOS system asset root discovery and VFS path classification.
//!
//! When a user mounts or links a read-only macOS system volume (via
//! `ROSEMARY_MACOS_SYS`, `~/.local/share/rosemary-box/macos-manifest.json`, or
//! `~/.local/share/rosemary-box/macos-sys`), Rosemary resolves read-only system
//! asset trees directly from that root with zero file copies and strictly
//! blocks any guest writes into it.

use std::ffi::OsStr;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

/// Cached read-only macOS system asset root, resolved once per process.
///
/// Lookup order:
/// 1. `ROSEMARY_MACOS_SYS` environment variable (`""`, `"0"`, or `"off"`
///    explicitly disables discovery).
/// 2. `sys_root` / `macos_sys` / `macos_sys_root` from
///    `<data_dir>/rosemary-box/macos-manifest.json`.
/// 3. `<data_dir>/rosemary-box/macos-sys` if it exists as a directory.
pub fn macos_sys_root() -> Option<&'static Path> {
    static ROOT: OnceLock<Option<PathBuf>> = OnceLock::new();
    ROOT.get_or_init(|| {
        resolve_root(
            std::env::var_os("ROSEMARY_MACOS_SYS").as_deref(),
            std::env::var_os("XDG_DATA_HOME").as_deref(),
            std::env::var_os("HOME").as_deref(),
        )
    })
    .as_deref()
}

/// Cached spellings (original + canonicalized) of [`macos_sys_root`] for fast
/// write-guard checks without repeated `canonicalize` syscalls.
pub(crate) fn macos_sys_roots() -> &'static [PathBuf] {
    static ROOTS: OnceLock<Vec<PathBuf>> = OnceLock::new();
    ROOTS.get_or_init(|| roots_for(macos_sys_root()))
}

pub(crate) fn roots_for(root: Option<&Path>) -> Vec<PathBuf> {
    let Some(root) = root else {
        return Vec::new();
    };
    let mut roots = vec![normalise_lexical(root)];
    if let Ok(canonical) = std::fs::canonicalize(root) {
        let canonical = normalise_lexical(&canonical);
        if !roots.contains(&canonical) {
            roots.push(canonical);
        }
    }
    roots
}

/// Pure, testable resolver behind [`macos_sys_root`].
pub fn resolve_root(
    env_val: Option<&OsStr>,
    xdg_data_home: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Option<PathBuf> {
    if let Some(value) = env_val {
        if matches!(value.to_str(), Some("" | "off" | "0")) {
            return None;
        }
        return validate_sys_root(PathBuf::from(value));
    }

    let mut box_dirs: Vec<PathBuf> = Vec::new();
    if let Some(xdg) = xdg_data_home.filter(|v| !v.is_empty()) {
        box_dirs.push(PathBuf::from(xdg).join("rosemary-box"));
    }
    if let Some(home) = home.filter(|v| !v.is_empty()) {
        let candidate = PathBuf::from(home).join(".local/share/rosemary-box");
        if !box_dirs.contains(&candidate) {
            box_dirs.push(candidate);
        }
    }

    for box_dir in &box_dirs {
        let manifest_path = box_dir.join("macos-manifest.json");
        if let Ok(text) = std::fs::read_to_string(&manifest_path)
            && let Some(raw_path) = parse_manifest_sys_root(&text)
        {
            let path = PathBuf::from(raw_path);
            let resolved = if path.is_relative() {
                box_dir.join(path)
            } else {
                path
            };
            if let Some(valid) = validate_sys_root(resolved) {
                return Some(valid);
            }
        }
        if let Some(valid) = validate_sys_root(box_dir.join("macos-sys")) {
            return Some(valid);
        }
    }

    None
}

/// Validate a candidate macOS system root directory.
///
/// Accepts either a direct macOS root (containing `System/` or `usr/`) or a
/// mount wrapper whose `root/System` holds the volume root (matching
/// `/mnt/macos-sys-ro/root`).
fn validate_sys_root(path: PathBuf) -> Option<PathBuf> {
    if !path.is_dir() {
        return None;
    }
    if !path.join("System").is_dir() && path.join("root/System").is_dir() {
        return Some(path.join("root"));
    }
    Some(path)
}

/// O(1) prefix check: whether a normalised absolute guest path belongs to one
/// of the read-only macOS system asset trees eligible for fallback into
/// [`macos_sys_root`].
///
/// Rejects any `..` traversal component so guest paths can never escape the
/// allowlisted read-only subtrees.
pub fn is_readonly_asset_path(guest_normalised: &str) -> bool {
    if let Some(rest) = guest_normalised.strip_prefix("/System/Library/") {
        let allowed = match_component(rest, "Fonts")
            || match_component(rest, "ColorSync")
            || match_component(rest, "CoreServices")
            || match_component(rest, "Sounds")
            || match_component(rest, "LinguisticData")
            || match_component(rest, "Keyboard Layouts")
            || match_framework_resources(rest, "Frameworks/")
            || match_framework_resources(rest, "PrivateFrameworks/");
        return allowed && !has_parent_dir(rest);
    }
    if let Some(rest) = guest_normalised.strip_prefix("/usr/share/") {
        let allowed = match_component(rest, "zoneinfo") || match_component(rest, "icu");
        return allowed && !has_parent_dir(rest);
    }
    false
}

/// Exact component match: `rest` is `name` or starts with `name/`.
#[inline]
fn match_component(rest: &str, name: &str) -> bool {
    rest == name || (rest.starts_with(name) && rest.as_bytes().get(name.len()) == Some(&b'/'))
}

/// Matches `<prefix><Framework>/Resources[/...]` and
/// `<prefix><Framework>/Versions/<Version>/Resources[/...]`.
fn match_framework_resources(rest: &str, prefix: &str) -> bool {
    let Some(after_prefix) = rest.strip_prefix(prefix) else {
        return false;
    };
    let Some((fw, after_fw)) = after_prefix.split_once('/') else {
        return false;
    };
    if fw.is_empty() || fw == "." || fw == ".." {
        return false;
    }
    if match_component(after_fw, "Resources") {
        return true;
    }
    let Some(after_versions) = after_fw.strip_prefix("Versions/") else {
        return false;
    };
    let Some((ver, after_ver)) = after_versions.split_once('/') else {
        return false;
    };
    if ver.is_empty() || ver == "." || ver == ".." {
        return false;
    }
    match_component(after_ver, "Resources")
}

#[inline]
fn has_parent_dir(path: &str) -> bool {
    path.split('/').any(|part| part == "..")
}

/// Whether `absolute` (checked lexically and through symlinked parents/targets)
/// lands inside any of `roots`.
pub(crate) fn is_in_roots(absolute: &Path, roots: &[PathBuf]) -> bool {
    if roots.is_empty() {
        return false;
    }
    let lexical = normalise_lexical(absolute);
    if roots.iter().any(|root| lexical.starts_with(root)) {
        return true;
    }
    // Check canonicalized target (for writes targeting an existing symlink into
    // `macos-sys`) and canonicalized parent + filename (for creates/unlinks
    // inside a symlinked directory pointing into `macos-sys`).
    if let Ok(resolved) = std::fs::canonicalize(&lexical) {
        let resolved = normalise_lexical(&resolved);
        if roots.iter().any(|root| resolved.starts_with(root)) {
            return true;
        }
    }
    if let (Some(parent), Some(name)) = (lexical.parent(), lexical.file_name())
        && let Ok(resolved_parent) = std::fs::canonicalize(parent)
    {
        let resolved = normalise_lexical(&resolved_parent.join(name));
        if roots.iter().any(|root| resolved.starts_with(root)) {
            return true;
        }
    }
    false
}

fn normalise_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            other => out.push(other),
        }
    }
    out
}

/// Extract `sys_root` (preferred), `macos_sys`, or `macos_sys_root` string
/// fields from a `macos-manifest.json` document without external JSON crates.
pub(crate) fn parse_manifest_sys_root(json: &str) -> Option<String> {
    let bytes = json.as_bytes();
    let mut i = 0;
    let mut best: Option<(u8, String)> = None;

    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        let Some((key, next)) = parse_json_string(json, i) else {
            break;
        };
        i = next;
        let priority = match key.as_str() {
            "sys_root" => Some(0u8),
            "macos_sys" => Some(1u8),
            "macos_sys_root" => Some(2u8),
            _ => None,
        };
        let mut j = skip_ws(bytes, i);
        if j < bytes.len() && bytes[j] == b':' {
            j = skip_ws(bytes, j + 1);
            if j < bytes.len() && bytes[j] == b'"' {
                let Some((val, after_val)) = parse_json_string(json, j) else {
                    break;
                };
                i = after_val;
                if let Some(prio) = priority
                    && !val.is_empty()
                    && best.as_ref().is_none_or(|(cur, _)| prio < *cur)
                {
                    best = Some((prio, val));
                }
            }
        }
    }
    best.map(|(_, value)| value)
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

fn parse_json_string(src: &str, start: usize) -> Option<(String, usize)> {
    let bytes = src.as_bytes();
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some((out, i + 1)),
            b'\\' => {
                i += 1;
                let esc = *bytes.get(i)?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\x08'),
                    b'f' => out.push('\x0c'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = src.get(i + 1..i + 5)?;
                        let code = u32::from_str_radix(hex, 16).ok()?;
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                        i += 4;
                    }
                    _ => return None,
                }
                i += 1;
            }
            _ => {
                let ch = src[i..].chars().next()?;
                out.push(ch);
                i += ch.len_utf8();
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("rosemary-macos-sys-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn resolves_env_manifest_and_default_directory_in_priority_order() {
        let base = scratch("resolve");
        let env_dir = base.join("from-env");
        let manifest_target = base.join("from-manifest");
        let default_dir = base.join("home/.local/share/rosemary-box/macos-sys");
        std::fs::create_dir_all(env_dir.join("System/Library/Fonts")).unwrap();
        std::fs::create_dir_all(manifest_target.join("System/Library/Fonts")).unwrap();
        std::fs::create_dir_all(default_dir.join("System/Library/Fonts")).unwrap();

        let manifest_path = base.join("home/.local/share/rosemary-box/macos-manifest.json");
        std::fs::write(
            &manifest_path,
            format!(
                "{{\n  \"version\": \"27.2\",\n  \"sys_root\": \"{}\"\n}}\n",
                manifest_target.display()
            ),
        )
        .unwrap();

        let home = base.join("home");
        // 1. Explicit env wins over manifest and default dir.
        assert_eq!(
            resolve_root(Some(env_dir.as_os_str()), None, Some(home.as_os_str())),
            Some(env_dir.clone())
        );
        // 2. Explicit disable ("off" / "0" / "") returns None even when manifest exists.
        for off in ["off", "0", ""] {
            assert_eq!(
                resolve_root(Some(OsStr::new(off)), None, Some(home.as_os_str())),
                None
            );
        }
        // 3. Manifest `sys_root` wins over default `macos-sys` dir.
        assert_eq!(
            resolve_root(None, None, Some(home.as_os_str())),
            Some(manifest_target.clone())
        );
        // 4. `macos_sys` key in manifest also works.
        std::fs::write(
            &manifest_path,
            format!("{{\"macos_sys\": \"{}\"}}", manifest_target.display()),
        )
        .unwrap();
        assert_eq!(
            resolve_root(None, None, Some(home.as_os_str())),
            Some(manifest_target)
        );
        // 5. Removing manifest falls back to `~/.local/share/rosemary-box/macos-sys`.
        std::fs::remove_file(&manifest_path).unwrap();
        assert_eq!(
            resolve_root(None, None, Some(home.as_os_str())),
            Some(default_dir)
        );

        // 6. Wrapper directory containing `root/System` resolves to `root`.
        let wrapper = base.join("wrapper");
        std::fs::create_dir_all(wrapper.join("root/System/Library/Fonts")).unwrap();
        assert_eq!(
            resolve_root(Some(wrapper.as_os_str()), None, None),
            Some(wrapper.join("root"))
        );

        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn classifies_readonly_asset_paths_and_rejects_escapes() {
        for allowed in [
            "/System/Library/Fonts",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Georgia.ttf",
            "/System/Library/ColorSync",
            "/System/Library/ColorSync/Profiles/Display P3.icc",
            "/System/Library/CoreServices/SystemVersion.plist",
            "/System/Library/Sounds/Ping.aiff",
            "/System/Library/LinguisticData/en",
            "/System/Library/Keyboard Layouts/AppleKeyboardLayouts.bundle",
            "/System/Library/Frameworks/AppKit.framework/Resources",
            "/System/Library/Frameworks/AppKit.framework/Resources/Info.plist",
            "/System/Library/Frameworks/AppKit.framework/Versions/C/Resources/Assets.car",
            "/System/Library/PrivateFrameworks/CoreUI.framework/Resources/Assets.car",
            "/System/Library/PrivateFrameworks/CoreUI.framework/Versions/A/Resources/Info.plist",
            "/usr/share/zoneinfo",
            "/usr/share/zoneinfo/America/Los_Angeles",
            "/usr/share/icu/icudt74l.dat",
        ] {
            assert!(is_readonly_asset_path(allowed), "expected allowed: {allowed}");
        }

        for denied in [
            "/",
            "/System",
            "/System/Library",
            "/System/Library/FontsExtra/foo.ttf",
            "/System/Library/Keychains/SystemRootCertificates.keychain",
            "/System/Library/Frameworks/AppKit.framework/AppKit",
            "/System/Library/Frameworks/AppKit.framework/Versions/C/AppKit",
            "/System/Library/Frameworks/AppKit.framework/ResourcesExtra/x",
            "/System/Library/PrivateFrameworks/CoreUI.framework/CoreUI",
            "/System/Library/Fonts/../Keychains/foo",
            "/System/Library/Fonts/../../../etc/passwd",
            "/usr/share",
            "/usr/share/zoneinfo2/UTC",
            "/usr/share/misc/magic",
            "/usr/lib/libSystem.B.dylib",
            "/Users/user/Documents/file.txt",
        ] {
            assert!(!is_readonly_asset_path(denied), "expected denied: {denied}");
        }
    }

    #[test]
    fn manifest_parser_prefers_sys_root_and_handles_escapes() {
        let json = r#"{
            "macos_sys": "/fallback/path",
            "sys_root": "/mnt/macos\\sys/root"
        }"#;
        assert_eq!(
            parse_manifest_sys_root(json),
            Some(r"/mnt/macos\sys/root".to_string())
        );
    }
}
