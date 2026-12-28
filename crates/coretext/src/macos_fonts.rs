//! Read-only macOS system font catalog backed directly by `prefix::macos_sys_root()`.
//!
//! Scans `<macos_sys_root>/System/Library/Fonts` and `Supplemental` once via
//! read-only `mmap` (zero file copies, minimal page faults even for 192 MiB
//! `Apple Color Emoji.ttc` or CJK collections) and indexes faces by family,
//! PostScript name, and filename for O(1) lookup at native speed.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use chrome::fonts::{self, FaceInfo};

use crate::alias::{Category, compact_key, parse_style_tokens, split_name_style};

static APP_REGISTERED: Mutex<Vec<FaceInfo>> = Mutex::new(Vec::new());

/// Record faces registered by the guest via `CTFontManager*` so they retain
/// priority ahead of both macOS system fonts and Linux fallback fonts.
pub(crate) fn note_registered(faces: &[FaceInfo]) {
    if faces.is_empty() {
        return;
    }
    let mut registered = APP_REGISTERED.lock().unwrap_or_else(|e| e.into_inner());
    for face in faces {
        if !registered
            .iter()
            .any(|existing| existing.path == face.path && existing.index == face.index)
        {
            registered.push(face.clone());
        }
    }
}

pub(crate) fn app_registered_faces() -> Vec<FaceInfo> {
    APP_REGISTERED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Process-wide cached catalog of macOS system fonts from
/// `<macos_sys_root>/System/Library/Fonts` and `Supplemental`, or `None` when
/// `prefix::macos_sys_root()` is unset or contains no usable fonts.
pub(crate) fn catalog() -> Option<&'static MacOsFontCatalog> {
    static CATALOG: OnceLock<Option<MacOsFontCatalog>> = OnceLock::new();
    CATALOG
        .get_or_init(|| prefix::macos_sys_root().and_then(MacOsFontCatalog::scan))
        .as_ref()
}

/// All available faces in priority order:
/// 1. Guest-registered application fonts (`CTFontManager*`).
/// 2. Real macOS system fonts (`Fonts/`, then `Supplemental/`) when mounted.
/// 3. Host Linux system fonts (fallback).
pub(crate) fn all_faces() -> Vec<FaceInfo> {
    let Some(cat) = catalog() else {
        return fonts::all_faces();
    };
    let app = app_registered_faces();
    let linux = fonts::all_faces();
    let mut out = Vec::with_capacity(app.len() + cat.faces.len() + linux.len());
    let mut seen: HashSet<(String, u32)> = HashSet::with_capacity(app.len() + cat.faces.len());

    for face in app {
        if seen.insert((face.path.clone(), face.index)) {
            out.push(face);
        }
    }
    for face in &cat.faces {
        if seen.insert((face.path.clone(), face.index)) {
            out.push(face.clone());
        }
    }
    for face in linux {
        if seen.insert((face.path.clone(), face.index)) {
            out.push(face);
        }
    }
    out
}

/// Direct filename candidates for common macOS UI / system font aliases.
///
/// Each entry gives `(upright_files, italic_files)` matching the exact
/// filenames under `/System/Library/Fonts` in macOS 27.2.
struct AliasFiles {
    upright: &'static [&'static str],
    italic: &'static [&'static str],
}

fn macos_alias_files(name: &str) -> Option<AliasFiles> {
    let key = compact_key(name);
    let stripped = key.trim_start_matches('.');
    let canonical = stripped
        .strip_suffix("psmt")
        .or_else(|| stripped.strip_suffix("mt"))
        .or_else(|| stripped.strip_suffix("ps"))
        .unwrap_or(stripped);

    match canonical {
        "applesystemuifont"
        | "applesystemuifontui"
        | "applesystem"
        | "blinkmacsystemfont"
        | "sfns"
        | "sfnstext"
        | "sfnsdisplay"
        | "sfpro"
        | "sfprotext"
        | "sfprodisplay"
        | "sanfrancisco"
        | "systemfont" => Some(AliasFiles {
            upright: &["sfns.ttf", "helveticaneue.ttc"],
            italic: &["sfnsitalic.ttf", "sfns.ttf", "helveticaneue.ttc"],
        }),
        "applesystemuifontrounded" | "sfnsrounded" | "sfprorounded" => Some(AliasFiles {
            upright: &["sfnsrounded.ttf", "sfns.ttf"],
            italic: &["sfnsrounded.ttf", "sfnsitalic.ttf", "sfns.ttf"],
        }),
        "sfcompact" | "sfcompacttext" | "sfcompactdisplay" => Some(AliasFiles {
            upright: &["sfcompact.ttf", "sfns.ttf"],
            italic: &["sfcompactitalic.ttf", "sfcompact.ttf", "sfnsitalic.ttf"],
        }),
        "sfcompactrounded" => Some(AliasFiles {
            upright: &["sfcompactrounded.ttf", "sfcompact.ttf", "sfnsrounded.ttf"],
            italic: &["sfcompactrounded.ttf", "sfcompactitalic.ttf", "sfns.ttf"],
        }),
        "applesystemuifontmonospaced" | "sfmono" | "sfnsmono" => Some(AliasFiles {
            upright: &["sfnsmono.ttf", "menlo.ttc", "monaco.ttf"],
            italic: &["sfnsmonoitalic.ttf", "sfnsmono.ttf", "menlo.ttc"],
        }),
        "applesystemuifontserif"
        | "newyork"
        | "newyorksmall"
        | "newyorkmedium"
        | "newyorklarge"
        | "newyorkextralarge" => Some(AliasFiles {
            upright: &["newyork.ttf", "times.ttc"],
            italic: &["newyorkitalic.ttf", "newyork.ttf", "times.ttc"],
        }),
        "helveticaneue" => Some(AliasFiles {
            upright: &["helveticaneue.ttc"],
            italic: &["helveticaneue.ttc"],
        }),
        "helvetica" => Some(AliasFiles {
            upright: &["helvetica.ttc", "helveticaneue.ttc"],
            italic: &["helvetica.ttc", "helveticaneue.ttc"],
        }),
        "menlo" => Some(AliasFiles {
            upright: &["menlo.ttc"],
            italic: &["menlo.ttc"],
        }),
        "monaco" => Some(AliasFiles {
            upright: &["monaco.ttf"],
            italic: &["monaco.ttf"],
        }),
        "courier" => Some(AliasFiles {
            upright: &["courier.ttc"],
            italic: &["courier.ttc"],
        }),
        "applecoloremoji" | "emoji" => Some(AliasFiles {
            upright: &["apple color emoji.ttc"],
            italic: &["apple color emoji.ttc"],
        }),
        "applesymbols" | "applesymbolfallback" => Some(AliasFiles {
            upright: &["apple symbols.ttf"],
            italic: &["apple symbols.ttf"],
        }),
        "symbol" => Some(AliasFiles {
            upright: &["symbol.ttf"],
            italic: &["symbol.ttf"],
        }),
        "zapfdingbats" => Some(AliasFiles {
            upright: &["zapfdingbats.ttf"],
            italic: &["zapfdingbats.ttf"],
        }),
        "lucidagrande" => Some(AliasFiles {
            upright: &["lucidagrande.ttc"],
            italic: &["lucidagrande.ttc"],
        }),
        "avenirnext" => Some(AliasFiles {
            upright: &["avenir next.ttc"],
            italic: &["avenir next.ttc"],
        }),
        "avenirnextcondensed" => Some(AliasFiles {
            upright: &["avenir next condensed.ttc"],
            italic: &["avenir next condensed.ttc"],
        }),
        "avenir" => Some(AliasFiles {
            upright: &["avenir.ttc"],
            italic: &["avenir.ttc"],
        }),
        "geneva" => Some(AliasFiles {
            upright: &["geneva.ttf"],
            italic: &["geneva.ttf"],
        }),
        "times" => Some(AliasFiles {
            upright: &["times.ttc"],
            italic: &["times.ttc"],
        }),
        "palatino" => Some(AliasFiles {
            upright: &["palatino.ttc"],
            italic: &["palatino.ttc"],
        }),
        "optima" => Some(AliasFiles {
            upright: &["optima.ttc"],
            italic: &["optima.ttc"],
        }),
        "lastresort" => Some(AliasFiles {
            upright: &["lastresort.otf"],
            italic: &["lastresort.otf"],
        }),
        _ => None,
    }
}

/// Indexed catalog of real macOS system fonts for O(1) resolution.
#[derive(Debug)]
pub(crate) struct MacOsFontCatalog {
    faces: Vec<FaceInfo>,
    by_family: HashMap<String, Vec<usize>>,
    by_postscript: HashMap<String, usize>,
    by_filename: HashMap<String, Vec<usize>>,
}

impl MacOsFontCatalog {
    /// Scan `<sys_root>/System/Library/Fonts` and `Supplemental` using
    /// read-only `mmap` so large collections are indexed with minimal I/O and
    /// zero file copies.
    pub(crate) fn scan(sys_root: &Path) -> Option<Self> {
        let fonts_dir = sys_root.join("System/Library/Fonts");
        if !fonts_dir.is_dir() {
            return None;
        }
        let dirs = [fonts_dir.clone(), fonts_dir.join("Supplemental")];
        let mut faces = Vec::new();
        let mut by_family: HashMap<String, Vec<usize>> = HashMap::new();
        let mut by_postscript: HashMap<String, usize> = HashMap::new();
        let mut by_filename: HashMap<String, Vec<usize>> = HashMap::new();

        for dir in &dirs {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            let mut paths: Vec<PathBuf> = entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| is_supported_font_file(path))
                .collect();
            paths.sort();

            for path in paths {
                let Some(filename) = path.file_name().and_then(|n| n.to_str()) else {
                    continue;
                };
                let filename_key = filename.to_ascii_lowercase();
                let parsed = parse_font_file(&path);
                for face in parsed {
                    let idx = faces.len();
                    by_family
                        .entry(face.family.to_ascii_lowercase())
                        .or_default()
                        .push(idx);
                    if !face.postscript.is_empty() {
                        by_postscript
                            .entry(face.postscript.to_ascii_lowercase())
                            .or_insert(idx);
                    }
                    by_filename
                        .entry(filename_key.clone())
                        .or_default()
                        .push(idx);
                    faces.push(face);
                }
            }
        }

        if faces.is_empty() {
            return None;
        }
        Some(Self {
            faces,
            by_family,
            by_postscript,
            by_filename,
        })
    }

    pub(crate) fn faces(&self) -> &[FaceInfo] {
        &self.faces
    }

    /// O(1) lookup for a single best face in this macOS font catalog.
    pub(crate) fn resolve_face(
        &self,
        requested: &str,
        style: Option<&str>,
        explicit_weight: Option<u16>,
        explicit_italic: Option<bool>,
        prefer_monospace: bool,
    ) -> Option<FaceInfo> {
        let trimmed = requested.trim();
        if trimmed.is_empty() {
            let cat = if prefer_monospace {
                Category::Monospace
            } else {
                Category::Sans
            };
            return self.preferred_face(
                cat,
                explicit_weight.unwrap_or(400),
                explicit_italic.unwrap_or(false),
            );
        }

        let (base, suffix_style) = split_name_style(trimmed);
        let weight = explicit_weight.or(suffix_style.weight).unwrap_or(400);
        let italic = explicit_italic.or(suffix_style.italic).unwrap_or(false);

        // 1. Direct exact PostScript match when no explicit traits override it.
        if explicit_weight.is_none()
            && explicit_italic.is_none()
            && style.is_none()
            && let Some(&idx) = self.by_postscript.get(&trimmed.to_ascii_lowercase())
        {
            return Some(self.faces[idx].clone());
        }

        // 2. Direct exact family match (O(1) hash lookup).
        if let Some(indices) = self.by_family.get(&trimmed.to_ascii_lowercase())
            && let Some(face) = self.pick_best(indices, style, weight, italic)
        {
            return Some(face);
        }

        // 3. Direct PostScript match with trait override -> select within its family.
        if let Some(&idx) = self.by_postscript.get(&trimmed.to_ascii_lowercase()) {
            let fam = self.faces[idx].family.to_ascii_lowercase();
            if let Some(indices) = self.by_family.get(&fam)
                && let Some(face) = self.pick_best(indices, style, weight, italic)
            {
                return Some(face);
            }
            return Some(self.faces[idx].clone());
        }

        // 4. Suffix-stripped family match (`HelveticaNeue-Bold`, `Menlo-BoldItalic`, ...).
        if base != trimmed
            && let Some(indices) = self.by_family.get(&base.to_ascii_lowercase())
            && let Some(face) = self.pick_best(indices, style, weight, italic)
        {
            return Some(face);
        }

        // 5. Direct macOS system UI / alias filename mapping (`.AppleSystemUIFont`,
        // `-apple-system`, `SF Pro`, `SF Mono`, `Helvetica Neue`, `Apple Color Emoji`, ...).
        if let Some(alias) = macos_alias_files(trimmed).or_else(|| macos_alias_files(base)) {
            let file_order = if italic { alias.italic } else { alias.upright };
            for &filename in file_order {
                if let Some(indices) = self.by_filename.get(filename)
                    && let Some(face) = self.pick_best(indices, style, weight, italic)
                {
                    return Some(face);
                }
            }
        }

        None
    }

    /// O(1) lookup returning all matching faces for descriptor collection queries.
    pub(crate) fn matching_faces(
        &self,
        requested: &str,
        style: Option<&str>,
        explicit_weight: Option<u16>,
        explicit_italic: Option<bool>,
        prefer_monospace: bool,
    ) -> Option<Vec<FaceInfo>> {
        let trimmed = requested.trim();
        let (base, suffix_style) = split_name_style(trimmed);

        let mut indices: Vec<usize> = if trimmed.is_empty() {
            let cat = if prefer_monospace {
                Category::Monospace
            } else {
                Category::Sans
            };
            self.category_indices(cat)
        } else if let Some(found) = self.by_family.get(&trimmed.to_ascii_lowercase()) {
            found.clone()
        } else if let Some(&idx) = self.by_postscript.get(&trimmed.to_ascii_lowercase()) {
            let fam = self.faces[idx].family.to_ascii_lowercase();
            self.by_family
                .get(&fam)
                .cloned()
                .unwrap_or_else(|| vec![idx])
        } else if base != trimmed
            && let Some(found) = self.by_family.get(&base.to_ascii_lowercase())
        {
            found.clone()
        } else if let Some(alias) = macos_alias_files(trimmed).or_else(|| macos_alias_files(base)) {
            let mut collected = Vec::new();
            let mut seen_files = HashSet::new();
            for &filename in alias.upright.iter().chain(alias.italic.iter()) {
                if !seen_files.insert(filename) {
                    continue;
                }
                if let Some(found) = self.by_filename.get(filename) {
                    collected.extend_from_slice(found);
                    // Stop after collecting the primary upright+italic pair
                    // (do not mix fallback files like HelveticaNeue into SFNS).
                    if collected.len() >= found.len()
                        && alias.upright.first() == Some(&filename)
                        && alias.italic.first() == Some(&filename)
                    {
                        break;
                    }
                }
            }
            // If upright primary existed, also include italic primary only if different.
            if let (Some(&up), Some(&it)) = (alias.upright.first(), alias.italic.first())
                && self.by_filename.contains_key(up)
            {
                collected.clear();
                if let Some(found) = self.by_filename.get(up) {
                    collected.extend_from_slice(found);
                }
                if it != up
                    && let Some(found) = self.by_filename.get(it)
                {
                    collected.extend_from_slice(found);
                }
            }
            collected
        } else {
            return None;
        };

        if indices.is_empty() {
            return None;
        }
        indices.sort_unstable();
        indices.dedup();

        if let Some(style) = style
            && !style.trim().is_empty()
        {
            let exact: Vec<FaceInfo> = indices
                .iter()
                .map(|&i| &self.faces[i])
                .filter(|f| f.style.eq_ignore_ascii_case(style.trim()))
                .cloned()
                .collect();
            if !exact.is_empty() {
                return Some(exact);
            }
            let parsed = parse_style_tokens(style);
            let eff_weight = explicit_weight.or(parsed.weight).unwrap_or(400);
            let eff_italic = explicit_italic.or(parsed.italic).unwrap_or(false);
            if let Some(best) = self.pick_best(&indices, None, eff_weight, eff_italic) {
                return Some(vec![best]);
            }
        }

        let target_weight = explicit_weight.or(suffix_style.weight);
        let target_italic = explicit_italic.or(suffix_style.italic);
        if target_weight.is_some() || target_italic.is_some() {
            let w = target_weight.unwrap_or(400);
            let it = target_italic.unwrap_or(false);
            if let Some(best) = self.pick_best(&indices, None, w, it) {
                return Some(vec![best]);
            }
        }

        Some(indices.into_iter().map(|i| self.faces[i].clone()).collect())
    }

    /// Preferred macOS system face for a broad typographic category.
    pub(crate) fn preferred_face(
        &self,
        category: Category,
        weight: u16,
        italic: bool,
    ) -> Option<FaceInfo> {
        let candidates: &[&str] = match category {
            Category::Monospace => {
                if italic {
                    &["sfnsmonoitalic.ttf", "sfnsmono.ttf", "menlo.ttc", "monaco.ttf", "courier.ttc"]
                } else {
                    &["sfnsmono.ttf", "menlo.ttc", "monaco.ttf", "courier.ttc"]
                }
            }
            Category::Sans => {
                if italic {
                    &["sfnsitalic.ttf", "sfns.ttf", "helveticaneue.ttc", "helvetica.ttc", "lucidagrande.ttc"]
                } else {
                    &["sfns.ttf", "helveticaneue.ttc", "helvetica.ttc", "lucidagrande.ttc"]
                }
            }
            Category::Serif => {
                if italic {
                    &["newyorkitalic.ttf", "newyork.ttf", "times.ttc", "times new roman.ttf", "georgia.ttf"]
                } else {
                    &["newyork.ttf", "times.ttc", "times new roman.ttf", "georgia.ttf"]
                }
            }
            Category::Emoji => &["apple color emoji.ttc"],
            Category::Symbols => &["apple symbols.ttf", "symbol.ttf"],
        };
        for &filename in candidates {
            if let Some(indices) = self.by_filename.get(filename)
                && let Some(face) = self.pick_best(indices, None, weight, italic)
            {
                return Some(face);
            }
        }
        None
    }

    fn category_indices(&self, category: Category) -> Vec<usize> {
        let files: &[&str] = match category {
            Category::Monospace => &["sfnsmono.ttf", "sfnsmonoitalic.ttf"],
            Category::Sans => &["sfns.ttf", "sfnsitalic.ttf"],
            Category::Serif => &["newyork.ttf", "newyorkitalic.ttf"],
            Category::Emoji => &["apple color emoji.ttc"],
            Category::Symbols => &["apple symbols.ttf"],
        };
        let mut out = Vec::new();
        for &filename in files {
            if let Some(indices) = self.by_filename.get(filename) {
                out.extend_from_slice(indices);
            }
        }
        out
    }

    /// Preferred cascade fallback faces from the macOS font set.
    pub(crate) fn cascade_faces(&self, current_family: Option<&str>) -> Vec<FaceInfo> {
        const CASCADE_FILES: &[&str] = &[
            "sfns.ttf",
            "helveticaneue.ttc",
            "hiragino sans gb.ttc",
            "applesdgothicneo.ttc",
            "apple color emoji.ttc",
            "apple symbols.ttf",
            "lastresort.otf",
        ];
        let mut out = Vec::new();
        let mut seen_families: Vec<String> = Vec::new();
        for &filename in CASCADE_FILES {
            let Some(indices) = self.by_filename.get(filename) else {
                continue;
            };
            let Some(face) = self.pick_best(indices, None, 400, false) else {
                continue;
            };
            if current_family.is_some_and(|cur| cur.eq_ignore_ascii_case(&face.family)) {
                continue;
            }
            if seen_families
                .iter()
                .any(|seen| seen.eq_ignore_ascii_case(&face.family))
            {
                continue;
            }
            seen_families.push(face.family.clone());
            out.push(face);
        }
        out
    }

    fn pick_best(
        &self,
        indices: &[usize],
        style: Option<&str>,
        weight: u16,
        italic: bool,
    ) -> Option<FaceInfo> {
        if indices.is_empty() {
            return None;
        }
        if let Some(style) = style
            && !style.trim().is_empty()
        {
            if let Some(&idx) = indices
                .iter()
                .find(|&&i| self.faces[i].style.eq_ignore_ascii_case(style.trim()))
            {
                return Some(self.faces[idx].clone());
            }
            let parsed = parse_style_tokens(style);
            let eff_weight = parsed.weight.unwrap_or(weight);
            let eff_italic = parsed.italic.unwrap_or(italic);
            return indices
                .iter()
                .map(|&i| &self.faces[i])
                .min_by_key(|f| {
                    (
                        f.italic != eff_italic,
                        f.weight.abs_diff(eff_weight),
                        f.style.len(),
                    )
                })
                .cloned();
        }
        indices
            .iter()
            .map(|&i| &self.faces[i])
            .min_by_key(|f| (f.italic != italic, f.weight.abs_diff(weight), f.style.len()))
            .cloned()
    }
}

fn is_supported_font_file(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
        return false;
    };
    ext.eq_ignore_ascii_case("ttf")
        || ext.eq_ignore_ascii_case("otf")
        || ext.eq_ignore_ascii_case("ttc")
}

/// Read-only memory map of a font file for zero-copy SFNT metadata inspection.
struct MappedFile {
    ptr: *mut libc::c_void,
    len: usize,
}

impl MappedFile {
    fn open(path: &Path) -> Option<Self> {
        let file = File::open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if len == 0 {
            return None;
        }
        // SAFETY: read-only private mapping over an open regular file descriptor;
        // unmapped unconditionally in `Drop`.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return None;
        }
        Some(Self { ptr, len })
    }

    fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` read-only bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }
}

impl Drop for MappedFile {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came directly from `libc::mmap`.
        unsafe {
            libc::munmap(self.ptr, self.len);
        }
    }
}

fn parse_font_file(path: &Path) -> Vec<FaceInfo> {
    let path_str = path.to_string_lossy();
    let Some(mapped) = MappedFile::open(path) else {
        return Vec::new();
    };
    let bytes = mapped.as_slice();
    let count = owned_ttf_parser::fonts_in_collection(bytes).unwrap_or(1);
    let mut out = Vec::new();
    for index in 0..count {
        let Some(face) = describe(bytes, index, &path_str) else {
            continue;
        };
        let instances = named_instances(bytes, &face);
        out.push(face);
        out.extend(instances);
    }
    out
}

fn describe(bytes: &[u8], index: u32, path: &str) -> Option<FaceInfo> {
    let face = owned_ttf_parser::Face::parse(bytes, index).ok()?;
    let name = |ids: &[u16]| {
        ids.iter().find_map(|id| {
            face.names()
                .into_iter()
                .filter(|name| name.name_id == *id && name.is_unicode())
                .find_map(|name| name.to_string())
        })
    };
    use owned_ttf_parser::name_id;
    let family = name(&[name_id::TYPOGRAPHIC_FAMILY, name_id::FAMILY])?;
    Some(FaceInfo {
        family,
        style: name(&[name_id::TYPOGRAPHIC_SUBFAMILY, name_id::SUBFAMILY])
            .unwrap_or_else(|| "Regular".to_string()),
        postscript: name(&[name_id::POST_SCRIPT_NAME]).unwrap_or_default(),
        path: path.to_string(),
        index,
        weight: face.weight().to_number(),
        italic: face.is_italic(),
        monospace: face.is_monospaced(),
    })
}

fn named_instances(bytes: &[u8], base: &FaceInfo) -> Vec<FaceInfo> {
    let Ok(face) = owned_ttf_parser::Face::parse(bytes, base.index) else {
        return Vec::new();
    };
    let name = |id: u16| {
        face.names()
            .into_iter()
            .filter(|name| name.name_id == id && name.is_unicode())
            .find_map(|name| name.to_string())
    };
    use owned_ttf_parser::name_id;
    let prefix = name(name_id::VARIATIONS_POST_SCRIPT_NAME_PREFIX)
        .unwrap_or_else(|| base.family.replace(' ', ""));
    fvar_instances(&face)
        .into_iter()
        .enumerate()
        .filter_map(|(instance, inst)| {
            let style = name(inst.subfamily)?;
            let coordinate = |tag: &[u8; 4]| {
                let tag = owned_ttf_parser::Tag::from_bytes(tag);
                inst.coordinates
                    .iter()
                    .find(|(axis, _)| *axis == tag)
                    .map(|&(_, value)| value)
            };
            let postscript = inst
                .postscript
                .and_then(name)
                .unwrap_or_else(|| format!("{prefix}-{}", style.replace(' ', "")));
            Some(FaceInfo {
                family: base.family.clone(),
                postscript,
                path: base.path.clone(),
                index: (u32::try_from(instance + 1).ok()? << 16) | base.index,
                weight: coordinate(b"wght").map_or(base.weight, |weight| {
                    weight.round().clamp(1.0, 1000.0) as u16
                }),
                italic: base.italic
                    || style.contains("Italic")
                    || style.contains("Oblique")
                    || coordinate(b"ital").is_some_and(|value| value >= 0.5)
                    || coordinate(b"slnt").is_some_and(|value| value != 0.0),
                monospace: base.monospace,
                style,
            })
        })
        .collect()
}

struct Instance {
    subfamily: u16,
    postscript: Option<u16>,
    coordinates: Vec<(owned_ttf_parser::Tag, f32)>,
}

fn fvar_instances(face: &owned_ttf_parser::Face<'_>) -> Vec<Instance> {
    let Some(fvar) = face
        .raw_face()
        .table(owned_ttf_parser::Tag::from_bytes(b"fvar"))
    else {
        return Vec::new();
    };
    let u16_at = |at: usize| {
        fvar.get(at..at + 2)
            .map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])))
    };
    let fixed_at = |at: usize| {
        fvar.get(at..at + 4)
            .map(|b| i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f32 / 65536.0)
    };
    let (Some(axes), Some(axis_count), Some(axis_size), Some(count), Some(size)) =
        (u16_at(4), u16_at(8), u16_at(10), u16_at(12), u16_at(14))
    else {
        return Vec::new();
    };
    let tags: Vec<owned_ttf_parser::Tag> = (0..axis_count)
        .map_while(|axis| {
            let tag = fvar.get(axes + axis * axis_size..)?.get(..4)?;
            Some(owned_ttf_parser::Tag::from_bytes(&[
                tag[0], tag[1], tag[2], tag[3],
            ]))
        })
        .collect();
    if tags.len() != axis_count {
        return Vec::new();
    }
    let first = axes + axis_count * axis_size;
    (0..count)
        .map_while(|instance| {
            let at = first + instance * size;
            let coordinates = tags
                .iter()
                .enumerate()
                .map(|(axis, &tag)| Some((tag, fixed_at(at + 4 + axis * 4)?)))
                .collect::<Option<Vec<_>>>()?;
            Some(Instance {
                subfamily: u16::try_from(u16_at(at)?).ok()?,
                postscript: (size >= axis_count * 4 + 6)
                    .then(|| u16_at(at + 4 + axis_count * 4))
                    .flatten()
                    .and_then(|id| u16::try_from(id).ok()),
                coordinates,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a minimal valid TrueType (.ttf) file in memory with the requested
    /// OpenType `name`, `OS/2`, `head`, `hhea`, `maxp`, and `post` tables so
    /// tests need zero external font fixtures.
    fn minimal_ttf(
        family: &str,
        subfamily: &str,
        postscript: &str,
        weight: u16,
        italic: bool,
        monospace: bool,
    ) -> Vec<u8> {
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magic
        head[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
        if italic {
            head[44..46].copy_from_slice(&0x0002u16.to_be_bytes()); // macStyle italic
        }

        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascender
        hhea[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descender
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes()); // numberOfHMetrics

        let mut maxp = vec![0u8; 6];
        maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&1u16.to_be_bytes()); // numGlyphs

        let mut os2 = vec![0u8; 78];
        os2[4..6].copy_from_slice(&weight.to_be_bytes());
        let mut fs_selection: u16 = 0;
        if italic {
            fs_selection |= 1 << 0;
        }
        if weight >= 700 {
            fs_selection |= 1 << 5;
        }
        if fs_selection == 0 {
            fs_selection = 1 << 6; // regular
        }
        os2[62..64].copy_from_slice(&fs_selection.to_be_bytes());

        let mut post = vec![0u8; 32];
        post[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        if monospace {
            post[12..16].copy_from_slice(&1u32.to_be_bytes()); // isFixedPitch
        }

        // Build `name` table (Platform 3 = Windows, Encoding 1 = Unicode BMP, Lang 0x0409 = en-US).
        let records: [(u16, &str); 3] = [(1, family), (2, subfamily), (6, postscript)];
        let string_offset = 6 + records.len() * 12;
        let mut name = Vec::new();
        name.extend_from_slice(&0u16.to_be_bytes()); // format 0
        name.extend_from_slice(&(records.len() as u16).to_be_bytes());
        name.extend_from_slice(&(string_offset as u16).to_be_bytes());
        let mut strings = Vec::new();
        for (name_id, text) in records {
            let encoded: Vec<u8> = text.encode_utf16().flat_map(u16::to_be_bytes).collect();
            let offset = strings.len() as u16;
            name.extend_from_slice(&3u16.to_be_bytes()); // platformID
            name.extend_from_slice(&1u16.to_be_bytes()); // encodingID
            name.extend_from_slice(&0x0409u16.to_be_bytes()); // languageID
            name.extend_from_slice(&name_id.to_be_bytes());
            name.extend_from_slice(&(encoded.len() as u16).to_be_bytes());
            name.extend_from_slice(&offset.to_be_bytes());
            strings.extend_from_slice(&encoded);
        }
        name.extend_from_slice(&strings);

        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
            (b"OS/2", os2),
            (b"head", head),
            (b"hhea", hhea),
            (b"maxp", maxp),
            (b"name", name),
            (b"post", post),
        ];
        tables.sort_by_key(|(tag, _)| **tag);

        let num_tables = tables.len() as u16;
        let mut out = Vec::new();
        out.extend_from_slice(&0x0001_0000u32.to_be_bytes()); // sfntVersion
        out.extend_from_slice(&num_tables.to_be_bytes());
        out.extend_from_slice(&64u16.to_be_bytes()); // searchRange
        out.extend_from_slice(&2u16.to_be_bytes()); // entrySelector
        out.extend_from_slice(&32u16.to_be_bytes()); // rangeShift

        let mut offset = 12 + tables.len() * 16;
        let mut body = Vec::new();
        for (tag, data) in tables {
            let padded_len = (data.len() + 3) & !3;
            out.extend_from_slice(tag);
            out.extend_from_slice(&0u32.to_be_bytes()); // checksum
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            body.extend_from_slice(&data);
            body.resize(body.len() + (padded_len - data.len()), 0);
            offset += padded_len;
        }
        out.extend_from_slice(&body);
        out
    }

    fn fake_linux_face(family: &str, monospace: bool) -> FaceInfo {
        FaceInfo {
            family: family.to_string(),
            style: "Regular".to_string(),
            postscript: format!("{}-Regular", family.replace(' ', "")),
            path: format!("/usr/share/fonts/{family}.ttf"),
            index: 0,
            weight: 400,
            italic: false,
            monospace,
        }
    }

    #[test]
    fn scans_macos_fonts_via_mmap_prioritizes_over_linux_and_falls_back_when_absent() {
        let root = std::env::temp_dir().join(format!("rosemary-macos-fonts-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let fonts_dir = root.join("System/Library/Fonts");
        let supp_dir = fonts_dir.join("Supplemental");
        std::fs::create_dir_all(&supp_dir).unwrap();

        std::fs::write(
            fonts_dir.join("SFNS.ttf"),
            minimal_ttf(".SF NS", "Regular", ".SFNS-Regular", 400, false, false),
        )
        .unwrap();
        std::fs::write(
            fonts_dir.join("SFNSItalic.ttf"),
            minimal_ttf(".SF NS", "Italic", ".SFNS-Italic", 400, true, false),
        )
        .unwrap();
        std::fs::write(
            fonts_dir.join("SFNSMono.ttf"),
            minimal_ttf(".SF NS Mono", "Regular", ".SFNSMono-Regular", 400, false, true),
        )
        .unwrap();
        std::fs::write(
            fonts_dir.join("HelveticaNeue.ttc"),
            minimal_ttf("Helvetica Neue", "Regular", "HelveticaNeue", 400, false, false),
        )
        .unwrap();
        std::fs::write(
            fonts_dir.join("Apple Color Emoji.ttc"),
            minimal_ttf(
                "Apple Color Emoji",
                "Regular",
                "AppleColorEmoji",
                400,
                false,
                false,
            ),
        )
        .unwrap();
        std::fs::write(
            supp_dir.join("Georgia.ttf"),
            minimal_ttf("Georgia", "Regular", "Georgia", 400, false, false),
        )
        .unwrap();
        // Non-SFNT resource file like macOS `HelveLTMM` must be ignored cleanly.
        std::fs::write(fonts_dir.join("HelveLTMM"), b"not-sfnt").unwrap();

        let catalog = MacOsFontCatalog::scan(&root).expect("scanned macos font catalog");
        let linux_faces = vec![
            fake_linux_face("Inter", false),
            fake_linux_face("Adwaita Mono", true),
            fake_linux_face("Noto Color Emoji", false),
            fake_linux_face("LinuxOnlyFont", false),
        ];

        // macOS system UI aliases map directly to real macOS font files ahead of Linux fonts.
        for alias in [
            ".AppleSystemUIFont",
            "-apple-system",
            "SF Pro",
            "SF Pro Text",
            "SF Pro Display",
        ] {
            let resolved = crate::alias::resolve_face_with_catalog(
                Some(&catalog),
                &linux_faces,
                alias,
                None,
                None,
                None,
                false,
            )
            .unwrap_or_else(|| panic!("expected match for {alias}"));
            assert!(
                resolved.path.ends_with("System/Library/Fonts/SFNS.ttf"),
                "{alias} resolved to {}",
                resolved.path
            );
        }

        // Italic UI font resolves to SFNSItalic.ttf.
        let sf_italic = crate::alias::resolve_face_with_catalog(
            Some(&catalog),
            &linux_faces,
            "SF Pro",
            None,
            None,
            Some(true),
            false,
        )
        .expect("SF Pro italic");
        assert!(sf_italic.path.ends_with("System/Library/Fonts/SFNSItalic.ttf"));
        assert!(sf_italic.italic);

        // SF Mono -> SFNSMono.ttf.
        let sf_mono = crate::alias::resolve_face_with_catalog(
            Some(&catalog),
            &linux_faces,
            "SF Mono",
            None,
            None,
            None,
            true,
        )
        .expect("SF Mono");
        assert!(sf_mono.path.ends_with("System/Library/Fonts/SFNSMono.ttf"));
        assert!(sf_mono.monospace);

        // Helvetica Neue, Apple Color Emoji, and Supplemental/Georgia.ttf.
        let helv = crate::alias::resolve_face_with_catalog(
            Some(&catalog),
            &linux_faces,
            "Helvetica Neue",
            None,
            None,
            None,
            false,
        )
        .expect("Helvetica Neue");
        assert!(helv.path.ends_with("System/Library/Fonts/HelveticaNeue.ttc"));

        let emoji = crate::alias::resolve_face_with_catalog(
            Some(&catalog),
            &linux_faces,
            "Apple Color Emoji",
            None,
            None,
            None,
            false,
        )
        .expect("Apple Color Emoji");
        assert!(
            emoji
                .path
                .ends_with("System/Library/Fonts/Apple Color Emoji.ttc")
        );

        let georgia = crate::alias::resolve_face_with_catalog(
            Some(&catalog),
            &linux_faces,
            "Georgia",
            None,
            None,
            None,
            false,
        )
        .expect("Georgia");
        assert!(
            georgia
                .path
                .ends_with("System/Library/Fonts/Supplemental/Georgia.ttf")
        );

        // Linux-only font still resolves when not in macOS catalog.
        let linux_only = crate::alias::resolve_face_with_catalog(
            Some(&catalog),
            &linux_faces,
            "LinuxOnlyFont",
            None,
            None,
            None,
            false,
        )
        .expect("LinuxOnlyFont");
        assert_eq!(linux_only.family, "LinuxOnlyFont");

        // When macOS catalog is absent (None), seamlessly falls back to Linux fonts.
        let fallback_sans = crate::alias::resolve_face_with_catalog(
            None,
            &linux_faces,
            ".AppleSystemUIFont",
            None,
            None,
            None,
            false,
        )
        .expect("Linux sans fallback");
        assert_eq!(fallback_sans.family, "Inter");

        let fallback_mono = crate::alias::resolve_face_with_catalog(
            None,
            &linux_faces,
            "SF Mono",
            None,
            None,
            None,
            true,
        )
        .expect("Linux mono fallback");
        assert_eq!(fallback_mono.family, "Adwaita Mono");

        let _ = std::fs::remove_dir_all(root);
    }
}
