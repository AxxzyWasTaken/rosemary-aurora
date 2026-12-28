//! macOS system font family aliasing and guaranteed fallback resolution.
//!
//! macOS applications request system and bundled fonts by their Apple family or
//! PostScript names (`Menlo`, `SF Pro`, `.AppleSystemUIFont`, `Helvetica Neue`,
//! `Times New Roman`, `Apple Color Emoji`, etc.). On Linux hosts those names
//! are rarely installed verbatim, so CoreText must map them to crisp installed
//! equivalents while preserving requested weight/slant traits and never failing
//! when any installed face exists.

use chrome::fonts::{self, FaceInfo};

use crate::macos_fonts::{self, MacOsFontCatalog};

/// Broad typographic bucket for macOS font aliasing and fallback selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Category {
    Monospace,
    Sans,
    Serif,
    Emoji,
    Symbols,
}

/// Ordered preference lists for each macOS font category.
/// Real Apple system fonts (present when `macos_sys_root()` is active) lead
/// each list, followed by crisp Linux equivalents when absent.
const MONOSPACE_PREFERENCES: &[&str] = &[
    ".SF NS Mono",
    "SF Mono",
    "Menlo",
    "Monaco",
    "CaskaydiaCove Nerd Font Mono",
    "JetBrains Mono",
    "Adwaita Mono",
    "DejaVu Sans Mono",
    "Liberation Mono",
    "Noto Sans Mono",
    "Ubuntu Mono",
    "Fira Mono",
    "Fira Code",
    "Source Code Pro",
    "Hack",
    "Inconsolata",
    "Droid Sans Mono",
    "FreeMono",
    "Nimbus Mono PS",
];

const SANS_PREFERENCES: &[&str] = &[
    ".SF NS",
    "SF Pro",
    "SF Pro Text",
    "SF Pro Display",
    "Helvetica Neue",
    "Helvetica",
    "Lucida Grande",
    "Inter",
    "Adwaita Sans",
    "Noto Sans",
    "DejaVu Sans",
    "Liberation Sans",
    "Ubuntu",
    "Cantarell",
    "Roboto",
    "FreeSans",
    "Nimbus Sans",
];

const SERIF_PREFERENCES: &[&str] = &[
    ".New York",
    "New York",
    "Times New Roman",
    "Times",
    "Georgia",
    "Noto Serif",
    "DejaVu Serif",
    "Liberation Serif",
    "FreeSerif",
    "Nimbus Roman",
    "URW Bookman",
    "C059",
];

const EMOJI_PREFERENCES: &[&str] = &[
    "Apple Color Emoji",
    "Noto Color Emoji",
    "Twemoji",
    "JoyPixels",
    "Segoe UI Emoji",
    "OpenMoji",
    "EmojiOne Color",
    "Symbola",
];

const SYMBOL_PREFERENCES: &[&str] = &[
    "Apple Symbols",
    "Noto Sans Symbols 2",
    "Noto Sans Symbols",
    "Symbola",
    "DejaVu Sans",
    "Noto Sans",
    "FreeSans",
];

/// Style hints parsed from a PostScript or hyphenated font name such as
/// `Menlo-BoldItalic`, `SFMono-Semibold`, or `HelveticaNeue-Light`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NameStyle {
    pub weight: Option<u16>,
    pub italic: Option<bool>,
}

/// Normalize a font name for alias table lookup: ASCII lowercase with spaces,
/// underscores, hyphens, and leading dots stripped where appropriate.
pub(crate) fn compact_key(name: &str) -> String {
    name.trim()
        .chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_'))
        .map(|c| c.to_ascii_lowercase())
        .collect()
}

/// Split a PostScript / hyphenated name into `(base_family, style_hints)`.
pub(crate) fn split_name_style(raw: &str) -> (&str, NameStyle) {
    let trimmed = raw.trim();
    let Some((base, suffix)) = trimmed.rsplit_once('-') else {
        return (trimmed, NameStyle::default());
    };
    if base.is_empty() || suffix.is_empty() {
        return (trimmed, NameStyle::default());
    }
    let parsed = parse_style_tokens(suffix);
    if parsed.weight.is_some() || parsed.italic.is_some() || is_regular_suffix(suffix) {
        (base.trim(), parsed)
    } else {
        (trimmed, NameStyle::default())
    }
}

fn is_regular_suffix(s: &str) -> bool {
    let lower = s.trim().to_ascii_lowercase();
    let lower = lower.strip_suffix("mt").unwrap_or(&lower);
    let lower = lower.strip_suffix("ps").unwrap_or(lower);
    matches!(
        lower,
        "regular" | "roman" | "book" | "normal" | "plain" | "text" | "display" | "upright"
    )
}

/// Parse weight/italic hints from a style name (`"Bold Italic"`, `"Semibold"`,
/// `"BoldMT"`, etc.).
pub(crate) fn parse_style_tokens(style: &str) -> NameStyle {
    let lower = style.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return NameStyle::default();
    }
    let italic = if lower.contains("italic") || lower.contains("oblique") || lower.contains("slanted")
    {
        Some(true)
    } else {
        None
    };

    let weight = if lower.contains("ultralight") || lower.contains("extralight") {
        Some(200)
    } else if lower.contains("thin") || lower.contains("hairline") {
        Some(100)
    } else if lower.contains("light") {
        Some(300)
    } else if lower.contains("semibold") || lower.contains("demibold") || lower.contains("demi") {
        Some(600)
    } else if lower.contains("extrabold") || lower.contains("ultrabold") || lower.contains("heavy") {
        Some(800)
    } else if lower.contains("black") || lower.contains("ultra") {
        Some(900)
    } else if lower.contains("bold") {
        Some(700)
    } else if lower.contains("medium") {
        Some(500)
    } else if lower.contains("regular")
        || lower.contains("roman")
        || lower.contains("book")
        || lower.contains("normal")
        || lower.contains("plain")
    {
        Some(400)
    } else {
        None
    };

    NameStyle { weight, italic }
}

/// Classify a macOS (or generic CSS/system) font family name into a category.
pub(crate) fn category_for_name(name: &str) -> Option<Category> {
    let key = compact_key(name);
    let stripped = key.trim_start_matches('.');
    // Also strip trailing "ps"/"mt"/"psmt" PostScript suffixes for families like
    // TimesNewRomanPS or ArialMT.
    let canonical = stripped
        .strip_suffix("psmt")
        .or_else(|| stripped.strip_suffix("mt"))
        .or_else(|| stripped.strip_suffix("ps"))
        .unwrap_or(stripped);

    match canonical {
        // Monospace
        "menlo"
        | "monaco"
        | "sfmono"
        | "sfnsmono"
        | "courier"
        | "couriernew"
        | "andalemono"
        | "ptmono"
        | "consolas"
        | "fixed"
        | "monospace"
        | "applesystemuifontmonospaced" => Some(Category::Monospace),

        // System Sans / UI
        "applesystemuifont"
        | "applesystemuifontui"
        | "applesystemuifontrounded"
        | "applesystem"
        | "blinkmacsystemfont"
        | "sfns"
        | "sfnstext"
        | "sfnsdisplay"
        | "sfnsrounded"
        | "sfpro"
        | "sfprotext"
        | "sfprodisplay"
        | "sfprorounded"
        | "sfcompact"
        | "sfcompacttext"
        | "sfcompactdisplay"
        | "sfcompactrounded"
        | "sanfrancisco"
        | "helveticaneue"
        | "helvetica"
        | "lucidagrande"
        | "avenir"
        | "avenirnext"
        | "arial"
        | "geneva"
        | "verdana"
        | "tahoma"
        | "trebuchetms"
        | "systemfont"
        | "sansserif"
        | "sans"
        | "ui" => Some(Category::Sans),

        // Serif
        "times"
        | "timesnewroman"
        | "newyork"
        | "newyorksmall"
        | "newyorkmedium"
        | "newyorklarge"
        | "newyorkextralarge"
        | "georgia"
        | "palatino"
        | "baskerville"
        | "hoeflertext"
        | "didot"
        | "cochin"
        | "charter"
        | "iowanoldstyle"
        | "americantypewriter"
        | "serif"
        | "applesystemuifontserif" => Some(Category::Serif),

        // Emoji
        "applecoloremoji" | "emoji" => Some(Category::Emoji),

        // Symbols
        "applesymbols" | "applesymbolfallback" | "symbol" | "zapfdingbats" => {
            Some(Category::Symbols)
        }

        _ => None,
    }
}

fn find_installed_family(faces: &[FaceInfo], family: &str) -> Option<String> {
    faces
        .iter()
        .find(|f| f.family.eq_ignore_ascii_case(family))
        .map(|f| f.family.clone())
}

/// Pick the best installed Linux font family for a macOS category.
pub(crate) fn preferred_family_in(faces: &[FaceInfo], category: Category) -> Option<String> {
    let prefs = match category {
        Category::Monospace => MONOSPACE_PREFERENCES,
        Category::Sans => SANS_PREFERENCES,
        Category::Serif => SERIF_PREFERENCES,
        Category::Emoji => EMOJI_PREFERENCES,
        Category::Symbols => SYMBOL_PREFERENCES,
    };

    for &candidate in prefs {
        if let Some(found) = find_installed_family(faces, candidate) {
            return Some(found);
        }
    }

    match category {
        Category::Monospace => {
            if let Some(default) = fonts::default_family(true)
                && let Some(found) = find_installed_family(faces, &default)
            {
                return Some(found);
            }
            if let Some(mono) = faces.iter().find(|f| f.monospace) {
                return Some(mono.family.clone());
            }
        }
        Category::Sans => {
            if let Some(default) = fonts::default_family(false)
                && let Some(found) = find_installed_family(faces, &default)
            {
                return Some(found);
            }
            if let Some(prop) = faces.iter().find(|f| !f.monospace) {
                return Some(prop.family.clone());
            }
        }
        Category::Serif => {
            if let Some(serif) = faces
                .iter()
                .find(|f| f.family.to_ascii_lowercase().contains("serif"))
            {
                return Some(serif.family.clone());
            }
            return preferred_family_in(faces, Category::Sans);
        }
        Category::Emoji => {
            if let Some(emoji) = faces
                .iter()
                .find(|f| f.family.to_ascii_lowercase().contains("emoji"))
            {
                return Some(emoji.family.clone());
            }
            return preferred_family_in(faces, Category::Sans);
        }
        Category::Symbols => {
            if let Some(sym) = faces
                .iter()
                .find(|f| f.family.to_ascii_lowercase().contains("symbol"))
            {
                return Some(sym.family.clone());
            }
            return preferred_family_in(faces, Category::Sans);
        }
    }

    // Guaranteed final fallback if any font at all is installed.
    faces.first().map(|f| f.family.clone())
}

pub(crate) fn preferred_family(category: Category) -> Option<String> {
    if let Some(cat) = macos_fonts::catalog()
        && let Some(face) = cat.preferred_face(category, 400, false)
    {
        return Some(face.family);
    }
    let faces = fonts::all_faces();
    preferred_family_in(&faces, category)
}

/// Resolve a UI font kind (`kCTFontUIFont*`) directly to a real macOS UI font
/// when `macos_sys_root()` is active, falling back to Linux fonts when absent.
pub(crate) fn resolve_ui_face(kind: u32) -> Option<FaceInfo> {
    // `kCTFontUIFontUserFixedPitch` = 1; emphasized system UI kinds = 3, 5, 7, 15.
    let (category, weight) = match kind {
        1 => (Category::Monospace, 400),
        3 | 5 | 7 | 15 => (Category::Sans, 700),
        _ => (Category::Sans, 400),
    };
    if let Some(cat) = macos_fonts::catalog()
        && let Some(face) = cat.preferred_face(category, weight, false)
    {
        return Some(face);
    }
    let faces = fonts::all_faces();
    let family = preferred_family_in(&faces, category)
        .or_else(|| fonts::default_family(kind == 1))?;
    pick_best_face_in_family(&faces, &family, None, weight, false)
        .or_else(|| fonts::resolve(&family, weight, false))
}

/// Resolve a requested family or PostScript name to an installed family name,
/// plus any style hints encoded in a PostScript suffix.
pub(crate) fn resolve_family_in(
    faces: &[FaceInfo],
    requested: &str,
    prefer_monospace: bool,
) -> Option<(String, NameStyle)> {
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        let cat = if prefer_monospace {
            Category::Monospace
        } else {
            Category::Sans
        };
        return preferred_family_in(faces, cat).map(|f| (f, NameStyle::default()));
    }

    // 1. Direct exact installed family match.
    if let Some(found) = find_installed_family(faces, trimmed) {
        return Some((found, NameStyle::default()));
    }

    // 2. Direct exact installed PostScript name match.
    if let Some(face) = faces
        .iter()
        .find(|f| !f.postscript.is_empty() && f.postscript.eq_ignore_ascii_case(trimmed))
    {
        return Some((
            face.family.clone(),
            NameStyle {
                weight: Some(face.weight),
                italic: Some(face.italic),
            },
        ));
    }

    // 3. Split PostScript suffix (`Menlo-Bold`, `HelveticaNeue-Italic`, etc.).
    let (base, suffix_style) = split_name_style(trimmed);
    if base != trimmed
        && let Some(found) = find_installed_family(faces, base)
    {
        return Some((found, suffix_style));
    }

    // 4. macOS alias table (try full name first, then suffix-stripped base).
    if let Some(cat) = category_for_name(trimmed).or_else(|| category_for_name(base))
        && let Some(found) = preferred_family_in(faces, cat)
    {
        return Some((found, suffix_style));
    }

    // 5. Fontconfig / `chrome::fonts::resolve` fallback for arbitrary names.
    if let Some(fc_face) = fonts::resolve(base, 400, false) {
        return Some((fc_face.family, suffix_style));
    }

    // 6. Guaranteed category fallback so CoreText never returns NULL when fonts exist.
    let fallback_cat = if prefer_monospace {
        Category::Monospace
    } else {
        Category::Sans
    };
    preferred_family_in(faces, fallback_cat).map(|f| (f, suffix_style))
}

/// Select the best matching face inside `family` for `(style, weight, italic)`.
fn pick_best_face_in_family(
    faces: &[FaceInfo],
    family: &str,
    style: Option<&str>,
    weight: u16,
    italic: bool,
) -> Option<FaceInfo> {
    let family_faces: Vec<&FaceInfo> = faces
        .iter()
        .filter(|f| f.family.eq_ignore_ascii_case(family))
        .collect();
    if family_faces.is_empty() {
        return None;
    }

    // Exact style name match first (when explicitly requested).
    if let Some(style) = style
        && !style.trim().is_empty()
    {
        if let Some(exact) = family_faces
            .iter()
            .find(|f| f.style.eq_ignore_ascii_case(style.trim()))
        {
            return Some((*exact).clone());
        }
        // Otherwise derive weight/italic hints from the requested style string
        // (e.g. macOS "Regular" matching Linux "Book" or "Bold Italic" matching "Bold Oblique").
        let parsed = parse_style_tokens(style);
        let eff_weight = parsed.weight.unwrap_or(weight);
        let eff_italic = parsed.italic.unwrap_or(italic);
        return family_faces
            .into_iter()
            .min_by_key(|f| {
                (
                    f.italic != eff_italic,
                    f.weight.abs_diff(eff_weight),
                    f.style.len(),
                )
            })
            .cloned();
    }

    family_faces
        .into_iter()
        .min_by_key(|f| (f.italic != italic, f.weight.abs_diff(weight), f.style.len()))
        .cloned()
}

/// Resolve a CoreText font request to a concrete installed [`FaceInfo`],
/// prioritizing real macOS system fonts when `macos_sys_root()` is active and
/// falling back cleanly to host Linux fonts.
pub(crate) fn resolve_face(
    requested: &str,
    style: Option<&str>,
    explicit_weight: Option<u16>,
    explicit_italic: Option<bool>,
    prefer_monospace: bool,
) -> Option<FaceInfo> {
    let app = macos_fonts::app_registered_faces();
    if !app.is_empty()
        && !requested.trim().is_empty()
        && let Some(face) = resolve_exact_in_faces(
            &app,
            requested,
            style,
            explicit_weight,
            explicit_italic,
        )
    {
        return Some(face);
    }
    if let Some(cat) = macos_fonts::catalog()
        && let Some(face) = cat.resolve_face(
            requested,
            style,
            explicit_weight,
            explicit_italic,
            prefer_monospace,
        )
    {
        return Some(face);
    }
    let linux_faces = fonts::all_faces();
    resolve_face_with_catalog(
        macos_fonts::catalog(),
        &linux_faces,
        requested,
        style,
        explicit_weight,
        explicit_italic,
        prefer_monospace,
    )
}

fn resolve_exact_in_faces(
    faces: &[FaceInfo],
    requested: &str,
    style: Option<&str>,
    explicit_weight: Option<u16>,
    explicit_italic: Option<bool>,
) -> Option<FaceInfo> {
    let trimmed = requested.trim();
    if explicit_weight.is_none()
        && explicit_italic.is_none()
        && style.is_none()
        && let Some(face) = faces
            .iter()
            .find(|f| !f.postscript.is_empty() && f.postscript.eq_ignore_ascii_case(trimmed))
    {
        return Some(face.clone());
    }
    let (base, suffix_style) = split_name_style(trimmed);
    let weight = explicit_weight.or(suffix_style.weight).unwrap_or(400);
    let italic = explicit_italic.or(suffix_style.italic).unwrap_or(false);
    if let Some(fam) = find_installed_family(faces, trimmed) {
        return pick_best_face_in_family(faces, &fam, style, weight, italic);
    }
    if base != trimmed
        && let Some(fam) = find_installed_family(faces, base)
    {
        return pick_best_face_in_family(faces, &fam, style, weight, italic);
    }
    None
}

/// Pure, testable face resolver combining an optional macOS font catalog with
/// fallback host faces.
pub(crate) fn resolve_face_with_catalog(
    catalog: Option<&MacOsFontCatalog>,
    linux_faces: &[FaceInfo],
    requested: &str,
    style: Option<&str>,
    explicit_weight: Option<u16>,
    explicit_italic: Option<bool>,
    prefer_monospace: bool,
) -> Option<FaceInfo> {
    let trimmed = requested.trim();
    let (base, suffix_style) = split_name_style(trimmed);
    let weight = explicit_weight.or(suffix_style.weight).unwrap_or(400);
    let italic = explicit_italic.or(suffix_style.italic).unwrap_or(false);

    if let Some(cat) = catalog {
        if let Some(face) = cat.resolve_face(
            trimmed,
            style,
            explicit_weight,
            explicit_italic,
            prefer_monospace,
        ) {
            return Some(face);
        }
        // If `requested` is a known macOS category (e.g. generic Sans/Monospace/Serif),
        // prefer the macOS catalog's primary face for that category before Linux.
        if let Some(category) = category_for_name(trimmed).or_else(|| category_for_name(base))
            && let Some(face) = cat.preferred_face(category, weight, italic)
        {
            return Some(face);
        }
    }

    if linux_faces.is_empty() {
        if let Some(cat) = catalog {
            let fallback_cat = if prefer_monospace {
                Category::Monospace
            } else {
                Category::Sans
            };
            return cat
                .preferred_face(fallback_cat, weight, italic)
                .or_else(|| cat.faces().first().cloned());
        }
        return fonts::resolve(
            requested,
            explicit_weight.unwrap_or(400),
            explicit_italic.unwrap_or(false),
        );
    }

    // Exact PostScript face match when no explicit traits override it.
    if explicit_weight.is_none()
        && explicit_italic.is_none()
        && style.is_none()
        && !trimmed.is_empty()
        && let Some(face) = linux_faces
            .iter()
            .find(|f| !f.postscript.is_empty() && f.postscript.eq_ignore_ascii_case(trimmed))
    {
        return Some(face.clone());
    }

    let (resolved_family, name_style) = resolve_family_in(linux_faces, trimmed, prefer_monospace)?;
    let weight = explicit_weight.or(name_style.weight).unwrap_or(400);
    let italic = explicit_italic.or(name_style.italic).unwrap_or(false);

    pick_best_face_in_family(linux_faces, &resolved_family, style, weight, italic)
        .or_else(|| fonts::resolve(&resolved_family, weight, italic))
        .or_else(|| linux_faces.first().cloned())
}

/// Return all matching installed faces for a descriptor query (used by
/// `CTFontDescriptorCreateMatchingFontDescriptors` and font collections).
///
/// When a family name like `"Menlo"` is queried, returns all faces (Regular,
/// Bold, Italic, BoldItalic, ...) of the resolved installed family so callers
/// like `crossfont` can inspect symbolic traits across the whole family.
pub(crate) fn matching_faces(
    requested: &str,
    style: Option<&str>,
    explicit_weight: Option<u16>,
    explicit_italic: Option<bool>,
    prefer_monospace: bool,
) -> Vec<FaceInfo> {
    if let Some(cat) = macos_fonts::catalog()
        && let Some(found) = cat.matching_faces(
            requested,
            style,
            explicit_weight,
            explicit_italic,
            prefer_monospace,
        )
    {
        return found;
    }
    let faces = fonts::all_faces();
    if faces.is_empty() {
        return fonts::resolve(
            requested,
            explicit_weight.unwrap_or(400),
            explicit_italic.unwrap_or(false),
        )
        .into_iter()
        .collect();
    }

    let Some((resolved_family, name_style)) =
        resolve_family_in(&faces, requested, prefer_monospace)
    else {
        return Vec::new();
    };

    let family_faces: Vec<FaceInfo> = faces
        .iter()
        .filter(|f| f.family.eq_ignore_ascii_case(&resolved_family))
        .cloned()
        .collect();

    if family_faces.is_empty() {
        return resolve_face(
            requested,
            style,
            explicit_weight,
            explicit_italic,
            prefer_monospace,
        )
        .into_iter()
        .collect();
    }

    // If a specific style name was requested, narrow to matching style(s) first,
    // falling back to the best face for that style's weight/slant, then all faces.
    if let Some(style) = style
        && !style.trim().is_empty()
    {
        let exact: Vec<FaceInfo> = family_faces
            .iter()
            .filter(|f| f.style.eq_ignore_ascii_case(style.trim()))
            .cloned()
            .collect();
        if !exact.is_empty() {
            return exact;
        }
        let parsed = parse_style_tokens(style);
        let eff_weight = explicit_weight.or(parsed.weight).unwrap_or(400);
        let eff_italic = explicit_italic.or(parsed.italic).unwrap_or(false);
        if let Some(best) =
            pick_best_face_in_family(&family_faces, &resolved_family, None, eff_weight, eff_italic)
        {
            return vec![best];
        }
    }

    // If the query carried explicit weight/italic (or a PostScript style suffix
    // like `Menlo-Bold`), filter or prioritize matching face(s) while keeping
    // plain family queries (e.g. `"Menlo"`) returning the entire family.
    let target_weight = explicit_weight.or(name_style.weight);
    let target_italic = explicit_italic.or(name_style.italic);
    if target_weight.is_some() || target_italic.is_some() {
        let w = target_weight.unwrap_or(400);
        let it = target_italic.unwrap_or(false);
        if let Some(best) =
            pick_best_face_in_family(&family_faces, &resolved_family, None, w, it)
        {
            return vec![best];
        }
    }

    family_faces
}

/// Build an ordered list of representative installed fallback faces for
/// `CTFontCopyDefaultCascadeListForLanguages`, excluding `current_family`.
pub(crate) fn cascade_faces(current_family: Option<&str>) -> Vec<FaceInfo> {
    let mut out: Vec<FaceInfo> = Vec::new();
    let mut chosen_families: Vec<String> = Vec::new();

    if let Some(cat) = macos_fonts::catalog() {
        for face in cat.cascade_faces(current_family) {
            chosen_families.push(face.family.clone());
            out.push(face);
        }
    }

    let faces = fonts::all_faces();
    if faces.is_empty() {
        return out;
    }

    let mut linux_families: Vec<String> = Vec::new();
    let mut push_family = |family: String| {
        if current_family.is_some_and(|cur| cur.eq_ignore_ascii_case(&family)) {
            return;
        }
        if chosen_families
            .iter()
            .chain(linux_families.iter())
            .any(|seen| seen.eq_ignore_ascii_case(&family))
        {
            return;
        }
        linux_families.push(family);
    };

    if let Some(sans) = preferred_family_in(&faces, Category::Sans) {
        push_family(sans);
    }
    for wanted in [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK KR",
        "Noto Sans Symbols 2",
        "Noto Sans Symbols",
        "Noto Sans",
        "DejaVu Sans",
        "Liberation Sans",
        "Noto Color Emoji",
        "Symbola",
    ] {
        if let Some(found) = find_installed_family(&faces, wanted) {
            push_family(found);
        }
    }
    if let Some(emoji) = preferred_family_in(&faces, Category::Emoji) {
        push_family(emoji);
    }
    if let Some(symbols) = preferred_family_in(&faces, Category::Symbols) {
        push_family(symbols);
    }
    if out.is_empty()
        && linux_families.is_empty()
        && let Some(first) = faces.first()
    {
        linux_families.push(first.family.clone());
    }

    out.extend(
        linux_families
            .into_iter()
            .filter_map(|family| pick_best_face_in_family(&faces, &family, None, 400, false)),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fake_face(family: &str, style: &str, weight: u16, italic: bool, monospace: bool) -> FaceInfo {
        FaceInfo {
            family: family.to_string(),
            style: style.to_string(),
            postscript: format!("{}-{}", family.replace(' ', ""), style.replace(' ', "")),
            path: format!("/fake/{family}-{style}.ttf"),
            index: 0,
            weight,
            italic,
            monospace,
        }
    }

    #[test]
    fn categorizes_standard_macos_families() {
        for mono in [
            "Menlo",
            "Monaco",
            "SF Mono",
            ".SFNSMono",
            "Courier",
            "Courier New",
            "Andale Mono",
            "PT Mono",
        ] {
            assert_eq!(category_for_name(mono), Some(Category::Monospace), "{mono}");
        }
        for sans in [
            ".AppleSystemUIFont",
            ".SF NS",
            ".SF NS Text",
            ".SF NS Display",
            "SF Pro",
            "SF Pro Text",
            "SF Pro Display",
            "SF Compact",
            "Helvetica Neue",
            "Helvetica",
            "Lucida Grande",
            "Avenir",
            "Avenir Next",
            "Arial",
            "Geneva",
            "Verdana",
            "System Font",
        ] {
            assert_eq!(category_for_name(sans), Some(Category::Sans), "{sans}");
        }
        for serif in [
            "Times",
            "Times New Roman",
            "New York",
            "Georgia",
            "Palatino",
            "Baskerville",
            "Hoefler Text",
        ] {
            assert_eq!(category_for_name(serif), Some(Category::Serif), "{serif}");
        }
        assert_eq!(category_for_name("Apple Color Emoji"), Some(Category::Emoji));
        assert_eq!(category_for_name("Apple Symbols"), Some(Category::Symbols));
    }

    #[test]
    fn splits_postscript_style_suffixes() {
        let (base, style) = split_name_style("Menlo-BoldItalic");
        assert_eq!(base, "Menlo");
        assert_eq!(style.weight, Some(700));
        assert_eq!(style.italic, Some(true));

        let (base, style) = split_name_style("SFMono-Regular");
        assert_eq!(base, "SFMono");
        assert_eq!(style.weight, Some(400));
        assert_eq!(style.italic, None);

        let (base, style) = split_name_style("HelveticaNeue-Semibold");
        assert_eq!(base, "HelveticaNeue");
        assert_eq!(style.weight, Some(600));
        assert_eq!(style.italic, None);
    }

    #[test]
    fn preference_order_picks_best_installed_equivalent() {
        let faces = vec![
            fake_face("DejaVu Sans Mono", "Regular", 400, false, true),
            fake_face("Adwaita Mono", "Regular", 400, false, true),
            fake_face("Adwaita Mono", "Bold", 700, false, true),
            fake_face("DejaVu Sans", "Regular", 400, false, false),
            fake_face("Inter", "Regular", 400, false, false),
            fake_face("Noto Serif", "Regular", 400, false, false),
            fake_face("Noto Color Emoji", "Regular", 400, false, false),
        ];

        assert_eq!(
            resolve_family_in(&faces, "Menlo", false).map(|(f, _)| f),
            Some("Adwaita Mono".to_string())
        );
        assert_eq!(
            resolve_family_in(&faces, ".AppleSystemUIFont", false).map(|(f, _)| f),
            Some("Inter".to_string())
        );
        assert_eq!(
            resolve_family_in(&faces, "Times New Roman", false).map(|(f, _)| f),
            Some("Noto Serif".to_string())
        );
        assert_eq!(
            resolve_family_in(&faces, "Apple Color Emoji", false).map(|(f, _)| f),
            Some("Noto Color Emoji".to_string())
        );
    }
}
