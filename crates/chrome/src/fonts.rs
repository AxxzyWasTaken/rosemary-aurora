use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use clearstem::darken::ContourCmd;
use clearstem::{CoverageLut, DarkeningParams, Mode};
use owned_ttf_parser::{AsFaceRef, FaceMut, OwnedFace};
use rust_fontconfig::{FcFontCache, FcPattern, GenericFamily, OwnedFontSource, PatternMatch};

/// One face a family offers.
#[derive(Clone, Debug, PartialEq)]
pub struct FaceInfo {
    pub family: String,
    pub style: String,
    pub postscript: String,
    pub path: String,
    pub index: u32,
    /// OpenType `usWeightClass`: 400 regular, 700 bold.
    pub weight: u16,
    pub italic: bool,
    pub monospace: bool,
}

static REGISTERED: Mutex<Vec<FaceInfo>> = Mutex::new(Vec::new());

/// The host's font cache, scanned once.
fn system_cache() -> &'static FcFontCache {
    static CACHE: OnceLock<FcFontCache> = OnceLock::new();
    CACHE.get_or_init(build_cache)
}

#[cfg(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
))]
fn build_cache() -> FcFontCache {
    FcFontCache::build()
}

/// rust-fontconfig only scans the hosts above, so parse the usual Unix font
/// directories directly elsewhere (the BSDs).
#[cfg(not(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "windows",
    target_os = "android"
)))]
fn build_cache() -> FcFontCache {
    use rust_fontconfig::{FcFallbackConfig, FcFontPath, OperatingSystem};
    let os = OperatingSystem::current();
    let cache = FcFontCache::default().with_fallback_config(FcFallbackConfig::os_defaults(os));
    let mut pending = rust_fontconfig::config::font_directories(os);
    while let Some(dir) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for path in entries.flatten().map(|entry| entry.path()) {
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            let Ok(bytes) = std::fs::read(&path) else {
                continue;
            };
            let path = path.to_string_lossy();
            for (pattern, font) in
                rust_fontconfig::FcParseFontBytes(&bytes, &path).unwrap_or_default()
            {
                cache.insert_builder_font(
                    pattern,
                    FcFontPath {
                        path: path.to_string(),
                        font_index: font.font_index,
                        bytes_hash: 0,
                    },
                );
            }
        }
    }
    cache
}

/// The host's faces, listed once.
fn system_faces() -> &'static [FaceInfo] {
    static FACES: OnceLock<Vec<FaceInfo>> = OnceLock::new();
    FACES.get_or_init(|| {
        let cache = system_cache();
        let mut faces = Vec::new();
        for (pattern, id) in cache.list() {
            let Some(OwnedFontSource::Disk(path)) = cache.get_font_by_id(&id) else {
                continue;
            };
            let Some(face) = face_from_pattern(&pattern, &path.path, path.font_index) else {
                continue;
            };
            // The cache maps the file, so this touches only the tables read.
            let instances = cache
                .get_font_bytes(&id)
                .map(|bytes| named_instances(bytes.as_slice(), &face))
                .unwrap_or_default();
            faces.push(face);
            faces.extend(instances);
        }
        faces.sort_by(|a, b| (&a.family, &a.style, &a.path).cmp(&(&b.family, &b.style, &b.path)));
        faces.dedup_by(|a, b| a.family == b.family && a.style == b.style);
        faces
    })
}

/// A face rust-fontconfig parsed, named the way [`describe`] names one.
fn face_from_pattern(pattern: &FcPattern, path: &str, index: usize) -> Option<FaceInfo> {
    // owned_ttf_parser cannot read WOFF, so keep to plain sfnt files.
    let lower = path.to_ascii_lowercase();
    if !(lower.ends_with(".ttf") || lower.ends_with(".otf") || lower.ends_with(".ttc")) {
        return None;
    }
    let metadata = &pattern.metadata;
    let family = metadata
        .preferred_family
        .clone()
        .or_else(|| pattern.family.clone())?;
    Some(FaceInfo {
        family,
        style: metadata
            .preferred_subfamily
            .clone()
            .or_else(|| metadata.font_subfamily.clone())
            .unwrap_or_else(|| "Regular".to_string()),
        postscript: metadata.postscript_name.clone().unwrap_or_default(),
        path: path.to_string(),
        index: u32::try_from(index).ok()?,
        weight: pattern.weight as u16,
        // fontconfig's slant counts oblique faces as italic too.
        italic: pattern.italic == PatternMatch::True || pattern.oblique == PatternMatch::True,
        monospace: pattern.monospace == PatternMatch::True,
    })
}

/// Everything a family lookup considers, application fonts first.
pub fn all_faces() -> Vec<FaceInfo> {
    let mut faces = REGISTERED.lock().unwrap_or_else(|e| e.into_inner()).clone();
    faces.extend(system_faces().iter().cloned());
    faces
}

/// Read the faces in a font file and make them available by family.
pub fn register_file(path: &str) -> Vec<FaceInfo> {
    let Ok(bytes) = std::fs::read(path) else {
        return Vec::new();
    };
    let count = owned_ttf_parser::fonts_in_collection(&bytes).unwrap_or(1);
    let faces: Vec<FaceInfo> = (0..count)
        .filter_map(|index| describe(&bytes, index, path))
        .flat_map(|face| {
            let instances = named_instances(&bytes, &face);
            std::iter::once(face).chain(instances)
        })
        .collect();
    let mut registered = REGISTERED.lock().unwrap_or_else(|e| e.into_inner());
    for face in &faces {
        if !registered.contains(face) {
            registered.push(face.clone());
        }
    }
    faces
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

/// The named instances in a variable face's `fvar` table. fontconfig lists
/// each as a face of its own at `instance << 16 | index`, and guests look
/// them up by PostScript name, so they keep that numbering.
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
        .filter_map(
            |(
                instance,
                Instance {
                    subfamily,
                    postscript,
                    coordinates,
                },
            )| {
                let style = name(subfamily)?;
                let coordinate = |tag: &[u8; 4]| {
                    let tag = owned_ttf_parser::Tag::from_bytes(tag);
                    coordinates
                        .iter()
                        .find(|(axis, _)| *axis == tag)
                        .map(|&(_, value)| value)
                };
                // The PostScript name ID is optional; fontconfig derives one when
                // it is missing.
                let postscript = postscript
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
            },
        )
        .collect()
}

/// One named instance in an `fvar` table.
struct Instance {
    subfamily: u16,
    postscript: Option<u16>,
    coordinates: Vec<(owned_ttf_parser::Tag, f32)>,
}

/// The named instances a variable face declares, in table order.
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

/// A family name that is a Mac's monospace font rather than its UI font.
fn wants_monospace(family: &str) -> bool {
    let family = family.to_ascii_lowercase();
    ["menlo", "monaco", "courier", "mono", "sf mono", "consol"]
        .iter()
        .any(|name| family.contains(name))
}

/// The face for `family` closest to `weight` and `italic`, falling back to the
/// host's default sans-serif or monospace family.
pub fn resolve(family: &str, weight: u16, italic: bool) -> Option<FaceInfo> {
    let faces = all_faces();
    let best = |family: &str| {
        faces
            .iter()
            .filter(|face| {
                face.family.eq_ignore_ascii_case(family)
                    || face.postscript.eq_ignore_ascii_case(family)
            })
            .min_by_key(|face| {
                (u32::from(face.italic != italic) * 1000) + u32::from(face.weight.abs_diff(weight))
            })
            .cloned()
    };
    if let Some(face) = best(family) {
        return Some(face);
    }
    let fallback = match wants_monospace(family) {
        true => default_family(true),
        false => default_family(false),
    }?;
    best(&fallback)
}

/// The first installed family the host's configuration lists for `sans-serif`
/// or `monospace`.
pub fn default_family(monospace: bool) -> Option<String> {
    static DEFAULTS: OnceLock<[Option<String>; 2]> = OnceLock::new();
    let defaults = DEFAULTS.get_or_init(|| {
        let config = system_cache().fallback_config();
        let faces = system_faces();
        let ask = |generic: GenericFamily| {
            config
                .generic_candidates(generic)
                .iter()
                .find_map(|wanted| {
                    faces
                        .iter()
                        .find(|face| face.family.eq_ignore_ascii_case(wanted))
                        .map(|face| face.family.clone())
                })
        };
        [ask(GenericFamily::SansSerif), ask(GenericFamily::Monospace)]
    });
    defaults[usize::from(monospace)].clone().or_else(|| {
        system_faces()
            .iter()
            .find(|face| face.monospace == monospace)
            .map(|face| face.family.clone())
    })
}

pub struct LoadedFace {
    face: OwnedFace,
    /// Effective typographic weight (`100..=900`), honoring variable `wght`
    /// instances over static `OS/2 usWeightClass`.
    weight: f32,
}

impl LoadedFace {
    pub fn face(&self) -> &owned_ttf_parser::Face<'_> {
        self.face.as_face_ref()
    }

    pub fn weight(&self) -> f32 {
        self.weight
    }
}

// Enumeration asks for every installed face, including every named instance
// of large collections. Keep only a working set, not a file copy per face for
// the lifetime of each guest process. Callers' Arcs survive cache eviction.
const FACE_CACHE_BYTES: usize = 64 * 1024 * 1024;
const FACE_CACHE_ENTRIES: usize = 128;

type FaceKey = (String, u32);
struct FaceCache<T> {
    entries: VecDeque<(FaceKey, Arc<T>, usize)>,
    bytes: usize,
    budget: usize,
}

impl<T> FaceCache<T> {
    fn new(budget: usize) -> Self {
        Self {
            entries: VecDeque::new(),
            bytes: 0,
            budget,
        }
    }

    fn get(&mut self, path: &str, index: u32) -> Option<Arc<T>> {
        // Used faces move to the back, so the one asked for is usually there.
        let position = self
            .entries
            .iter()
            .rposition(|(key, _, _)| key.1 == index && key.0 == path)?;
        let entry = self.entries.remove(position)?;
        let face = Arc::clone(&entry.1);
        self.entries.push_back(entry);
        Some(face)
    }

    fn insert(&mut self, key: FaceKey, face: Arc<T>, bytes: usize) {
        if bytes > self.budget {
            return;
        }
        while self.bytes > self.budget - bytes || self.entries.len() >= FACE_CACHE_ENTRIES {
            if let Some((_, _, size)) = self.entries.pop_front() {
                self.bytes -= size;
            }
        }
        self.bytes += bytes;
        self.entries.push_back((key, face, bytes));
    }
}

/// The parsed face at `path` and `index`, from a bounded working-set cache.
pub fn load(path: &str, index: u32) -> Option<Arc<LoadedFace>> {
    static CACHE: Mutex<Option<FaceCache<LoadedFace>>> = Mutex::new(None);
    let mut guard = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    let cache = guard.get_or_insert_with(|| FaceCache::new(FACE_CACHE_BYTES));
    if let Some(face) = cache.get(path, index) {
        return Some(face);
    }
    let bytes = std::fs::read(path).ok()?;
    let size = bytes.len();
    // The high half picks a variable font's named instance, which
    // ttf-parser only knows as a set of axis coordinates.
    let mut face = OwnedFace::from_vec(bytes, index & 0xffff).ok()?;
    let mut variation_weight = None;
    if let Some(instance) = (index >> 16).checked_sub(1) {
        let instance = fvar_instances(face.as_face_ref())
            .into_iter()
            .nth(usize::try_from(instance).ok()?)?;
        let wght = owned_ttf_parser::Tag::from_bytes(b"wght");
        for (axis, value) in instance.coordinates {
            if axis == wght {
                variation_weight = Some(value);
            }
            face.set_variation(axis, value);
        }
    }
    let weight = variation_weight
        .or_else(|| {
            let w = face.as_face_ref().weight().to_number();
            (w > 0).then_some(f32::from(w))
        })
        .unwrap_or(400.0)
        .clamp(100.0, 900.0);
    let face = Arc::new(LoadedFace { face, weight });
    cache.insert((path.to_string(), index), Arc::clone(&face), size);
    Some(face)
}

/// Parse a ClearStem mode specification (`coretext`, `accurate`, `oled`,
/// `retina`, `stock`, `off`, `0`, `linear:<g>,<c>`, `perceptual:<d>,<l>`).
/// Empty input returns Rosemary's default (`Mode::CoreText`).
pub fn parse_text_mode(spec: &str) -> Mode {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Mode::CoreText;
    }
    Mode::parse(&trimmed.to_ascii_lowercase())
}

/// Rosemary's process-wide text rendering mode, defaulting to `Mode::CoreText`
/// for macOS fidelity. Overridden by `ROSEMARY_TEXT_RENDER`,
/// `ROSEMARY_CLEARSTEM`, or `CLEARSTEM_MODE`.
pub fn text_render_mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        for key in [
            "ROSEMARY_TEXT_RENDER",
            "ROSEMARY_CLEARSTEM",
            "CLEARSTEM_MODE",
        ] {
            if let Ok(val) = std::env::var(key)
                && !val.trim().is_empty()
            {
                return parse_text_mode(&val);
            }
        }
        Mode::CoreText
    })
}

/// Cached coverage lookup table for `mode` (lock-free for canonical modes).
pub fn coverage_lut(mode: Mode) -> Cow<'static, CoverageLut> {
    match mode {
        Mode::Stock => {
            static LUT: OnceLock<CoverageLut> = OnceLock::new();
            Cow::Borrowed(LUT.get_or_init(|| CoverageLut::new(Mode::Stock)))
        }
        Mode::Accurate => {
            static LUT: OnceLock<CoverageLut> = OnceLock::new();
            Cow::Borrowed(LUT.get_or_init(|| CoverageLut::new(Mode::Accurate)))
        }
        Mode::CoreText => {
            static LUT: OnceLock<CoverageLut> = OnceLock::new();
            Cow::Borrowed(LUT.get_or_init(|| CoverageLut::new(Mode::CoreText)))
        }
        Mode::Oled => {
            static LUT: OnceLock<CoverageLut> = OnceLock::new();
            Cow::Borrowed(LUT.get_or_init(|| CoverageLut::new(Mode::Oled)))
        }
        Mode::Retina => {
            static LUT: OnceLock<CoverageLut> = OnceLock::new();
            Cow::Borrowed(LUT.get_or_init(|| CoverageLut::new(Mode::Retina)))
        }
        other => Cow::Owned(CoverageLut::new(other)),
    }
}

/// Stem-darkening parameter curve paired with `mode`.
pub fn darkening_params(mode: Mode) -> DarkeningParams {
    match mode {
        Mode::Retina => DarkeningParams::RETINA,
        _ => DarkeningParams::DEFAULT,
    }
}

/// Composite straight sRGB foreground `fg` (opacity `src_a` in `0..=1`) and
/// geometric glyph `coverage` (`0..=255`) over a premultiplied `[r, g, b, a]`
/// destination pixel using ClearStem `lut`.
#[inline]
pub fn blend_clearstem_rgba(
    lut: &CoverageLut,
    fg: [u8; 3],
    src_a: f32,
    coverage: u8,
    dst: [u8; 4],
) -> [u8; 4] {
    if coverage == 0 || src_a <= 0.0 {
        return dst;
    }
    let src_a = src_a.clamp(0.0, 1.0);
    if dst[3] == 255 {
        let bg = [dst[0], dst[1], dst[2]];
        let opaque_src = src_a >= 1.0 - 1e-4;
        let eff_fg = if opaque_src {
            fg
        } else {
            let keep = 1.0 - src_a;
            [
                (f32::from(fg[0]) * src_a + f32::from(bg[0]) * keep).round() as u8,
                (f32::from(fg[1]) * src_a + f32::from(bg[1]) * keep).round() as u8,
                (f32::from(fg[2]) * src_a + f32::from(bg[2]) * keep).round() as u8,
            ]
        };
        let out = if lut.mode() == Mode::Accurate {
            clearstem::blend_srgb_true_linear(eff_fg, bg, coverage)
        } else if opaque_src {
            clearstem::blend_srgb_with_mode(lut, fg, bg, coverage)
        } else {
            // Preserve the ink's true polarity in the LUT even for low-opacity
            // translucent text (e.g. disabled labels on dark or light panels).
            let a = u32::from(lut.map_alpha(fg, coverage));
            let inv = 255 - a;
            [0, 1, 2]
                .map(|c| ((u32::from(eff_fg[c]) * a + u32::from(bg[c]) * inv + 127) / 255) as u8)
        };
        return [out[0], out[1], out[2], 255];
    }
    // Translucent or empty destination (bitmap glyph masks, transparency layers):
    // remap geometric coverage through the foreground LUT and SourceOver in
    // premultiplied space so `c <= a` always holds.
    let adj_cov = lut.map_alpha(fg, coverage);
    let alpha = (f32::from(adj_cov) / 255.0) * src_a;
    if alpha >= 1.0 - 1e-4 {
        return [fg[0], fg[1], fg[2], 255];
    }
    let keep = 1.0 - alpha;
    let out_a = (alpha * 255.0 + f32::from(dst[3]) * keep)
        .round()
        .clamp(0.0, 255.0) as u8;
    let mix = |s: u8, d: u8| -> u8 {
        (f32::from(s) * alpha + f32::from(d) * keep)
            .round()
            .clamp(0.0, f32::from(out_a)) as u8
    };
    [
        mix(fg[0], dst[0]),
        mix(fg[1], dst[1]),
        mix(fg[2], dst[2]),
        out_a,
    ]
}

/// A glyph's closed contours, in font units, y up.
pub fn contours(face: &owned_ttf_parser::Face<'_>, glyph: u16) -> Vec<Vec<ContourCmd>> {
    let mut builder = ContourCollector::default();
    face.outline_glyph(owned_ttf_parser::GlyphId(glyph), &mut builder);
    builder.finish()
}

/// Map `contours` through `transform` into device pixels and, when `params` is
/// supplied, expand stems outward using ClearStem's adaptive darkening curve.
pub fn map_and_darken_contours(
    contours: &[Vec<ContourCmd>],
    transform: impl Fn(f32, f32) -> (f32, f32),
    params: Option<&DarkeningParams>,
    ppem: f32,
    weight: f32,
) -> Vec<Vec<ContourCmd>> {
    if contours.is_empty() {
        return Vec::new();
    }
    let mapped: Vec<Vec<ContourCmd>> = contours
        .iter()
        .map(|contour| {
            contour
                .iter()
                .map(|&cmd| match cmd {
                    ContourCmd::MoveTo(x, y) => {
                        let (x, y) = transform(x, y);
                        ContourCmd::MoveTo(x, y)
                    }
                    ContourCmd::LineTo(x, y) => {
                        let (x, y) = transform(x, y);
                        ContourCmd::LineTo(x, y)
                    }
                    ContourCmd::QuadTo(cx, cy, x, y) => {
                        let (cx, cy) = transform(cx, cy);
                        let (x, y) = transform(x, y);
                        ContourCmd::QuadTo(cx, cy, x, y)
                    }
                    ContourCmd::CurveTo(c1x, c1y, c2x, c2y, x, y) => {
                        let (c1x, c1y) = transform(c1x, c1y);
                        let (c2x, c2y) = transform(c2x, c2y);
                        let (x, y) = transform(x, y);
                        ContourCmd::CurveTo(c1x, c1y, c2x, c2y, x, y)
                    }
                    ContourCmd::Close => ContourCmd::Close,
                })
                .collect()
        })
        .collect();
    let Some(params) = params else {
        return mapped;
    };
    let darkening = clearstem::compute_darkening(params, ppem, weight, mapped.len());
    if darkening.is_zero() {
        return mapped;
    }
    clearstem::darken::embolden_contours(&mapped, darkening)
}

/// Convert closed contours into flat line and curve segments.
pub fn contours_to_segments(contours: &[Vec<ContourCmd>]) -> Vec<Segment> {
    let mut segments = Vec::new();
    for contour in contours {
        let mut start = None;
        let mut at = (0.0f32, 0.0f32);
        for &cmd in contour {
            match cmd {
                ContourCmd::MoveTo(x, y) => {
                    start = Some((x, y));
                    at = (x, y);
                }
                ContourCmd::LineTo(x, y) => {
                    segments.push(Segment::Line(at, (x, y)));
                    at = (x, y);
                }
                ContourCmd::QuadTo(cx, cy, x, y) => {
                    segments.push(Segment::Quad(at, (cx, cy), (x, y)));
                    at = (x, y);
                }
                ContourCmd::CurveTo(c1x, c1y, c2x, c2y, x, y) => {
                    segments.push(Segment::Cubic(at, (c1x, c1y), (c2x, c2y), (x, y)));
                    at = (x, y);
                }
                ContourCmd::Close => {
                    if let Some(s) = start
                        && at != s
                    {
                        segments.push(Segment::Line(at, s));
                        at = s;
                    }
                }
            }
        }
    }
    segments
}

/// Collects closed contours directly from `ttf-parser`, closing open CFF2
/// charstrings just like [`OutlineCollector`].
#[derive(Default)]
struct ContourCollector {
    contours: Vec<Vec<ContourCmd>>,
    current: Vec<ContourCmd>,
}

impl ContourCollector {
    fn flush(&mut self) {
        if self.current.len() > 1 {
            self.current.push(ContourCmd::Close);
            self.contours.push(std::mem::take(&mut self.current));
        } else {
            self.current.clear();
        }
    }

    fn ensure_started(&mut self) {
        if self.current.is_empty() {
            self.current.push(ContourCmd::MoveTo(0.0, 0.0));
        }
    }

    fn finish(mut self) -> Vec<Vec<ContourCmd>> {
        self.flush();
        self.contours
    }
}

impl owned_ttf_parser::OutlineBuilder for ContourCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.flush();
        self.current.push(ContourCmd::MoveTo(x, y));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.ensure_started();
        self.current.push(ContourCmd::LineTo(x, y));
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.ensure_started();
        self.current.push(ContourCmd::QuadTo(x1, y1, x, y));
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.ensure_started();
        self.current.push(ContourCmd::CurveTo(x1, y1, x2, y2, x, y));
    }
    fn close(&mut self) {
        self.flush();
    }
}

/// A glyph's outline as line and curve segments, in font units, y up.
pub fn outline(face: &owned_ttf_parser::Face<'_>, glyph: u16) -> Vec<Segment> {
    let mut builder = OutlineCollector::default();
    face.outline_glyph(owned_ttf_parser::GlyphId(glyph), &mut builder);
    builder.finish()
}

/// Collects a glyph's outline, closing every contour: CFF2 charstrings have
/// no closepath and ttf-parser leaves their contours open, and an open
/// contour's unbalanced winding fills the rest of the glyph's box.
#[derive(Default)]
struct OutlineCollector {
    segments: Vec<Segment>,
    start: (f32, f32),
    at: (f32, f32),
}

impl OutlineCollector {
    fn finish(mut self) -> Vec<Segment> {
        owned_ttf_parser::OutlineBuilder::close(&mut self);
        self.segments
    }
}

impl owned_ttf_parser::OutlineBuilder for OutlineCollector {
    fn move_to(&mut self, x: f32, y: f32) {
        self.close();
        self.start = (x, y);
        self.at = (x, y);
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.segments.push(Segment::Line(self.at, (x, y)));
        self.at = (x, y);
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.segments.push(Segment::Quad(self.at, (x1, y1), (x, y)));
        self.at = (x, y);
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.segments
            .push(Segment::Cubic(self.at, (x1, y1), (x2, y2), (x, y)));
        self.at = (x, y);
    }
    fn close(&mut self) {
        if self.at != self.start {
            self.segments.push(Segment::Line(self.at, self.start));
        }
        self.at = self.start;
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Segment {
    Line((f32, f32), (f32, f32)),
    Quad((f32, f32), (f32, f32), (f32, f32)),
    Cubic((f32, f32), (f32, f32), (f32, f32), (f32, f32)),
}

/// Coverage of `segments` after `transform` maps them to device pixels, y up.
///
/// Returns the mask's left column, top row (as a device y, the row of the
/// mask's first line) and width, and the coverage rows running down.
pub fn rasterize(
    segments: &[Segment],
    transform: impl Fn(f32, f32) -> (f32, f32),
) -> Option<(i64, i64, usize, Vec<f32>)> {
    let mut points = Vec::with_capacity(segments.len() * 4);
    let mut mapped = Vec::with_capacity(segments.len());
    for segment in segments {
        let segment = match *segment {
            Segment::Line(a, b) => Segment::Line(transform(a.0, a.1), transform(b.0, b.1)),
            Segment::Quad(a, b, c) => Segment::Quad(
                transform(a.0, a.1),
                transform(b.0, b.1),
                transform(c.0, c.1),
            ),
            Segment::Cubic(a, b, c, d) => Segment::Cubic(
                transform(a.0, a.1),
                transform(b.0, b.1),
                transform(c.0, c.1),
                transform(d.0, d.1),
            ),
        };
        match segment {
            Segment::Line(a, b) => points.extend([a, b]),
            Segment::Quad(a, b, c) => points.extend([a, b, c]),
            Segment::Cubic(a, b, c, d) => points.extend([a, b, c, d]),
        }
        mapped.push(segment);
    }
    let (min_x, max_x, min_y, max_y) = points.iter().fold(
        (f32::MAX, f32::MIN, f32::MAX, f32::MIN),
        |(a, b, c, d), &(x, y)| (a.min(x), b.max(x), c.min(y), d.max(y)),
    );
    if points.is_empty() || !min_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    let left = min_x.floor();
    let top = max_y.ceil();
    let width = (max_x.ceil() - left).max(1.0) as usize;
    let height = (top - min_y.floor()).max(1.0) as usize;
    if width > 4096 || height > 4096 {
        return None;
    }
    let mut rasterizer = ab_glyph_rasterizer::Rasterizer::new(width, height);
    let local = |(x, y): (f32, f32)| ab_glyph_rasterizer::point(x - left, top - y);
    for segment in mapped {
        match segment {
            Segment::Line(a, b) => rasterizer.draw_line(local(a), local(b)),
            Segment::Quad(a, b, c) => rasterizer.draw_quad(local(a), local(b), local(c)),
            Segment::Cubic(a, b, c, d) => {
                rasterizer.draw_cubic(local(a), local(b), local(c), local(d))
            }
        }
    }
    let mut coverage = vec![0.0f32; width * height];
    rasterizer.for_each_pixel(|at, value| coverage[at] = value);
    // Row 0 of the mask spans device y from `top - 1` to `top`.
    Some((left as i64, top as i64 - 1, width, coverage))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enumeration_releases_old_faces_but_keeps_borrowed_faces_alive() {
        let mut cache = FaceCache::new(8);
        let first = Arc::new(vec![1u8; 4]);
        let weak = Arc::downgrade(&first);
        cache.insert(("collection".into(), 0), first.clone(), 4);
        for index in 1..100 {
            let face = Arc::new(vec![index as u8; 4]);
            cache.insert(("collection".into(), index), face, 4);
            assert!(cache.bytes <= 8);
        }
        assert!(cache.get("collection", 0).is_none());
        assert_eq!(&*first, &[1; 4]);
        drop(first);
        assert!(weak.upgrade().is_none());
    }

    #[test]
    fn recently_used_faces_survive_eviction_and_oversized_faces_are_not_retained() {
        let mut cache = FaceCache::new(8);
        for index in 0..2 {
            cache.insert(("font".into(), index), Arc::new(index), 4);
        }
        let first = cache.get("font", 0).unwrap();
        cache.insert(("font".into(), 2), Arc::new(2), 4);
        assert!(Arc::ptr_eq(&first, &cache.get("font", 0).unwrap()));
        assert!(cache.get("font", 1).is_none());
        let large = Arc::new(3);
        let weak = Arc::downgrade(&large);
        cache.insert(("large".into(), 0), large, 9);
        assert!(weak.upgrade().is_none());
        assert_eq!(cache.bytes, 8);
    }

    #[test]
    fn names_faces_by_typographic_family() {
        use rust_fontconfig::{FcFontMetadata, FcWeight};
        let pattern = FcPattern {
            family: Some("Noto Sans SemiBold".to_string()),
            weight: FcWeight::SemiBold,
            oblique: PatternMatch::True,
            monospace: PatternMatch::False,
            metadata: FcFontMetadata {
                preferred_family: Some("Noto Sans".to_string()),
                font_subfamily: Some("Italic".to_string()),
                preferred_subfamily: Some("SemiBold Italic".to_string()),
                postscript_name: Some("NotoSans-SemiBoldItalic".to_string()),
                ..Default::default()
            },
            ..Default::default()
        };
        let face =
            face_from_pattern(&pattern, "/fonts/NotoSans-SemiBoldItalic.ttf", 0).expect("a face");
        assert_eq!(face.family, "Noto Sans");
        assert_eq!(face.style, "SemiBold Italic");
        assert_eq!(face.postscript, "NotoSans-SemiBoldItalic");
        assert_eq!(face.weight, 600);
        assert!(face.italic);
        assert!(!face.monospace);
        assert!(face_from_pattern(&pattern, "/fonts/NotoSans.woff2", 0).is_none());
    }

    #[test]
    fn closes_contours_the_font_leaves_open() {
        use owned_ttf_parser::OutlineBuilder;
        let mut builder = OutlineCollector::default();
        builder.move_to(0.0, 0.0);
        builder.line_to(2.0, 0.0);
        builder.line_to(2.0, 2.0);
        builder.move_to(5.0, 0.0);
        builder.line_to(6.0, 0.0);
        builder.line_to(6.0, 1.0);
        builder.close();
        builder.move_to(8.0, 0.0);
        builder.line_to(9.0, 0.0);
        builder.line_to(9.0, 1.0);
        let segments = builder.finish();
        let closing: Vec<_> = segments
            .iter()
            .filter_map(|segment| match *segment {
                Segment::Line(a, b) if b.1 == 0.0 && a.1 != 0.0 => Some((a, b)),
                _ => None,
            })
            .collect();
        assert_eq!(
            closing,
            [
                ((2.0, 2.0), (0.0, 0.0)),
                ((6.0, 1.0), (5.0, 0.0)),
                ((9.0, 1.0), (8.0, 0.0)),
            ]
        );
        assert_eq!(segments.len(), 9);
    }

    #[test]
    fn rasterizes_a_square_covering_its_pixels() {
        let square = [
            Segment::Line((0.0, 0.0), (2.0, 0.0)),
            Segment::Line((2.0, 0.0), (2.0, 2.0)),
            Segment::Line((2.0, 2.0), (0.0, 2.0)),
            Segment::Line((0.0, 2.0), (0.0, 0.0)),
        ];
        let (left, top, width, coverage) =
            rasterize(&square, |x, y| (x + 3.0, y + 5.0)).expect("coverage");
        assert_eq!((left, top, width), (3, 6, 2));
        assert!(coverage.iter().all(|value| (value - 1.0).abs() < 1e-3));
    }

    #[test]
    fn parse_text_mode_defaults_to_coretext_and_handles_overrides() {
        assert_eq!(parse_text_mode(""), Mode::CoreText);
        assert_eq!(parse_text_mode("   "), Mode::CoreText);
        assert_eq!(parse_text_mode("coretext"), Mode::CoreText);
        assert_eq!(parse_text_mode("CoreText"), Mode::CoreText);
        assert_eq!(parse_text_mode("accurate"), Mode::Accurate);
        assert_eq!(parse_text_mode("linear"), Mode::Accurate);
        assert_eq!(parse_text_mode("oled"), Mode::Oled);
        assert_eq!(parse_text_mode("OLED"), Mode::Oled);
        assert_eq!(parse_text_mode("retina"), Mode::Retina);
        assert_eq!(parse_text_mode("stock"), Mode::Stock);
        assert_eq!(parse_text_mode("STOCK"), Mode::Stock);
        assert_eq!(parse_text_mode("off"), Mode::Stock);
        assert_eq!(parse_text_mode("0"), Mode::Stock);
    }

    #[test]
    fn blend_clearstem_rgba_handles_dual_polarity_and_alpha_invariants() {
        let coretext = coverage_lut(Mode::CoreText);
        let stock = coverage_lut(Mode::Stock);

        // Opaque dual-polarity 50% coverage matches ClearStem's CoreText curve.
        let bow = blend_clearstem_rgba(&coretext, [0, 0, 0], 1.0, 128, [255, 255, 255, 255]);
        let wob = blend_clearstem_rgba(&coretext, [255, 255, 255], 1.0, 128, [0, 0, 0, 255]);
        assert_eq!(bow[3], 255);
        assert_eq!(wob[3], 255);
        assert!(bow[0].abs_diff(161) <= 1, "CoreText BoW={bow:?}");
        assert!(wob[0].abs_diff(174) <= 1, "CoreText WoB={wob:?}");

        // Stock matches raw sRGB 50% blend.
        let stock_bow = blend_clearstem_rgba(&stock, [0, 0, 0], 1.0, 128, [255, 255, 255, 255]);
        assert!(stock_bow[0].abs_diff(128) <= 1, "Stock BoW={stock_bow:?}");

        // Translucent text keeps exact interior opacity at full coverage.
        let interior = blend_clearstem_rgba(&coretext, [0, 0, 0], 0.85, 255, [242, 242, 242, 255]);
        let expected = (242.0f32 * 0.15).round() as u8;
        assert!(
            interior[0].abs_diff(expected) <= 1 && interior[3] == 255,
            "interior={interior:?}, expected={expected}"
        );

        // Low-opacity light-on-dark disabled text keeps light-ink lift (above raw sRGB midpoint).
        let disabled_ct =
            blend_clearstem_rgba(&coretext, [255, 255, 255], 0.30, 128, [42, 42, 43, 255]);
        let disabled_stock =
            blend_clearstem_rgba(&stock, [255, 255, 255], 0.30, 128, [42, 42, 43, 255]);
        assert!(
            disabled_ct[0] > disabled_stock[0],
            "disabled light-on-dark should lift: ct={disabled_ct:?} stock={disabled_stock:?}"
        );

        // Mode::Accurate uses true per-channel IEC sRGB linear blending on colored text.
        let accurate = coverage_lut(Mode::Accurate);
        let blue_acc =
            blend_clearstem_rgba(&accurate, [0, 122, 255], 1.0, 128, [255, 255, 255, 255]);
        assert!(
            blue_acc[0].abs_diff(188) <= 1 && blue_acc[2] == 255 && blue_acc[3] == 255,
            "Accurate colored linear blend={blue_acc:?}"
        );

        // Transparent destination keeps premultiplied invariant (c <= a).
        for fg in [[0, 0, 0], [255, 255, 255], [0, 122, 255]] {
            for cov in [1u8, 64, 128, 200, 255] {
                let out = blend_clearstem_rgba(&coretext, fg, 0.85, cov, [0, 0, 0, 0]);
                assert!(
                    out[0] <= out[3] && out[1] <= out[3] && out[2] <= out[3],
                    "{out:?}"
                );
            }
        }
    }

    #[test]
    fn map_and_darken_contours_expands_small_tapers_large_and_attenuates_dense() {
        let square = vec![vec![
            ContourCmd::MoveTo(0.0, 0.0),
            ContourCmd::LineTo(4.0, 0.0),
            ContourCmd::LineTo(4.0, 8.0),
            ContourCmd::LineTo(0.0, 8.0),
            ContourCmd::Close,
        ]];
        let params = DarkeningParams::DEFAULT;

        let emb_13 = map_and_darken_contours(&square, |x, y| (x, y), Some(&params), 13.0, 400.0);
        let emb_bold = map_and_darken_contours(&square, |x, y| (x, y), Some(&params), 13.0, 800.0);
        let emb_48 = map_and_darken_contours(&square, |x, y| (x, y), Some(&params), 48.0, 400.0);

        let x0_of = |c: &[Vec<ContourCmd>]| match c[0][0] {
            ContourCmd::MoveTo(x, _) => x,
            _ => panic!("expected MoveTo"),
        };
        // Expanded outward past 0.0 at 13px regular, less at bold, zero at 48px.
        assert!(x0_of(&emb_13) < -0.05, "13px x0={}", x0_of(&emb_13));
        assert!(
            x0_of(&emb_bold) > x0_of(&emb_13),
            "bold should darken less: bold={} reg={}",
            x0_of(&emb_bold),
            x0_of(&emb_13)
        );
        assert_eq!(x0_of(&emb_48), 0.0, "48px should taper to zero");

        // Dense multi-contour glyph (> 6 contours) attenuates darkening.
        let dense: Vec<Vec<ContourCmd>> = (0..12)
            .map(|i| {
                let ox = i as f32 * 5.0;
                vec![
                    ContourCmd::MoveTo(ox, 0.0),
                    ContourCmd::LineTo(ox + 2.0, 0.0),
                    ContourCmd::LineTo(ox + 2.0, 8.0),
                    ContourCmd::LineTo(ox, 8.0),
                    ContourCmd::Close,
                ]
            })
            .collect();
        let emb_dense = map_and_darken_contours(&dense, |x, y| (x, y), Some(&params), 13.0, 400.0);
        assert!(
            x0_of(&emb_dense) > x0_of(&emb_13),
            "dense contours should attenuate: dense={} single={}",
            x0_of(&emb_dense),
            x0_of(&emb_13)
        );
    }
}
