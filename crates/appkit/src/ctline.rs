#![allow(non_snake_case)]

//! `CTLine`, `CTParagraphStyle` and `CTTextTab`: a line of attributed text
//! laid out left to right with the attributed fonts, measured, hit-tested and
//! drawn into a context.
//!
//! FIXME (ACCURACY): no shaping beyond one glyph per character - no
//! ligatures, kerning pairs, bidirectional reordering or font fallback for a
//! character the attributed font lacks, which draws as that font's missing
//! glyph.

use std::ffi::c_void;

use corefoundation::base::{CFTypeID, CFTypeRef};
use corefoundation::callbacks::Policy;
use corefoundation::collections;
use foundation::geometry::{NSPoint, NSRange, NSRect, NSSize};
use objc::object::Id;
use objc::sel::Sel;

/// `CFRange`, matching CoreFoundation's layout (`CFIndex location; CFIndex length;`).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CFRange {
    pub location: isize,
    pub length: isize,
}

/// A stretch of the line drawn with one font and one colour, backing `CTRunRef`.
struct RunData {
    /// Retained `CTFontRef`.
    font: CFTypeRef,
    /// A `CGColor`, retained, or null to draw in the context's fill colour.
    color: CFTypeRef,
    /// Retained `CFDictionaryRef` of run attributes (always includes `kCTFontAttributeName`).
    attributes: CFTypeRef,
    underline: i64,
    glyphs: Vec<u16>,
    positions: Vec<NSPoint>,
    advances: Vec<NSSize>,
    indices: Vec<isize>,
    string_range: NSRange,
    ascent: f64,
    descent: f64,
    leading: f64,
    width: f64,
}

impl Drop for RunData {
    fn drop(&mut self) {
        for object in [self.font, self.color, self.attributes] {
            if !object.is_null() {
                // SAFETY: references this run took.
                unsafe { corefoundation::api::CFRelease(object) };
            }
        }
    }
}

#[repr(C)]
struct RunObject {
    isa: *const c_void,
    run: *mut RunData,
}

pub struct Line {
    /// Owned immutable `CFArrayRef` of `CTRunRef` objects.
    runs_array: CFTypeRef,
    width: f64,
    ascent: f64,
    descent: f64,
    leading: f64,
    /// UTF-16 units in the string the line was made from.
    length: usize,
}

impl Drop for Line {
    fn drop(&mut self) {
        if !self.runs_array.is_null() {
            // SAFETY: owned array created by `layout`.
            unsafe { corefoundation::api::CFRelease(self.runs_array) };
        }
    }
}

impl Line {
    fn run_refs(&self) -> &[CFTypeRef] {
        // SAFETY: `runs_array` is a live immutable CFArray owned by `self`.
        unsafe { collections::array(self.runs_array) }
            .map(|a| a.values.as_slice())
            .unwrap_or(&[])
    }
}

#[repr(C)]
struct LineObject {
    isa: *const c_void,
    line: *mut Line,
}

/// A `CTParagraphStyle`: only the settings a line here acts on.
#[derive(Clone, Default)]
pub struct Paragraph {
    /// Tab stop locations, in points from the line's start.
    tabs: Vec<f64>,
    /// `kCTParagraphStyleSpecifierDefaultTabInterval`: zero for none.
    tab_interval: f64,
}

#[repr(C)]
struct ParagraphObject {
    isa: *const c_void,
    paragraph: *mut Paragraph,
}

#[repr(C)]
struct TabObject {
    isa: *const c_void,
    alignment: u8,
    location: f64,
}

fn send_id(receiver: Id, sel: &str) -> Id {
    // SAFETY: `id (id, SEL)`, as each selector this is used with is.
    unsafe { objc::msg_send!(receiver, objc::sel::get(sel); Id) }
}

fn is_kind(object: CFTypeRef, name: &std::ffi::CStr) -> bool {
    let Some(class) = objc::class::lookup(name) else {
        return false;
    };
    // SAFETY: null or an object of this runtime's.
    !object.is_null() && unsafe { corefoundation::base::is_kind_of(object, class) }
}

fn attribute(attributes: CFTypeRef, name: &'static str) -> CFTypeRef {
    let key = foundation::notification::name_object(name) as CFTypeRef;
    // SAFETY: a dictionary of this runtime's, and a string key.
    unsafe { corefoundation::api::CFDictionaryGetValue(attributes, key) }
}

fn number(value: CFTypeRef) -> Option<f64> {
    if value.is_null() {
        return None;
    }
    // SAFETY: `-doubleValue`, which a number answers.
    Some(unsafe { objc::msg_send!(value as Id, objc::sel::get("doubleValue"); f64) })
}

/// The colour an attribute dictionary draws its text in, as a `CGColor`
/// this call owns, or null for the context's fill colour.
fn run_color(attributes: CFTypeRef) -> CFTypeRef {
    let from_context = attribute(attributes, "CTForegroundColorFromContext");
    if number(from_context).is_some_and(|v| v != 0.0) {
        return std::ptr::null();
    }
    let cg = attribute(attributes, "CTForegroundColor");
    let cg = match cg.is_null() {
        false => cg,
        // AppKit's spelling holds an `NSColor`, which knows its `CGColor`.
        true => {
            let ns = attribute(attributes, "NSColor");
            if ns.is_null() {
                return std::ptr::null();
            }
            send_id(ns as Id, "CGColor") as CFTypeRef
        }
    };
    if cg.is_null() {
        return cg;
    }
    // SAFETY: a colour the dictionary holds, kept for the run.
    unsafe { corefoundation::api::CFRetain(cg) }
}

/// The font for a run's attributes, retained: the attributed one, or
/// Helvetica at 12 points as CoreText defaults to.
fn run_font(attributes: CFTypeRef) -> CFTypeRef {
    let font = attribute(attributes, "NSFont");
    if !font.is_null() {
        // SAFETY: a font the dictionary holds, kept for the run.
        return unsafe { corefoundation::api::CFRetain(font) };
    }
    let name = foundation::notification::name_object("Helvetica") as CFTypeRef;
    // SAFETY: a name and a size; no matrix.
    unsafe { coretext::CTFontCreateWithName(name, 12.0, std::ptr::null()) }
}

fn paragraph_of(attributes: CFTypeRef) -> Paragraph {
    let style = attribute(attributes, "NSParagraphStyle");
    if !is_kind(style, c"CTParagraphStyle") {
        return Paragraph::default();
    }
    // SAFETY: a paragraph style made below.
    unsafe { (*(style as *const ParagraphObject)).paragraph.as_ref() }
        .cloned()
        .unwrap_or_default()
}

/// Where a tab at `x` takes the pen: the next stop past it, then every
/// interval, then AppKit's default of every 28 points.
fn next_tab(paragraph: &Paragraph, x: f64) -> f64 {
    if let Some(stop) = paragraph.tabs.iter().copied().find(|t| *t > x + 0.001) {
        return stop;
    }
    let interval = match paragraph.tab_interval > 0.0 {
        true => paragraph.tab_interval,
        false => 28.0,
    };
    ((x / interval).floor() + 1.0) * interval
}

/// Lay out an attributed string.
/// `kCGFontIndexInvalid`: the glyph of a character with nothing to draw.
const INVISIBLE: u16 = 0xFFFF;

fn run_attributes(attributes: CFTypeRef, font: CFTypeRef) -> CFTypeRef {
    let font_key = foundation::notification::name_object("NSFont") as CFTypeRef;
    // SAFETY: `attributes` is null or a live dictionary.
    if let Some(dict) = unsafe { collections::dictionary(attributes) } {
        let mut pairs: Vec<(CFTypeRef, CFTypeRef)> = dict
            .entries()
            .iter()
            .map(|&(k, v)| (k, v))
            .collect();
        if !pairs.iter().any(|&(k, _)| k == font_key) && !font.is_null() {
            pairs.push((font_key, font));
        }
        return collections::new_dictionary(
            &pairs,
            Policy::from_key_callbacks(),
            Policy::from_type_callbacks(),
            false,
        );
    }
    let pairs = if font.is_null() {
        Vec::new()
    } else {
        vec![(font_key, font)]
    };
    collections::new_dictionary(
        &pairs,
        Policy::from_key_callbacks(),
        Policy::from_type_callbacks(),
        false,
    )
}

fn new_run_object(data: RunData) -> CFTypeRef {
    let class = objc::class::lookup(c"CTRun").expect("installed during bootstrap");
    // SAFETY: `RunObject` is the registered layout.
    let object = unsafe { corefoundation::base::allocate::<RunObject>(class) };
    // SAFETY: a fresh allocation.
    unsafe { (*object).run = Box::into_raw(Box::new(data)) };
    object as CFTypeRef
}

fn run_of<'a>(run: CFTypeRef) -> Option<&'a RunData> {
    if !is_kind(run, c"CTRun") {
        return None;
    }
    // SAFETY: a run object made by `new_run_object`.
    unsafe { (*(run as *const RunObject)).run.as_ref() }
}

fn layout(string: Id) -> Line {
    let length = send_length(string);
    let text = send_id(string, "string");
    // SAFETY: an NSString.
    let units: Vec<u16> = {
        let bytes = unsafe { foundation::string::bytes(text) };
        String::from_utf8_lossy(&bytes).encode_utf16().collect()
    };
    let mut run_objs: Vec<CFTypeRef> = Vec::new();
    let mut x = 0.0;
    let (mut ascent, mut descent, mut leading) = (0.0f64, 0.0f64, 0.0f64);
    let mut at = 0;
    while at < length.min(units.len()) {
        let mut effective = NSRange::default();
        // SAFETY: `-attributesAtIndex:effectiveRange:`.
        let attributes = unsafe {
            let f: unsafe extern "C" fn(Id, Sel, usize, *mut NSRange) -> Id =
                std::mem::transmute(objc::msg::entry());
            f(
                string,
                objc::sel::get("attributesAtIndex:effectiveRange:"),
                at,
                &mut effective,
            )
        } as CFTypeRef;
        let end = (effective.location + effective.length).clamp(at + 1, units.len());
        let font = run_font(attributes);
        let color = run_color(attributes);
        let run_attrs = run_attributes(attributes, font);
        let paragraph = paragraph_of(attributes);
        let kern = number(attribute(attributes, "NSKern")).unwrap_or(0.0);
        let underline = number(attribute(attributes, "NSUnderline")).unwrap_or(0.0) as i64;
        // SAFETY: a font this run holds.
        let (run_ascent, run_descent, run_leading) = unsafe {
            (
                coretext::CTFontGetAscent(font),
                coretext::CTFontGetDescent(font),
                coretext::CTFontGetLeading(font),
            )
        };
        ascent = ascent.max(run_ascent);
        descent = descent.max(run_descent);
        leading = leading.max(run_leading);
        let mut glyphs = Vec::new();
        let mut positions = Vec::new();
        let mut advances = Vec::new();
        let mut indices = Vec::new();
        let run_start_x = x;
        let mut i = at;
        while i < end {
            let width = match (units[i], units.get(i + 1)) {
                (0xD800..=0xDBFF, Some(0xDC00..=0xDFFF)) if i + 1 < end => 2,
                _ => 1,
            };
            // A surrogate pair maps to its glyph in the first slot.
            let mut out = [0u16; 2];
            // SAFETY: `width` readable units and as many writable glyphs.
            unsafe {
                coretext::CTFontGetGlyphsForCharacters(
                    font,
                    units[i..].as_ptr(),
                    out.as_mut_ptr(),
                    width as isize,
                );
            }
            // A control character - a tab, a line end - is laid out but has
            // nothing to draw: `kCGFontIndexInvalid`, which drawing skips.
            let glyph = match units[i] {
                0x00..=0x1F | 0x7F => INVISIBLE,
                _ => out[0],
            };
            let advance = match units[i] {
                0x09 => next_tab(&paragraph, x) - x,
                // Line ends take no room.
                0x0A | 0x0D => 0.0,
                _ => {
                    let mut size = NSSize::default();
                    // SAFETY: one glyph and one advance.
                    unsafe { coretext::CTFontGetAdvancesForGlyphs(font, 0, &glyph, &mut size, 1) };
                    size.width + kern
                }
            };
            glyphs.push(glyph);
            positions.push(NSPoint { x, y: 0.0 });
            advances.push(NSSize {
                width: advance,
                height: 0.0,
            });
            indices.push(i as isize);
            x += advance;
            i += width;
        }
        run_objs.push(new_run_object(RunData {
            font,
            color,
            attributes: run_attrs,
            underline,
            glyphs,
            positions,
            advances,
            indices,
            string_range: NSRange {
                location: at,
                length: end - at,
            },
            ascent: run_ascent,
            descent: run_descent,
            leading: run_leading,
            width: x - run_start_x,
        }));
        at = end;
    }
    let runs_array = collections::new_array(&run_objs, Policy::from_type_callbacks(), false);
    for obj in run_objs {
        // SAFETY: `runs_array` retained each run object.
        unsafe { corefoundation::api::CFRelease(obj) };
    }
    Line {
        runs_array,
        width: x,
        ascent,
        descent,
        leading,
        length: units.len(),
    }
}

fn send_length(string: Id) -> usize {
    // SAFETY: `-length`, which an attributed string answers.
    unsafe {
        let f: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc::msg::entry());
        f(string, objc::sel::get("length"))
    }
}

fn line_of<'a>(line: CFTypeRef) -> Option<&'a Line> {
    if !is_kind(line, c"CTLine") {
        return None;
    }
    // SAFETY: a line object made by `CTLineCreateWithAttributedString`.
    unsafe { (*(line as *const LineObject)).line.as_ref() }
}

/// `CTLineRef CTLineCreateWithAttributedString(CFAttributedStringRef)`.
pub unsafe extern "C" fn CTLineCreateWithAttributedString(string: CFTypeRef) -> CFTypeRef {
    if string.is_null() {
        return std::ptr::null();
    }
    let line = layout(string as Id);
    let class = objc::class::lookup(c"CTLine").expect("installed during bootstrap");
    // SAFETY: `LineObject` is the registered layout.
    let object = unsafe { corefoundation::base::allocate::<LineObject>(class) };
    // SAFETY: a fresh allocation.
    unsafe { (*object).line = Box::into_raw(Box::new(line)) };
    object as CFTypeRef
}

/// `double CTLineGetTypographicBounds(CTLineRef, CGFloat *ascent, CGFloat
/// *descent, CGFloat *leading)`: the width, and the three metrics.
pub unsafe extern "C" fn CTLineGetTypographicBounds(
    line: CFTypeRef,
    ascent: *mut f64,
    descent: *mut f64,
    leading: *mut f64,
) -> f64 {
    let Some(line) = line_of(line) else {
        return 0.0;
    };
    for (out, value) in [
        (ascent, line.ascent),
        (descent, line.descent),
        (leading, line.leading),
    ] {
        // SAFETY: null or writable, by the caller.
        if let Some(out) = unsafe { out.as_mut() } {
            *out = value;
        }
    }
    line.width
}

/// `CFArrayRef CTLineGetGlyphRuns(CTLineRef)`: borrowed array of `CTRunRef`s.
pub unsafe extern "C" fn CTLineGetGlyphRuns(line: CFTypeRef) -> CFTypeRef {
    line_of(line).map_or(std::ptr::null(), |l| l.runs_array)
}

/// Resolve a CoreText `CFRange` over `len` elements: `length == 0` means from
/// `location` to the end of the run.
fn run_slice_range(range: CFRange, len: usize) -> std::ops::Range<usize> {
    let start = usize::try_from(range.location).unwrap_or(0).min(len);
    let end = if range.length <= 0 {
        len
    } else {
        start.saturating_add(range.length as usize).min(len)
    };
    start..end
}

/// `CFTypeID CTRunGetTypeID(void)`.
pub extern "C" fn CTRunGetTypeID() -> CFTypeID {
    let class = objc::class::lookup(c"CTRun").expect("installed during bootstrap");
    corefoundation::base::type_id_of(class)
}

/// `CFIndex CTRunGetGlyphCount(CTRunRef)`.
pub unsafe extern "C" fn CTRunGetGlyphCount(run: CFTypeRef) -> isize {
    run_of(run).map_or(0, |r| r.glyphs.len() as isize)
}

/// `CFDictionaryRef CTRunGetAttributes(CTRunRef)`: borrowed dictionary.
pub unsafe extern "C" fn CTRunGetAttributes(run: CFTypeRef) -> CFTypeRef {
    run_of(run).map_or(std::ptr::null(), |r| r.attributes)
}

/// `CTRunStatus CTRunGetStatus(CTRunRef)`: left-to-right monotonic (`0`).
pub unsafe extern "C" fn CTRunGetStatus(_run: CFTypeRef) -> u32 {
    0
}

/// `CFRange CTRunGetStringRange(CTRunRef)`.
pub unsafe extern "C" fn CTRunGetStringRange(run: CFTypeRef) -> NSRange {
    run_of(run).map_or(NSRange::default(), |r| r.string_range)
}

/// `const CGGlyph *CTRunGetGlyphsPtr(CTRunRef)`.
pub unsafe extern "C" fn CTRunGetGlyphsPtr(run: CFTypeRef) -> *const u16 {
    run_of(run).map_or(std::ptr::null(), |r| {
        if r.glyphs.is_empty() {
            std::ptr::null()
        } else {
            r.glyphs.as_ptr()
        }
    })
}

/// `void CTRunGetGlyphs(CTRunRef, CFRange, CGGlyph *)`.
pub unsafe extern "C" fn CTRunGetGlyphs(run: CFTypeRef, range: CFRange, buffer: *mut u16) {
    if buffer.is_null() {
        return;
    }
    let Some(run) = run_of(run) else {
        return;
    };
    let slice = &run.glyphs[run_slice_range(range, run.glyphs.len())];
    // SAFETY: caller allocated `buffer` for at least `slice.len()` glyphs.
    unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), buffer, slice.len()) };
}

/// `const CGPoint *CTRunGetPositionsPtr(CTRunRef)`.
pub unsafe extern "C" fn CTRunGetPositionsPtr(run: CFTypeRef) -> *const NSPoint {
    run_of(run).map_or(std::ptr::null(), |r| {
        if r.positions.is_empty() {
            std::ptr::null()
        } else {
            r.positions.as_ptr()
        }
    })
}

/// `void CTRunGetPositions(CTRunRef, CFRange, CGPoint *)`.
pub unsafe extern "C" fn CTRunGetPositions(run: CFTypeRef, range: CFRange, buffer: *mut NSPoint) {
    if buffer.is_null() {
        return;
    }
    let Some(run) = run_of(run) else {
        return;
    };
    let slice = &run.positions[run_slice_range(range, run.positions.len())];
    // SAFETY: caller allocated `buffer` for at least `slice.len()` points.
    unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), buffer, slice.len()) };
}

/// `const CGSize *CTRunGetAdvancesPtr(CTRunRef)`.
pub unsafe extern "C" fn CTRunGetAdvancesPtr(run: CFTypeRef) -> *const NSSize {
    run_of(run).map_or(std::ptr::null(), |r| {
        if r.advances.is_empty() {
            std::ptr::null()
        } else {
            r.advances.as_ptr()
        }
    })
}

/// `void CTRunGetAdvances(CTRunRef, CFRange, CGSize *)`.
pub unsafe extern "C" fn CTRunGetAdvances(run: CFTypeRef, range: CFRange, buffer: *mut NSSize) {
    if buffer.is_null() {
        return;
    }
    let Some(run) = run_of(run) else {
        return;
    };
    let slice = &run.advances[run_slice_range(range, run.advances.len())];
    // SAFETY: caller allocated `buffer` for at least `slice.len()` sizes.
    unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), buffer, slice.len()) };
}

/// `const CFIndex *CTRunGetStringIndicesPtr(CTRunRef)`.
pub unsafe extern "C" fn CTRunGetStringIndicesPtr(run: CFTypeRef) -> *const isize {
    run_of(run).map_or(std::ptr::null(), |r| {
        if r.indices.is_empty() {
            std::ptr::null()
        } else {
            r.indices.as_ptr()
        }
    })
}

/// `void CTRunGetStringIndices(CTRunRef, CFRange, CFIndex *)`.
pub unsafe extern "C" fn CTRunGetStringIndices(
    run: CFTypeRef,
    range: CFRange,
    buffer: *mut isize,
) {
    if buffer.is_null() {
        return;
    }
    let Some(run) = run_of(run) else {
        return;
    };
    let slice = &run.indices[run_slice_range(range, run.indices.len())];
    // SAFETY: caller allocated `buffer` for at least `slice.len()` indices.
    unsafe { std::ptr::copy_nonoverlapping(slice.as_ptr(), buffer, slice.len()) };
}

/// `double CTRunGetTypographicBounds(CTRunRef, CFRange, CGFloat *, CGFloat *, CGFloat *)`.
pub unsafe extern "C" fn CTRunGetTypographicBounds(
    run: CFTypeRef,
    range: CFRange,
    ascent: *mut f64,
    descent: *mut f64,
    leading: *mut f64,
) -> f64 {
    let Some(run) = run_of(run) else {
        return 0.0;
    };
    for (out, value) in [
        (ascent, run.ascent),
        (descent, run.descent),
        (leading, run.leading),
    ] {
        // SAFETY: optional writable out-parameter.
        if let Some(out) = unsafe { out.as_mut() } {
            *out = value;
        }
    }
    let slice = &run.advances[run_slice_range(range, run.advances.len())];
    if slice.len() == run.advances.len() {
        run.width
    } else {
        slice.iter().map(|a| a.width).sum()
    }
}

/// `CGFloat CTLineGetTrailingWhitespaceWidth(CTLineRef)`.
pub unsafe extern "C" fn CTLineGetTrailingWhitespaceWidth(line: CFTypeRef) -> f64 {
    let Some(line) = line_of(line) else {
        return 0.0;
    };
    let mut width = 0.0;
    for &run_ref in line.run_refs().iter().rev() {
        let Some(run) = run_of(run_ref) else {
            continue;
        };
        for (&glyph, adv) in run.glyphs.iter().zip(run.advances.iter()).rev() {
            // A glyph with no outline and an advance is white space; it is
            // the closest test that needs no copy of the string.
            if adv.width <= 0.0 {
                continue;
            }
            let Some((face, _)) = coretext::face_of(run.font) else {
                return width;
            };
            let blank = face
                .face()
                .glyph_bounding_box(owned_ttf_parser::GlyphId(glyph))
                .is_none();
            if !blank {
                return width;
            }
            width += adv.width;
        }
    }
    width
}

/// `CFIndex CTLineGetGlyphCount(CTLineRef)`.
pub unsafe extern "C" fn CTLineGetGlyphCount(line: CFTypeRef) -> isize {
    line_of(line).map_or(0, |l| {
        l.run_refs()
            .iter()
            .filter_map(|&r| run_of(r))
            .map(|r| r.glyphs.len())
            .sum::<usize>() as isize
    })
}

/// `CFRange CTLineGetStringRange(CTLineRef)`.
pub unsafe extern "C" fn CTLineGetStringRange(line: CFTypeRef) -> NSRange {
    NSRange {
        location: 0,
        length: line_of(line).map_or(0, |l| l.length),
    }
}

/// `CGFloat CTLineGetOffsetForStringIndex(CTLineRef, CFIndex, CGFloat
/// *secondaryOffset)`: where the caret before `index` stands.
pub unsafe extern "C" fn CTLineGetOffsetForStringIndex(
    line: CFTypeRef,
    index: isize,
    secondary: *mut f64,
) -> f64 {
    let offset = line_of(line).map_or(0.0, |line| {
        let index = index.max(0);
        line.run_refs()
            .iter()
            .filter_map(|&r| run_of(r))
            .flat_map(|r| r.indices.iter().zip(r.positions.iter()))
            .find(|&(&idx, _)| idx >= index)
            .map_or(line.width, |(_, pos)| pos.x)
    });
    // SAFETY: null or writable. Left to right only, so one caret.
    if let Some(secondary) = unsafe { secondary.as_mut() } {
        *secondary = offset;
    }
    offset
}

/// `CFIndex CTLineGetStringIndexForPosition(CTLineRef, CGPoint)`: the
/// character boundary nearest `position`.
pub unsafe extern "C" fn CTLineGetStringIndexForPosition(
    line: CFTypeRef,
    position: NSPoint,
) -> isize {
    let Some(line) = line_of(line) else {
        return -1;
    };
    for &run_ref in line.run_refs() {
        let Some(run) = run_of(run_ref) else {
            continue;
        };
        for ((pos, adv), &idx) in run
            .positions
            .iter()
            .zip(run.advances.iter())
            .zip(run.indices.iter())
        {
            if position.x < pos.x + adv.width / 2.0 {
                return idx;
            }
        }
    }
    line.length as isize
}

/// `CGRect CTLineGetImageBounds(CTLineRef, CGContextRef)`: the typographic
/// box at the text position, which covers what the glyphs draw.
pub unsafe extern "C" fn CTLineGetImageBounds(line: CFTypeRef, context: CFTypeRef) -> NSRect {
    let Some(line) = line_of(line) else {
        return NSRect::default();
    };
    // SAFETY: a context or null.
    let at = unsafe { crate::cgcontext::CGContextGetTextPosition(context) };
    NSRect {
        origin: NSPoint {
            x: at.x,
            y: at.y - line.descent,
        },
        size: NSSize {
            width: line.width,
            height: line.ascent + line.descent,
        },
    }
}

/// `void CTLineDraw(CTLineRef, CGContextRef)`: at the context's text
/// position, each run in its colour, underlines after.
pub unsafe extern "C" fn CTLineDraw(line: CFTypeRef, context: CFTypeRef) {
    let Some(line) = line_of(line) else {
        return;
    };
    // SAFETY: a context.
    let origin = unsafe { crate::cgcontext::CGContextGetTextPosition(context) };
    for &run_ref in line.run_refs() {
        let Some(run) = run_of(run_ref) else {
            continue;
        };
        if run.glyphs.is_empty() {
            continue;
        }
        // SAFETY: a context, saved and restored around the run's colour.
        unsafe {
            crate::cgcontext::CGContextSaveGState(context);
            if !run.color.is_null() {
                crate::cgcontext::CGContextSetFillColorWithColor(context, run.color);
            }
        }
        let mut glyphs = Vec::with_capacity(run.glyphs.len());
        let mut positions = Vec::with_capacity(run.positions.len());
        for (&g, &p) in run.glyphs.iter().zip(run.positions.iter()) {
            if g != INVISIBLE {
                glyphs.push(g);
                positions.push(p);
            }
        }
        // SAFETY: as many glyphs as positions.
        unsafe {
            crate::ctdraw::CTFontDrawGlyphs(
                run.font,
                glyphs.as_ptr(),
                positions.as_ptr(),
                glyphs.len(),
                context,
            );
        }
        if run.underline != 0 {
            let first = run.positions[0].x;
            let last = run
                .positions
                .last()
                .zip(run.advances.last())
                .map_or(first, |(p, a)| p.x + a.width);
            // SAFETY: the run's font, and a rectangle in the context.
            unsafe {
                let position = coretext::CTFontGetUnderlinePosition(run.font);
                let thickness = coretext::CTFontGetUnderlineThickness(run.font).max(1.0);
                crate::cgcontext::CGContextFillRect(
                    context,
                    NSRect {
                        origin: NSPoint {
                            x: origin.x + first,
                            y: origin.y + position - thickness / 2.0,
                        },
                        size: NSSize {
                            width: last - first,
                            height: thickness,
                        },
                    },
                );
            }
        }
        // SAFETY: as above.
        unsafe { crate::cgcontext::CGContextRestoreGState(context) };
    }
}

/// `CTParagraphStyleSetting`.
#[repr(C)]
pub struct Setting {
    spec: u32,
    size: usize,
    value: *const c_void,
}

/// `kCTParagraphStyleSpecifierTabStops` and `...DefaultTabInterval`.
const TAB_STOPS: u32 = 4;
const DEFAULT_TAB_INTERVAL: u32 = 5;

/// `CTParagraphStyleRef CTParagraphStyleCreate(const CTParagraphStyleSetting
/// *settings, size_t count)`. Settings a line here does not act on are kept
/// out rather than refused.
pub unsafe extern "C" fn CTParagraphStyleCreate(
    settings: *const Setting,
    count: usize,
) -> CFTypeRef {
    let mut paragraph = Paragraph::default();
    if !settings.is_null() {
        // SAFETY: `count` settings, by the caller.
        for setting in unsafe { std::slice::from_raw_parts(settings, count) } {
            match setting.spec {
                // A `CFArrayRef` of `CTTextTab`s, passed by address.
                TAB_STOPS if !setting.value.is_null() => {
                    // SAFETY: a pointer to an array reference.
                    let array = unsafe { *(setting.value as *const CFTypeRef) };
                    // SAFETY: null or an array of this runtime's.
                    if let Some(array) = unsafe { corefoundation::collections::array(array) } {
                        for tab in &array.values {
                            if is_kind(*tab, c"CTTextTab") {
                                // SAFETY: a tab made below.
                                paragraph
                                    .tabs
                                    .push(unsafe { (*(*tab as *const TabObject)).location });
                            }
                        }
                    }
                    paragraph.tabs.sort_by(f64::total_cmp);
                }
                // A `CGFloat`, by address.
                DEFAULT_TAB_INTERVAL if !setting.value.is_null() => {
                    // SAFETY: a pointer to a double.
                    paragraph.tab_interval = unsafe { *(setting.value as *const f64) };
                }
                _ => {}
            }
        }
    }
    let class = objc::class::lookup(c"CTParagraphStyle").expect("installed during bootstrap");
    // SAFETY: `ParagraphObject` is the registered layout.
    let object = unsafe { corefoundation::base::allocate::<ParagraphObject>(class) };
    // SAFETY: a fresh allocation.
    unsafe { (*object).paragraph = Box::into_raw(Box::new(paragraph)) };
    object as CFTypeRef
}

/// `CTTextTabRef CTTextTabCreate(CTTextAlignment, double location,
/// CFDictionaryRef options)`.
///
/// FIXME (ACCURACY): every tab is a left tab.
pub unsafe extern "C" fn CTTextTabCreate(
    alignment: u8,
    location: f64,
    _options: CFTypeRef,
) -> CFTypeRef {
    let class = objc::class::lookup(c"CTTextTab").expect("installed during bootstrap");
    // SAFETY: `TabObject` is the registered layout.
    let object = unsafe { corefoundation::base::allocate::<TabObject>(class) };
    // SAFETY: a fresh allocation.
    unsafe {
        (*object).alignment = alignment;
        (*object).location = location;
    }
    object as CFTypeRef
}

unsafe extern "C" fn run_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: a run object whose payload came from `Box::into_raw`.
    unsafe {
        let object = &mut *(receiver as *mut RunObject);
        if !object.run.is_null() {
            drop(Box::from_raw(object.run));
            object.run = std::ptr::null_mut();
        }
    }
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn line_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: a line object whose payload came from `Box::into_raw`.
    unsafe {
        let object = &mut *(receiver as *mut LineObject);
        if !object.line.is_null() {
            drop(Box::from_raw(object.line));
            object.line = std::ptr::null_mut();
        }
    }
    objc::arc::finalize(receiver);
}

unsafe extern "C" fn paragraph_dealloc(receiver: Id, _sel: Sel) {
    // SAFETY: as `line_dealloc`.
    unsafe {
        let object = &mut *(receiver as *mut ParagraphObject);
        if !object.paragraph.is_null() {
            drop(Box::from_raw(object.paragraph));
            object.paragraph = std::ptr::null_mut();
        }
    }
    objc::arc::finalize(receiver);
}

pub(crate) fn install() {
    let line = corefoundation::base::register(c"CTLine", None, size_of::<LineObject>(), true);
    line.replace_method(
        objc::sel::get("dealloc"),
        line_dealloc as *const c_void,
        c"v16@0:8",
    );
    let run = corefoundation::base::register(c"CTRun", None, size_of::<RunObject>(), true);
    run.replace_method(
        objc::sel::get("dealloc"),
        run_dealloc as *const c_void,
        c"v16@0:8",
    );
    let paragraph = corefoundation::base::register(
        c"CTParagraphStyle",
        None,
        size_of::<ParagraphObject>(),
        true,
    );
    paragraph.replace_method(
        objc::sel::get("dealloc"),
        paragraph_dealloc as *const c_void,
        c"v16@0:8",
    );
    corefoundation::base::register(c"CTTextTab", None, size_of::<TabObject>(), true);
}

exports::exports! {
    functions {
        "CTLineCreateWithAttributedString" => CTLineCreateWithAttributedString,
        "CTLineGetGlyphRuns" => CTLineGetGlyphRuns,
        "CTLineGetTypographicBounds" => CTLineGetTypographicBounds,
        "CTLineGetTrailingWhitespaceWidth" => CTLineGetTrailingWhitespaceWidth,
        "CTLineGetGlyphCount" => CTLineGetGlyphCount,
        "CTLineGetStringRange" => CTLineGetStringRange,
        "CTLineGetOffsetForStringIndex" => CTLineGetOffsetForStringIndex,
        "CTLineGetStringIndexForPosition" => CTLineGetStringIndexForPosition,
        "CTLineGetImageBounds" => CTLineGetImageBounds,
        "CTLineDraw" => CTLineDraw,
        "CTRunGetTypeID" => CTRunGetTypeID,
        "CTRunGetGlyphCount" => CTRunGetGlyphCount,
        "CTRunGetAttributes" => CTRunGetAttributes,
        "CTRunGetStatus" => CTRunGetStatus,
        "CTRunGetStringRange" => CTRunGetStringRange,
        "CTRunGetGlyphsPtr" => CTRunGetGlyphsPtr,
        "CTRunGetGlyphs" => CTRunGetGlyphs,
        "CTRunGetPositionsPtr" => CTRunGetPositionsPtr,
        "CTRunGetPositions" => CTRunGetPositions,
        "CTRunGetAdvancesPtr" => CTRunGetAdvancesPtr,
        "CTRunGetAdvances" => CTRunGetAdvances,
        "CTRunGetStringIndicesPtr" => CTRunGetStringIndicesPtr,
        "CTRunGetStringIndices" => CTRunGetStringIndices,
        "CTRunGetTypographicBounds" => CTRunGetTypographicBounds,
        "CTParagraphStyleCreate" => CTParagraphStyleCreate,
        "CTTextTabCreate" => CTTextTabCreate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctline_exposes_ctruns_with_glyphs_positions_advances_and_indices() {
        crate::bootstrap();
        let text = foundation::attributed_string("Hello");
        unsafe {
            let line = CTLineCreateWithAttributedString(text as CFTypeRef);
            assert!(!line.is_null());
            let runs = CTLineGetGlyphRuns(line);
            assert!(!runs.is_null());
            let run_count = corefoundation::api::CFArrayGetCount(runs);
            assert!(run_count >= 1);
            let run = corefoundation::api::CFArrayGetValueAtIndex(runs, 0);
            assert!(!run.is_null());
            assert_eq!(corefoundation::api::CFGetTypeID(run), CTRunGetTypeID());
            let glyph_count = CTRunGetGlyphCount(run);
            assert_eq!(glyph_count, CTLineGetGlyphCount(line));
            assert_eq!(CTRunGetStatus(run), 0);
            assert!(!CTRunGetAttributes(run).is_null());

            let range = CTRunGetStringRange(run);
            assert_eq!(range.location, 0);
            assert_eq!(range.length, 5);

            if glyph_count > 0 {
                let n = glyph_count as usize;
                assert!(!CTRunGetGlyphsPtr(run).is_null());
                assert!(!CTRunGetPositionsPtr(run).is_null());
                assert!(!CTRunGetAdvancesPtr(run).is_null());
                assert!(!CTRunGetStringIndicesPtr(run).is_null());

                let mut glyphs = vec![0u16; n];
                let mut positions = vec![NSPoint::default(); n];
                let mut advances = vec![NSSize::default(); n];
                let mut indices = vec![0isize; n];
                let all = CFRange {
                    location: 0,
                    length: 0,
                };
                CTRunGetGlyphs(run, all, glyphs.as_mut_ptr());
                CTRunGetPositions(run, all, positions.as_mut_ptr());
                CTRunGetAdvances(run, all, advances.as_mut_ptr());
                CTRunGetStringIndices(run, all, indices.as_mut_ptr());
                assert_eq!(indices[0], 0);
                let mut ascent = 0.0;
                let mut descent = 0.0;
                let mut leading = 0.0;
                let width = CTRunGetTypographicBounds(run, all, &mut ascent, &mut descent, &mut leading);
                assert!(width > 0.0);
                assert!(ascent > 0.0);
            }
            corefoundation::api::CFRelease(line);
        }
    }
}
