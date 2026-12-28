//! `NSVisualEffectView`, macOS 26 `NSGlassEffectView` /
//! `NSGlassEffectContainerView`, and frosted backdrop blur rendering.
//!
//! Behind-window effect views render premultiplied semi-transparent
//! appearance-aware materials and register their surface-local rectangles with
//! the Wayland compositor blur extension (`ext_background_effect_v1` /
//! `org_kde_kwin_blur_manager`). Within-window effect views (and
//! `NSGlassEffectView` floating over drawn window content) apply a fast
//! separable multi-pass box blur over the backing buffer underneath their
//! rounded rectangle before compositing the frosted/glass tint and specular
//! edge highlight on top.

use foundation::geometry::{NSPoint, NSRect};
use objc::object::Id;
use objc::sel::Sel;

use crate::backing::Rect;
use crate::define::methods;
use crate::props::{self, properties};

/// `NSVisualEffectMaterial` constants.
const MATERIAL_TITLEBAR: usize = 3;
const MATERIAL_SELECTION: usize = 4;
const MATERIAL_MENU: usize = 5;
const MATERIAL_POPOVER: usize = 6;
const MATERIAL_SIDEBAR: usize = 7;
const MATERIAL_HEADER_VIEW: usize = 10;
const MATERIAL_HUD_WINDOW: usize = 13;
const MATERIAL_FULL_SCREEN_UI: usize = 15;
const MATERIAL_CONTENT_BACKGROUND: usize = 18;
const MATERIAL_UNDER_WINDOW_BACKGROUND: usize = 21;

/// `NSVisualEffectBlendingMode`.
const BEHIND_WINDOW: usize = 0;
const WITHIN_WINDOW: usize = 1;

/// `NSVisualEffectState`.
const STATE_INACTIVE: usize = 2;

/// `NSGlassEffectViewStyle`.
const GLASS_STYLE_CLEAR: usize = 1;

/// `NSCompositingOperationDestinationIn`: keep what is drawn where the
/// source covers it.
const DESTINATION_IN: usize = 7;

/// `NSViewWidthSizable | NSViewHeightSizable` for content views.
const AUTORESIZE_WIDTH_AND_HEIGHT: usize = (1 << 1) | (1 << 4);

/// Default blur radius in logical points for within-window frosted glass.
const DEFAULT_BLUR_RADIUS_PT: f64 = 6.0;

/// Whether `view` uses a dark appearance (checking its effective appearance
/// first, then falling back to the current drawing appearance).
fn is_dark_for(view: Id) -> bool {
    if !view.is_null() {
        let appearance = crate::appearance::effective_of(view);
        if !appearance.is_null() {
            // SAFETY: `effective_of` returns an `NSAppearance` whose `-name` is an `NSString`.
            let name = unsafe { crate::appearance::name(appearance, objc::sel::get("name")) };
            if !name.is_null() {
                // SAFETY: `name` is an `NSString` allocated by this runtime.
                let bytes = unsafe { foundation::string::bytes(name) };
                return String::from_utf8_lossy(&bytes).contains("Dark");
            }
        }
    }
    crate::appearance::is_dark()
}

/// Appearance-aware `(r, g, b, a)` in straight sRGB `[0.0, 1.0]` for an
/// `NSVisualEffectView`.
fn visual_effect_rgba(view: Id) -> [f64; 4] {
    let dark = is_dark_for(view);
    let material = props::integer(view, "material");
    let inactive = props::integer(view, "state") == STATE_INACTIVE;

    let [r, g, b, mut a]: [f64; 4] = match (dark, material) {
        (false, MATERIAL_SELECTION) => [0.0, 0.39, 0.88, 0.72],
        (true, MATERIAL_SELECTION) => [0.04, 0.42, 0.92, 0.72],
        (false, MATERIAL_CONTENT_BACKGROUND) => [0.98, 0.98, 0.99, 0.75],
        (true, MATERIAL_CONTENT_BACKGROUND) => [0.13, 0.13, 0.15, 0.75],
        (false, MATERIAL_MENU | MATERIAL_POPOVER | MATERIAL_HUD_WINDOW) => [0.96, 0.96, 0.97, 0.74],
        (true, MATERIAL_MENU | MATERIAL_POPOVER | MATERIAL_HUD_WINDOW) => [0.19, 0.19, 0.21, 0.74],
        (false, MATERIAL_TITLEBAR | MATERIAL_HEADER_VIEW) => [0.95, 0.95, 0.96, 0.72],
        (true, MATERIAL_TITLEBAR | MATERIAL_HEADER_VIEW) => [0.17, 0.17, 0.19, 0.72],
        (false, MATERIAL_SIDEBAR) => [0.94, 0.94, 0.96, 0.68],
        (true, MATERIAL_SIDEBAR) => [0.15, 0.15, 0.17, 0.68],
        (false, MATERIAL_UNDER_WINDOW_BACKGROUND | MATERIAL_FULL_SCREEN_UI) => {
            [0.93, 0.93, 0.95, 0.64]
        }
        (true, MATERIAL_UNDER_WINDOW_BACKGROUND | MATERIAL_FULL_SCREEN_UI) => {
            [0.14, 0.14, 0.16, 0.64]
        }
        (false, _) => [0.93, 0.93, 0.95, 0.66],
        (true, _) => [0.16, 0.16, 0.18, 0.66],
    };

    if inactive {
        a = (a + 0.12).min(0.90);
    }
    [r, g, b, a]
}

/// Appearance-aware `(r, g, b, a)` in straight sRGB `[0.0, 1.0]` for an
/// `NSGlassEffectView`, mixing in any configured `tintColor`.
fn glass_effect_rgba(view: Id) -> [f64; 4] {
    let dark = is_dark_for(view);
    let style = props::integer(view, "style");
    let [mut r, mut g, mut b, mut a]: [f64; 4] = match (dark, style) {
        (false, GLASS_STYLE_CLEAR) => [0.97, 0.98, 1.00, 0.30],
        (true, GLASS_STYLE_CLEAR) => [0.14, 0.15, 0.18, 0.30],
        (false, _) => [0.95, 0.96, 0.99, 0.58],
        (true, _) => [0.16, 0.17, 0.21, 0.56],
    };

    let tint = props::object(view, "tintColor");
    if !tint.is_null() {
        // SAFETY: `tintColor` is a retained `NSColor` allocated by this runtime.
        let (tr, tg, tb, ta) = unsafe { crate::color::components(tint) };
        let weight = (ta.clamp(0.0, 1.0) * 0.45).clamp(0.0, 0.75);
        if weight > 0.0 {
            r = r * (1.0 - weight) + tr.clamp(0.0, 1.0) * weight;
            g = g * (1.0 - weight) + tg.clamp(0.0, 1.0) * weight;
            b = b * (1.0 - weight) + tb.clamp(0.0, 1.0) * weight;
            a = (a + weight * 0.18).min(0.85);
        }
    }
    [r, g, b, a]
}

/// Convert straight sRGB `[r, g, b, a]` into premultiplied `[B, G, R, A]`.
fn premul_bgra([r, g, b, a]: [f64; 4]) -> [u8; 4] {
    let a = a.clamp(0.0, 1.0);
    let ch = |c: f64| (c.clamp(0.0, 1.0) * a * 255.0).round().clamp(0.0, 255.0) as u8;
    [
        ch(b),
        ch(g),
        ch(r),
        (a * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Signed distance in pixels from pixel center `(px, py)` to the boundary of a
/// rounded rectangle `rect` with corner radius `radius` (`< 0` inside, `> 0`
/// outside).
fn rounded_rect_sdf(px: f64, py: f64, rect: Rect, radius: f64) -> f64 {
    let half_w = rect.width as f64 * 0.5;
    let half_h = rect.height as f64 * 0.5;
    let r = radius.max(0.0).min(half_w).min(half_h);
    let cx = rect.x as f64 + half_w;
    let cy = rect.y as f64 + half_h;
    let qx = (px - cx).abs() - (half_w - r);
    let qy = (py - cy).abs() - (half_h - r);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    outside + inside - r
}

/// Smooth anti-aliased coverage `[0.0, 1.0]` of pixel `(px, py)` inside a
/// rounded rectangle `rect` with corner radius `radius`.
pub(crate) fn rounded_rect_coverage(px: f64, py: f64, rect: Rect, radius: f64) -> f64 {
    if rect.is_empty() {
        return 0.0;
    }
    if radius <= 0.0 {
        let inside = px >= rect.x as f64
            && py >= rect.y as f64
            && px <= (rect.x + rect.width) as f64
            && py <= (rect.y + rect.height) as f64;
        return if inside { 1.0 } else { 0.0 };
    }
    let sdf = rounded_rect_sdf(px, py, rect, radius);
    (0.5 - sdf).clamp(0.0, 1.0)
}

/// Compute one premultiplied BGRA Liquid Glass pixel at `(px, py)` inside
/// `view_rect` (with corner radius `radius_px` in pixels), including a subtle
/// top glass sheen and 1px specular rim highlight around the rounded border.
fn glass_pixel_at(
    px: f64,
    py: f64,
    view_rect: Rect,
    radius_px: f64,
    base_rgba: [f64; 4],
    dark: bool,
    density: f64,
) -> ([u8; 4], f64) {
    let sdf = rounded_rect_sdf(px, py, view_rect, radius_px);
    let cov = if radius_px <= 0.0 {
        if px >= view_rect.x as f64
            && py >= view_rect.y as f64
            && px <= (view_rect.x + view_rect.width) as f64
            && py <= (view_rect.y + view_rect.height) as f64
        {
            1.0
        } else {
            0.0
        }
    } else {
        (0.5 - sdf).clamp(0.0, 1.0)
    };
    if cov <= 0.0 {
        return ([0, 0, 0, 0], 0.0);
    }

    let mut r = base_rgba[0];
    let mut g = base_rgba[1];
    let mut b = base_rgba[2];
    let mut a = base_rgba[3];

    // Subtle vertical glass sheen across the upper 28% of the surface.
    let h = (view_rect.height as f64).max(1.0);
    let rel_y = ((py - view_rect.y as f64) / h).clamp(0.0, 1.0);
    if rel_y < 0.28 {
        let sheen = (1.0 - rel_y / 0.28) * if dark { 0.08 } else { 0.12 };
        r = (r + sheen).min(1.0);
        g = (g + sheen).min(1.0);
        b = (b + sheen).min(1.0);
        a = (a + sheen * 0.35).min(0.95);
    }

    // Specular rim highlight along the inner perimeter of the rounded rect,
    // scaled cleanly for 1x and 2x Retina displays: strongest along the top
    // edge and softer along sides and bottom.
    let scale = density.clamp(1.0, 4.0);
    let rim_band = 1.0 * scale;
    let rim_center = -0.5 * scale;
    if sdf >= -(rim_band + 0.5) && sdf <= 0.5 {
        let edge_strength = (1.0 - ((sdf - rim_center).abs() / (rim_band * 0.75).max(1.0))).clamp(0.0, 1.0);
        let dist_top = (py - view_rect.y as f64).max(0.0);
        let dist_bottom = ((view_rect.y + view_rect.height) as f64 - py).max(0.0);
        let top_bias = if dist_top <= 2.0 * scale + radius_px * 0.35 {
            1.0
        } else if dist_bottom <= 2.0 * scale {
            0.42
        } else {
            0.58
        };
        let rim_alpha = edge_strength * top_bias * if dark { 0.38 } else { 0.58 };
        // Specular white highlight composited over the glass tint.
        let out_a = (rim_alpha + a * (1.0 - rim_alpha)).clamp(0.0, 1.0);
        if out_a > 0.0 {
            r = (rim_alpha + r * a * (1.0 - rim_alpha)) / out_a;
            g = (rim_alpha + g * a * (1.0 - rim_alpha)) / out_a;
            b = (rim_alpha + b * a * (1.0 - rim_alpha)) / out_a;
            a = out_a;
        }
    }

    let pixel = premul_bgra([r, g, b, a * cov]);
    (pixel, cov)
}

/// `-drawRect:` for `NSVisualEffectView`: fills with an appearance-aware
/// premultiplied semi-transparent material, optionally masked by `maskImage`.
unsafe extern "C" fn draw_rect(receiver: Id, _sel: Sel, dirty: NSRect) {
    let [r, g, b, a] = visual_effect_rgba(receiver);
    // SAFETY: `+[NSColor colorWithSRGBRed:green:blue:alpha:]` returns an
    // autoreleased colour, sent `-set`.
    unsafe {
        let class = objc::class::lookup(c"NSColor").expect("NSColor");
        let make: unsafe extern "C" fn(Id, Sel, f64, f64, f64, f64) -> Id =
            std::mem::transmute(objc::msg::entry());
        let color = make(
            objc::class::ptr(class) as Id,
            objc::sel::get("colorWithSRGBRed:green:blue:alpha:"),
            r,
            g,
            b,
            a,
        );
        if color.is_null() {
            return;
        }
        let set: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc::msg::entry());
        set(color, objc::sel::get("set"));
    }
    let mask = props::object(receiver, "maskImage");
    if mask.is_null() {
        crate::color::NSRectFill(dirty);
        return;
    }
    let bounds = crate::view::bounds_of(receiver);
    crate::color::NSRectFill(bounds);
    // SAFETY: `-drawInRect:fromRect:operation:fraction:` is
    // `void (id, SEL, NSRect, NSRect, NSCompositingOperation, CGFloat)`.
    unsafe {
        let draw: unsafe extern "C" fn(Id, Sel, NSRect, NSRect, usize, f64) =
            std::mem::transmute(objc::msg::entry());
        draw(
            mask,
            objc::sel::get("drawInRect:fromRect:operation:fraction:"),
            bounds,
            NSRect::default(),
            DESTINATION_IN,
            1.0,
        );
    }
}

/// `-drawRect:` for `NSGlassEffectView`: draws a rounded Liquid Glass tint
/// with subtle vertical sheen and 1px specular rim highlight in premultiplied
/// BGRA.
unsafe extern "C" fn draw_glass_rect(receiver: Id, _sel: Sel, _dirty: NSRect) {
    let rgba = glass_effect_rgba(receiver);
    let dark = is_dark_for(receiver);
    let radius_pt = corner_radius_of(receiver);
    let density = crate::backing::current_focus_density();
    let radius_px = radius_pt * density;
    crate::backing::draw_focused(|pixels, width, height| {
        if width == 0 || height == 0 {
            return None;
        }
        let view_rect = Rect {
            x: 0,
            y: 0,
            width: i64::from(width),
            height: i64::from(height),
        };
        for y in 0..height as usize {
            let py = y as f64 + 0.5;
            let row_start = y * width as usize * 4;
            let row = &mut pixels[row_start..row_start + width as usize * 4];
            for (x, dst) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let px = x as f64 + 0.5;
                let (pixel, _) = glass_pixel_at(px, py, view_rect, radius_px, rgba, dark, density);
                *dst = pixel;
            }
        }
        Some(view_rect)
    });
}

/// Whether `view` is an `NSVisualEffectView` (or subclass).
pub(crate) fn is_visual_effect_view(view: Id) -> bool {
    let Some(class) = objc::class::lookup(c"NSVisualEffectView") else {
        return false;
    };
    // SAFETY: null or a live object allocated by this runtime.
    unsafe { corefoundation::base::is_kind_of(view.cast(), class) }
}

/// Whether `view` is an `NSGlassEffectView` (or subclass).
pub(crate) fn is_glass_effect_view(view: Id) -> bool {
    let Some(class) = objc::class::lookup(c"NSGlassEffectView") else {
        return false;
    };
    // SAFETY: null or a live object allocated by this runtime.
    unsafe { corefoundation::base::is_kind_of(view.cast(), class) }
}

/// Whether `view` is an `NSVisualEffectView` blending behind its window.
pub(crate) fn blends_behind_window(view: Id) -> bool {
    is_visual_effect_view(view) && props::integer(view, "blendingMode") == BEHIND_WINDOW
}

/// Whether `view` is an `NSVisualEffectView` blending within its window.
pub(crate) fn blends_within_window(view: Id) -> bool {
    is_visual_effect_view(view) && props::integer(view, "blendingMode") == WITHIN_WINDOW
}

/// Corner radius in points for `NSGlassEffectView`, or `0.0` for other views.
pub(crate) fn corner_radius_of(view: Id) -> f64 {
    if !is_glass_effect_view(view) {
        return 0.0;
    }
    let radius = f64::from_bits(props::integer(view, "cornerRadius") as u64);
    if radius.is_finite() && radius > 0.0 {
        radius
    } else {
        0.0
    }
}

/// Unmasked base alpha `[0.0, 1.0]` of an effect view's material.
pub(crate) fn base_alpha_of(view: Id) -> f64 {
    if is_glass_effect_view(view) {
        glass_effect_rgba(view)[3]
    } else if is_visual_effect_view(view) {
        visual_effect_rgba(view)[3]
    } else {
        1.0
    }
}

/// Default blur radius in pixels for a backing scale `density`.
pub(crate) fn default_blur_radius_px(density: f64) -> usize {
    let scale = if density.is_finite() && density > 0.0 {
        density
    } else {
        1.0
    };
    (DEFAULT_BLUR_RADIUS_PT * scale).round().clamp(1.0, 24.0) as usize
}

/// Fast separable multi-pass box blur over the backing buffer `pixels`
/// (premultiplied BGRA, `buf_w x buf_h`) inside `clip`, smoothly masked to the
/// rounded rectangle `(view_rect, corner_radius)`.
///
/// Safe for zero-size, negative, out-of-bounds, or 1x1 regions (never panics).
pub(crate) fn blur_backdrop_region(
    pixels: &mut [u8],
    buf_w: u32,
    buf_h: u32,
    view_rect: Rect,
    clip: Rect,
    corner_radius: f64,
    radius: usize,
) {
    if buf_w == 0 || buf_h == 0 || radius == 0 || clip.is_empty() || view_rect.is_empty() {
        return;
    }
    let needed = (buf_w as usize)
        .checked_mul(buf_h as usize)
        .and_then(|n| n.checked_mul(4));
    if needed.is_none_or(|n| pixels.len() < n) {
        return;
    }
    let whole = Rect {
        x: 0,
        y: 0,
        width: i64::from(buf_w),
        height: i64::from(buf_h),
    };
    let area = clip.intersection(&whole);
    if area.is_empty() {
        return;
    }
    let r = radius.min(24);
    let pad = r as i64;
    let src_x0 = (area.x - pad).max(0) as usize;
    let src_y0 = (area.y - pad).max(0) as usize;
    let src_x1 = (area.x + area.width + pad).min(i64::from(buf_w)) as usize;
    let src_y1 = (area.y + area.height + pad).min(i64::from(buf_h)) as usize;
    let pw = src_x1.saturating_sub(src_x0);
    let ph = src_y1.saturating_sub(src_y0);
    if pw == 0 || ph == 0 {
        return;
    }

    let mut buf_a = vec![[0u8; 4]; pw * ph];
    let mut buf_b = vec![[0u8; 4]; pw * ph];
    let stride = buf_w as usize;
    for row in 0..ph {
        let sy = src_y0 + row;
        let src_start = (sy * stride + src_x0) * 4;
        let src_row = pixels[src_start..src_start + pw * 4].as_chunks::<4>().0;
        buf_a[row * pw..(row + 1) * pw].copy_from_slice(src_row);
    }

    // Two separable box-blur passes yield a smooth tent/Gaussian-like frosted
    // response at O(pw * ph) independent of radius.
    let eff_r = r.min(pw.max(ph).saturating_sub(1));
    if eff_r > 0 {
        for _ in 0..2 {
            box_blur_horizontal(&buf_a, &mut buf_b, pw, ph, eff_r);
            box_blur_vertical(&buf_b, &mut buf_a, pw, ph, eff_r);
        }
    }

    let x0 = area.x as usize;
    let y0 = area.y as usize;
    let x1 = (area.x + area.width) as usize;
    let y1 = (area.y + area.height) as usize;
    for gy in y0..y1 {
        let py = gy as f64 + 0.5;
        let local_y = gy - src_y0;
        for gx in x0..x1 {
            let cov = if corner_radius > 0.0 {
                rounded_rect_coverage(gx as f64 + 0.5, py, view_rect, corner_radius)
            } else {
                1.0
            };
            if cov <= 0.0 {
                continue;
            }
            let blurred = buf_a[local_y * pw + (gx - src_x0)];
            let dst_idx = (gy * stride + gx) * 4;
            if cov >= 1.0 {
                pixels[dst_idx..dst_idx + 4].copy_from_slice(&blurred);
            } else {
                let keep = 1.0 - cov;
                for c in 0..4 {
                    let mixed =
                        f64::from(blurred[c]) * cov + f64::from(pixels[dst_idx + c]) * keep;
                    pixels[dst_idx + c] = mixed.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

fn box_blur_horizontal(src: &[[u8; 4]], dst: &mut [[u8; 4]], w: usize, h: usize, r: usize) {
    let d = (2 * r + 1) as u32;
    let half = d / 2;
    for y in 0..h {
        let row_base = y * w;
        let mut sum = [0u32; 4];
        // Left-clamped initial window for x = 0: [-r..=r].
        let first = src[row_base];
        for c in 0..4 {
            sum[c] = u32::from(first[c]) * (r as u32 + 1);
        }
        for k in 1..=r {
            let sample = src[row_base + k.min(w - 1)];
            for c in 0..4 {
                sum[c] += u32::from(sample[c]);
            }
        }
        for x in 0..w {
            dst[row_base + x] = [
                ((sum[0] + half) / d) as u8,
                ((sum[1] + half) / d) as u8,
                ((sum[2] + half) / d) as u8,
                ((sum[3] + half) / d) as u8,
            ];
            let add_idx = (x + r + 1).min(w - 1);
            let rem_idx = x.saturating_sub(r);
            let add = src[row_base + add_idx];
            let rem = src[row_base + rem_idx];
            for c in 0..4 {
                sum[c] = sum[c] + u32::from(add[c]) - u32::from(rem[c]);
            }
        }
    }
}

fn box_blur_vertical(src: &[[u8; 4]], dst: &mut [[u8; 4]], w: usize, h: usize, r: usize) {
    let d = (2 * r + 1) as u32;
    let half = d / 2;
    for x in 0..w {
        let mut sum = [0u32; 4];
        let first = src[x];
        for c in 0..4 {
            sum[c] = u32::from(first[c]) * (r as u32 + 1);
        }
        for k in 1..=r {
            let sample = src[k.min(h - 1) * w + x];
            for c in 0..4 {
                sum[c] += u32::from(sample[c]);
            }
        }
        for y in 0..h {
            dst[y * w + x] = [
                ((sum[0] + half) / d) as u8,
                ((sum[1] + half) / d) as u8,
                ((sum[2] + half) / d) as u8,
                ((sum[3] + half) / d) as u8,
            ];
            let add_y = (y + r + 1).min(h - 1);
            let rem_y = y.saturating_sub(r);
            let add = src[add_y * w + x];
            let rem = src[rem_y * w + x];
            for c in 0..4 {
                sum[c] = sum[c] + u32::from(add[c]) - u32::from(rem[c]);
            }
        }
    }
}

/// Composite a behind-window effect view's premultiplied `src` store into the
/// window backing buffer `dst`, replacing the window's default opaque
/// background inside the view's mask/rounded rect so the window surface
/// carries real translucent alpha for the Wayland compositor blur.
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_behind_window_store(
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    src: &[u8],
    src_w: u32,
    src_h: u32,
    src_origin: (i64, i64),
    left: i64,
    top: i64,
    view_rect: Rect,
    clip: Rect,
    opacity: f64,
    corner_radius: f64,
    base_alpha: f64,
) {
    if opacity <= 0.0 || dst_w == 0 || dst_h == 0 || src_w == 0 || src_h == 0 {
        return;
    }
    let scale = (opacity.min(1.0) * 256.0).round() as u32;
    let (left, top) = (left + src_origin.0, top + src_origin.1);
    let source_rect = Rect {
        x: left,
        y: top,
        width: i64::from(src_w),
        height: i64::from(src_h),
    };
    let whole = Rect {
        x: 0,
        y: 0,
        width: i64::from(dst_w),
        height: i64::from(dst_h),
    };
    let area = clip.intersection(&source_rect).intersection(&whole);
    if area.is_empty() {
        return;
    }
    let inv_base = if base_alpha > 0.01 {
        1.0 / (base_alpha * 255.0)
    } else {
        1.0 / 255.0
    };
    let columns = area.width as usize;
    for row in area.y..area.y + area.height {
        let py = row as f64 + 0.5;
        let from = ((row - top) as usize * src_w as usize + (area.x - left) as usize) * 4;
        let to = (row as usize * dst_w as usize + area.x as usize) * 4;
        let from_row = &src[from..from + columns * 4];
        let to_row = &mut dst[to..to + columns * 4];
        for (dx, (target, texel)) in to_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(from_row.as_chunks::<4>().0)
            .enumerate()
        {
            let gx = area.x + dx as i64;
            let texel = match scale {
                256 => *texel,
                _ => texel.map(|ch| ((u32::from(ch) * scale) >> 8) as u8),
            };
            if texel[3] == 0 {
                continue;
            }
            let cov = if corner_radius > 0.0 {
                rounded_rect_coverage(gx as f64 + 0.5, py, view_rect, corner_radius)
            } else {
                (f64::from(texel[3]) * inv_base).clamp(0.0, 1.0)
            };
            if cov <= 0.0 {
                continue;
            }
            if cov >= 0.995 {
                target.copy_from_slice(&texel);
            } else {
                let keep = 1.0 - cov;
                for c in 0..4 {
                    let mixed = f64::from(texel[c]) + f64::from(target[c]) * keep;
                    target[c] = mixed.round().clamp(0.0, 255.0) as u8;
                }
            }
        }
    }
}

/// Direct fallback renderer for an effect view that has not yet drawn into
/// `VIEW_STORES` (e.g. before the first `-drawRect:` pass).
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_effect_into_buffer(
    view: Id,
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
    view_rect: Rect,
    clip: Rect,
    density: f64,
    opacity: f64,
    behind_window: bool,
) {
    if opacity <= 0.0 || dst_w == 0 || dst_h == 0 || clip.is_empty() || view_rect.is_empty() {
        return;
    }
    let whole = Rect {
        x: 0,
        y: 0,
        width: i64::from(dst_w),
        height: i64::from(dst_h),
    };
    let area = clip.intersection(&whole);
    if area.is_empty() {
        return;
    }
    let is_glass = is_glass_effect_view(view);
    let dark = is_dark_for(view);
    let mut rgba = if is_glass {
        glass_effect_rgba(view)
    } else {
        visual_effect_rgba(view)
    };
    rgba[3] *= opacity.clamp(0.0, 1.0);
    let radius_px = if is_glass {
        corner_radius_of(view) * density
    } else {
        0.0
    };
    let flat_pixel = premul_bgra(rgba);
    let stride = dst_w as usize;

    for row in area.y..area.y + area.height {
        let py = row as f64 + 0.5;
        let base = (row as usize * stride + area.x as usize) * 4;
        let to_row = &mut dst[base..base + area.width as usize * 4];
        for (dx, target) in to_row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let (texel, cov) = if is_glass {
                glass_pixel_at(
                    (area.x + dx as i64) as f64 + 0.5,
                    py,
                    view_rect,
                    radius_px,
                    rgba,
                    dark,
                    density,
                )
            } else {
                (flat_pixel, 1.0)
            };
            if cov <= 0.0 || texel[3] == 0 {
                continue;
            }
            if behind_window {
                if cov >= 0.995 {
                    *target = texel;
                } else {
                    let keep = 1.0 - cov;
                    for c in 0..4 {
                        let mixed = f64::from(texel[c]) + f64::from(target[c]) * keep;
                        target[c] = mixed.round().clamp(0.0, 255.0) as u8;
                    }
                }
            } else {
                let keep = 255 - u32::from(texel[3]);
                for c in 0..4 {
                    let blended = u32::from(texel[c]) + u32::from(target[c]) * keep / 255;
                    target[c] = blended.min(255) as u8;
                }
            }
        }
    }
}

/// `-hitTest:`: a view blending behind its window is the window's background,
/// so a point that is in none of its subviews passes through to what is
/// drawn over it.
unsafe extern "C" fn hit_test(receiver: Id, _sel: Sel, point: NSPoint) -> Id {
    // SAFETY: a view of this crate's, and a point in its superview's space.
    let hit = unsafe { crate::view::hit_base(receiver, point) };
    match hit == receiver && blends_behind_window(receiver) {
        true => std::ptr::null_mut(),
        false => hit,
    }
}

/// `-interiorBackgroundStyle`: `NSBackgroundStyleEmphasized` (1) for dark
/// appearance or selection material, `NSBackgroundStyleNormal` (0) otherwise.
unsafe extern "C" fn interior_background_style(receiver: Id, _sel: Sel) -> usize {
    if is_dark_for(receiver) || props::integer(receiver, "material") == MATERIAL_SELECTION {
        1
    } else {
        0
    }
}

/// Shared `-setContentView:` for `NSGlassEffectView` and
/// `NSGlassEffectContainerView`: swaps the managed content subview and sizes
/// it to fill the container's bounds.
unsafe extern "C" fn set_glass_content_view(receiver: Id, _sel: Sel, content: Id) {
    let old = props::object(receiver, "contentView");
    if old == content {
        return;
    }
    if !old.is_null() {
        // SAFETY: `old` is a live `NSView` previously installed by this setter.
        let superview: Id = unsafe {
            let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc::msg::entry());
            f(old, objc::sel::get("superview"))
        };
        if superview == receiver {
            // SAFETY: `-removeFromSuperview` is `void (id, SEL)`.
            unsafe {
                let f: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc::msg::entry());
                f(old, objc::sel::get("removeFromSuperview"));
            }
        }
    }
    props::set_object_for(receiver, "contentView", content);
    if !content.is_null() {
        let bounds = crate::view::bounds_of(receiver);
        // SAFETY: `content` is an `NSView`; configure frame, autoresizing, and parent.
        unsafe {
            let set_frame: unsafe extern "C" fn(Id, Sel, NSRect) =
                std::mem::transmute(objc::msg::entry());
            set_frame(content, objc::sel::get("setFrame:"), bounds);
            let set_mask: unsafe extern "C" fn(Id, Sel, usize) =
                std::mem::transmute(objc::msg::entry());
            set_mask(
                content,
                objc::sel::get("setAutoresizingMask:"),
                AUTORESIZE_WIDTH_AND_HEIGHT,
            );
            objc::msg_send!(receiver, objc::sel::get("addSubview:"), content => Id; ());
        }
    }
    crate::backing::needs_display(receiver);
}

unsafe extern "C" fn set_glass_corner_radius(receiver: Id, sel: Sel, radius: f64) {
    unsafe { props::set_double(receiver, sel, radius) };
    crate::backing::needs_display(receiver);
}

unsafe extern "C" fn set_glass_style(receiver: Id, sel: Sel, style: usize) {
    unsafe { props::set_integer(receiver, sel, style) };
    crate::backing::needs_display(receiver);
}

unsafe extern "C" fn set_glass_tint_color(receiver: Id, sel: Sel, color: Id) {
    unsafe { props::set_retained(receiver, sel, color) };
    crate::backing::needs_display(receiver);
}

pub(crate) fn install() {
    let class = objc::class::lookup(c"NSVisualEffectView").expect("declared before its methods");
    properties!(class, {
        integer "material", "setMaterial:";
        integer "blendingMode", "setBlendingMode:";
        integer "state", "setState:";
        bool "isEmphasized", "setEmphasized:";
        retained "maskImage", "setMaskImage:";
    });
    methods!(class, {
        "drawRect:" => draw_rect, c"v48@0:8{CGRect={CGPoint=dd}{CGSize=dd}}16";
        "interiorBackgroundStyle" => interior_background_style, c"q16@0:8";
        "hitTest:" => hit_test, c"@32@0:8{CGPoint=dd}16";
    });

    let glass = objc::class::lookup(c"NSGlassEffectView").expect("declared before its methods");
    methods!(glass, {
        "contentView" => props::get_object, c"@16@0:8";
        "setContentView:" => set_glass_content_view, c"v24@0:8@16";
        "cornerRadius" => props::get_double, c"d16@0:8";
        "setCornerRadius:" => set_glass_corner_radius, c"v24@0:8d16";
        "style" => props::get_integer, c"q16@0:8";
        "setStyle:" => set_glass_style, c"v24@0:8q16";
        "tintColor" => props::get_object, c"@16@0:8";
        "setTintColor:" => set_glass_tint_color, c"v24@0:8@16";
        "drawRect:" => draw_glass_rect, c"v48@0:8{CGRect={CGPoint=dd}{CGSize=dd}}16";
    });

    let container =
        objc::class::lookup(c"NSGlassEffectContainerView").expect("declared before its methods");
    properties!(container, {
        double "spacing", "setSpacing:";
    });
    methods!(container, {
        "contentView" => props::get_object, c"@16@0:8";
        "setContentView:" => set_glass_content_view, c"v24@0:8@16";
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(class: &std::ffi::CStr, frame: NSRect) -> Id {
        crate::bootstrap();
        let class = objc::class::lookup(class).expect("a view class");
        let object = objc::object::create_instance(class, 0);
        // SAFETY: `-initWithFrame:` is `id (id, SEL, NSRect)`.
        unsafe {
            let f: unsafe extern "C" fn(Id, Sel, NSRect) -> Id =
                std::mem::transmute(objc::msg::entry());
            f(object, objc::sel::get("initWithFrame:"), frame)
        }
    }

    fn rect(width: f64, height: f64) -> NSRect {
        NSRect {
            origin: NSPoint::default(),
            size: foundation::geometry::NSSize { width, height },
        }
    }

    fn add(parent: Id, child: Id) {
        // SAFETY: `-addSubview:` is `void (id, SEL, NSView *)`.
        unsafe {
            objc::msg_send!(parent, objc::sel::get("addSubview:"), child => Id; ());
        }
    }

    /// A view blending behind the window is the window's background: a click
    /// over it reaches the sibling drawn under it in the tree.
    #[test]
    fn a_behind_window_effect_view_passes_a_click_to_what_is_under_it() {
        let pane = view(c"NSView", rect(100.0, 100.0));
        let list = view(c"NSView", rect(100.0, 100.0));
        let effect = view(c"NSVisualEffectView", rect(100.0, 100.0));
        add(pane, list);
        add(pane, effect);
        let point = NSPoint { x: 50.0, y: 50.0 };
        // SAFETY: views of this crate's.
        assert_eq!(unsafe { crate::view::hit_test(pane, point) }, list);
        props::set_integer_of(effect, "blendingMode", 1);
        // SAFETY: as above.
        assert_eq!(unsafe { crate::view::hit_test(pane, point) }, effect);
    }

    #[test]
    fn glass_effect_and_container_views_round_trip_properties_and_content_view() {
        crate::bootstrap();
        let glass = view(c"NSGlassEffectView", rect(120.0, 80.0));
        let container = view(c"NSGlassEffectContainerView", rect(200.0, 100.0));
        let child_a = view(c"NSView", rect(10.0, 10.0));
        let child_b = view(c"NSView", rect(10.0, 10.0));

        assert!(is_glass_effect_view(glass));
        assert!(!is_glass_effect_view(container));

        unsafe {
            let get_f64: unsafe extern "C" fn(Id, Sel) -> f64 =
                std::mem::transmute(objc::msg::entry());
            let set_f64: unsafe extern "C" fn(Id, Sel, f64) =
                std::mem::transmute(objc::msg::entry());
            let get_int: unsafe extern "C" fn(Id, Sel) -> usize =
                std::mem::transmute(objc::msg::entry());
            let set_int: unsafe extern "C" fn(Id, Sel, usize) =
                std::mem::transmute(objc::msg::entry());
            let get_id: unsafe extern "C" fn(Id, Sel) -> Id =
                std::mem::transmute(objc::msg::entry());
            let set_id: unsafe extern "C" fn(Id, Sel, Id) =
                std::mem::transmute(objc::msg::entry());

            set_f64(glass, objc::sel::get("setCornerRadius:"), 16.0);
            assert_eq!(get_f64(glass, objc::sel::get("cornerRadius")), 16.0);
            assert_eq!(corner_radius_of(glass), 16.0);

            set_int(glass, objc::sel::get("setStyle:"), GLASS_STYLE_CLEAR);
            assert_eq!(get_int(glass, objc::sel::get("style")), GLASS_STYLE_CLEAR);

            let color_cls = objc::class::lookup(c"NSColor").expect("NSColor");
            let blue = get_id(
                objc::class::ptr(color_cls) as Id,
                objc::sel::get("systemBlueColor"),
            );
            set_id(glass, objc::sel::get("setTintColor:"), blue);
            assert_eq!(get_id(glass, objc::sel::get("tintColor")), blue);

            set_id(glass, objc::sel::get("setContentView:"), child_a);
            assert_eq!(get_id(glass, objc::sel::get("contentView")), child_a);
            assert_eq!(get_id(child_a, objc::sel::get("superview")), glass);

            set_id(glass, objc::sel::get("setContentView:"), child_b);
            assert_eq!(get_id(glass, objc::sel::get("contentView")), child_b);
            assert!(get_id(child_a, objc::sel::get("superview")).is_null());
            assert_eq!(get_id(child_b, objc::sel::get("superview")), glass);

            set_f64(container, objc::sel::get("setSpacing:"), 12.5);
            assert_eq!(get_f64(container, objc::sel::get("spacing")), 12.5);
            set_id(container, objc::sel::get("setContentView:"), child_a);
            assert_eq!(get_id(container, objc::sel::get("contentView")), child_a);
            assert_eq!(get_id(child_a, objc::sel::get("superview")), container);
        }
    }

    #[test]
    fn blur_backdrop_region_blurs_high_contrast_edge_and_handles_degenerate_rects() {
        // Degenerate / out-of-bounds calls must be clean no-ops with zero panics.
        let mut empty = Vec::new();
        blur_backdrop_region(&mut empty, 0, 0, Rect::default(), Rect::default(), 8.0, 6);
        let mut tiny = vec![10, 20, 30, 255];
        blur_backdrop_region(
            &mut tiny,
            1,
            1,
            Rect {
                x: -10,
                y: -10,
                width: 5,
                height: 5,
            },
            Rect {
                x: -10,
                y: -10,
                width: 5,
                height: 5,
            },
            4.0,
            6,
        );
        assert_eq!(tiny, vec![10, 20, 30, 255]);

        // 40x20 split image: left half pure red (BGRA [0, 0, 255, 255]),
        // right half pure blue (BGRA [255, 0, 0, 255]).
        let (w, h) = (40u32, 20u32);
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h as usize {
            for x in 0..w as usize {
                let i = (y * w as usize + x) * 4;
                if x < 20 {
                    pixels[i..i + 4].copy_from_slice(&[0, 0, 255, 255]);
                } else {
                    pixels[i..i + 4].copy_from_slice(&[255, 0, 0, 255]);
                }
            }
        }
        let area = Rect {
            x: 4,
            y: 2,
            width: 32,
            height: 16,
        };
        blur_backdrop_region(&mut pixels, w, h, area, area, 6.0, 4);

        // At the center boundary (x = 19, y = 10), both red and blue channels
        // must be mixed by the separable blur.
        let mid_idx = (10 * w as usize + 19) * 4;
        let mid = &pixels[mid_idx..mid_idx + 4];
        assert!(
            mid[0] > 40 && mid[2] > 40,
            "expected blurred edge pixel to blend blue and red, got {mid:?}"
        );
        assert_eq!(mid[3], 255);

        // Corner outside the rounded rectangle (x = 4, y = 2 is at the corner
        // of area with radius 6) must remain unblurred pure red.
        let corner_idx = (2 * w as usize + 4) * 4;
        assert_eq!(&pixels[corner_idx..corner_idx + 4], &[0, 0, 255, 255]);
    }

    fn test_window(frame: NSRect) -> Id {
        crate::bootstrap();
        let class = objc::class::lookup(c"NSWindow").expect("NSWindow");
        let window = objc::object::create_instance(class, 0);
        let content = view(c"NSView", frame);
        // SAFETY: `NSWindow`'s designated initializer and `-setContentView:` / `-orderFront:`.
        unsafe {
            let init: unsafe extern "C" fn(Id, Sel, NSRect, u64, u64, u8) -> Id =
                std::mem::transmute(objc::msg::entry());
            init(
                window,
                objc::sel::get("initWithContentRect:styleMask:backing:defer:"),
                frame,
                0,
                2,
                0,
            );
            let send: unsafe extern "C" fn(Id, Sel, Id) = std::mem::transmute(objc::msg::entry());
            send(window, objc::sel::get("setContentView:"), content);
            send(window, objc::sel::get("orderFront:"), std::ptr::null_mut());
        }
        window
    }

    fn close_test_window(window: Id) {
        // SAFETY: `-close` is `void (id, SEL)` on a live `NSWindow`.
        unsafe {
            let close: unsafe extern "C" fn(Id, Sel) = std::mem::transmute(objc::msg::entry());
            close(window, objc::sel::get("close"));
        }
    }

    #[test]
    fn behind_window_visual_effect_produces_translucent_alpha_and_blur_regions() {
        if !sdl3::isolated::run_here() {
            return;
        }
        crate::bootstrap();
        if !sdl3::may_pump() {
            return;
        }
        crate::appearance::use_aqua_on_this_thread();
        let frame = NSRect {
            origin: NSPoint { x: 0.0, y: 0.0 },
            size: foundation::geometry::NSSize {
                width: 120.0,
                height: 80.0,
            },
        };
        let window = test_window(frame);
        let content = crate::window::content_view_of(window);
        let effect = view(
            c"NSVisualEffectView",
            NSRect {
                origin: NSPoint { x: 10.0, y: 10.0 },
                size: foundation::geometry::NSSize {
                    width: 60.0,
                    height: 50.0,
                },
            },
        );
        props::set_integer_of(effect, "material", MATERIAL_SIDEBAR);
        props::set_integer_of(effect, "blendingMode", BEHIND_WINDOW);
        add(content, effect);

        crate::backing::needs_display(effect);
        crate::backing::pump();

        let pixel = crate::backing::shown_pixel_for_tests(window, 30, 35);
        assert!(
            pixel[3] >= 140 && pixel[3] <= 210,
            "expected semi-transparent frosted behind-window alpha, got {pixel:?}"
        );
        // Premultiplied invariant: every colour channel <= alpha.
        assert!(pixel[0] <= pixel[3] && pixel[1] <= pixel[3] && pixel[2] <= pixel[3]);

        // SAFETY: a window created by `test_window`.
        let sdl = unsafe { crate::window::sdl_window(window) };
        let regions = crate::decor::blur_regions_for_tests(sdl);
        assert_eq!(
            regions.len(),
            1,
            "expected one behind-window blur region, got {regions:?}"
        );
        assert!(regions[0].2 > 0 && regions[0].3 > 0);
        assert!(crate::decor::has_blur_regions(sdl));

        close_test_window(window);
    }

    #[test]
    fn within_window_effect_and_glass_view_blur_and_tint_underlying_pixels() {
        if !sdl3::isolated::run_here() {
            return;
        }
        crate::bootstrap();
        if !sdl3::may_pump() {
            return;
        }
        crate::appearance::use_aqua_on_this_thread();
        let frame = NSRect {
            origin: NSPoint { x: 0.0, y: 0.0 },
            size: foundation::geometry::NSSize {
                width: 120.0,
                height: 80.0,
            },
        };
        let window = test_window(frame);
        let content = crate::window::content_view_of(window);

        // Underlying view with a sharp red/blue split at x = 60.
        let backdrop = view(c"NSView", frame);
        let mut split = vec![0u8; 120 * 80 * 4];
        for y in 0..80usize {
            for x in 0..120usize {
                let i = (y * 120 + x) * 4;
                if x < 60 {
                    split[i..i + 4].copy_from_slice(&[0, 0, 240, 255]);
                } else {
                    split[i..i + 4].copy_from_slice(&[240, 0, 0, 255]);
                }
            }
        }
        crate::backing::set_native_view_pixels_for_tests(backdrop, 120, 80, split);
        add(content, backdrop);

        // Within-window NSVisualEffectView spanning the split on the top half.
        let within = view(
            c"NSVisualEffectView",
            NSRect {
                origin: NSPoint { x: 20.0, y: 40.0 },
                size: foundation::geometry::NSSize {
                    width: 80.0,
                    height: 30.0,
                },
            },
        );
        props::set_integer_of(within, "blendingMode", WITHIN_WINDOW);
        props::set_integer_of(within, "material", MATERIAL_SIDEBAR);
        add(content, within);

        // NSGlassEffectView floating over the split on the bottom half.
        let glass = view(
            c"NSGlassEffectView",
            NSRect {
                origin: NSPoint { x: 20.0, y: 8.0 },
                size: foundation::geometry::NSSize {
                    width: 80.0,
                    height: 24.0,
                },
            },
        );
        unsafe {
            let set_f64: unsafe extern "C" fn(Id, Sel, f64) =
                std::mem::transmute(objc::msg::entry());
            set_f64(glass, objc::sel::get("setCornerRadius:"), 8.0);
        }
        add(content, glass);

        crate::backing::needs_display(within);
        crate::backing::needs_display(glass);
        crate::backing::pump();

        // Pixel inside the within-window NSVisualEffectView at the red/blue seam
        // (window top-down y = 25 is inside y=[40..70] in bottom-up AppKit coords).
        let frosted = crate::backing::shown_pixel_for_tests(window, 59, 25);
        assert_eq!(frosted[3], 255);
        // Frosted light tint lifts green above 0 (original backdrop had G = 0),
        // and blur mixes both red and blue channels.
        assert!(
            frosted[1] > 100 && frosted[0] > 100 && frosted[2] > 100,
            "expected blurred + frosted within-window pixel, got {frosted:?}"
        );

        // Pixel inside the floating NSGlassEffectView at the red/blue seam
        // (bottom-up y=[8..32] -> top-down y=[48..72], center y = 60).
        let glass_px = crate::backing::shown_pixel_for_tests(window, 59, 60);
        assert_eq!(glass_px[3], 255);
        assert!(
            glass_px[1] > 80 && glass_px[0] > 80 && glass_px[2] > 80,
            "expected blurred + tinted glass pixel over opaque content, got {glass_px:?}"
        );

        // Because both effect views sit over opaque content (and `within` is
        // WithinWindow), no behind-window Wayland blur regions should be registered.
        let sdl = unsafe { crate::window::sdl_window(window) };
        assert!(
            crate::decor::blur_regions_for_tests(sdl).is_empty(),
            "expected no behind-window blur regions when glass floats over opaque content"
        );

        close_test_window(window);
    }

    #[test]
    fn behind_window_glass_view_renders_rounded_translucent_glass_with_specular_rim() {
        if !sdl3::isolated::run_here() {
            return;
        }
        crate::bootstrap();
        if !sdl3::may_pump() {
            return;
        }
        crate::appearance::use_aqua_on_this_thread();
        let frame = NSRect {
            origin: NSPoint { x: 0.0, y: 0.0 },
            size: foundation::geometry::NSSize {
                width: 120.0,
                height: 80.0,
            },
        };
        let window = test_window(frame);
        let content = crate::window::content_view_of(window);
        let glass = view(
            c"NSGlassEffectView",
            NSRect {
                origin: NSPoint { x: 10.0, y: 10.0 },
                size: foundation::geometry::NSSize {
                    width: 80.0,
                    height: 60.0,
                },
            },
        );
        unsafe {
            let set_f64: unsafe extern "C" fn(Id, Sel, f64) =
                std::mem::transmute(objc::msg::entry());
            set_f64(glass, objc::sel::get("setCornerRadius:"), 16.0);
        }
        add(content, glass);

        crate::backing::needs_display(glass);
        crate::backing::pump();

        // Center of the glass view (top-down x=50, y=40): translucent premultiplied glass.
        let center = crate::backing::shown_pixel_for_tests(window, 50, 40);
        assert!(
            center[3] >= 120 && center[3] <= 200,
            "expected translucent behind-window glass alpha, got {center:?}"
        );
        // Top rim pixel (x=50, y=10) has the specular edge highlight -> brighter/higher alpha
        // than the interior center pixel.
        let top_rim = crate::backing::shown_pixel_for_tests(window, 50, 10);
        assert!(
            top_rim[3] > center[3],
            "expected specular top rim ({top_rim:?}) to stand out above interior ({center:?})"
        );
        // Extreme corner pixel (x=10, y=10) lies outside cornerRadius=16 -> stays opaque
        // window background, not punched through.
        let corner = crate::backing::shown_pixel_for_tests(window, 10, 10);
        assert_eq!(corner[3], 255);

        let sdl = unsafe { crate::window::sdl_window(window) };
        let regions = crate::decor::blur_regions_for_tests(sdl);
        assert_eq!(regions.len(), 1);
        assert!(crate::decor::has_blur_regions(sdl));

        close_test_window(window);
    }

    #[test]
    fn glass_specular_rim_scales_cleanly_at_2x_retina() {
        let rect = Rect {
            x: 0,
            y: 0,
            width: 160,
            height: 120,
        };
        let base = [0.16, 0.17, 0.21, 0.56];
        let (rim_top, cov_top) = glass_pixel_at(80.5, 1.5, rect, 20.0, base, true, 2.0);
        let (interior, cov_mid) = glass_pixel_at(80.5, 60.5, rect, 20.0, base, true, 2.0);
        assert!((cov_top - 1.0).abs() < 1e-6);
        assert!((cov_mid - 1.0).abs() < 1e-6);
        assert!(
            rim_top[3] > interior[3],
            "2x Retina glass top rim ({rim_top:?}) must brighten above interior ({interior:?})"
        );
    }
}
