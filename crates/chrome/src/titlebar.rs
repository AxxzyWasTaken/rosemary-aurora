use crate::geometry::{Point, Rect};
use crate::paint::{Canvas, Color};
use crate::text::Font;
use crate::theme::Theme;
use crate::view::View;

/// Something in a bar a click can land on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Close,
    Minimize,
    Zoom,
    /// A menu title, by its index in [`Bar::menus`].
    Menu(usize),
    /// The chevron standing in for the menus that did not fit, the first of
    /// which is the index given.
    Overflow(usize),
}

impl Part {
    pub fn is_light(self) -> bool {
        matches!(self, Part::Close | Part::Minimize | Part::Zoom)
    }
}

/// Which of the three window buttons the window has.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lights {
    pub closable: bool,
    pub minimizable: bool,
    pub zoomable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MenuTitle {
    pub title: String,
    pub enabled: bool,
}

/// A titlebar, a menu strip, or a titlebar with the menus in it: the same
/// row with different parts switched on.
///
/// The first menu is the application menu and is drawn bold, as a Mac's
/// menu bar draws it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Bar {
    pub title: String,
    pub show_title: bool,
    /// The window buttons, or `None` for a bar without them.
    pub lights: Option<Lights>,
    pub menus: Vec<MenuTitle>,
    /// Whether the window is the key window: an inactive one is drawn grey.
    pub active: bool,
    pub hover: Option<Part>,
    pub pressed: Option<Part>,
    /// The menu whose panel is open.
    pub open: Option<usize>,
    /// A hairline along the bottom edge, between the bar and the content.
    pub separator: bool,
    /// A solid fill in place of the bar's own, for a titlebar that shows the
    /// window behind it.
    pub background: Option<Color>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct BarLayout {
    pub bounds: Rect,
    pub parts: Vec<(Part, Rect)>,
    /// Where the title's baseline starts, and the title as it fits.
    pub title: Option<(Point, String)>,
}

impl BarLayout {
    pub fn rect_of(&self, part: Part) -> Option<Rect> {
        self.parts
            .iter()
            .find(|(candidate, _)| *candidate == part)
            .map(|(_, rect)| *rect)
    }
}

/// Space kept free after the menus and around the title.
const GAP: f32 = 12.0;
/// The chevron's width.
const OVERFLOW_WIDTH: f32 = 22.0;

fn fonts() -> (
    Option<std::sync::Arc<Font>>,
    Option<std::sync::Arc<Font>>,
    Option<std::sync::Arc<Font>>,
) {
    let regular = Font::system(400);
    let bold = Font::system(700);
    let semibold = Font::system(600).or_else(|| bold.clone()).or_else(|| regular.clone());
    (regular, semibold, bold)
}

impl Bar {
    fn light_parts(&self, bounds: Rect, theme: &Theme) -> Vec<(Part, Rect)> {
        if self.lights.is_none() {
            return Vec::new();
        }
        let radius = theme.light_diameter / 2.0;
        // A little larger than the circle, so a click just off the edge
        // still lands - but never overlapping the next one.
        let reach = (radius + 3.0).min(theme.light_pitch / 2.0);
        [Part::Close, Part::Minimize, Part::Zoom]
            .into_iter()
            .enumerate()
            .map(|(at, part)| {
                let center = Point::new(
                    bounds.x + theme.light_inset + at as f32 * theme.light_pitch,
                    bounds.center().y,
                );
                (
                    part,
                    Rect::new(center.x - reach, center.y - reach, reach * 2.0, reach * 2.0),
                )
            })
            .collect()
    }

    fn light_enabled(&self, part: Part) -> bool {
        let Some(lights) = self.lights else {
            return false;
        };
        match part {
            Part::Close => lights.closable,
            Part::Minimize => lights.minimizable,
            Part::Zoom => lights.zoomable,
            _ => false,
        }
    }

    fn paint_light(&self, canvas: &mut Canvas, part: Part, rect: Rect, theme: &Theme) {
        let center = rect.center();
        let radius = theme.light_diameter / 2.0;
        let enabled = self.light_enabled(part);
        let group_hovered = self.hover.is_some_and(Part::is_light);
        let colored = enabled && (self.active || group_hovered);
        let (mut fill, border) = match (colored, part) {
            (false, _) => (theme.light_inactive, theme.light_border),
            (true, Part::Close) => (theme.close, theme.close_border),
            (true, Part::Minimize) => (theme.minimize, theme.minimize_border),
            (true, _) => (theme.zoom, theme.zoom_border),
        };
        if enabled && self.pressed == Some(part) {
            fill = fill.mix(Color::rgb(0, 0, 0), 0.22);
        }
        canvas.fill_circle(center, radius, fill);
        let ring = Rect::new(
            center.x - radius,
            center.y - radius,
            radius * 2.0,
            radius * 2.0,
        );
        canvas.stroke_rounded_rect(ring, radius, 0.5, border);
        if !(enabled && group_hovered) {
            return;
        }
        let glyph = match part {
            Part::Close => theme.close_glyph,
            Part::Minimize => theme.minimize_glyph,
            _ => theme.zoom_glyph,
        };
        let arm = radius * 0.45;
        let width = 1.15;
        match part {
            Part::Close => {
                canvas.stroke_line(
                    Point::new(center.x - arm, center.y - arm),
                    Point::new(center.x + arm, center.y + arm),
                    width,
                    glyph,
                );
                canvas.stroke_line(
                    Point::new(center.x - arm, center.y + arm),
                    Point::new(center.x + arm, center.y - arm),
                    width,
                    glyph,
                );
            }
            Part::Minimize => canvas.stroke_line(
                Point::new(center.x - arm * 1.25, center.y),
                Point::new(center.x + arm * 1.25, center.y),
                width,
                glyph,
            ),
            _ => {
                // Authentic macOS opposing diagonal expand arrows (`⤢`):
                // upper-left arrowhead and lower-right arrowhead with a crisp
                // diagonal gap between them.
                let outer = radius * 0.48;
                let inner = radius * 0.08;
                let head = radius * 0.34;
                // Upper-left triangle/chevron pointing to (-outer, -outer)
                canvas.stroke_line(
                    Point::new(center.x - outer, center.y - outer),
                    Point::new(center.x - outer + head, center.y - outer),
                    width,
                    glyph,
                );
                canvas.stroke_line(
                    Point::new(center.x - outer, center.y - outer),
                    Point::new(center.x - outer, center.y - outer + head),
                    width,
                    glyph,
                );
                canvas.stroke_line(
                    Point::new(center.x - outer, center.y - outer),
                    Point::new(center.x - inner, center.y - inner),
                    width,
                    glyph,
                );
                // Lower-right triangle/chevron pointing to (+outer, +outer)
                canvas.stroke_line(
                    Point::new(center.x + outer, center.y + outer),
                    Point::new(center.x + outer - head, center.y + outer),
                    width,
                    glyph,
                );
                canvas.stroke_line(
                    Point::new(center.x + outer, center.y + outer),
                    Point::new(center.x + outer, center.y + outer - head),
                    width,
                    glyph,
                );
                canvas.stroke_line(
                    Point::new(center.x + outer, center.y + outer),
                    Point::new(center.x + inner, center.y + inner),
                    width,
                    glyph,
                );
            }
        }
    }
}

impl View for Bar {
    type Part = Part;
    type Layout = BarLayout;

    fn layout(&self, bounds: Rect, theme: &Theme) -> BarLayout {
        let (regular, semibold, bold) = fonts();
        let mut parts = self.light_parts(bounds, theme);
        let mut x = match self.lights {
            Some(_) => {
                bounds.x + theme.light_inset + 2.0 * theme.light_pitch + theme.light_diameter
            }
            None => bounds.x + 4.0,
        };
        if let (Some(regular), Some(bold)) = (&regular, &bold) {
            let right = bounds.right() - GAP;
            let widths: Vec<f32> = self
                .menus
                .iter()
                .enumerate()
                .map(|(at, menu)| {
                    let font = if at == 0 { bold } else { regular };
                    font.measure(&menu.title, theme.menu_title_size)
                        + 2.0 * theme.menu_title_padding
                })
                .collect();
            for (at, width) in widths.iter().enumerate() {
                let rest: f32 = widths[at..].iter().sum();
                let fits_with_rest = x + rest <= right;
                // Once the rest cannot all fit, keep room for the chevron.
                let limit = match fits_with_rest {
                    true => right,
                    false => right - OVERFLOW_WIDTH,
                };
                if x + width > limit {
                    parts.push((
                        Part::Overflow(at),
                        Rect::new(x, bounds.y, OVERFLOW_WIDTH, bounds.height),
                    ));
                    x += OVERFLOW_WIDTH;
                    break;
                }
                parts.push((
                    Part::Menu(at),
                    Rect::new(x, bounds.y, *width, bounds.height),
                ));
                x += width;
            }
        }
        let title = match (&semibold, self.show_title && !self.title.is_empty()) {
            (Some(font), true) => {
                let size = theme.title_size;
                let left = match self.menus.is_empty() && self.lights.is_none() {
                    true => bounds.x + GAP,
                    false => x + GAP,
                };
                let right = bounds.right() - GAP;
                let width = font.measure(&self.title, size);
                // Centred on the window when that clears everything to its
                // left, as a Mac centres it; pushed right when it does not.
                let centered = bounds.center().x - width / 2.0;
                let start = centered.max(left);
                let shown = font.truncate(&self.title, size, right - start);
                (!shown.is_empty()).then(|| {
                    let baseline = font.centered_baseline(size, bounds.y, bounds.height);
                    (Point::new(start.round(), baseline), shown)
                })
            }
            _ => None,
        };
        BarLayout {
            bounds,
            parts,
            title,
        }
    }

    fn paint(&self, canvas: &mut Canvas, layout: &BarLayout, theme: &Theme) {
        let bounds = layout.bounds;
        match (self.background, self.active) {
            (Some(color), _) => canvas.fill_rect(bounds, color),
            (None, true) => {
                canvas.fill_vertical_gradient(bounds, theme.titlebar_top, theme.titlebar_bottom)
            }
            (None, false) => canvas.fill_rect(bounds, theme.titlebar_inactive),
        }
        let hairline = 1.0 / canvas.scale();
        if self.background.is_none() && bounds.y == 0.0 {
            // Subtle 1-physical-pixel specular top edge highlight, matching
            // macOS Sequoia/Tahoe window chrome.
            canvas.fill_rect(
                Rect::new(bounds.x, bounds.y, bounds.width, hairline),
                theme.window_top_highlight,
            );
        }
        if self.separator {
            canvas.fill_rect(
                Rect::new(bounds.x, bounds.bottom() - hairline, bounds.width, hairline),
                theme.separator,
            );
        }
        let (regular, semibold, bold) = fonts();
        for (part, rect) in &layout.parts {
            match *part {
                Part::Close | Part::Minimize | Part::Zoom => {
                    self.paint_light(canvas, *part, *rect, theme)
                }
                Part::Menu(at) => {
                    let Some(menu) = self.menus.get(at) else {
                        continue;
                    };
                    let font = match at {
                        0 => &bold,
                        _ => &regular,
                    };
                    let Some(font) = font else {
                        continue;
                    };
                    let lit = self.open == Some(at) || self.pressed == Some(*part);
                    if lit || (self.hover == Some(*part) && self.open.is_some()) {
                        let pill = rect.inset(0.0, 4.0);
                        canvas.fill_rounded_rect(pill, 4.0, theme.menu_title_highlight);
                    }
                    let color = match menu.enabled && self.active {
                        true => theme.menu_title,
                        false => theme.menu_title_disabled,
                    };
                    let size = theme.menu_title_size;
                    let baseline = font.centered_baseline(size, rect.y, rect.height);
                    canvas.draw_text(
                        &menu.title,
                        font,
                        size,
                        Point::new(rect.x + theme.menu_title_padding, baseline),
                        color,
                    );
                }
                Part::Overflow(_) => {
                    if self.pressed == Some(*part) {
                        canvas.fill_rounded_rect(
                            rect.inset(0.0, 4.0),
                            4.0,
                            theme.menu_title_highlight,
                        );
                    }
                    let c = rect.center();
                    for dx in [-3.0, 2.0] {
                        let x = c.x + dx;
                        canvas.stroke_line(
                            Point::new(x - 2.0, c.y - 3.5),
                            Point::new(x + 1.5, c.y),
                            1.2,
                            theme.menu_title,
                        );
                        canvas.stroke_line(
                            Point::new(x + 1.5, c.y),
                            Point::new(x - 2.0, c.y + 3.5),
                            1.2,
                            theme.menu_title,
                        );
                    }
                }
            }
        }
        if let (Some((origin, title)), Some(font)) = (&layout.title, &semibold) {
            let color = match self.active {
                true => theme.title,
                false => theme.title_inactive,
            };
            canvas.draw_text(title, font, theme.title_size, *origin, color);
        }
    }

    fn hit(&self, layout: &BarLayout, point: Point) -> Option<Part> {
        layout
            .parts
            .iter()
            .find(|(_, rect)| rect.contains(point))
            .map(|(part, _)| *part)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn titles(names: &[&str]) -> Vec<MenuTitle> {
        names
            .iter()
            .map(|title| MenuTitle {
                title: title.to_string(),
                enabled: true,
            })
            .collect()
    }

    fn bar() -> Bar {
        Bar {
            title: "Untitled".into(),
            show_title: true,
            lights: Some(Lights {
                closable: true,
                minimizable: true,
                zoomable: true,
            }),
            active: true,
            ..Bar::default()
        }
    }

    #[test]
    fn the_lights_are_hit_where_they_are_drawn() {
        let theme = Theme::light();
        let bar = bar();
        let layout = bar.layout(Rect::new(0.0, 0.0, 600.0, 28.0), &theme);
        let at = |x| bar.hit(&layout, Point::new(x, 14.0));
        assert_eq!(at(theme.light_inset), Some(Part::Close));
        assert_eq!(
            at(theme.light_inset + theme.light_pitch),
            Some(Part::Minimize)
        );
        assert_eq!(
            at(theme.light_inset + 2.0 * theme.light_pitch),
            Some(Part::Zoom)
        );
        assert_eq!(at(300.0), None, "the title is somewhere to drag from");
    }

    #[test]
    fn menus_follow_the_lights_and_do_not_overlap() {
        if Font::system(400).is_none() {
            return;
        }
        let theme = Theme::light();
        let bar = Bar {
            menus: titles(&["App", "File", "Edit", "View"]),
            ..bar()
        };
        let layout = bar.layout(Rect::new(0.0, 0.0, 800.0, 28.0), &theme);
        let zoom = layout.rect_of(Part::Zoom).expect("a zoom button");
        let rects: Vec<Rect> = (0..4)
            .map(|at| layout.rect_of(Part::Menu(at)).expect("every menu fits"))
            .collect();
        assert!(rects[0].x >= zoom.right());
        for pair in rects.windows(2) {
            assert!(pair[1].x >= pair[0].right());
        }
        let (origin, _) = layout.title.as_ref().expect("room for the title");
        assert!(
            origin.x >= rects[3].right(),
            "the title yields to the menus"
        );
    }

    #[test]
    fn menus_that_do_not_fit_collapse_into_a_chevron() {
        if Font::system(400).is_none() {
            return;
        }
        let theme = Theme::light();
        let bar = Bar {
            menus: titles(&["Application", "File", "Edit", "Format", "View", "Window"]),
            ..bar()
        };
        let layout = bar.layout(Rect::new(0.0, 0.0, 260.0, 28.0), &theme);
        let overflow = layout
            .parts
            .iter()
            .find_map(|(part, rect)| match part {
                Part::Overflow(first) => Some((*first, *rect)),
                _ => None,
            })
            .expect("a chevron");
        assert!(overflow.1.right() <= 260.0);
        assert!(layout.rect_of(Part::Menu(overflow.0)).is_none());
    }

    #[test]
    fn a_strip_has_no_lights_and_no_title() {
        let theme = Theme::light();
        let strip = Bar {
            menus: titles(&["App", "File"]),
            ..Bar::default()
        };
        let layout = strip.layout(Rect::new(0.0, 0.0, 400.0, 24.0), &theme);
        assert!(layout.parts.iter().all(|(part, _)| !part.is_light()));
        assert!(layout.title.is_none());
    }

    #[test]
    fn painting_fills_the_whole_bar() {
        let theme = Theme::light();
        let bar = bar();
        let (width, height) = (200, 28);
        let mut pixels = vec![0u8; width * height * 4];
        let mut canvas = Canvas::new(&mut pixels, width, height, width * 4, 1.0);
        let layout = bar.layout(Rect::new(0.0, 0.0, 200.0, 28.0), &theme);
        bar.paint(&mut canvas, &layout, &theme);
        assert!(pixels.chunks(4).all(|texel| texel[3] == 255));
    }

    #[test]
    fn macos_traffic_light_geometry_colors_inactive_state_and_diagonal_zoom_glyph() {
        for dark in [false, true] {
            let theme = Theme::for_appearance(dark);
            assert_eq!(theme.light_diameter, 12.0);
            assert_eq!(theme.light_pitch, 20.0);
            assert_eq!(theme.light_inset, 14.0);
            assert_eq!(theme.close, Color::rgb(0xFF, 0x5F, 0x57));
            assert_eq!(theme.minimize, Color::rgb(0xFE, 0xBC, 0x2E));
            assert_eq!(theme.zoom, Color::rgb(0x28, 0xC8, 0x40));

            // Render at 2x Retina scale so physical pixels are 400x56.
            let scale = 2.0f32;
            let (pw, ph) = (400usize, 56usize);
            let bounds = Rect::new(0.0, 0.0, 200.0, 28.0);
            let sample = |pixels: &[u8], pt_x: f32, pt_y: f32| -> [u8; 4] {
                let x = (pt_x * scale).floor() as usize;
                let y = (pt_y * scale).floor() as usize;
                let at = (y * pw + x) * 4;
                [pixels[at], pixels[at + 1], pixels[at + 2], pixels[at + 3]]
            };

            // Active bar shows saturated traffic lights at their centers.
            let active_bar = bar();
            let layout = active_bar.layout(bounds, &theme);
            let mut active_px = vec![0u8; pw * ph * 4];
            let mut canvas = Canvas::new(&mut active_px, pw, ph, pw * 4, scale);
            active_bar.paint(&mut canvas, &layout, &theme);
            let close_px = sample(&active_px, theme.light_inset, 14.0);
            assert!(close_px[2] > 230 && close_px[1] < 120, "close red: {close_px:?}");
            let zoom_center_x = theme.light_inset + 2.0 * theme.light_pitch;
            let zoom_px = sample(&active_px, zoom_center_x, 14.0);
            assert!(zoom_px[1] > 180 && zoom_px[2] < 80, "zoom green: {zoom_px:?}");

            // Inactive bar desaturates all three traffic lights to neutral gray.
            let inactive_bar = Bar {
                active: false,
                ..bar()
            };
            let mut inactive_px = vec![0u8; pw * ph * 4];
            let mut canvas = Canvas::new(&mut inactive_px, pw, ph, pw * 4, scale);
            inactive_bar.paint(&mut canvas, &layout, &theme);
            let inactive_close = sample(&inactive_px, theme.light_inset, 14.0);
            let spread = inactive_close[0]
                .max(inactive_close[1])
                .max(inactive_close[2])
                - inactive_close[0]
                    .min(inactive_close[1])
                    .min(inactive_close[2]);
            assert!(
                spread <= 8,
                "inactive close light must be desaturated gray, got {inactive_close:?}"
            );

            // Hovering over the traffic-light group draws diagonal opposing arrows (`⤢`)
            // on the zoom button (top-left & bottom-right darkened), NOT a `+` cross
            // through the dead center.
            let hover_bar = Bar {
                hover: Some(Part::Zoom),
                ..bar()
            };
            let mut hover_px = vec![0u8; pw * ph * 4];
            let mut canvas = Canvas::new(&mut hover_px, pw, ph, pw * 4, scale);
            hover_bar.paint(&mut canvas, &layout, &theme);
            let diag_tl = sample(&hover_px, zoom_center_x - 2.0, 14.0 - 2.0);
            let diag_br = sample(&hover_px, zoom_center_x + 2.0, 14.0 + 2.0);
            let off_diag_tr = sample(&hover_px, zoom_center_x + 2.5, 14.0 - 2.5);
            assert!(
                diag_tl[1] < zoom_px[1] - 25 && diag_br[1] < zoom_px[1] - 25,
                "diagonal arrows must darken top-left ({diag_tl:?}) and bottom-right ({diag_br:?}) vs fill ({zoom_px:?})"
            );
            assert!(
                off_diag_tr[1] > diag_tl[1] + 20,
                "opposite diagonal ({off_diag_tr:?}) stays green"
            );
        }
    }
}
