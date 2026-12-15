//! The workbench look: one [`Palette`] per light/dark mode, the egui [`Style`] built from it,
//! and one [`ViewportPalette`] per mode for the 3D scene, its shaders and the HUD over it.
//!
//! Hosts call [`install`] once on their `egui::Context`. Widgets then pick colours by role
//! (`Palette::of_ui(ui).text_muted`, [`Tone::Pass`], [`series`]) and never by RGB.

use std::sync::Arc;

use egui::{
    Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Margin, ProgressBar,
    Response, RichText, Shadow, Stroke, Style, TextStyle, Theme, ThemePreference, Ui, Visuals,
    style::HandleShape, vec2,
};

/// Corner radius of buttons, fields, progress bars and other widgets.
pub const WIDGET_RADIUS: u8 = 4;

/// Colours for one light/dark mode, named by what they are for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Palette {
    /// Behind the docks and panels.
    pub panel: Color32,
    /// Floating windows, menus and popups.
    pub window: Color32,
    /// Text fields, plot backgrounds and other recessed wells.
    pub well: Color32,
    /// Alternating table rows.
    pub stripe: Color32,
    /// Buttons, checkboxes and cards at rest.
    pub surface: Color32,
    pub surface_hover: Color32,
    pub surface_active: Color32,
    /// Separators and card outlines.
    pub border: Color32,
    /// Outlines that must stand out: hovered widgets, the viewport frame.
    pub border_strong: Color32,
    pub text: Color32,
    pub text_strong: Color32,
    /// Secondary labels, units, hints.
    pub text_muted: Color32,
    /// Selected, focused or running: the one colour that means "this one".
    pub accent: Color32,
    /// Background behind a selection.
    pub selection: Color32,
    pub pass: Color32,
    pub fail: Color32,
    pub warn: Color32,
    /// Plot gridlines and rings.
    pub plot_grid: Color32,
    /// Plot axes and outer rings.
    pub plot_axis: Color32,
}

impl Palette {
    pub const DARK: Palette = Palette {
        panel: Color32::from_rgb(24, 26, 32),
        window: Color32::from_rgb(30, 33, 40),
        well: Color32::from_rgb(16, 18, 23),
        stripe: Color32::from_rgb(29, 32, 39),
        surface: Color32::from_rgb(40, 44, 54),
        surface_hover: Color32::from_rgb(50, 55, 68),
        surface_active: Color32::from_rgb(60, 67, 82),
        border: Color32::from_rgb(46, 51, 62),
        border_strong: Color32::from_rgb(72, 80, 96),
        text: Color32::from_rgb(208, 214, 225),
        text_strong: Color32::from_rgb(242, 245, 250),
        text_muted: Color32::from_rgb(138, 147, 163),
        accent: Color32::from_rgb(100, 170, 255),
        selection: Color32::from_rgb(38, 74, 122),
        pass: Color32::from_rgb(65, 200, 95),
        fail: Color32::from_rgb(235, 80, 80),
        warn: Color32::from_rgb(220, 170, 55),
        plot_grid: Color32::from_rgba_unmultiplied_const(120, 132, 154, 70),
        plot_axis: Color32::from_rgba_unmultiplied_const(150, 164, 190, 115),
    };

    pub const LIGHT: Palette = Palette {
        panel: Color32::from_rgb(244, 245, 248),
        window: Color32::from_rgb(255, 255, 255),
        well: Color32::from_rgb(236, 239, 244),
        stripe: Color32::from_rgb(236, 238, 242),
        surface: Color32::from_rgb(228, 231, 237),
        surface_hover: Color32::from_rgb(216, 221, 229),
        surface_active: Color32::from_rgb(200, 207, 219),
        border: Color32::from_rgb(214, 218, 226),
        border_strong: Color32::from_rgb(176, 183, 196),
        text: Color32::from_rgb(42, 47, 58),
        text_strong: Color32::from_rgb(12, 15, 22),
        text_muted: Color32::from_rgb(100, 108, 122),
        accent: Color32::from_rgb(30, 100, 200),
        selection: Color32::from_rgb(200, 220, 248),
        pass: Color32::from_rgb(25, 135, 55),
        fail: Color32::from_rgb(190, 40, 40),
        warn: Color32::from_rgb(165, 110, 0),
        plot_grid: Color32::from_rgba_unmultiplied_const(90, 100, 120, 55),
        plot_axis: Color32::from_rgba_unmultiplied_const(70, 80, 100, 120),
    };

    pub fn of(dark_mode: bool) -> &'static Palette {
        if dark_mode { &Self::DARK } else { &Self::LIGHT }
    }

    /// The palette for the current light/dark visuals of `ui`.
    pub fn of_ui(ui: &Ui) -> &'static Palette {
        Self::of(ui.visuals().dark_mode)
    }
}

/// Installs the workbench fonts and the style for both light and dark mode. Call once per
/// `egui::Context`; switching theme afterwards (`ctx.set_theme`) keeps the workbench look.
pub fn install(ctx: &egui::Context) {
    ctx.set_fonts(fonts());
    ctx.set_style_of(Theme::Dark, style(Theme::Dark));
    ctx.set_style_of(Theme::Light, style(Theme::Light));
}

/// Inter for UI text and JetBrains Mono for numbers and code, both under the SIL Open Font
/// License (see `assets/fonts/*-OFL.txt`).
const INTER: &[u8] = include_bytes!("../../assets/fonts/Inter-Regular.ttf");
const JETBRAINS_MONO: &[u8] = include_bytes!("../../assets/fonts/JetBrainsMono-Regular.ttf");

/// egui's default fonts with Inter and JetBrains Mono in front, and the Material Symbols icon
/// font straight after Inter, so an [`icons`] codepoint draws inside any proportional text.
/// egui's own fonts stay as fallbacks for emoji and scripts the two fonts lack.
pub fn fonts() -> FontDefinitions {
    let mut defs = FontDefinitions::default();
    defs.font_data
        .insert("Inter".into(), Arc::new(FontData::from_static(INTER)));
    defs.font_data.insert(
        "JetBrainsMono".into(),
        Arc::new(FontData::from_static(JETBRAINS_MONO)),
    );

    let icons = egui_material_icons::font_insert();
    defs.font_data
        .insert(icons.name.clone(), Arc::new(icons.data));
    // Named families that `MaterialIcon::rich_text` asks for.
    for family in icons.families {
        if matches!(family.family, FontFamily::Name(_)) {
            defs.families
                .entry(family.family)
                .or_default()
                .insert(0, icons.name.clone());
        }
    }

    let proportional = defs.families.entry(FontFamily::Proportional).or_default();
    proportional.splice(0..0, ["Inter".to_owned(), icons.name]);
    let monospace = defs.families.entry(FontFamily::Monospace).or_default();
    monospace.insert(0, "JetBrainsMono".to_owned());
    defs
}

/// Material Symbols icons. Use one alone (`ui.button(icons::ICON_PLAY_ARROW)`) or before a
/// label with [`icon_text`].
pub use egui_material_icons::{MaterialIcon, icons};

/// `icon` followed by `label`, as one string for buttons and labels.
///
/// When `label` is empty, returns just the icon codepoint without trailing spaces so icon-only
/// buttons stay centered and square.
pub fn icon_text(icon: egui_material_icons::MaterialIcon, label: impl AsRef<str>) -> String {
    let label = label.as_ref();
    if label.is_empty() {
        icon.codepoint.to_string()
    } else {
        format!("{}  {label}", icon.codepoint)
    }
}

/// A progress bar with the same corners as the buttons. egui rounds progress bars into pills
/// unless given a radius, because the style has no setting for them.
///
/// With a radius set, `.animate(true)` still pulses the fill but drops egui's spinner arc.
pub fn progress_bar(progress: f32) -> ProgressBar {
    ProgressBar::new(progress).corner_radius(WIDGET_RADIUS)
}

/// A slider whose filled track is the accent colour; use it instead of `egui::Slider::new`.
///
/// egui fills sliders with the selection colour, which is also the background of selected
/// rows, tabs and toggles, so a plain slider on a selected row loses its fill. The accent
/// stands out on every surface. Progress bars keep the selection fill, because egui draws
/// their text in the accent colour.
pub fn slider<'a, Num: egui::emath::Numeric>(
    value: &'a mut Num,
    range: std::ops::RangeInclusive<Num>,
) -> AccentSlider<'a> {
    AccentSlider(egui::Slider::new(value, range))
}

/// An `egui::Slider` drawn with an accent fill; made by [`slider`]. The common builder methods
/// are forwarded; reach the rest with [`AccentSlider::map`].
#[must_use = "add it to a Ui with `ui.add(...)`"]
pub struct AccentSlider<'a>(egui::Slider<'a>);

impl<'a> AccentSlider<'a> {
    /// Applies any other `egui::Slider` builder method.
    pub fn map(self, f: impl FnOnce(egui::Slider<'a>) -> egui::Slider<'a>) -> Self {
        Self(f(self.0))
    }

    pub fn text(self, text: impl Into<egui::WidgetText>) -> Self {
        self.map(|s| s.text(text))
    }

    pub fn show_value(self, show_value: bool) -> Self {
        self.map(|s| s.show_value(show_value))
    }

    pub fn clamping(self, clamping: egui::SliderClamping) -> Self {
        self.map(|s| s.clamping(clamping))
    }

    pub fn logarithmic(self, logarithmic: bool) -> Self {
        self.map(|s| s.logarithmic(logarithmic))
    }

    pub fn step_by(self, step: f64) -> Self {
        self.map(|s| s.step_by(step))
    }

    pub fn fixed_decimals(self, num_decimals: usize) -> Self {
        self.map(|s| s.fixed_decimals(num_decimals))
    }

    pub fn max_decimals(self, max_decimals: usize) -> Self {
        self.map(|s| s.max_decimals(max_decimals))
    }

    pub fn prefix(self, prefix: impl egui::IntoAtoms<'a>) -> Self {
        self.map(|s| s.prefix(prefix))
    }

    pub fn suffix(self, suffix: impl egui::IntoAtoms<'a>) -> Self {
        self.map(|s| s.suffix(suffix))
    }
}

impl egui::Widget for AccentSlider<'_> {
    fn ui(self, ui: &mut Ui) -> Response {
        // egui reads the fill from the selection colour while it paints, so swap it for this one
        // widget and put it back.
        let accent = Palette::of_ui(ui).accent;
        let selection = std::mem::replace(&mut ui.visuals_mut().selection.bg_fill, accent);
        let response = ui.add(self.0);
        ui.visuals_mut().selection.bg_fill = selection;
        response
    }
}

/// Dropdown choosing between following the system theme, light mode and dark mode.
pub fn theme_picker(ui: &mut Ui) -> Response {
    let label = |pref: ThemePreference| match pref {
        ThemePreference::System => icon_text(icons::ICON_BRIGHTNESS_AUTO, "System"),
        ThemePreference::Light => icon_text(icons::ICON_LIGHT_MODE, "Light"),
        ThemePreference::Dark => icon_text(icons::ICON_DARK_MODE, "Dark"),
    };
    let mut pref = ui.ctx().options(|o| o.theme_preference);
    let before = pref;
    let response = egui::ComboBox::from_id_salt("workbench:theme_picker")
        .selected_text(label(pref))
        .width(96.0)
        .show_ui(ui, |ui| {
            for option in [
                ThemePreference::System,
                ThemePreference::Light,
                ThemePreference::Dark,
            ] {
                ui.selectable_value(&mut pref, option, label(option));
            }
        })
        .response
        .on_hover_text("Colour theme");
    if pref != before {
        ui.ctx().set_theme(pref);
    }
    response
}

/// The full egui style for `theme`.
pub fn style(theme: Theme) -> Style {
    let mut style = Style {
        visuals: visuals(theme),
        ..Style::default()
    };

    let spacing = &mut style.spacing;
    spacing.item_spacing = vec2(8.0, 5.0);
    spacing.button_padding = vec2(8.0, 3.0);
    spacing.interact_size.y = 20.0;
    spacing.window_margin = Margin::same(10);
    spacing.menu_margin = Margin::same(6);
    spacing.indent = 16.0;

    style.text_styles = [
        (
            TextStyle::Small,
            FontId::new(10.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(13.0, FontFamily::Proportional)),
        (
            TextStyle::Button,
            FontId::new(13.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Heading,
            FontId::new(17.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(12.0, FontFamily::Monospace),
        ),
    ]
    .into();

    style
}

fn visuals(theme: Theme) -> Visuals {
    let (mut v, p) = match theme {
        Theme::Dark => (Visuals::dark(), &Palette::DARK),
        Theme::Light => (Visuals::light(), &Palette::LIGHT),
    };
    let dark = theme == Theme::Dark;
    let shadow_alpha = if dark { 110 } else { 40 };

    v.panel_fill = p.panel;
    v.window_fill = p.window;
    v.window_stroke = Stroke::new(1.0, p.border);
    v.extreme_bg_color = p.well;
    v.faint_bg_color = p.stripe;
    v.code_bg_color = p.surface;
    v.hyperlink_color = p.accent;
    v.warn_fg_color = p.warn;
    v.error_fg_color = p.fail;
    v.weak_text_color = Some(p.text_muted);

    v.selection.bg_fill = p.selection;
    v.selection.stroke = Stroke::new(1.0, p.accent);

    v.window_corner_radius = CornerRadius::same(8);
    v.menu_corner_radius = CornerRadius::same(6);
    v.window_shadow = Shadow {
        offset: [0, 6],
        blur: 18,
        spread: 0,
        color: Color32::from_black_alpha(shadow_alpha),
    };
    v.popup_shadow = Shadow {
        offset: [0, 3],
        blur: 10,
        spread: 0,
        color: Color32::from_black_alpha(shadow_alpha),
    };

    v.slider_trailing_fill = true;
    v.handle_shape = HandleShape::Circle;
    v.collapsing_header_frame = true;

    let radius = CornerRadius::same(WIDGET_RADIUS);
    let w = &mut v.widgets;
    // Labels, separators, frames: text colour and the hairline used for separators.
    w.noninteractive.bg_fill = p.panel;
    w.noninteractive.weak_bg_fill = p.panel;
    w.noninteractive.bg_stroke = Stroke::new(1.0, p.border);
    w.noninteractive.fg_stroke = Stroke::new(1.0, p.text);
    w.noninteractive.corner_radius = radius;

    w.inactive.bg_fill = p.surface;
    w.inactive.weak_bg_fill = p.surface;
    w.inactive.bg_stroke = Stroke::NONE;
    w.inactive.fg_stroke = Stroke::new(1.0, p.text);
    w.inactive.corner_radius = radius;

    w.hovered.bg_fill = p.surface_hover;
    w.hovered.weak_bg_fill = p.surface_hover;
    w.hovered.bg_stroke = Stroke::new(1.0, p.border_strong);
    w.hovered.fg_stroke = Stroke::new(1.5, p.text_strong);
    w.hovered.corner_radius = radius;
    w.hovered.expansion = 0.0;

    w.active.bg_fill = p.surface_active;
    w.active.weak_bg_fill = p.surface_active;
    w.active.bg_stroke = Stroke::new(1.0, p.accent);
    w.active.fg_stroke = Stroke::new(1.5, p.text_strong);
    w.active.corner_radius = radius;
    w.active.expansion = 0.0;

    w.open.bg_fill = p.window;
    w.open.weak_bg_fill = p.surface_hover;
    w.open.bg_stroke = Stroke::new(1.0, p.border_strong);
    w.open.fg_stroke = Stroke::new(1.0, p.text_strong);
    w.open.corner_radius = radius;

    v
}

/// Colour `i` of the categorical palette for data series in plots, readable on the plot
/// background of the current mode. Wraps after eight.
pub fn series(i: usize, dark_mode: bool) -> Color32 {
    const DARK: [Color32; 8] = [
        Color32::from_rgb(0, 210, 255),   // cyan
        Color32::from_rgb(255, 165, 64),  // amber
        Color32::from_rgb(80, 230, 130),  // green
        Color32::from_rgb(235, 110, 250), // magenta
        Color32::from_rgb(250, 225, 90),  // yellow
        Color32::from_rgb(255, 100, 100), // coral
        Color32::from_rgb(150, 160, 255), // periwinkle
        Color32::from_rgb(100, 221, 190), // seafoam
    ];
    const LIGHT: [Color32; 8] = [
        Color32::from_rgb(0, 130, 190),
        Color32::from_rgb(205, 105, 0),
        Color32::from_rgb(20, 145, 70),
        Color32::from_rgb(170, 50, 190),
        Color32::from_rgb(160, 130, 0),
        Color32::from_rgb(205, 50, 50),
        Color32::from_rgb(80, 90, 210),
        Color32::from_rgb(0, 140, 120),
    ];
    let set = if dark_mode { &DARK } else { &LIGHT };
    set[i % set.len()]
}

/// `color` with its alpha replaced by `alpha`.
pub fn with_alpha(color: Color32, alpha: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), alpha)
}

/// `color`, darkened in light mode so a colour picked for a dark background (a gizmo or
/// material colour) still reads as text on a light panel.
pub fn legible(ui: &Ui, color: Color32) -> Color32 {
    if ui.visuals().dark_mode {
        color
    } else {
        color.lerp_to_gamma(Color32::BLACK, 0.45)
    }
}

/// Colours for the 3D viewport and everything drawn over it: the scene background, the
/// shaders' neutral and accent colours, the egui HUD (text plates, axis triad, colour bars) and
/// the setup overlay elements. One per light/dark mode, like [`Palette`].
///
/// The scene renders to an `Unorm` target, so `[f32; 4]` colours are display values, not linear.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportPalette {
    /// Behind the 3D scene, and the neutral (zero) colour of the volume's diverging colour map.
    pub background: [f32; 4],
    /// Zero-field colour of the 2D slice.
    pub slice_neutral: [f32; 4],
    /// Low and high ends of the slice's material (eps_r, mu_r, sigma) ramp.
    pub slice_material_low: [f32; 4],
    pub slice_material_high: [f32; 4],
    /// The thin frame around the slice plane.
    pub slice_border: [f32; 4],
    /// Translucent plate behind text, colour bars and the axis triad.
    pub plate: Color32,
    pub plate_border: Color32,
    pub text: Color32,
    pub text_muted: Color32,
    /// Outline around colour bars.
    pub colorbar_frame: Color32,
    /// Reference rings and other guide lines in 3D.
    pub guide: Color32,
    pub axis_x: Color32,
    pub axis_y: Color32,
    pub axis_z: Color32,
    /// The overlay element the user picked.
    pub highlight: Color32,
    pub source: Color32,
    pub pec: Color32,
    pub lumped: Color32,
    pub ntff: Color32,
    pub pml: Color32,
    probes: [Color32; 8],
    /// Whether gizmo colours, picked for a dark scene, are darkened by [`Self::ink`].
    darken_ink: bool,
}

impl ViewportPalette {
    pub const DARK: ViewportPalette = ViewportPalette {
        background: [0.02, 0.03, 0.06, 1.0],
        slice_neutral: [0.06, 0.08, 0.13, 1.0],
        slice_material_low: [0.08, 0.10, 0.15, 1.0],
        slice_material_high: [0.25, 0.80, 0.95, 1.0],
        slice_border: [0.55, 0.85, 1.0, 1.0],
        plate: Color32::from_rgba_unmultiplied_const(12, 15, 22, 190),
        plate_border: Color32::from_rgba_unmultiplied_const(110, 125, 150, 90),
        text: Color32::from_rgb(225, 232, 246),
        text_muted: Color32::from_rgb(180, 190, 210),
        colorbar_frame: Color32::from_rgb(130, 140, 160),
        guide: Color32::from_rgba_unmultiplied_const(150, 165, 195, 75),
        axis_x: Color32::from_rgb(245, 92, 92),
        axis_y: Color32::from_rgb(92, 232, 125),
        axis_z: Color32::from_rgb(92, 168, 255),
        highlight: Color32::from_rgb(255, 255, 110),
        source: Color32::from_rgb(255, 92, 128),
        pec: Color32::from_rgb(165, 215, 255),
        lumped: Color32::from_rgb(255, 196, 64),
        ntff: Color32::from_rgb(0, 229, 255),
        pml: Color32::from_rgb(160, 130, 220),
        probes: [
            Color32::from_rgb(0, 229, 255),   // cyan
            Color32::from_rgb(80, 250, 123),  // mint green
            Color32::from_rgb(255, 184, 108), // peach/amber
            Color32::from_rgb(189, 147, 249), // lavender
            Color32::from_rgb(241, 250, 140), // soft yellow
            Color32::from_rgb(139, 233, 253), // sky
            Color32::from_rgb(255, 121, 198), // pink
            Color32::from_rgb(100, 221, 160), // seafoam
        ],
        darken_ink: false,
    };

    pub const LIGHT: ViewportPalette = ViewportPalette {
        background: [0.925, 0.937, 0.957, 1.0],
        slice_neutral: [0.80, 0.83, 0.88, 1.0],
        slice_material_low: [0.85, 0.87, 0.91, 1.0],
        slice_material_high: [0.0, 0.45, 0.70, 1.0],
        slice_border: [0.10, 0.45, 0.85, 1.0],
        plate: Color32::from_rgba_unmultiplied_const(255, 255, 255, 215),
        plate_border: Color32::from_rgba_unmultiplied_const(60, 70, 90, 70),
        text: Color32::from_rgb(25, 30, 40),
        text_muted: Color32::from_rgb(70, 78, 92),
        colorbar_frame: Color32::from_rgb(90, 100, 115),
        guide: Color32::from_rgba_unmultiplied_const(60, 75, 100, 90),
        axis_x: Color32::from_rgb(205, 45, 45),
        axis_y: Color32::from_rgb(25, 150, 60),
        axis_z: Color32::from_rgb(35, 100, 210),
        highlight: Color32::from_rgb(245, 120, 0),
        source: Color32::from_rgb(215, 30, 85),
        pec: Color32::from_rgb(40, 110, 200),
        lumped: Color32::from_rgb(165, 110, 0),
        ntff: Color32::from_rgb(0, 150, 180),
        pml: Color32::from_rgb(115, 75, 195),
        probes: [
            Color32::from_rgb(0, 150, 185),
            Color32::from_rgb(20, 160, 70),
            Color32::from_rgb(210, 110, 20),
            Color32::from_rgb(125, 80, 210),
            Color32::from_rgb(150, 150, 0),
            Color32::from_rgb(0, 130, 200),
            Color32::from_rgb(205, 50, 140),
            Color32::from_rgb(0, 150, 110),
        ],
        darken_ink: true,
    };

    pub fn of(dark_mode: bool) -> &'static ViewportPalette {
        if dark_mode { &Self::DARK } else { &Self::LIGHT }
    }

    /// The viewport palette for the current light/dark visuals of `ui`.
    pub fn of_ui(ui: &Ui) -> &'static ViewportPalette {
        Self::of(ui.visuals().dark_mode)
    }

    /// The scene background as an egui colour, for empty viewers and swatches.
    pub fn canvas(&self) -> Color32 {
        let [r, g, b, _] = self
            .background
            .map(|c| (c.clamp(0.0, 1.0) * 255.0).round() as u8);
        Color32::from_rgb(r, g, b)
    }

    /// Colour of probe `id`, stable across the viewport and the overlay inspector.
    pub fn probe(&self, id: usize) -> Color32 {
        self.probes[id % self.probes.len()]
    }

    /// A gizmo colour (display RGBA in `0..1`, picked for a dark scene) made readable on this
    /// background: unchanged on dark, darkened on light. Alpha is kept.
    pub fn ink(&self, rgba: [f32; 4]) -> [f32; 4] {
        if self.darken_ink {
            let [r, g, b, a] = rgba;
            [r * 0.55, g * 0.55, b * 0.55, a]
        } else {
            rgba
        }
    }
}

/// Semantic colour of a status: what it means, not which RGB it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Pass,
    Fail,
    /// Pending, queued, unapplied or otherwise needing attention.
    Warn,
    /// Running, selected or in focus.
    Active,
    Neutral,
}

impl Tone {
    pub fn color(self, dark_mode: bool) -> Color32 {
        let p = Palette::of(dark_mode);
        match self {
            Tone::Pass => p.pass,
            Tone::Fail => p.fail,
            Tone::Warn => p.warn,
            Tone::Active => p.accent,
            Tone::Neutral => p.text_muted,
        }
    }

    /// This tone's colour for the current light/dark visuals of `ui`.
    pub fn in_ui(self, ui: &Ui) -> Color32 {
        self.color(ui.visuals().dark_mode)
    }
}

/// `text` coloured by `tone`, for buttons and headers.
pub fn tone_text(ui: &Ui, tone: Tone, text: impl Into<String>) -> RichText {
    RichText::new(text).color(tone.in_ui(ui))
}

/// Bold status label such as a tick and `PASS`.
pub fn tone_label(ui: &mut Ui, tone: Tone, text: impl Into<String>) -> Response {
    let text = tone_text(ui, tone, text).strong();
    ui.label(text)
}

/// Bold button coloured by `tone` (e.g. a green "Run all", an amber "Stop").
pub fn tone_button(ui: &mut Ui, tone: Tone, text: impl Into<String>) -> Response {
    let text = tone_text(ui, tone, text).strong();
    ui.button(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn installed_style_follows_the_theme() {
        let ctx = egui::Context::default();
        install(&ctx);
        for (theme, palette) in [
            (Theme::Dark, &Palette::DARK),
            (Theme::Light, &Palette::LIGHT),
        ] {
            ctx.set_theme(theme);
            let style = ctx.global_style();
            assert_eq!(style.visuals.dark_mode, theme == Theme::Dark);
            assert_eq!(style.visuals.panel_fill, palette.panel);
            assert_eq!(style.visuals.selection.bg_fill, palette.selection);
        }
    }

    #[test]
    fn custom_fonts_lead_their_families() {
        let defs = fonts();
        let proportional = &defs.families[&FontFamily::Proportional];
        assert_eq!(proportional[0], "Inter");
        assert_eq!(proportional[1], egui_material_icons::FONT_FAMILY);
        assert_eq!(defs.families[&FontFamily::Monospace][0], "JetBrainsMono");
        let icon_family = icons::ICON_PLAY_ARROW.font_family();
        assert_eq!(
            defs.families[&icon_family][0],
            egui_material_icons::FONT_FAMILY
        );
    }

    #[test]
    fn icons_lay_out_inside_proportional_text() {
        let ctx = egui::Context::default();
        install(&ctx);
        let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
        out.textures_delta.clear();
        let glyph = icons::ICON_PLAY_ARROW.codepoint.chars().next().unwrap();
        let font = FontId::proportional(13.0);
        assert!(ctx.fonts_mut(|f| f.has_glyph(&font, glyph)));
    }

    /// Inter comes before the icon font, so any Private Use Area glyph of its own would draw
    /// instead of the Material icon at that code point (see `assets/fonts/README.md`).
    #[test]
    fn inter_leaves_the_private_use_area_to_the_icons() {
        let mut defs = FontDefinitions::empty();
        defs.font_data
            .insert("Inter".into(), Arc::new(FontData::from_static(INTER)));
        let inter_only = FontFamily::Name("inter-only".into());
        defs.families
            .insert(inter_only.clone(), vec!["Inter".to_owned()]);
        let ctx = egui::Context::default();
        ctx.set_fonts(defs);
        let mut out = ctx.run_ui(egui::RawInput::default(), |_| {});
        out.textures_delta.clear();

        let font = FontId::new(13.0, inter_only);
        let shadowed: Vec<String> = ('\u{E000}'..='\u{F8FF}')
            .filter(|&c| ctx.fonts_mut(|f| f.has_glyph(&font, c)))
            .map(|c| format!("U+{:04X}", c as u32))
            .collect();
        assert!(shadowed.is_empty(), "Inter maps {shadowed:?}");
        assert!(ctx.fonts_mut(|f| f.has_glyph(&font, 'a')));
    }

    #[test]
    fn tones_come_from_the_palette() {
        assert_eq!(Tone::Active.color(true), Palette::DARK.accent);
        assert_eq!(Tone::Fail.color(false), Palette::LIGHT.fail);
    }
}
