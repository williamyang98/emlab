//! A style gallery: every palette colour, tone, series colour and widget the workbench uses,
//! dark and light side by side, so the theme can be tuned in one place and snapshot-tested.

use egui::{Color32, CornerRadius, Frame, Margin, Sense, Stroke, Theme, Ui, Vec2, vec2};

use super::chrome::{card, chip, section_header, tab, tab_bar, toolbar_group};
use super::theme::{
    self, Palette, Tone, hud, icon_text, icons, progress_bar, tone_button, tone_label,
};

/// The interactive state behind the gallery's sample widgets.
#[derive(Clone, Debug)]
pub struct StyleGallery {
    checked: bool,
    radio: usize,
    slider: f32,
    drag: usize,
    text: String,
    tab: usize,
    segment: usize,
}

impl Default for StyleGallery {
    fn default() -> Self {
        Self {
            checked: true,
            radio: 0,
            slider: 0.4,
            drag: 8,
            text: "Microstrip 50 Ω".to_owned(),
            tab: 0,
            segment: 0,
        }
    }
}

impl StyleGallery {
    /// Draws the gallery twice, dark on the left and light on the right.
    pub fn ui(&mut self, ui: &mut Ui) {
        ui.columns(2, |columns| {
            for (column, theme) in columns.iter_mut().zip([Theme::Dark, Theme::Light]) {
                column.push_id(theme, |ui| self.themed(ui, theme));
            }
        });
    }

    fn themed(&mut self, ui: &mut Ui, theme: Theme) {
        ui.set_style(theme::style(theme));
        let pal = Palette::of(theme == Theme::Dark);
        Frame::new()
            .fill(pal.panel)
            .stroke(Stroke::new(1.0, pal.border))
            .corner_radius(8)
            .inner_margin(Margin::same(12))
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.heading(match theme {
                    Theme::Dark => "Dark",
                    Theme::Light => "Light",
                });
                ui.add_space(6.0);
                palette_card(ui, pal);
                colours_card(ui);
                text_card(ui);
                self.controls_card(ui);
                self.chrome_card(ui);
            });
    }

    fn controls_card(&mut self, ui: &mut Ui) {
        card(ui, Some("Controls"), |ui| {
            ui.horizontal_wrapped(|ui| {
                let _ = ui.button(icon_text(icons::ICON_SKIP_NEXT, "Button"));
                let _ = tone_button(ui, Tone::Pass, icon_text(icons::ICON_PLAY_ARROW, "Start"));
                let _ = tone_button(ui, Tone::Warn, icon_text(icons::ICON_STOP, "Stop"));
                ui.add_enabled(false, egui::Button::new("Disabled"));
                let _ = ui.small_button(icon_text(icons::ICON_CLOSE, "Small"));
            });
            ui.horizontal_wrapped(|ui| {
                ui.checkbox(&mut self.checked, "Checkbox");
                ui.radio_value(&mut self.radio, 0, "Radio A");
                ui.radio_value(&mut self.radio, 1, "Radio B");
                let _ = ui.selectable_label(true, "Selected");
                let _ = ui.selectable_label(false, "Selectable");
            });
            ui.horizontal(|ui| {
                ui.add(egui::Slider::new(&mut self.slider, 0.0..=1.0).text("Slider"));
            });
            ui.horizontal(|ui| {
                let label = ui.label("Drag value");
                ui.add(egui::DragValue::new(&mut self.drag).range(1..=256))
                    .labelled_by(label.id);
                egui::ComboBox::from_label("Combo box")
                    .selected_text("Option")
                    .show_ui(ui, |ui| {
                        let _ = ui.selectable_label(true, "Option");
                    });
            });
            ui.horizontal(|ui| {
                let label = ui.label("Text field");
                ui.add(egui::TextEdit::singleline(&mut self.text).desired_width(180.0))
                    .labelled_by(label.id);
            });
            ui.add(progress_bar(self.slider).text("Step 400 / 1000"));
            egui::CollapsingHeader::new("Collapsing header")
                .id_salt("gallery:collapsing")
                .default_open(true)
                .show(ui, |ui| {
                    ui.label("Contents");
                });
            ui.hyperlink_to("Hyperlink", "https://github.com/emilk/egui");
        });
    }

    fn chrome_card(&mut self, ui: &mut Ui) {
        card(ui, Some("Chrome"), |ui| {
            tab_bar(ui, |ui| {
                for (idx, title) in ["Setup", "Metrics", "Plots"].into_iter().enumerate() {
                    if tab(ui, self.tab == idx, title).clicked() {
                        self.tab = idx;
                    }
                }
            });
            ui.horizontal(|ui| {
                toolbar_group(ui, |ui| {
                    for (idx, label) in ["Iso", "Axis"].into_iter().enumerate() {
                        if ui.selectable_label(self.segment == idx, label).clicked() {
                            self.segment = idx;
                        }
                    }
                });
                toolbar_group(ui, |ui| {
                    let _ = ui.button(icon_text(icons::ICON_SKIP_NEXT, "Step"));
                    let _ = ui.button(icon_text(icons::ICON_RESTART_ALT, "Reset"));
                });
            });
            ui.horizontal(|ui| {
                chip(ui, "128 × 64 × 32");
                chip(ui, "CPML on");
                chip(ui, "Step 400");
            });
        });
    }
}

/// Every [`Palette`] role as a named swatch.
fn palette_card(ui: &mut Ui, pal: &Palette) {
    let roles = [
        ("panel", pal.panel),
        ("window", pal.window),
        ("well", pal.well),
        ("stripe", pal.stripe),
        ("surface", pal.surface),
        ("surface_hover", pal.surface_hover),
        ("surface_active", pal.surface_active),
        ("border", pal.border),
        ("border_strong", pal.border_strong),
        ("text", pal.text),
        ("text_strong", pal.text_strong),
        ("text_muted", pal.text_muted),
        ("accent", pal.accent),
        ("selection", pal.selection),
        ("pass", pal.pass),
        ("fail", pal.fail),
        ("warn", pal.warn),
        ("plot_grid", pal.plot_grid),
        ("plot_axis", pal.plot_axis),
    ];
    card(ui, Some("Palette"), |ui| {
        egui::Grid::new("gallery:palette")
            .num_columns(4)
            .spacing(vec2(10.0, 4.0))
            .show(ui, |ui| {
                for pair in roles.chunks(2) {
                    for &(name, color) in pair {
                        swatch(ui, color, pal.border_strong);
                        ui.monospace(name);
                    }
                    ui.end_row();
                }
            });
    });
}

/// Tones, the plot series and the fixed viewport colours.
fn colours_card(ui: &mut Ui) {
    let dark = ui.visuals().dark_mode;
    let border = Palette::of(dark).border_strong;
    card(ui, Some("Tones, series and HUD"), |ui| {
        ui.horizontal_wrapped(|ui| {
            for (tone, word) in [
                (Tone::Pass, "PASS"),
                (Tone::Fail, "FAIL"),
                (Tone::Warn, "WARN"),
                (Tone::Active, "ACTIVE"),
                (Tone::Neutral, "NEUTRAL"),
            ] {
                tone_label(ui, tone, word);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Series");
            for i in 0..8 {
                swatch(ui, theme::series(i, dark), border);
            }
        });
        // The HUD colours sit on the viewport canvas, whatever the mode.
        Frame::new()
            .fill(hud::CANVAS)
            .corner_radius(4)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for color in [
                        hud::TEXT,
                        hud::TEXT_MUTED,
                        hud::AXIS_X,
                        hud::AXIS_Y,
                        hud::AXIS_Z,
                        hud::HIGHLIGHT,
                        hud::SOURCE,
                        hud::PEC,
                        hud::LUMPED,
                        hud::NTFF,
                        hud::PML,
                    ] {
                        swatch(ui, color, hud::PLATE_BORDER);
                    }
                    for id in 0..8 {
                        swatch(ui, hud::probe(id), hud::PLATE_BORDER);
                    }
                });
            });
    });
}

/// Each text style, the text colours and an inline icon.
fn text_card(ui: &mut Ui) {
    card(ui, Some("Text"), |ui| {
        ui.heading("Heading");
        ui.label("Body text in Inter, 13 px.");
        ui.strong("Strong text");
        ui.weak("Weak text for hints and units");
        ui.small("Small text");
        ui.monospace("Monospace 0.123 ns  S11 = -24.6 dB");
        section_header(ui, "Section header");
        ui.label(icon_text(icons::ICON_SCIENCE, "Icon with a label"));
    });
}

/// A small square of `color`, outlined so pale colours stay visible.
fn swatch(ui: &mut Ui, color: Color32, outline: Color32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(16.0), Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(3), color);
    painter.rect_stroke(
        rect,
        CornerRadius::same(3),
        Stroke::new(1.0, outline),
        egui::StrokeKind::Inside,
    );
}
