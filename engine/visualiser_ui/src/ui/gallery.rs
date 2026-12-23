//! A style gallery: every palette colour, tone, series colour and widget the workbench uses,
//! dark and light side by side, so the theme can be tuned in one place and snapshot-tested.

use egui::{Color32, CornerRadius, Frame, Margin, Sense, Stroke, Theme, Ui, Vec2, vec2};

use crate::app::GALLERY_SHORTCUT;

use super::chrome::{chip, page_tabs, section_header, tab, tone_chip, toolbar_group};
use super::material::{checkbox, filled_button, icon_button, tone_button};
use super::panels::{
    Split, foldable_panel, main_area, padded, panel, panel_body, panel_stack, title_bar,
};
use super::theme::{
    self, Palette, Tone, ViewportPalette, icon_text, icons, progress_bar, slider, tone_label,
};
use super::toast::Toast;

/// The interactive state behind the gallery's sample widgets.
#[derive(Clone, Debug)]
pub struct StyleGallery {
    checked: bool,
    unchecked: bool,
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
            unchecked: false,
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
    /// What the window's state is kept under in the `Context`, while it is open. There, the button
    /// of any page and the host that draws the window share it.
    fn window_id() -> egui::Id {
        egui::Id::unique("workbench:style_gallery")
    }

    /// Opens the floating style gallery window, or closes it.
    pub fn toggle(ctx: &egui::Context) {
        ctx.data_mut(|data| {
            if data.remove_temp::<Self>(Self::window_id()).is_none() {
                data.insert_temp(Self::window_id(), Self::default());
            }
        });
        ctx.request_repaint();
    }

    pub fn is_open(ctx: &egui::Context) -> bool {
        ctx.data(|data| data.get_temp::<Self>(Self::window_id())).is_some()
    }

    /// Draws the style gallery window while it is open, and toggles it on [`GALLERY_SHORTCUT`]. The
    /// host of the pages calls this once per frame.
    pub fn window_ui(ctx: &egui::Context) {
        if ctx.input_mut(|i| i.consume_shortcut(&GALLERY_SHORTCUT)) {
            Self::toggle(ctx);
        }
        let id = Self::window_id();
        let Some(mut gallery) = ctx.data(|data| data.get_temp::<Self>(id)) else {
            return;
        };
        let mut open = true;
        egui::Window::new("Style gallery")
            .open(&mut open)
            .default_size([960.0, 720.0])
            .vscroll(true)
            .show(ctx, |ui| gallery.ui(ui));
        ctx.data_mut(|data| {
            if open {
                data.insert_temp(id, gallery);
            } else {
                data.remove_temp::<Self>(id);
            }
        });
    }

    /// The button that opens and closes the window, for the right end of a page's view bar.
    pub fn button(ui: &mut Ui) -> egui::Response {
        let is_open = Self::is_open(ui.ctx());
        let shortcut = ui.ctx().format_shortcut(&GALLERY_SHORTCUT);
        let response = ui
            .add(icon_button(icons::ICON_PALETTE).selected(is_open))
            .on_hover_text(format!("Style gallery: every colour and control ({shortcut})"));
        let enabled = ui.is_enabled();
        response.widget_info(|| {
            egui::WidgetInfo::selected(egui::Role::Button, enabled, is_open, "Style gallery")
        });
        if response.clicked() {
            Self::toggle(ui.ctx());
        }
        response
    }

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
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                padded(ui, |ui| ui.heading(match theme {
                    Theme::Dark => "Dark",
                    Theme::Light => "Light",
                }));
                palette_panel(ui, pal);
                colours_panel(ui);
                text_panel(ui);
                self.controls_panel(ui);
                self.chrome_panel(ui);
                layout_panel(ui);
            });
    }

    fn controls_panel(&mut self, ui: &mut Ui) {
        panel(ui, "Controls", |ui| {
            ui.horizontal_wrapped(|ui| {
                let _ = ui.add(filled_button(icon_text(icons::ICON_PLAY_ARROW, "Main")));
                let _ = ui.button(icon_text(icons::ICON_SKIP_NEXT, "Button"));
                let _ = tone_button(ui, Tone::Pass, icon_text(icons::ICON_PLAY_ARROW, "Start"));
                let _ = tone_button(ui, Tone::Warn, icon_text(icons::ICON_PAUSE, "Pause"));
                ui.add_enabled(false, egui::Button::new("Disabled"));
                let _ = ui.small_button(icon_text(icons::ICON_CLOSE, "Small"));
                let _ = ui.add(icon_button(icons::ICON_SEARCH)).on_hover_text("Icon button");
            });
            ui.horizontal_wrapped(|ui| {
                checkbox(ui, &mut self.checked, "Checkbox");
                checkbox(ui, &mut self.unchecked, "Unchecked");
                ui.radio_value(&mut self.radio, 0, "Radio A");
                ui.radio_value(&mut self.radio, 1, "Radio B");
                let _ = ui.selectable_label(true, "Selected");
                let _ = ui.selectable_label(false, "Selectable");
            });
            ui.horizontal(|ui| {
                ui.add(slider(&mut self.slider, 0.0..=1.0).text("Slider"));
                // On a selected row, as in the layers panel, the fill must still show.
                Frame::new()
                    .fill(Palette::of_ui(ui).selection)
                    .corner_radius(3)
                    .inner_margin(Margin::symmetric(5, 2))
                    .show(ui, |ui| {
                        ui.add(slider(&mut self.slider, 0.0..=1.0).text("On a selection"));
                    });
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
            ui.hyperlink_to("Hyperlink", "https://github.com/emilk/egui");
        });
    }

    fn chrome_panel(&mut self, ui: &mut Ui) {
        panel(ui, "Chrome", |ui| {
            page_tabs(ui, |ui| {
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
                tone_chip(ui, Tone::Warn, "Outdated");
                tone_chip(ui, Tone::Pass, "Solved");
            });
            Toast::new(Tone::Fail, "Board not opened", "report.txt: this is not a Gerber file").ui(ui);
        });
    }
}

/// A small page: panels beside and below each other.
fn layout_panel(ui: &mut Ui) {
    panel(ui, "Splits and Panels", |ui| {
        let size = vec2(ui.available_width(), 230.0);
        ui.allocate_ui(size, |ui| {
            ui.set_min_size(size);
            Split::left("gallery:left").default_size(200.0).min_size(120.0).show(ui, |ui| {
                panel_stack(ui, "gallery:panels", |ui| {
                    panel(ui, "Panel", |ui| {
                        ui.strong("Group");
                        ui.label("Drag its edge to resize.");
                        ui.separator();
                        ui.label("Split within a group");
                    });
                    foldable_panel(ui, "gallery:fold", "Foldable panel", false, |ui| {
                        ui.label("Contents");
                    });
                });
            });
            let bottom = Split::bottom("gallery:bottom").default_size(90.0).min_size(60.0);
            bottom.leave(60.0).show(ui, |ui| panel(ui, "Bottom", |ui| ui.label("Such as a table")));
            main_area(ui, |ui| {
                title_bar(ui, "Main area", |ui| tone_chip(ui, Tone::Pass, "Solved"));
                panel_body(ui, |ui| ui.label("Such as a plot"));
            });
        });
    });
}

/// Every [`Palette`] role as a named swatch.
fn palette_panel(ui: &mut Ui, pal: &Palette) {
    let roles = [
        ("panel", pal.panel),
        ("title_bar", pal.title_bar),
        ("window", pal.window),
        ("well", pal.well),
        ("stripe", pal.stripe),
        ("surface", pal.surface),
        ("surface_hover", pal.surface_hover),
        ("surface_active", pal.surface_active),
        ("border", pal.border),
        ("border_strong", pal.border_strong),
        ("outline", pal.outline),
        ("text", pal.text),
        ("text_strong", pal.text_strong),
        ("text_muted", pal.text_muted),
        ("accent", pal.accent),
        ("on_accent", pal.on_accent),
        ("selection", pal.selection),
        ("pass", pal.pass),
        ("fail", pal.fail),
        ("warn", pal.warn),
        ("plot_grid", pal.plot_grid),
        ("plot_axis", pal.plot_axis),
    ];
    panel(ui, "Palette", |ui| {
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
fn colours_panel(ui: &mut Ui) {
    let dark = ui.visuals().dark_mode;
    let border = Palette::of(dark).border_strong;
    panel(ui, "Tones, series and viewport", |ui| {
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
        // The viewport palette of this mode, on its own scene background.
        let vp = ViewportPalette::of(dark);
        let rgb = |c: [f32; 4]| {
            let [r, g, b, _] = c.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
            Color32::from_rgb(r, g, b)
        };
        Frame::new()
            .fill(vp.canvas())
            .corner_radius(4)
            .inner_margin(Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for color in [
                        vp.text,
                        vp.text_muted,
                        vp.axis_x,
                        vp.axis_y,
                        vp.axis_z,
                        vp.highlight,
                        vp.source,
                        vp.pec,
                        vp.lumped,
                        vp.ntff,
                        vp.pml,
                    ] {
                        swatch(ui, color, vp.plate_border);
                    }
                    for id in 0..8 {
                        swatch(ui, vp.probe(id), vp.plate_border);
                    }
                    for color in [
                        vp.slice_neutral,
                        vp.slice_material_low,
                        vp.slice_material_high,
                        vp.slice_border,
                    ] {
                        swatch(ui, rgb(color), vp.plate_border);
                    }
                    Frame::new()
                        .fill(vp.plate)
                        .stroke(Stroke::new(1.0, vp.plate_border))
                        .corner_radius(3)
                        .inner_margin(Margin::symmetric(4, 1))
                        .show(ui, |ui| {
                            ui.label(egui::RichText::new("plate").small().color(vp.text));
                        });
                });
            });
    });
}

/// Each text style, the text colours and an inline icon.
fn text_panel(ui: &mut Ui) {
    panel(ui, "Text", |ui| {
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
