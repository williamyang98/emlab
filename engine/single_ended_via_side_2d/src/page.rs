//! Interactive 2D Single-Ended Via Side Cross-Section Designer page (`SingleEndedVia2dPage`),
//! enabled by the `ui` feature.
//!
//! Matches the Impedance Lab 3-column Calculator layout (`Stackup` + schematic via diagram |
//! 2-column `Parameters` with Size & Copper Pour units | `Impedance` readout + `Run`), plus
//! mirrored axisymmetric `Viewer` and `Mesh` tabs.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use visualiser_ui::profiler_panel::SharedProfiler;

use crate::{
    InductanceModel, SingleEndedVia2dConfig, SingleEndedVia2dResults, SingleEndedVia2dRunner,
    ViaLayerKind, ViaStackLayer, config::ViaDielectricLayer,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageTab {
    Calculator,
    Viewer,
    Mesh,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldViewMode {
    Voltage,
    ElectricFieldMag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SizeUnit {
    Mm,
    Mil,
    Um,
}

impl SizeUnit {
    const ALL: [Self; 3] = [Self::Mm, Self::Mil, Self::Um];

    const fn label(self) -> &'static str {
        match self {
            Self::Mm => "mm",
            Self::Mil => "mil",
            Self::Um => "µm",
        }
    }

    const fn meters_per_unit(self) -> f64 {
        match self {
            Self::Mm => 1e-3,
            Self::Mil => 25.4e-6,
            Self::Um => 1e-6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopperPourUnit {
    Oz,
    Um,
    Mil,
}

impl CopperPourUnit {
    const ALL: [Self; 3] = [Self::Oz, Self::Um, Self::Mil];

    const fn label(self) -> &'static str {
        match self {
            Self::Oz => "oz",
            Self::Um => "µm",
            Self::Mil => "mil",
        }
    }

    const fn meters_per_unit(self) -> f64 {
        match self {
            Self::Oz => 0.035e-3,
            Self::Um => 1e-6,
            Self::Mil => 25.4e-6,
        }
    }
}

/// Interactive `egui` page for axisymmetric 2D single-ended via side cross-section design.
pub struct SingleEndedVia2dPage {
    config: SingleEndedVia2dConfig,
    tab: PageTab,
    size_unit: SizeUnit,
    copper_unit: CopperPourUnit,
    z0_target_ohms: f64,
    field_mode: FieldViewMode,
    runner: Option<SingleEndedVia2dRunner>,
    results: Option<SingleEndedVia2dResults>,
    last_error: Option<String>,
    auto_started: bool,
    _profiler: Option<SharedProfiler>,
}

impl Default for SingleEndedVia2dPage {
    fn default() -> Self {
        Self::new()
    }
}

impl SingleEndedVia2dPage {
    pub fn new() -> Self {
        Self {
            config: SingleEndedVia2dConfig::standard_3layer_fr4(),
            tab: PageTab::Calculator,
            size_unit: SizeUnit::Mm,
            copper_unit: CopperPourUnit::Oz,
            z0_target_ohms: 50.0,
            field_mode: FieldViewMode::Voltage,
            runner: None,
            results: None,
            last_error: None,
            auto_started: false,
            _profiler: None,
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self._profiler = Some(profiler);
    }

    fn trigger_solve(&mut self, ctx: &egui::Context) {
        let repaint_ctx = ctx.clone();
        match SingleEndedVia2dRunner::start(&self.config, move || {
            repaint_ctx.request_repaint();
        }) {
            Ok(runner) => {
                self.runner = Some(runner);
                self.last_error = None;
            }
            Err(err) => {
                self.runner = None;
                self.last_error = Some(err);
            }
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();

        if !self.auto_started {
            self.auto_started = true;
            self.trigger_solve(&ctx);
        }

        if let Some(runner) = self.runner.as_mut()
            && let Some(outcome) = runner.poll()
        {
            self.runner = None;
            match outcome {
                Ok(res) => {
                    self.results = Some(res);
                    self.last_error = None;
                }
                Err(err) => {
                    self.last_error = Some(err);
                }
            }
        }

        let is_running = self.runner.is_some();

        // Top sub-tab bar matching Impedance Lab (`Calculator` | `Viewer` | `Mesh`)
        egui::Panel::top("via_side_2d_tabs").show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.tab, PageTab::Calculator, "Calculator");
                ui.selectable_value(&mut self.tab, PageTab::Viewer, "Viewer");
                ui.selectable_value(&mut self.tab, PageTab::Mesh, "Mesh");
                ui.separator();
                ui.label("Preset:");
                egui::ComboBox::from_id_salt("via_side_2d_preset")
                    .selected_text(&self.config.label)
                    .show_ui(ui, |ui| {
                        for preset in SingleEndedVia2dConfig::presets() {
                            let selected = preset.label == self.config.label;
                            if ui.selectable_label(selected, &preset.label).clicked() {
                                self.config = preset;
                                self.trigger_solve(&ctx);
                            }
                        }
                    });
                if is_running {
                    ui.spinner();
                    ui.label("Solving...");
                }
            });
        });

        match self.tab {
            PageTab::Calculator => self.calculator_ui(ui, &ctx, is_running),
            PageTab::Viewer => self.viewer_ui(ui, false, is_running),
            PageTab::Mesh => self.viewer_ui(ui, true, is_running),
        }
    }

    fn calculator_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, is_running: bool) {
        egui::Panel::left("via_side_2d_stackup")
            .resizable(true)
            .default_size(360.0)
            .min_size(280.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.stackup_panel_ui(ui);
                });
            });

        egui::Panel::right("via_side_2d_impedance")
            .resizable(true)
            .default_size(320.0)
            .min_size(260.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.impedance_panel_ui(ui, ctx, is_running);
                });
            });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.parameters_panel_ui(ui);
            });
        });
    }

    fn stackup_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Stackup");
        ui.separator();

        // Compact layer list with role selector and delete button
        let n_layers = self.config.copper_layers.len();
        let mut remove_idx: Option<usize> = None;

        for i in 0..n_layers {
            ui.horizontal(|ui| {
                ui.label(format!("L{i}:"));
                let is_plane = matches!(self.config.copper_layers[i].kind, ViaLayerKind::Plane { .. });
                let mut role_plane = is_plane;
                egui::ComboBox::from_id_salt(("via_layer_role", i))
                    .selected_text(if role_plane {
                        "plane (inner)"
                    } else if i == 0 || i + 1 == n_layers {
                        "surface (pad)"
                    } else {
                        "inner (pad)"
                    })
                    .width(170.0)
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut role_plane, false, "pad");
                        ui.selectable_value(&mut role_plane, true, "plane (antipad)");
                    });

                if role_plane != is_plane {
                    let db = self.config.barrel_diameter_m;
                    self.config.copper_layers[i].kind = if role_plane {
                        ViaLayerKind::Plane {
                            antipad_diameter_m: (db + 0.20e-3).max(0.35e-3),
                            pad_diameter_m: Some((db + 0.10e-3).max(0.25e-3)),
                        }
                    } else {
                        ViaLayerKind::Pad {
                            pad_diameter_m: (db + 0.10e-3).max(0.25e-3),
                            antipad_diameter_m: None,
                        }
                    };
                }

                if n_layers > 2 && ui.small_button("×").on_hover_text("Remove layer").clicked() {
                    remove_idx = Some(i);
                }
            });
        }

        if let Some(idx) = remove_idx {
            self.config.copper_layers.remove(idx);
            let diel_idx = idx.min(self.config.dielectrics.len().saturating_sub(1));
            self.config.dielectrics.remove(diel_idx);
        }

        if ui.small_button("+ Add Inner Plane Layer").clicked() {
            let insert_at = self.config.copper_layers.len() - 1;
            let db = self.config.barrel_diameter_m;
            self.config.copper_layers.insert(
                insert_at,
                ViaStackLayer {
                    name: format!("L{insert_at} (plane)"),
                    thickness_m: 0.035e-3,
                    kind: ViaLayerKind::Plane {
                        antipad_diameter_m: (db + 0.20e-3).max(0.35e-3),
                        pad_diameter_m: None,
                    },
                },
            );
            self.config.dielectrics.insert(
                insert_at.saturating_sub(1),
                ViaDielectricLayer {
                    name: format!("H{insert_at}"),
                    height_m: 0.15e-3,
                    epsilon_r: 4.1,
                },
            );
        }

        ui.add_space(10.0);
        self.draw_via_schematic(ui);
    }

    fn draw_via_schematic(&self, ui: &mut egui::Ui) {
        let avail_w = ui.available_width().max(240.0);
        let desired = Vec2::new(avail_w, 300.0);
        let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
        let p = ui.painter_at(rect);

        p.rect_filled(rect, 4.0, Color32::from_rgb(245, 248, 245));

        let left_margin = 42.0;
        let right_margin = 14.0;
        let top_margin = 10.0;
        let bottom_margin = 62.0;
        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.left() + left_margin, rect.top() + top_margin),
            Pos2::new(rect.right() - right_margin, rect.bottom() - bottom_margin),
        );

        let (cu_spans, diel_spans) = self.config.z_spans();
        let z_min = -self.config.bottom_soldermask_height_m;
        let z_max = self.config.barrel_height_m() + self.config.top_soldermask_height_m;
        let z_total = (z_max - z_min).max(1e-6);

        let cx = draw_rect.center().x;
        let half_w = 0.5 * draw_rect.width();
        let r_display_max = self.config.board_radius_m.min(
            self.config
                .copper_layers
                .iter()
                .map(|l| match l.kind {
                    ViaLayerKind::Pad {
                        pad_diameter_m,
                        antipad_diameter_m,
                    } => antipad_diameter_m.unwrap_or(pad_diameter_m),
                    ViaLayerKind::Plane {
                        antipad_diameter_m, ..
                    } => antipad_diameter_m,
                })
                .fold(self.config.barrel_diameter_m * 2.0, f64::max)
                * 0.9,
        );
        let r_scale = half_w as f64 / r_display_max.max(1e-6);

        let z_to_y = |z: f64| -> f32 {
            draw_rect.bottom() - (((z - z_min) / z_total) as f32) * draw_rect.height()
        };
        let r_to_dx = |r: f64| -> f32 { (r * r_scale).min(half_w as f64) as f32 };

        let mask_col = Color32::from_rgb(18, 138, 28);
        let diel_col_a = Color32::from_rgb(86, 198, 52);
        let diel_col_b = Color32::from_rgb(112, 214, 72);
        let fill_col = Color32::from_rgb(168, 232, 148);
        let cu_col = Color32::from_rgb(232, 186, 46);
        let plane_col = Color32::from_rgb(214, 162, 34);

        // Dielectrics
        for (i, &(z0, z1)) in diel_spans.iter().enumerate() {
            let y0 = z_to_y(z1);
            let y1 = z_to_y(z0);
            let r = Rect::from_min_max(Pos2::new(draw_rect.left(), y0), Pos2::new(draw_rect.right(), y1));
            p.rect_filled(r, 0.0, if i % 2 == 0 { diel_col_a } else { diel_col_b });
            p.text(
                Pos2::new(draw_rect.left() + 6.0, 0.5 * (y0 + y1)),
                Align2::LEFT_CENTER,
                format!("ER{}", i + 1),
                FontId::proportional(10.0),
                Color32::BLACK,
            );
            p.text(
                Pos2::new(draw_rect.left() - 4.0, 0.5 * (y0 + y1)),
                Align2::RIGHT_CENTER,
                format!("H{}", i + 1),
                FontId::proportional(10.0),
                Color32::from_rgb(30, 41, 59),
            );
        }

        // Top & bottom soldermask
        if self.config.top_soldermask_height_m > 0.0 {
            let y0 = z_to_y(z_max);
            let y1 = z_to_y(cu_spans[0].0);
            let r = Rect::from_min_max(Pos2::new(draw_rect.left(), y0), Pos2::new(draw_rect.right(), y1));
            p.rect_filled(r, 0.0, mask_col);
            p.text(
                Pos2::new(draw_rect.left() + 6.0, 0.5 * (y0 + y1)),
                Align2::LEFT_CENTER,
                "ER0",
                FontId::proportional(10.0),
                Color32::WHITE,
            );
            p.text(
                Pos2::new(draw_rect.left() - 4.0, 0.5 * (y0 + y1)),
                Align2::RIGHT_CENTER,
                "H0",
                FontId::proportional(10.0),
                Color32::from_rgb(30, 41, 59),
            );
        }
        if self.config.bottom_soldermask_height_m > 0.0 {
            let last = cu_spans.len() - 1;
            let y0 = z_to_y(cu_spans[last].1);
            let y1 = z_to_y(z_min);
            let r = Rect::from_min_max(Pos2::new(draw_rect.left(), y0), Pos2::new(draw_rect.right(), y1));
            p.rect_filled(r, 0.0, mask_col);
            p.text(
                Pos2::new(draw_rect.left() - 4.0, 0.5 * (y0 + y1)),
                Align2::RIGHT_CENTER,
                format!("H{}", last + 1),
                FontId::proportional(10.0),
                Color32::from_rgb(30, 41, 59),
            );
        }

        // Hollow barrel fill (ERB)
        let r_out = r_to_dx(0.5 * self.config.barrel_diameter_m);
        let r_in = r_to_dx(0.5 * self.config.inner_barrel_diameter_m());
        let y_b_top = z_to_y(self.config.barrel_height_m());
        let y_b_bot = z_to_y(0.0);

        if r_in > 1.0 {
            let fill_rect = Rect::from_min_max(
                Pos2::new(cx - r_in, y_b_top),
                Pos2::new(cx + r_in, y_b_bot),
            );
            p.rect_filled(fill_rect, 0.0, fill_col);
            p.text(
                fill_rect.center(),
                Align2::CENTER_CENTER,
                "ERB",
                FontId::proportional(10.0),
                Color32::BLACK,
            );
        }

        // Copper barrel walls (left and right mirrored)
        for sign in [-1.0_f32, 1.0_f32] {
            let x0 = (cx + sign * r_in).min(cx + sign * r_out);
            let x1 = (cx + sign * r_in).max(cx + sign * r_out);
            p.rect_filled(
                Rect::from_min_max(Pos2::new(x0, y_b_top), Pos2::new(x1, y_b_bot)),
                0.0,
                cu_col,
            );
        }

        // Pads and planes on each copper layer
        let mut max_pad_dx = r_out;
        let mut max_anti_dx = r_out;
        for (i, layer) in self.config.copper_layers.iter().enumerate() {
            let (z0, z1) = cu_spans[i];
            let y0 = z_to_y(z1);
            let y1 = z_to_y(z0);
            p.text(
                Pos2::new(draw_rect.left() - 4.0, 0.5 * (y0 + y1)),
                Align2::RIGHT_CENTER,
                format!("T{i}"),
                FontId::proportional(10.0),
                Color32::from_rgb(30, 41, 59),
            );

            let (pad_d, anti_d) = match layer.kind {
                ViaLayerKind::Pad {
                    pad_diameter_m,
                    antipad_diameter_m,
                } => (Some(pad_diameter_m), antipad_diameter_m),
                ViaLayerKind::Plane {
                    antipad_diameter_m,
                    pad_diameter_m,
                } => (pad_diameter_m, Some(antipad_diameter_m)),
            };

            if let Some(dp) = pad_d {
                let r_pad = r_to_dx(0.5 * dp);
                max_pad_dx = max_pad_dx.max(r_pad);
                for sign in [-1.0_f32, 1.0_f32] {
                    let x0 = (cx + sign * r_out).min(cx + sign * r_pad);
                    let x1 = (cx + sign * r_out).max(cx + sign * r_pad);
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1, y1)),
                        0.0,
                        cu_col,
                    );
                }
            }

            if let Some(da) = anti_d {
                let r_anti = r_to_dx(0.5 * da);
                max_anti_dx = max_anti_dx.max(r_anti);
                // Left plane
                if cx - r_anti > draw_rect.left() {
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(draw_rect.left(), y0), Pos2::new(cx - r_anti, y1)),
                        0.0,
                        plane_col,
                    );
                }
                // Right plane
                if cx + r_anti < draw_rect.right() {
                    p.rect_filled(
                        Rect::from_min_max(Pos2::new(cx + r_anti, y0), Pos2::new(draw_rect.right(), y1)),
                        0.0,
                        plane_col,
                    );
                }
            }
        }

        // Bottom horizontal dimension callouts: DB-2TB, DB, DPn, DAn
        let dim_color = Color32::from_rgb(30, 41, 59);
        let callouts = [
            (r_in, "DB-2TB", 12.0_f32),
            (r_out, "DB", 26.0),
            (max_pad_dx, "DPn", 40.0),
            (max_anti_dx, "DAn", 54.0),
        ];
        for (half_span, label, dy) in callouts {
            if half_span < 2.0 {
                continue;
            }
            let y = draw_rect.bottom() + dy;
            p.line_segment(
                [Pos2::new(cx - half_span, y), Pos2::new(cx + half_span, y)],
                Stroke::new(1.0, dim_color),
            );
            p.text(
                Pos2::new(cx, y),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(9.5),
                dim_color,
            );
        }
    }

    fn parameters_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Parameters");
        ui.separator();

        ui.columns(2, |cols| {
            // Left sub-column: Size Unit + Soldermask / Dielectric / Copper / Er
            let left = &mut cols[0];
            left.horizontal(|ui| {
                ui.label("Size Unit:");
                egui::ComboBox::from_id_salt("via_size_unit")
                    .selected_text(self.size_unit.label())
                    .show_ui(ui, |ui| {
                        for u in SizeUnit::ALL {
                            ui.selectable_value(&mut self.size_unit, u, u.label());
                        }
                    });
            });
            left.add_space(6.0);

            let s_scale = self.size_unit.meters_per_unit();
            let s_lbl = self.size_unit.label();
            let c_scale = self.copper_unit.meters_per_unit();
            let c_lbl = self.copper_unit.label();

            left.strong(format!("Soldermask Height ({s_lbl})"));
            edit_scaled_value(left, "H0 (top)", &mut self.config.top_soldermask_height_m, s_scale, 0.0..=0.5e-3);
            edit_scaled_value(
                left,
                "H_bot",
                &mut self.config.bottom_soldermask_height_m,
                s_scale,
                0.0..=0.5e-3,
            );

            left.add_space(6.0);
            left.strong(format!("Dielectric Height ({s_lbl})"));
            for (i, d) in self.config.dielectrics.iter_mut().enumerate() {
                edit_scaled_value(left, &format!("H{}", i + 1), &mut d.height_m, s_scale, 0.01e-3..=5.0e-3);
            }

            left.add_space(6.0);
            left.strong(format!("Copper Thickness ({c_lbl})"));
            for (i, layer) in self.config.copper_layers.iter_mut().enumerate() {
                edit_scaled_value(
                    left,
                    &format!("T{i}"),
                    &mut layer.thickness_m,
                    c_scale,
                    0.005e-3..=0.5e-3,
                );
            }

            left.add_space(6.0);
            left.strong("Dielectric Constant");
            edit_plain_value(left, "ER0 (top)", &mut self.config.top_soldermask_er, 1.0..=20.0);
            for (i, d) in self.config.dielectrics.iter_mut().enumerate() {
                edit_plain_value(left, &format!("ER{}", i + 1), &mut d.epsilon_r, 1.0..=20.0);
            }
            edit_plain_value(left, "ER_bot", &mut self.config.bottom_soldermask_er, 1.0..=20.0);

            // Right sub-column: Copper Pour Unit + Pads / Antipads / Barrel / Mesh
            let right = &mut cols[1];
            right.horizontal(|ui| {
                ui.label("Copper Pour Unit:");
                egui::ComboBox::from_id_salt("via_copper_unit")
                    .selected_text(self.copper_unit.label())
                    .show_ui(ui, |ui| {
                        for u in CopperPourUnit::ALL {
                            ui.selectable_value(&mut self.copper_unit, u, u.label());
                        }
                    });
            });
            right.add_space(6.0);

            right.strong(format!("Via Pad Diameter ({s_lbl})"));
            for (i, layer) in self.config.copper_layers.iter_mut().enumerate() {
                match &mut layer.kind {
                    ViaLayerKind::Pad { pad_diameter_m, .. } => {
                        edit_scaled_value(
                            right,
                            &format!("DP{i}"),
                            pad_diameter_m,
                            s_scale,
                            0.05e-3..=3.0e-3,
                        );
                    }
                    ViaLayerKind::Plane {
                        pad_diameter_m: Some(dp),
                        ..
                    } => {
                        edit_scaled_value(right, &format!("DP{i}"), dp, s_scale, 0.05e-3..=3.0e-3);
                    }
                    ViaLayerKind::Plane {
                        pad_diameter_m: None,
                        ..
                    } => {}
                }
            }

            right.add_space(6.0);
            right.strong(format!("Plane Antipad Diameter ({s_lbl})"));
            for (i, layer) in self.config.copper_layers.iter_mut().enumerate() {
                match &mut layer.kind {
                    ViaLayerKind::Plane {
                        antipad_diameter_m, ..
                    } => {
                        edit_scaled_value(
                            right,
                            &format!("DA{i}"),
                            antipad_diameter_m,
                            s_scale,
                            0.10e-3..=5.0e-3,
                        );
                    }
                    ViaLayerKind::Pad {
                        antipad_diameter_m: Some(da),
                        ..
                    } => {
                        edit_scaled_value(right, &format!("DA{i}"), da, s_scale, 0.10e-3..=5.0e-3);
                    }
                    ViaLayerKind::Pad {
                        antipad_diameter_m: None,
                        ..
                    } => {}
                }
            }

            right.add_space(6.0);
            right.strong(format!("Barrel Diameter ({s_lbl})"));
            edit_scaled_value(
                right,
                "DB",
                &mut self.config.barrel_diameter_m,
                s_scale,
                0.05e-3..=2.0e-3,
            );

            right.add_space(6.0);
            right.strong(format!("Barrel Thickness ({c_lbl})"));
            edit_scaled_value(
                right,
                "TB",
                &mut self.config.barrel_thickness_m,
                c_scale,
                0.005e-3..=0.5e-3,
            );

            right.add_space(6.0);
            right.strong("Barrel Dielectric Constant");
            edit_plain_value(right, "ERB", &mut self.config.barrel_fill_er, 1.0..=20.0);

            right.add_space(8.0);
            right.strong("Solver & Inductance Model");
            egui::ComboBox::from_id_salt("via_inductance_model")
                .selected_text(self.config.inductance_model.label())
                .show_ui(right, |ui| {
                    for m in InductanceModel::ALL {
                        ui.selectable_value(&mut self.config.inductance_model, m, m.label());
                    }
                });
            edit_scaled_value(
                right,
                "Fine step",
                &mut self.config.resolution_m,
                SizeUnit::Um.meters_per_unit(),
                2.0e-6..=100.0e-6,
            );
        });
    }

    fn impedance_panel_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, is_running: bool) {
        ui.heading("Impedance");
        ui.separator();

        ui.horizontal(|ui| {
            ui.label("Z0 target (Ω)");
            ui.add(
                egui::DragValue::new(&mut self.z0_target_ohms)
                    .range(5.0..=200.0)
                    .speed(0.5),
            );
        });
        ui.add_space(6.0);

        if let Some(err) = &self.last_error {
            ui.colored_label(Color32::from_rgb(239, 68, 68), err);
            ui.add_space(6.0);
        }

        if let Some(res) = &self.results {
            egui::Grid::new("via_side_2d_results")
                .num_columns(2)
                .striped(true)
                .show(ui, |ui| {
                    ui.label("Z0");
                    ui.strong(format!("{:.2} Ω", res.z0_ohms));
                    ui.end_row();

                    ui.label("Capacitance");
                    ui.label(format!("{:.2} fF", res.capacitance_f * 1e15));
                    ui.end_row();

                    ui.label("Inductance");
                    ui.label(format!("{:.2} pH", res.inductance_h * 1e12));
                    ui.end_row();

                    ui.label("Propagation Delay");
                    ui.label(format!("{:.3} ps", res.propagation_delay_s * 1e12));
                    ui.end_row();

                    ui.label("Resonant Frequency");
                    ui.label(format!("{:.2} GHz", res.resonant_freq_hz * 1e-9));
                    ui.end_row();

                    ui.label("DC Resistance");
                    if res.dc_resistance_ohms < 1e-3 {
                        ui.label(format!("{:.1} µΩ", res.dc_resistance_ohms * 1e6));
                    } else {
                        ui.label(format!("{:.3} mΩ", res.dc_resistance_ohms * 1e3));
                    }
                    ui.end_row();

                    ui.label("Effective Er");
                    ui.label(format!("{:.3}", res.eps_eff));
                    ui.end_row();
                });

            ui.add_space(10.0);
            ui.strong("Mesh Summary");
            egui::Grid::new("via_side_2d_mesh")
                .num_columns(2)
                .striped(true)
                .show(ui, |ui| {
                    ui.label("Grid (r × z)");
                    ui.label(format!(
                        "{} × {} ({} nodes)",
                        res.mesh.nx, res.mesh.ny, res.mesh.num_nodes
                    ));
                    ui.end_row();
                    ui.label("dr range");
                    ui.label(format!(
                        "{:.1} – {:.1} µm",
                        res.mesh.min_dx * 1e6,
                        res.mesh.max_dx * 1e6
                    ));
                    ui.end_row();
                    ui.label("dz range");
                    ui.label(format!(
                        "{:.1} – {:.1} µm",
                        res.mesh.min_dy * 1e6,
                        res.mesh.max_dy * 1e6
                    ));
                    ui.end_row();
                });
        } else {
            ui.label(if is_running {
                "Solving axisymmetric cylindrical system..."
            } else {
                "Click Run to compute via impedance."
            });
        }

        ui.add_space(10.0);
        if ui
            .add_enabled(
                !is_running,
                egui::Button::new("Run").min_size(Vec2::new(ui.available_width(), 30.0)),
            )
            .clicked()
        {
            self.trigger_solve(ctx);
        }
    }

    fn viewer_ui(&mut self, ui: &mut egui::Ui, show_mesh: bool, is_running: bool) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.field_mode, FieldViewMode::Voltage, "Voltage V");
                ui.selectable_value(
                    &mut self.field_mode,
                    FieldViewMode::ElectricFieldMag,
                    "|E| Field",
                );
                if is_running {
                    ui.spinner();
                }
            });
            ui.separator();

            let Some(res) = &self.results else {
                ui.centered_and_justified(|ui| {
                    ui.label("Waiting for cylindrical electrostatic solution...");
                });
                return;
            };
            let sol = &res.solution;
            let grid = sol.grid();
            let nr = grid.nx();
            let nz = grid.ny();
            let r_max = grid.node_x(nr).max(1e-12);
            let z0 = grid.node_y(0);
            let z_h = grid.height().max(1e-12);

            let avail = ui.available_size();
            let (rect, response) =
                ui.allocate_exact_size(Vec2::new(avail.x.max(200.0), avail.y.max(200.0)), Sense::hover());
            let painter = ui.painter_at(rect);
            painter.rect_filled(rect, 4.0, Color32::from_rgb(15, 23, 42));

            let inner = rect.shrink(16.0);
            // Mirrored full width: [-r_max, +r_max]
            let full_w = 2.0 * r_max;
            let scale = (inner.width() as f64 / full_w).min(inner.height() as f64 / z_h);
            let cx = inner.center().x;
            let draw_h = (z_h * scale) as f32;
            let bottom_y = inner.center().y + 0.5 * draw_h;

            let (v_min, v_max) = match self.field_mode {
                FieldViewMode::Voltage => (0.0_f64, 1.0_f64),
                FieldViewMode::ElectricFieldMag => {
                    let mut hi = 0.0_f64;
                    for j in 0..nz {
                        for i in 0..nr {
                            let er = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
                            let ez = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
                            hi = hi.max(er.hypot(ez));
                        }
                    }
                    (0.0, hi.max(1.0))
                }
            };

            for j in 0..nz {
                let py0 = bottom_y - ((grid.node_y(j + 1) - z0) * scale) as f32;
                let py1 = bottom_y - ((grid.node_y(j) - z0) * scale) as f32;
                for i in 0..nr {
                    let dx0 = (grid.node_x(i) * scale) as f32;
                    let dx1 = (grid.node_x(i + 1) * scale) as f32;

                    let val = match self.field_mode {
                        FieldViewMode::Voltage => {
                            0.25 * (sol.voltage(i, j)
                                + sol.voltage(i + 1, j)
                                + sol.voltage(i, j + 1)
                                + sol.voltage(i + 1, j + 1))
                        }
                        FieldViewMode::ElectricFieldMag => {
                            let er = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
                            let ez = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
                            er.hypot(ez)
                        }
                    };
                    let t = ((val - v_min) / (v_max - v_min)).clamp(0.0, 1.0);
                    let color = colormap(t, self.field_mode);

                    // Draw mirrored on both +r and -r sides around r = 0
                    for cell_rect in [
                        Rect::from_min_max(Pos2::new(cx + dx0, py0), Pos2::new(cx + dx1, py1)),
                        Rect::from_min_max(Pos2::new(cx - dx1, py0), Pos2::new(cx - dx0, py1)),
                    ] {
                        painter.rect_filled(cell_rect, 0.0, color);
                        if show_mesh {
                            painter.rect_stroke(
                                cell_rect,
                                0.0,
                                Stroke::new(0.5, Color32::from_rgba_unmultiplied(255, 255, 255, 40)),
                                StrokeKind::Inside,
                            );
                        }
                    }
                }
            }

            // Symmetry axis line r = 0
            painter.line_segment(
                [Pos2::new(cx, bottom_y - draw_h), Pos2::new(cx, bottom_y)],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 90)),
            );

            if let Some(pos) = response.hover_pos() {
                let wr = ((pos.x - cx) as f64 / scale).abs();
                let wz = z0 + (bottom_y - pos.y) as f64 / scale;
                if wr <= r_max && wz >= z0 && wz <= z0 + z_h {
                    let ir = grid
                        .x_lines()
                        .partition_point(|&r| r < wr)
                        .saturating_sub(1)
                        .min(nr - 1);
                    let iz = grid
                        .y_lines()
                        .partition_point(|&z| z < wz)
                        .saturating_sub(1)
                        .min(nz - 1);
                    let v = sol.voltage(ir, iz);
                    let er = 0.5 * (sol.ex(ir, iz) + sol.ex(ir, iz + 1));
                    let ez = 0.5 * (sol.ey(ir, iz) + sol.ey(ir + 1, iz));
                    let emag_kv_m = er.hypot(ez) * 1e-3;
                    painter.text(
                        Pos2::new(rect.left() + 10.0, rect.bottom() - 10.0),
                        Align2::LEFT_BOTTOM,
                        format!(
                            "r={:.3} mm, z={:.3} mm | V={v:.3} V | |E|={emag_kv_m:.1} kV/m",
                            wr * 1e3,
                            wz * 1e3
                        ),
                        FontId::monospace(11.0),
                        Color32::WHITE,
                    );
                }
            }
        });
    }
}

fn edit_scaled_value(
    ui: &mut egui::Ui,
    label: &str,
    value_m: &mut f64,
    meters_per_unit: f64,
    range_m: std::ops::RangeInclusive<f64>,
) {
    let mut display = *value_m / meters_per_unit;
    let lo = *range_m.start() / meters_per_unit;
    let hi = *range_m.end() / meters_per_unit;
    ui.horizontal(|ui| {
        ui.label(label);
        if ui
            .add(
                egui::DragValue::new(&mut display)
                    .range(lo..=hi)
                    .speed((hi - lo) * 0.002)
                    .max_decimals(4),
            )
            .changed()
        {
            *value_m = display * meters_per_unit;
        }
    });
}

fn edit_plain_value(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut f64,
    range: std::ops::RangeInclusive<f64>,
) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .range(range)
                .speed(0.05)
                .max_decimals(3),
        );
    });
}

fn colormap(t: f64, mode: FieldViewMode) -> Color32 {
    let t = t.clamp(0.0, 1.0) as f32;
    match mode {
        FieldViewMode::Voltage => {
            let r = (255.0 * (1.5 * t - 0.25).clamp(0.0, 1.0)) as u8;
            let g = (255.0 * (1.0 - (2.0 * t - 1.0).abs()).clamp(0.0, 1.0)) as u8;
            let b = (255.0 * (1.25 - 1.5 * t).clamp(0.0, 1.0)) as u8;
            Color32::from_rgb(r, g, b)
        }
        FieldViewMode::ElectricFieldMag => {
            let r = (255.0 * t.powf(0.55)) as u8;
            let g = (255.0 * (t * t)) as u8;
            let b = (255.0 * (0.65 * (1.0 - t) * t * 4.0).clamp(0.0, 1.0)) as u8;
            Color32::from_rgb(r, g, b)
        }
    }
}
