//! Interactive 2D Electrostatic Transmission Line Designer page (`TransmissionLine2dPage`),
//! enabled by the `ui` feature.
//!
//! Runs `faer` sparse LU solves off the UI thread via [`TransmissionLine2dRunner`]
//! (`std::thread` on native, Dedicated Web Worker on browser `wasm32`).

use egui::{Color32, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use pcb_stackup::{
    LengthUnit,
    ui::{DiagramGuard, DiagramOverlay, compact_stackup_list_ui, stackup_diagram_ui},
};
use visualiser_ui::profiler_panel::SharedProfiler;

use crate::{
    CoplanarGuard2d, LineAnalytics2d, SignalTopology2d, TransmissionLine2dConfig,
    TransmissionLine2dResults, TransmissionLine2dRunner,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldViewMode {
    Voltage,
    ElectricFieldMag,
}

/// Interactive `egui` page for 2D quasi-TEM transmission-line cross-section design.
pub struct TransmissionLine2dPage {
    config: TransmissionLine2dConfig,
    selected_layer: Option<usize>,
    runner: Option<TransmissionLine2dRunner>,
    results: Option<TransmissionLine2dResults>,
    last_error: Option<String>,
    field_mode: FieldViewMode,
    selected_solution: usize,
    show_mesh: bool,
    auto_started: bool,
    _profiler: Option<SharedProfiler>,
}

impl Default for TransmissionLine2dPage {
    fn default() -> Self {
        Self::new()
    }
}

impl TransmissionLine2dPage {
    pub fn new() -> Self {
        Self {
            config: TransmissionLine2dConfig::microstrip_50ohm_fr4(),
            selected_layer: None,
            runner: None,
            results: None,
            last_error: None,
            field_mode: FieldViewMode::Voltage,
            selected_solution: 0,
            show_mesh: false,
            auto_started: false,
            _profiler: None,
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self._profiler = Some(profiler);
    }

    fn trigger_solve(&mut self, ctx: &egui::Context) {
        let repaint_ctx = ctx.clone();
        match TransmissionLine2dRunner::start(&self.config, move || {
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
                    if self.selected_solution >= res.solutions.len() {
                        self.selected_solution = 0;
                    }
                    self.results = Some(res);
                    self.last_error = None;
                }
                Err(err) => {
                    self.last_error = Some(err);
                }
            }
        }

        let is_running = self.runner.is_some();

        egui::Panel::left("tline_2d_left")
            .resizable(true)
            .default_size(320.0)
            .min_size(260.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.controls_ui(ui, &ctx, is_running);
                });
            });

        egui::Panel::right("tline_2d_right")
            .resizable(true)
            .default_size(300.0)
            .min_size(240.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.results_ui(ui, is_running);
                });
            });

        egui::CentralPanel::default().show(ui, |ui| {
            self.field_view_ui(ui, is_running);
        });
    }

    fn controls_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context, is_running: bool) {
        ui.heading("2D Transmission Line");
        ui.label("Fast quasi-TEM electrostatic solver (faer sparse LU)");
        ui.separator();

        // Presets
        ui.horizontal(|ui| {
            ui.label("Preset:");
            egui::ComboBox::from_id_salt("tline_2d_preset")
                .selected_text(&self.config.label)
                .show_ui(ui, |ui| {
                    for preset in TransmissionLine2dConfig::presets() {
                        let selected = preset.label == self.config.label;
                        if ui.selectable_label(selected, &preset.label).clicked() {
                            self.config = preset;
                            self.selected_layer = None;
                            self.trigger_solve(ctx);
                        }
                    }
                });
        });

        ui.add_space(6.0);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!is_running, egui::Button::new("Solve 2D Cross-Section"))
                .clicked()
            {
                self.trigger_solve(ctx);
            }
            if is_running {
                ui.spinner();
                ui.label("Solving...");
            }
        });

        if let Some(err) = &self.last_error {
            ui.add_space(4.0);
            ui.colored_label(Color32::from_rgb(239, 68, 68), err);
        }

        ui.separator();
        ui.strong("Trace & Topology");
        let mut is_diff = self.config.is_coupled();
        ui.horizontal(|ui| {
            if ui.radio_value(&mut is_diff, false, "Single-Ended").clicked() {
                let w = match self.config.topology {
                    SignalTopology2d::SingleEnded { width_m }
                    | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
                };
                self.config.topology = SignalTopology2d::SingleEnded { width_m: w };
            }
            if ui.radio_value(&mut is_diff, true, "Differential Pair").clicked() {
                let w = match self.config.topology {
                    SignalTopology2d::SingleEnded { width_m }
                    | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
                };
                self.config.topology = SignalTopology2d::DifferentialPair {
                    width_m: w,
                    gap_m: 0.3e-3,
                };
            }
        });

        match &mut self.config.topology {
            SignalTopology2d::SingleEnded { width_m } => {
                let mut w_mm = *width_m * 1e3;
                if ui
                    .add(
                        egui::Slider::new(&mut w_mm, 0.05..=5.0)
                            .text("Trace width (mm)")
                            .fixed_decimals(3),
                    )
                    .changed()
                {
                    *width_m = w_mm * 1e-3;
                }
            }
            SignalTopology2d::DifferentialPair { width_m, gap_m } => {
                let mut w_mm = *width_m * 1e3;
                if ui
                    .add(
                        egui::Slider::new(&mut w_mm, 0.05..=4.0)
                            .text("Trace width (mm)")
                            .fixed_decimals(3),
                    )
                    .changed()
                {
                    *width_m = w_mm * 1e-3;
                }
                let mut g_mm = *gap_m * 1e3;
                if ui
                    .add(
                        egui::Slider::new(&mut g_mm, 0.05..=3.0)
                            .text("Pair gap (mm)")
                            .fixed_decimals(3),
                    )
                    .changed()
                {
                    *gap_m = g_mm * 1e-3;
                }
            }
        }

        ui.add(
            egui::Slider::new(&mut self.config.etch_top_ratio, 0.5..=1.0)
                .text("Etch top/bot ratio")
                .fixed_decimals(2),
        );

        let mut has_guard = self.config.coplanar_guard.is_some();
        if ui.checkbox(&mut has_guard, "Coplanar ground (GCPW)").changed() {
            self.config.coplanar_guard = has_guard.then_some(CoplanarGuard2d {
                gap_m: 0.25e-3,
                guard_width_m: None,
            });
        }
        if let Some(guard) = &mut self.config.coplanar_guard {
            let mut g_mm = guard.gap_m * 1e3;
            if ui
                .add(
                    egui::Slider::new(&mut g_mm, 0.05..=2.0)
                        .text("Guard gap (mm)")
                        .fixed_decimals(3),
                )
                .changed()
            {
                guard.gap_m = g_mm * 1e-3;
            }
        }

        ui.separator();
        ui.strong("Mesh");
        let mut res_um = self.config.resolution_m * 1e6;
        if ui
            .add(
                egui::Slider::new(&mut res_um, 5.0..=200.0)
                    .text("Fine step (µm)")
                    .fixed_decimals(1),
            )
            .changed()
        {
            self.config.resolution_m = res_um * 1e-6;
            if self.config.max_cell_m < self.config.resolution_m {
                self.config.max_cell_m = self.config.resolution_m;
            }
        }
        ui.add(
            egui::Slider::new(&mut self.config.max_ratio, 1.05..=1.6)
                .text("Grading ratio")
                .fixed_decimals(2),
        );

        ui.separator();
        ui.strong("PCB Stackup");
        let resp = compact_stackup_list_ui(
            ui,
            &mut self.config.stackup,
            &mut self.selected_layer,
            Some(self.config.signal_layer_index),
        );
        if let Some(remapped) = resp.remapped_active_signal {
            self.config.signal_layer_index = remapped;
        }

        let overlay = self.diagram_overlay();
        stackup_diagram_ui(
            ui,
            &self.config.stackup,
            LengthUnit::Mm,
            &overlay,
            &mut self.selected_layer,
        );
    }

    fn diagram_overlay(&self) -> DiagramOverlay {
        let levels = self.config.stack_y_levels().ok();
        let (trace_widths_m, pair_gap_m, trace_polarities) = match self.config.topology {
            SignalTopology2d::SingleEnded { width_m } => (vec![width_m], None, vec![Some('+')]),
            SignalTopology2d::DifferentialPair { width_m, gap_m } => (
                vec![width_m, width_m],
                Some(gap_m),
                vec![Some('+'), Some('-')],
            ),
        };
        let guard = self.config.coplanar_guard.map(|g| DiagramGuard {
            gap_m: g.gap_m,
            guard_width_m: g.guard_width_m,
            has_stitching_vias: false,
            via_radius_m: 0.0,
            via_inset_m: 0.0,
        });
        DiagramOverlay {
            signal_layer: Some(self.config.signal_layer_index),
            trace_widths_m,
            pair_gap_m,
            trace_polarities,
            guard,
            ref_plane_below: levels.as_ref().map(|l| l.plane_below_idx),
            ref_plane_above: levels.as_ref().and_then(|l| l.plane_above_idx),
            show_numeric_values: true,
            subtitle: None,
        }
    }

    fn results_ui(&self, ui: &mut egui::Ui, is_running: bool) {
        ui.heading("Impedance & RLGC");
        ui.separator();

        let Some(res) = &self.results else {
            if is_running {
                ui.label("Running 2D electrostatic solve...");
            } else {
                ui.label("Click Solve to compute impedance and fields.");
            }
            return;
        };

        egui::Grid::new("tline_2d_metrics")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                if let Some(z0) = res.z0_ohms() {
                    ui.label("Z0");
                    ui.strong(format!("{z0:.2} Ω"));
                    ui.end_row();
                }
                if let Some(eps) = res.eps_eff() {
                    ui.label("ε_eff");
                    ui.strong(format!("{eps:.3}"));
                    ui.end_row();
                }
                if let Some(z_diff) = res.z_diff_ohms() {
                    ui.label("Z_diff");
                    ui.strong(format!("{z_diff:.2} Ω"));
                    ui.end_row();
                }
                if let Some(z_comm) = res.z_comm_ohms() {
                    ui.label("Z_comm");
                    ui.label(format!("{z_comm:.2} Ω"));
                    ui.end_row();
                }
                if let Some(ze) = res.z_even_ohms() {
                    ui.label("Z_even");
                    ui.label(format!("{ze:.2} Ω"));
                    ui.end_row();
                }
                if let Some(zo) = res.z_odd_ohms() {
                    ui.label("Z_odd");
                    ui.label(format!("{zo:.2} Ω"));
                    ui.end_row();
                }
                if let Some(k) = res.coupling_k() {
                    ui.label("Coupling k");
                    ui.label(format!("{k:.4}"));
                    ui.end_row();
                }
                if let Some(c) = res.c_pf_per_m() {
                    ui.label("C' (self)");
                    ui.label(format!("{c:.2} pF/m"));
                    ui.end_row();
                }
                if let Some(l) = res.l_nh_per_m() {
                    ui.label("L' (self)");
                    ui.label(format!("{l:.2} nH/m"));
                    ui.end_row();
                }
            });

        if let Some(analytics) = res.analytics {
            ui.add_space(10.0);
            ui.strong("Analytical Reference");
            egui::Grid::new("tline_2d_analytics")
                .num_columns(2)
                .striped(true)
                .show(ui, |ui| match analytics {
                    LineAnalytics2d::Microstrip(m) => {
                        ui.label("Hammerstad–Jensen Z0");
                        ui.label(format!("{:.2} Ω", m.z0_ohms));
                        ui.end_row();
                        ui.label("Hammerstad–Jensen ε_eff");
                        ui.label(format!("{:.3}", m.eps_eff));
                        ui.end_row();
                    }
                    LineAnalytics2d::CoupledMicrostrip(m) => {
                        ui.label("Kirschning–Jensen Z_diff");
                        ui.label(format!("{:.2} Ω", m.z_diff_ohms));
                        ui.end_row();
                        ui.label("K–J Z_even / Z_odd");
                        ui.label(format!("{:.2} / {:.2} Ω", m.z0_even_ohms, m.z0_odd_ohms));
                        ui.end_row();
                    }
                    LineAnalytics2d::Stripline(s) => {
                        ui.label("Cohn Stripline Z0");
                        ui.label(format!("{:.2} Ω", s.z0_ohms));
                        ui.end_row();
                    }
                    LineAnalytics2d::CoupledStripline(s) => {
                        ui.label("Cohn Coupled Z_diff");
                        ui.label(format!("{:.2} Ω", s.z_diff_ohms));
                        ui.end_row();
                    }
                });
        }

        ui.add_space(10.0);
        ui.strong("Mesh Summary");
        egui::Grid::new("tline_2d_mesh_summary")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                ui.label("Grid (cells)");
                ui.label(format!("{} × {} ({})", res.mesh.nx, res.mesh.ny, res.mesh.num_cells));
                ui.end_row();
                ui.label("Nodes (unknowns)");
                ui.label(format!("{}", res.mesh.num_nodes));
                ui.end_row();
                ui.label("dx range");
                ui.label(format!(
                    "{:.1} – {:.1} µm",
                    res.mesh.min_dx * 1e6,
                    res.mesh.max_dx * 1e6
                ));
                ui.end_row();
                ui.label("dy range");
                ui.label(format!(
                    "{:.1} – {:.1} µm",
                    res.mesh.min_dy * 1e6,
                    res.mesh.max_dy * 1e6
                ));
                ui.end_row();
            });
    }

    fn field_view_ui(&mut self, ui: &mut egui::Ui, is_running: bool) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.field_mode, FieldViewMode::Voltage, "Voltage V");
            ui.selectable_value(
                &mut self.field_mode,
                FieldViewMode::ElectricFieldMag,
                "|E| Field",
            );
            if let Some(res) = &self.results
                && res.solutions.len() > 1
            {
                ui.separator();
                for (idx, (label, _)) in res.solutions.iter().enumerate() {
                    ui.selectable_value(&mut self.selected_solution, idx, label);
                }
            }
            ui.separator();
            ui.checkbox(&mut self.show_mesh, "Mesh");
            if is_running {
                ui.spinner();
            }
        });
        ui.separator();

        let Some(res) = &self.results else {
            ui.centered_and_justified(|ui| {
                ui.label("Waiting for 2D electrostatic solution...");
            });
            return;
        };
        let Some((_label, sol)) = res.solutions.get(self.selected_solution) else {
            return;
        };

        let avail = ui.available_size();
        let (rect, response) =
            ui.allocate_exact_size(Vec2::new(avail.x.max(200.0), avail.y.max(200.0)), Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, Color32::from_rgb(15, 23, 42));

        let grid = sol.grid();
        let nx = grid.nx();
        let ny = grid.ny();
        let x0 = grid.node_x(0);
        let y0 = grid.node_y(0);
        let w = grid.width().max(1e-12);
        let h = grid.height().max(1e-12);

        let pad = 16.0;
        let inner = rect.shrink(pad);
        let scale = (inner.width() as f64 / w).min(inner.height() as f64 / h);
        let draw_w = (w * scale) as f32;
        let draw_h = (h * scale) as f32;
        let origin_x = inner.center().x - 0.5 * draw_w;
        let origin_y = inner.center().y + 0.5 * draw_h;

        let to_screen = |x: f64, y: f64| -> Pos2 {
            Pos2::new(
                origin_x + ((x - x0) * scale) as f32,
                origin_y - ((y - y0) * scale) as f32,
            )
        };

        // Compute dynamic range
        let (v_min, v_max) = match self.field_mode {
            FieldViewMode::Voltage => {
                let mut lo = f64::INFINITY;
                let mut hi = f64::NEG_INFINITY;
                for &v in sol.voltages() {
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
                if (hi - lo).abs() < 1e-12 {
                    (lo - 1.0, hi + 1.0)
                } else {
                    (lo, hi)
                }
            }
            FieldViewMode::ElectricFieldMag => {
                let mut hi = 0.0_f64;
                for j in 0..ny {
                    for i in 0..nx {
                        let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
                        let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
                        hi = hi.max(ex.hypot(ey));
                    }
                }
                (0.0, hi.max(1.0))
            }
        };

        for j in 0..ny {
            let py0 = to_screen(x0, grid.node_y(j + 1)).y;
            let py1 = to_screen(x0, grid.node_y(j)).y;
            for i in 0..nx {
                let px0 = to_screen(grid.node_x(i), y0).x;
                let px1 = to_screen(grid.node_x(i + 1), y0).x;
                let cell_rect = Rect::from_min_max(Pos2::new(px0, py0), Pos2::new(px1, py1));

                let val = match self.field_mode {
                    FieldViewMode::Voltage => {
                        0.25 * (sol.voltage(i, j)
                            + sol.voltage(i + 1, j)
                            + sol.voltage(i, j + 1)
                            + sol.voltage(i + 1, j + 1))
                    }
                    FieldViewMode::ElectricFieldMag => {
                        let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
                        let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
                        ex.hypot(ey)
                    }
                };
                let t = ((val - v_min) / (v_max - v_min)).clamp(0.0, 1.0);
                let color = colormap(t, self.field_mode);
                painter.rect_filled(cell_rect, 0.0, color);

                if self.show_mesh {
                    painter.rect_stroke(
                        cell_rect,
                        0.0,
                        Stroke::new(0.5, Color32::from_rgba_unmultiplied(255, 255, 255, 35)),
                        StrokeKind::Inside,
                    );
                }
            }
        }

        // Hover readout
        if let Some(pos) = response.hover_pos() {
            let wx = x0 + (pos.x - origin_x) as f64 / scale;
            let wy = y0 + (origin_y - pos.y) as f64 / scale;
            if wx >= x0 && wx <= x0 + w && wy >= y0 && wy <= y0 + h {
                let ix = grid
                    .x_lines()
                    .partition_point(|&x| x < wx)
                    .saturating_sub(1)
                    .min(nx - 1);
                let iy = grid
                    .y_lines()
                    .partition_point(|&y| y < wy)
                    .saturating_sub(1)
                    .min(ny - 1);
                let v = sol.voltage(ix, iy);
                let ex = 0.5 * (sol.ex(ix, iy) + sol.ex(ix, iy + 1));
                let ey = 0.5 * (sol.ey(ix, iy) + sol.ey(ix + 1, iy));
                let emag_kv_m = ex.hypot(ey) * 1e-3;
                let text = format!(
                    "x={:.3} mm, y={:.3} mm | V={v:.3} V | |E|={emag_kv_m:.1} kV/m",
                    wx * 1e3,
                    wy * 1e3
                );
                painter.text(
                    Pos2::new(rect.left() + 10.0, rect.bottom() - 10.0),
                    egui::Align2::LEFT_BOTTOM,
                    text,
                    egui::FontId::monospace(11.0),
                    Color32::WHITE,
                );
            }
        }
    }
}

fn colormap(t: f64, mode: FieldViewMode) -> Color32 {
    let t = t.clamp(0.0, 1.0) as f32;
    match mode {
        FieldViewMode::Voltage => {
            // Cool-to-warm diverging-friendly blue -> cyan -> yellow -> red
            let r = (255.0 * (1.5 * t - 0.25).clamp(0.0, 1.0)) as u8;
            let g = (255.0 * (1.0 - (2.0 * t - 1.0).abs()).clamp(0.0, 1.0)) as u8;
            let b = (255.0 * (1.25 - 1.5 * t).clamp(0.0, 1.0)) as u8;
            Color32::from_rgb(r, g, b)
        }
        FieldViewMode::ElectricFieldMag => {
            // Inferno-like dark -> purple -> orange -> bright yellow
            let r = (255.0 * t.powf(0.55)) as u8;
            let g = (255.0 * (t * t)) as u8;
            let b = (255.0 * (0.65 * (1.0 - t) * t * 4.0).clamp(0.0, 1.0)) as u8;
            Color32::from_rgb(r, g, b)
        }
    }
}
