//! Interactive 2D Electrostatic Transmission Line Designer page (`TransmissionLine2dPage`),
//! hosted inside [`electrostatic_2d_ui::Workbench2dUi`] (`Calculator | Workbench | Profiler`).

use egui::Color32;
use electrostatic_2d_ui::{Page2d, Workbench2dData, Workbench2dUi, record_worker_profile};
use pcb_stackup::{
    LengthUnit,
    ui::{DiagramGuard, DiagramOverlay, compact_stackup_list_ui, stackup_diagram_ui},
};
use visualiser_ui::profiler_panel::SharedProfiler;

use crate::{
    CoplanarGuard2d, LineAnalytics2d, SignalTopology2d, TransmissionLine2dConfig,
    TransmissionLine2dResults, TransmissionLine2dRunner,
};

struct TransmissionLine2dDriver {
    config: TransmissionLine2dConfig,
    selected_layer: Option<usize>,
    runner: Option<TransmissionLine2dRunner>,
    results: Option<TransmissionLine2dResults>,
    last_error: Option<String>,
    auto_started: bool,
}

impl TransmissionLine2dDriver {
    fn new() -> Self {
        Self {
            config: TransmissionLine2dConfig::microstrip_50ohm_fr4(),
            selected_layer: None,
            runner: None,
            results: None,
            last_error: None,
            auto_started: false,
        }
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

    fn stackup_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Stackup");
        ui.separator();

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

        let resp = compact_stackup_list_ui(
            ui,
            &mut self.config.stackup,
            &mut self.selected_layer,
            Some(self.config.signal_layer_index),
        );
        if let Some(remapped) = resp.remapped_active_signal {
            self.config.signal_layer_index = remapped;
        }

        ui.add_space(6.0);
        let overlay = self.diagram_overlay();
        stackup_diagram_ui(
            ui,
            &self.config.stackup,
            LengthUnit::Mm,
            &overlay,
            &mut self.selected_layer,
        );
    }

    fn parameters_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Parameters");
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
            if ui
                .radio_value(&mut is_diff, true, "Differential Pair")
                .clicked()
            {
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
        ui.strong("Mesh & Padding");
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
    }

    fn impedance_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui.heading("Impedance");
        ui.separator();

        let is_running = self.runner.is_some();
        if ui
            .add_enabled(
                !is_running,
                egui::Button::new("Solve 2D Cross-Section")
                    .min_size(egui::Vec2::new(ui.available_width(), 28.0)),
            )
            .clicked()
        {
            self.trigger_solve(ctx);
        }

        if let Some(err) = &self.last_error {
            ui.add_space(6.0);
            ui.colored_label(Color32::from_rgb(239, 68, 68), err);
        }

        let Some(res) = &self.results else {
            ui.add_space(6.0);
            ui.label(if is_running {
                "Solving 2D quasi-TEM system..."
            } else {
                "Click Solve to compute impedance and fields."
            });
            return;
        };

        ui.add_space(8.0);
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
                ui.label("Worker time");
                ui.label(format!("{:.2} ms", res.profile.total_ns as f64 * 1e-6));
                ui.end_row();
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
    }
}

impl Page2d for TransmissionLine2dDriver {
    fn page_title(&self) -> &'static str {
        "Calculator"
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if !self.auto_started {
            self.auto_started = true;
            self.trigger_solve(ctx);
        }
        if let Some(runner) = self.runner.as_mut()
            && let Some(outcome) = runner.poll()
        {
            self.runner = None;
            match outcome {
                Ok(res) => {
                    record_worker_profile(&res.profile);
                    self.results = Some(res);
                    self.last_error = None;
                }
                Err(err) => {
                    self.last_error = Some(err);
                }
            }
        }
    }

    fn is_running(&self) -> bool {
        self.runner.is_some()
    }

    fn page_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        egui::Panel::left("tline_2d_stackup")
            .resizable(true)
            .default_size(360.0)
            .min_size(280.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.stackup_ui(ui, &ctx);
                });
            });

        egui::Panel::right("tline_2d_impedance")
            .resizable(true)
            .default_size(320.0)
            .min_size(260.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.impedance_ui(ui, &ctx);
                });
            });

        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                self.parameters_ui(ui);
            });
        });
    }

    fn workbench_data(&self) -> Option<Workbench2dData<'_>> {
        let res = self.results.as_ref()?;
        Some(Workbench2dData {
            discrete: &res.discrete,
            report: &res.mesh,
            solutions: &res.solutions,
        })
    }
}

/// Interactive `egui` page for 2D quasi-TEM transmission-line cross-section design,
/// wrapped in [`Workbench2dUi`].
pub struct TransmissionLine2dPage {
    shell: Workbench2dUi<TransmissionLine2dDriver>,
}

impl Default for TransmissionLine2dPage {
    fn default() -> Self {
        Self::new()
    }
}

impl TransmissionLine2dPage {
    pub fn new() -> Self {
        Self {
            shell: Workbench2dUi::new(TransmissionLine2dDriver::new()),
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.shell.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.shell.ui(ui);
    }
}
