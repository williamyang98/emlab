//! Interactive 3D Via Designer page (`Via3dDriver` + `Via3dPage`), enabled by the `ui` feature.
//!
//! Layout mirrors `transmission_line_3d`:
//! - `Calculator` (default, starts paused): 3-column workspace (`Via Stackup` with Top `X–Y` +
//!   Side `X–Z` 2D schematic views | `Parameters` with `egui::Sides`-aligned inputs, inline `▾`
//!   dielectric preset pickers, and inline `🔍` goal-seek buttons | `Impedance` with `Z0 target`,
//!   the 3D simulation results kept apart from live estimates and geometry, `Preview 3D`, and
//!   `Calculate`).
//! - `Parameter Search (N)`: convergence graph (FDTD + 2D coax theoretical curve + target),
//!   frequency evaluation settings, and saved per-point configs/results for inspection.
//! - `Optimiser (N)`: joint TDR fit of the microstrips and the whole via body, with the parameter
//!   ranges, the original against the best design, and every run saved for inspection.
//! - `Measurements`: Port voltages, TDR (time or distance), Via `Z0(f)`, and S-parameters.
//! - Built-in `Workbench` & `Profiler` views for 3D FDTD / Geometry / Mesh inspection.

mod layers;
mod optimiser_tab;
mod search;
mod tdr_view;

use std::sync::Arc;

use ec_fdtd_3d::{PulsedRun as _, grid::FieldData};
use egui_extras::{Size, StripBuilder};
use gpu_common::{GpuContext, PollMode};
use pcb_stackup::LengthUnit;
use search_ui::{SearchAction, SearchPanel, SearchView};
use visualiser_ui::{
    app::VisualiserUi,
    driver::{RunProgress, SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    plot_panel::PolarPlotState,
    pulsed_driver::{PulsedBake, PulsedDriver},
    report::{MetricCheck, MetricStatus, PlotData, PlotSeries},
    ui::{
        self, Action, Actions, CalculateAction, Dock, LengthSetting, Mesher3dFields, MetricRow, PlotItem, TabId,
        TabSpec, ViewId, ViewSpec, icons, theme,
    },
};

use crate::{
    FeedEnd, FeedSizing, TraceWidth, ViaConfig, ViaProbeSet, ViaResults, ViaSearchParam, ViaSimulation,
    ViaTopology,
    s11_limit_ghz,
};
use optimiser_tab::OptimiserState;
use tdr_view::{TdrLine, TdrView, TdrViewState, tdr_view_ui};

/// The via designer's page-specific view.
pub const VIA_DESIGN_VIEW: ViewId = ViewId("via_3d:view");
/// Full-width 3-column Via Stackup + Parameters + Impedance calculator.
pub const CALCULATOR_TAB: TabId = TabId("via_3d:calculator");
/// Parametric weighted binary search & convergence graph.
pub const SEARCH_TAB: TabId = TabId("via_3d:search");
/// Joint TDR optimiser over the microstrips and the via body.
pub const OPTIMISER_TAB: TabId = TabId("via_3d:optimiser");
/// Port voltages, TDR, `Z0(f)` and S-parameters.
pub const PLOTS_TAB: TabId = TabId("via_3d:plots");
/// Compact playback and impedance readout pinned in [`ViewId::WORKBENCH`]'s right dock.
pub const LIVE_SUMMARY_TAB: TabId = TabId("via_3d:live_summary");

/// Ring-down threshold matching the coaxial-via scenario check (2% of peak).
const RING_DOWN_PCT: f64 = 2.0;

fn bake(ctx: &GpuContext, config: &ViaConfig) -> Result<PulsedBake<ViaProbeSet>, String> {
    let stream = ctx.stream(Some("via_3d_page"));
    let (simulation, scene, discrete, report) = ViaSimulation::from_config(stream, config.clone())?;
    let (sim, run) = simulation.into_parts();
    let mode = if config.return_vias.is_some() {
        "Coaxial Via"
    } else {
        "Unstitched Via"
    };
    Ok(PulsedBake {
        title: format!("3D {mode} ({})", config.label()),
        z_slice: run.core_z_mid,
        sim,
        run,
        geometry: SceneGeometry {
            scene,
            discrete,
            report,
        },
    })
}

#[derive(Clone)]
enum CachedVia2dEstimate {
    SingleEnded(Option<f64>),
    Differential(Option<rf_math::DiffCoaxAnalytics>),
}

/// `(label, value)` rows of the Impedance card, grouped by where the numbers come from.
struct ImpedanceReadout {
    /// 3D FDTD results of the draft design: `—` until it has been simulated.
    simulated: Vec<(String, String)>,
    /// Which saved run `simulated` came from, when it is not the live one.
    source: Option<String>,
    /// 2D field solve and closed-form formulas, recomputed on every edit.
    estimates: Vec<(String, String)>,
    geometry: Vec<(String, String)>,
}

fn readout_rows_ui(ui: &mut egui::Ui, rows: &[(String, String)], estimate: bool) {
    for (label, value) in rows {
        egui::Sides::new().show(
            ui,
            |ui| {
                let label = egui::RichText::new(label);
                ui.label(if estimate {
                    label.weak()
                } else {
                    label.strong()
                });
            },
            |ui| {
                let value = egui::RichText::new(value);
                ui.label(if estimate { value.weak() } else { value });
            },
        );
        ui.add_space(2.0);
    }
}

/// Interactive [`WorkbenchPage`] for designing and simulating 3D PCB vias.
pub struct Via3dDriver {
    live: PulsedDriver<ViaProbeSet>,
    draft_config: ViaConfig,
    tdr_view: TdrViewState,
    selected_plot_index: usize,
    polar_state: PolarPlotState,

    // Calculator UI state
    unit: LengthUnit,
    selected_layer: Option<usize>,
    show_numeric_dimensions: bool,
    /// The 3D preview of the design, where the return vias are dragged.
    preview3d: crate::preview3d::Via3dPreview,
    preset_picker: visualiser_ui::ui::PresetPicker,
    /// Each preset's picture in the picker, by its index, kept so it's drawn once.
    preset_tiles: Vec<crate::preview3d::Via3dPreview>,
    cached_2d_estimate: Option<(ViaConfig, CachedVia2dEstimate)>,

    search: SearchPanel<ViaConfig>,

    optimiser: OptimiserState,

    /// The feed width solve running in the background, if any.
    feed_sizing: Option<FeedSizing>,
    /// The feed cross-section wanted next and when it was first wanted (UI seconds): a solve
    /// starts once it has held still for [`FEED_SOLVE_DEBOUNCE_S`].
    feed_wanted: Option<(String, f64)>,
}

/// How long the feed cross-section must stay unchanged before its 2D solve starts (seconds).
const FEED_SOLVE_DEBOUNCE_S: f64 = 0.4;

/// What the shared mesher form edits.
fn mesher_fields(config: &mut ViaConfig) -> Mesher3dFields<'_> {
    Mesher3dFields {
        resolution_m: &mut config.resolution_m,
        resolution_range_m: 0.025e-3..=0.4e-3,
        presets_m: &ViaConfig::SWEEP_M,
        min_z_step_m: Some(&mut config.min_z_step_m),
        f_max_hz: Some(&mut config.f_max_hz),
        domain: vec![
            LengthSetting {
                label: "Board width",
                help: "Width of the board across the traces. It must hold the via and its return vias.",
                value_m: &mut config.board_width_m,
                range_m: 1.0e-3..=30.0e-3,
            },
            LengthSetting {
                label: "Past the ports",
                help: "Board between each port and the absorbing layer, along the traces.",
                value_m: &mut config.port_margin_m,
                range_m: 0.2e-3..=10.0e-3,
            },
            LengthSetting {
                label: "Air above/below",
                help: "Air between the board and the absorbing layers.",
                value_m: &mut config.air_padding_m,
                range_m: 0.2e-3..=20.0e-3,
            },
        ],
        pml_cells: &mut [],
    }
}

impl Via3dDriver {
    /// Creates a new driver initialized with the 0.1 mm 4-layer coaxial via preset, starting
    /// paused in design/preview mode.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, String> {
        let first = ViaConfig::preset_at_resolution(0, ViaConfig::SWEEP_M[1]).expect("a preset");
        Self::with_config(device, queue, first)
    }

    pub fn with_config(
        device: wgpu::Device,
        queue: wgpu::Queue,
        config: ViaConfig,
    ) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let baked = bake(&ctx, &config)?;
        let search = SearchPanel::new(&config);
        Ok(Self {
            // Starts paused, so users can design before they simulate.
            live: PulsedDriver::new(ctx, baked),
            draft_config: config,
            tdr_view: TdrViewState::default(),
            selected_plot_index: 1, // Start on Reflectometer (TDR)
            polar_state: PolarPlotState::default(),
            unit: LengthUnit::Mm,
            selected_layer: Some(0),
            show_numeric_dimensions: false,
            preview3d: crate::preview3d::Via3dPreview::new(),
            preset_picker: visualiser_ui::ui::PresetPicker::default(),
            preset_tiles: Vec::new(),
            cached_2d_estimate: None,
            search,
            optimiser: OptimiserState::default(),
            feed_sizing: None,
            feed_wanted: None,
        })
    }

    pub fn gpu_context(&self) -> &GpuContext {
        self.live.gpu_context()
    }

    pub fn active_config(&self) -> &ViaConfig {
        &self.live.run().config
    }

    pub fn results(&self) -> &ViaResults {
        self.live.results()
    }

    /// Applies `next_config`, rebuilding and rebaking the FDTD grid and starting simulation.
    pub fn rebake(&mut self, next_config: ViaConfig) {
        self.rebake_with_run_state(next_config, true, true);
    }

    /// Rebuilds the simulation from `next_config` without starting FDTD stepping.
    pub fn rebake_paused(&mut self, next_config: ViaConfig) {
        self.rebake_with_run_state(next_config, false, true);
    }

    fn rebake_with_run_state(
        &mut self,
        next_config: ViaConfig,
        start_running: bool,
        sync_draft: bool,
    ) {
        let baked = bake(self.live.gpu_context(), &next_config);
        if self.live.replace(baked, start_running) && sync_draft {
            self.draft_config = next_config;
        }
    }

    /// Starts a search around the draft, from any inline `🔍` button or the search tab.
    fn trigger_param_search(&mut self, param: Option<ViaSearchParam>) {
        if let Some(param) = param {
            self.search.select_param(param, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.live.last_error = Some(err);
            return;
        }
        self.clear_inspection();
        match self.search.start(&self.draft_config) {
            Ok(config) => self.run_search_config(config),
            Err(err) => self.live.last_error = Some(err),
        }
    }

    fn run_search_config(&mut self, config: ViaConfig) {
        self.rebake_with_run_state(config, true, false);
        if let Some(err) = self.live.last_error.clone() {
            self.search.fail(err);
        }
    }

    /// Whether a parametric search or the optimiser is driving the simulation.
    fn is_searching(&self) -> bool {
        self.search.is_running() || self.optimiser.is_running()
    }

    /// Shows the live run again instead of a saved search or optimiser run.
    fn clear_inspection(&mut self) {
        self.search.clear_inspection();
        self.optimiser.inspected = None;
    }

    /// Sets the impedance target everywhere it applies: ports, automatic trace width, searches.
    fn set_target_ohms(&mut self, target: f64) {
        self.search.form.target_value = target;
        self.draft_config.port_ohms = target;
        let config = &mut self.draft_config;
        for width in [Some(&mut config.trace_width), config.exit_trace_width.as_mut()] {
            if let Some(TraceWidth::AutoTargetOhms(z)) = width {
                *z = target;
            }
        }
    }

    fn stop_search(&mut self) {
        if self.optimiser.is_running() {
            self.optimiser.stop();
            self.live.halt();
        }
        if self.search.is_running() {
            self.search.stop();
            self.live.halt();
        }
    }

    /// Records the completed run and launches the next one, or drafts the best config.
    fn advance_search(&mut self) {
        let results = self.live.results().clone();
        match self.search.record_adjusted(self.active_config().clone(), results) {
            Ok(Some(next)) => self.run_search_config(next),
            Ok(None) => {
                self.live.halt();
                if let Some(best) = self.search.best() {
                    self.draft_config = best.config.clone();
                }
            }
            Err(err) => {
                self.live.halt();
                self.live.last_error = Some(err);
            }
        }
    }

    fn displayed_results(&self) -> &ViaResults {
        if let Some(point) = self.optimiser.inspected_point() {
            return &point.results;
        }
        if let Some((_, point)) = self.search.inspected() {
            return &point.results;
        }
        self.live.results()
    }

    fn build_plots(&self) -> Vec<PlotData> {
        let res = self.displayed_results();
        let mut plots = vec![PlotData {
            title: "Port voltages".to_owned(),
            x_label: "Time (ps)".to_owned(),
            y_label: "V".to_owned(),
            series: vec![
                PlotSeries::solid("V1(t)", res.port_voltages.v1_trace()),
                PlotSeries::solid("V2(t)", res.port_voltages.v2_trace()),
            ],
        }];

        let tdr_plot = if let Some(tdr) = &res.tdr {
            let (x_label, main_series, ideal_series) = if self.tdr_view.by_distance {
                (
                    "Distance along path (mm)".to_owned(),
                    tdr.by_distance_mm.clone(),
                    tdr.ideal_profile_distance_mm.clone(),
                )
            } else {
                (
                    "Round-trip time (ps)".to_owned(),
                    tdr.by_time_ps.clone(),
                    tdr.ideal_profile.clone(),
                )
            };
            let mut series = vec![PlotSeries::solid("FDTD Z", main_series)];
            if !ideal_series.is_empty() {
                series.push(PlotSeries::dashed("Ideal sections", ideal_series));
            }
            PlotData {
                title: "Reflectometer (TDR)".to_owned(),
                x_label,
                y_label: "Z (Ω)".to_owned(),
                series,
            }
        } else {
            PlotData {
                title: "Reflectometer (TDR)".to_owned(),
                x_label: "Round-trip time (ps)".to_owned(),
                y_label: "Z (Ω)".to_owned(),
                series: Vec::new(),
            }
        };
        plots.push(tdr_plot);

        if let Some(via_z) = &res.via_impedance {
            let flat = |z: f64| {
                via_z
                    .curve_ghz_ohms
                    .iter()
                    .map(|p| [p[0], z])
                    .collect::<Vec<_>>()
            };
            let mut series = vec![PlotSeries::solid(
                "FDTD (two-plane)",
                via_z.curve_ghz_ohms.clone(),
            )];
            if let Some(z2d) = via_z.theory_2d_ohms {
                series.push(PlotSeries::dashed("Approx. (2D BEM)", flat(z2d)));
            }
            if let Some(zcf) = via_z.theory_closed_form_ohms {
                series.push(PlotSeries::dashed("Approx. (Closed form)", flat(zcf)));
            }
            plots.push(PlotData {
                title: "Via impedance Z0(f)".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "Z0 (Ω)".to_owned(),
                series,
            });
        }

        let sp_plot = if let Some(sp) = &res.sparams {
            let cutoff_ghz = res.core_cutoff_hz * 1e-9;
            let mut series = vec![
                PlotSeries::solid("|S11|", sp.s11_db()),
                PlotSeries::solid("|S21|", sp.s21_db()),
            ];
            if cutoff_ghz.is_finite() {
                series.push(PlotSeries::dashed(
                    "Core parallel-plate cutoff",
                    vec![[cutoff_ghz, -40.0], [cutoff_ghz, 0.0]],
                ));
            }
            for stub in self.active_config().stubs() {
                let f_ghz = stub.quarter_wave_hz * 1e-9;
                if f_ghz <= 1e-9 * self.active_config().f_max_hz {
                    series.push(PlotSeries::dashed(
                        format!("{} stub λ/4", stub.side.label()),
                        vec![[f_ghz, -40.0], [f_ghz, 0.0]],
                    ));
                }
            }
            PlotData {
                title: "S-parameters".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "dB".to_owned(),
                series,
            }
        } else {
            PlotData {
                title: "S-parameters".to_owned(),
                x_label: "Frequency (GHz)".to_owned(),
                y_label: "dB".to_owned(),
                series: Vec::new(),
            }
        };
        plots.push(sp_plot);

        plots
    }

    fn build_metrics(&self) -> Vec<MetricCheck> {
        let res = self.displayed_results();
        let cfg = self.active_config();
        let mut metrics = Vec::new();

        if !res.complete {
            metrics.push(MetricCheck {
                name: "Pulse progress".to_owned(),
                measured: format!("{} / {} steps", res.steps_completed, res.total_steps),
                expected: "Complete".to_owned(),
                error: "—".to_owned(),
                status: MetricStatus::Pending,
            });
            return metrics;
        }

        if let Some(via_z) = &res.via_impedance
            && let (Some(z0), Some(theory)) = (via_z.median_z0_ohms, via_z.theory_2d_ohms)
        {
            let err = z0 / theory - 1.0;
            let tol = cfg.coax_z0_tolerance();
            metrics.push(MetricCheck {
                name: "Via Z0 (two-plane)".to_owned(),
                measured: format!("{z0:.2} Ω"),
                expected: format!("{theory:.2} Ω (±{:.0}%)", 100.0 * tol),
                error: format!("{:+.2}%", 100.0 * err),
                status: if err.abs() <= tol {
                    MetricStatus::Pass
                } else {
                    MetricStatus::Fail
                },
            });
        }

        if let Some(tdr) = &res.tdr {
            if let Some(coax_tdr) = tdr.coax_section_ohms {
                metrics.push(MetricCheck {
                    name: "Core TDR level".to_owned(),
                    measured: format!("{coax_tdr:.2} Ω"),
                    expected: format!("{:.1} Ω nom.", cfg.port_ohms),
                    error: "—".to_owned(),
                    status: MetricStatus::Pass,
                });
            }
            if let (Some(lo), Some(hi)) = (tdr.z_min_ohms, tdr.z_max_ohms) {
                metrics.push(MetricCheck {
                    name: "TDR range".to_owned(),
                    measured: format!("{lo:.1} – {hi:.1} Ω"),
                    expected: format!("{:.1} Ω nom.", cfg.port_ohms),
                    error: format!("Δ {:.1} Ω", hi - lo),
                    status: MetricStatus::Pass,
                });
            }
        }

        if let Some(tail) = res.tail_pct_of_peak {
            metrics.push(MetricCheck {
                name: "Board rang down".to_owned(),
                measured: format!("{tail:.2}% of peak"),
                expected: format!("< {RING_DOWN_PCT:.1}%"),
                error: "—".to_owned(),
                status: if tail < RING_DOWN_PCT {
                    MetricStatus::Pass
                } else {
                    MetricStatus::Fail
                },
            });
        }

        metrics
    }
}

impl SimSource for Via3dDriver {
    fn field_data(&self) -> FieldData {
        self.live.field_data()
    }

    fn status(&self) -> SourceStatus {
        self.live.status()
    }

    fn run_progress(&self) -> RunProgress {
        let name = match (self.search.run_count(), self.optimiser.progress_label()) {
            (Some((run, max)), _) => format!("Search {run}/{max}"),
            (_, Some(run)) => run,
            _ => "Simulating".to_owned(),
        };
        self.live.progress_of(&name)
    }

    fn suggested_z_slice(&self) -> usize {
        self.live.suggested_z_slice()
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        self.live.scene_overlay()
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        self.live.scene_geometry()
    }

    fn set_running(&mut self, running: bool) {
        self.live.set_running(running);
    }

    fn step(&mut self, steps: usize) {
        if let Err(err) = self.live.try_step(steps) {
            self.optimiser.fail(&err);
            self.search.fail(err);
        }
    }

    fn reset(&mut self) {
        self.live.reset();
    }

    fn poll(&mut self) -> SourceEvents {
        let readback = self.live.poll_readback();
        let mut repaint = readback.updated || !readback.drained;
        if self.is_searching() {
            repaint = true;
            if readback.drained && self.live.results().complete {
                if self.optimiser.is_running() {
                    self.advance_optimiser();
                } else {
                    self.advance_search();
                }
            }
        }
        self.live.take_events(repaint)
    }
}

impl WorkbenchPage for Via3dDriver {
    fn toolbar_ui(&mut self, ui: &mut egui::Ui, _actions: &mut Actions) -> bool {
        let running = self.live.is_running() || self.is_searching();
        match ui::calculate_bar(ui, running, &self.draft_config.validate()) {
            Some(CalculateAction::Calculate) => {
                self.clear_inspection();
                self.rebake(self.draft_config.clone());
            }
            Some(CalculateAction::Stop) => {
                self.stop_search();
                self.set_running(false);
            }
            None => {}
        }
        true
    }

    fn views(&self) -> Vec<ViewSpec> {
        vec![
            ViewSpec::new(VIA_DESIGN_VIEW, icons::ICON_LAYERS, "Via Designer")
                .hover("3D via stackup calculator with a 3D preview, and parametric FDTD search"),
        ]
    }

    fn tabs(&self) -> Vec<TabSpec> {
        let search_title = self.search.tab_title();
        vec![
            TabSpec::new(CALCULATOR_TAB, "Calculator", Dock::Center).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(SEARCH_TAB, search_title, Dock::Center).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(OPTIMISER_TAB, self.optimiser.tab_title(), Dock::Center)
                .in_view(VIA_DESIGN_VIEW),
            TabSpec::new(PLOTS_TAB, "Measurements", Dock::Center).in_view(VIA_DESIGN_VIEW),
            TabSpec::new(LIVE_SUMMARY_TAB, "Via Run", Dock::Right),
        ]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, actions: &mut Actions) {
        match id {
            CALCULATOR_TAB => self.calculator_ui(ui, actions),
            SEARCH_TAB => self.search_tab_ui(ui),
            OPTIMISER_TAB => self.optimiser_tab_ui(ui),
            PLOTS_TAB => self.plots_ui(ui),
            LIVE_SUMMARY_TAB => self.live_summary_ui(ui),
            _ => {}
        }
    }
}

impl Via3dDriver {
    /// Full-width 3-column Calculator layout: Via Stackup (Top + Side 2D views) | Parameters | Impedance.
    /// Keeps the 2D feed solve for the draft design going in the background: drops a solve the
    /// design has moved on from, starts one once the design holds still, and polls it.
    fn drive_feed_sizing(&mut self, ctx: &egui::Context) {
        let cfg = &self.draft_config;
        let wanted = FeedEnd::ALL
            .into_iter()
            .find(|&end| cfg.has_auto_width(end) && cfg.solved_feed(end).is_none())
            .filter(|_| cfg.validate().is_ok())
            .and_then(|end| Some((end, crate::feed2d::feed_key(cfg, end)?)));
        if self
            .feed_sizing
            .as_ref()
            .is_some_and(|s| wanted.as_ref().is_none_or(|(_, k)| k != s.key()))
        {
            self.feed_sizing = None;
        }
        let now = ctx.input(|i| i.time);
        match (&wanted, &self.feed_sizing) {
            (None, _) => self.feed_wanted = None,
            (Some((end, key)), None) => {
                let since = match &self.feed_wanted {
                    Some((k, t)) if k == key || k.is_empty() => *t,
                    _ => {
                        self.feed_wanted = Some((key.clone(), now));
                        now
                    }
                };
                if now - since >= FEED_SOLVE_DEBOUNCE_S {
                    self.feed_sizing = FeedSizing::new(cfg, *end).ok();
                } else {
                    ctx.request_repaint_after(std::time::Duration::from_secs_f64(
                        FEED_SOLVE_DEBOUNCE_S - (now - since),
                    ));
                }
            }
            (Some(_), Some(_)) => {}
        }
        if let Some(sizing) = &mut self.feed_sizing {
            let repaint = ctx.clone();
            if sizing.poll(move || repaint.request_repaint()).is_some() {
                self.feed_sizing = None;
                // The other feed, if it still needs solving, starts at once: the design has
                // already held still.
                self.feed_wanted = Some((String::new(), f64::NEG_INFINITY));
                // The width changed under the design: the search's 2D estimate follows it.
                self.search.sync_with_config(&self.draft_config);
                ctx.request_repaint();
            }
        }
    }

    /// Whether a 2D feed solve is waiting or running for the draft design.
    fn feed_solving(&self) -> bool {
        self.feed_sizing.is_some() || self.feed_wanted.is_some()
    }

    fn calculator_ui(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
        self.drive_feed_sizing(ui.ctx());
        self.search.sync_with_config(&self.draft_config);
        let mut pending_search_param: Option<ViaSearchParam> = None;

        StripBuilder::new(ui)
            .size(Size::relative(0.35).at_least(220.0))
            .size(Size::relative(0.37).at_least(240.0))
            .size(Size::remainder().at_least(200.0))
            .clip(true)
            .horizontal(|mut strip| {
                // =====================================================================
                // COLUMN 1: VIA STACKUP (stackup editor above the 3D preview)
                // =====================================================================
                strip.cell(|ui| {
                    ui::card(ui, None, |ui| {
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui::section_header(ui, "Stackup");
                            },
                            |ui| {
                                let eye = if self.show_numeric_dimensions {
                                    icons::ICON_VISIBILITY
                                } else {
                                    icons::ICON_VISIBILITY_OFF
                                };
                                if ui
                                    .add(ui::icon_button(eye))
                                    .on_hover_text(if self.show_numeric_dimensions {
                                        "Showing numeric values (click for symbolic labels)"
                                    } else {
                                        "Showing symbolic labels (click for numeric values)"
                                    })
                                    .clicked()
                                {
                                    self.show_numeric_dimensions = !self.show_numeric_dimensions;
                                }
                            },
                        );
                        ui.add_space(4.0);

                        // Preset picker: shows which preset the design still matches, if any.
                        let presets = ViaConfig::presets();
                        let res = self.draft_config.resolution_m;
                        let current = presets.iter().position(|(_, p)| {
                            ViaConfig { resolution_m: res, ..p.clone() } == self.draft_config
                        });
                        let label = current.map_or("Custom design", |i| presets[i].0);
                        let unit = self.unit;
                        let tiles = std::cell::RefCell::new(&mut self.preset_tiles);
                        let picked = self.preset_picker.show(
                            ui,
                            "via_3d",
                            label,
                            || ViaConfig::presets().into_iter().enumerate().collect::<Vec<_>>(),
                            |(_, (name, _))| name,
                            |ui, rect, (i, (_, config))| {
                                let mut tiles = tiles.borrow_mut();
                                if tiles.len() <= *i {
                                    tiles.resize_with(i + 1, crate::preview3d::Via3dPreview::thumbnail);
                                }
                                tiles[*i].set_config(config);
                                tiles[*i].paint(ui, rect, unit);
                            },
                        );
                        // Starting from a preset keeps the cell size.
                        if let Some((i, _)) = picked
                            && Some(i) != current
                            && let Some(next) = ViaConfig::preset_at_resolution(i, res)
                        {
                            self.search.form.target_value = next.port_ohms;
                            self.draft_config = next;
                            self.selected_layer = None;
                            self.search.sync_with_config(&self.draft_config);
                        }
                        ui.add_space(4.0);

                        // Single-ended / Differential selector
                        let was_diff = self.draft_config.is_differential();
                        let mut want_diff = was_diff;
                        egui::ComboBox::from_id_salt("via_3d:topology")
                            .width(ui.available_width())
                            .selected_text(if want_diff {
                                "differential"
                            } else {
                                "single-ended"
                            })
                            .show_ui(ui, |ui| {
                                ui.selectable_value(&mut want_diff, false, "single-ended");
                                ui.selectable_value(&mut want_diff, true, "differential");
                            });
                        if want_diff != was_diff {
                            let res = self.draft_config.resolution_m;
                            let old = &self.draft_config;
                            let mut next = ViaConfig::fab_through_hole(
                                old.stackup.clone(),
                                old.entry_layer,
                                old.exit_layer,
                                want_diff,
                                false,
                                res,
                            );
                            let target = if want_diff { 100.0 } else { 50.0 };
                            next.stackup = old.stackup.clone();
                            next.entry_layer = old.entry_layer;
                            next.exit_layer = old.exit_layer;
                            next.drill = old.drill;
                            next.backdrill_top = old.backdrill_top;
                            next.backdrill_bottom = old.backdrill_bottom;
                            next.non_functional_pads = old.non_functional_pads;
                            next.pour = old.pour;
                            next.barrel_radius_m = old.barrel_radius_m;
                            // The ring keeps its size and span; its angles start from the
                            // preset's, as a pair's ring differs from a single via's.
                            next.return_vias = old.return_vias.as_ref().map(|ring| {
                                let mut ring = ring.clone();
                                if let Some(preset) = &next.return_vias {
                                    ring.angles = preset.angles.clone();
                                }
                                ring
                            });
                            self.draft_config = next;
                            self.search.form.target_value = target;
                            self.search.sync_with_config(&self.draft_config);
                        }
                        ui.add_space(4.0);

                        // Shared compact stackup editor + 3D preview
                        egui::ScrollArea::vertical()
                            .id_salt("via_3d:diagrams_scroll")
                            .show(ui, |ui| {
                                let table_resp = pcb_stackup::ui::compact_stackup_list_ui(
                                    ui,
                                    &mut self.draft_config.stackup,
                                    &mut self.selected_layer,
                                    None,
                                );
                                if table_resp.changed {
                                    self.draft_config.fit_layers_to_stackup();
                                    self.search.sync_with_config(&self.draft_config);
                                }
                                ui.add_space(6.0);
                                self.preview3d.settings.numeric = self.show_numeric_dimensions;
                                let size = egui::vec2(ui.available_width().max(240.0), 380.0);
                                let (_, changed) =
                                    self.preview3d.edit(ui, &mut self.draft_config, size, self.unit);
                                self.show_numeric_dimensions = self.preview3d.settings.numeric;
                                if changed {
                                    self.search.sync_with_config(&self.draft_config);
                                }
                            });
                    });
                });

                // =====================================================================
                // COLUMN 2: PARAMETERS (2-column aligned grid + inline 🔍)
                // =====================================================================
                strip.cell(|ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("via_3d:params_scroll")
                        .show(ui, |ui| {
                            ui::card(ui, Some("Parameters"), |ui| {
                                ui.add_space(4.0);
                                let is_searching = self.is_searching();
                                let active_search_param = self.search.searched_param();

                                ui.columns(2, |cols| {
                                    // --- LEFT SUB-COLUMN: Unit, Stackup Heights, Dielectrics, Feed Trace ---
                                    {
                                        let ui = &mut cols[0];
                                        ui.label(egui::RichText::new("Size Unit").strong());
                                        egui::ComboBox::from_id_salt("via_3d:size_unit")
                                            .width(ui.available_width())
                                            .selected_text(self.unit.label())
                                            .show_ui(ui, |ui| {
                                                for &u in &LengthUnit::ALL {
                                                    ui.selectable_value(&mut self.unit, u, u.label());
                                                }
                                            });
                                        ui.add_space(8.0);

                                        let diel_rows: Vec<(usize, usize, String)> = self
                                            .draft_config
                                            .stackup
                                            .layers
                                            .iter()
                                            .enumerate()
                                            .filter_map(|(idx, l)| {
                                                let di = self
                                                    .draft_config
                                                    .stackup
                                                    .dielectric_symbol_index(idx)?;
                                                Some((idx, di, l.name.clone()))
                                            })
                                            .collect();

                                        for (layer_idx, di, name) in &diel_rows {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "{name} Height ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let param = ViaSearchParam::LayerThickness(*layer_idx);
                                            let (_, h_search) = param_length_row(
                                                ui,
                                                &format!("H{di}"),
                                                &mut self.draft_config.stackup.layers[*layer_idx]
                                                    .thickness_m,
                                                self.unit,
                                                0.01e-3..=6.0e-3,
                                                active_search_param == Some(param),
                                                !is_searching,
                                            );
                                            if h_search {
                                                pending_search_param = Some(param);
                                            }
                                            ui.add_space(6.0);
                                        }

                                        ui.label(
                                            egui::RichText::new("Copper Thickness (µm)").strong(),
                                        )
                                        .on_hover_text(
                                            "Of the traces, pads and pour, or the plane, on each copper layer: \
                                             1 oz is 35 µm. At 0 they are thin sheets.",
                                        );
                                        for (n, layer_idx) in
                                            self.draft_config.copper_indices().into_iter().enumerate()
                                        {
                                            let layer = &mut self.draft_config.stackup.layers[layer_idx];
                                            copper_thickness_row(ui, n, &layer.name, &mut layer.thickness_m);
                                            ui.add_space(3.0);
                                        }
                                        ui.add_space(4.0);

                                        if !diel_rows.is_empty() {
                                            ui.label(
                                                egui::RichText::new("Dielectric Constant").strong(),
                                            );
                                            for (layer_idx, di, _) in &diel_rows {
                                                let param = ViaSearchParam::LayerEpsilonR(*layer_idx);
                                                let (mut er, mut mat_name) = match &self
                                                    .draft_config
                                                    .stackup
                                                    .layers[*layer_idx]
                                                    .kind
                                                {
                                                    pcb_stackup::StackupLayerKind::Dielectric {
                                                        epsilon_r,
                                                        material,
                                                        ..
                                                    } => (*epsilon_r, material.clone()),
                                                    _ => continue,
                                                };
                                                let (changed, er_search) = param_dielectric_er_row(
                                                    ui,
                                                    &format!("ER{di}"),
                                                    &mut er,
                                                    &mut mat_name,
                                                    active_search_param == Some(param),
                                                    !is_searching,
                                                );
                                                if changed
                                                    && let pcb_stackup::StackupLayerKind::Dielectric {
                                                        epsilon_r,
                                                        material,
                                                        ..
                                                    } = &mut self.draft_config.stackup.layers
                                                        [*layer_idx]
                                                        .kind
                                                {
                                                    *epsilon_r = er;
                                                    *material = mat_name;
                                                }
                                                if er_search {
                                                    pending_search_param = Some(param);
                                                }
                                                ui.add_space(4.0);
                                            }
                                        }
                                        ui.add_space(4.0);

                                        trace_widths_ui(ui, &mut self.draft_config, self.unit);

                                        // Differential Trace Gap S (with 45° dogbone fanout)
                                        if let ViaTopology::Differential { trace_gap_m, .. } =
                                            &mut self.draft_config.topology
                                        {
                                            ui.add_space(6.0);
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Trace Gap ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            )
                                            .on_hover_text(
                                                "Edge-to-edge gap between the parallel entry/exit differential microstrips (45° dogbone fanout connects to the via pads)",
                                            );
                                            let (_, gap_search) = param_length_row(
                                                ui,
                                                "S",
                                                trace_gap_m,
                                                self.unit,
                                                0.05e-3..=2.0e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::TraceGap),
                                                !is_searching,
                                            );
                                            if gap_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::TraceGap);
                                            }
                                        }
                                    }

                                    // --- RIGHT SUB-COLUMN: Via Pitch (diff), Barrel, Pad, Antipad, Return Vias ---
                                    {
                                        let ui = &mut cols[1];
                                        if let ViaTopology::Differential { via_pitch_m, .. } =
                                            &mut self.draft_config.topology
                                        {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Via Pitch ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            )
                                            .on_hover_text(
                                                "Centre-to-centre spacing between the + and − differential via barrels",
                                            );
                                            let (_, p_search) = param_length_row(
                                                ui,
                                                "P",
                                                via_pitch_m,
                                                self.unit,
                                                0.4e-3..=3.5e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::ViaPitch),
                                                !is_searching,
                                            );
                                            if p_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::ViaPitch);
                                            }
                                            ui.add_space(6.0);
                                        }

                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Barrel Radius ({})",
                                                self.unit.label()
                                            ))
                                            .strong(),
                                        );
                                        let (_, rb_search) = param_length_row(
                                            ui,
                                            "Rb",
                                            &mut self.draft_config.barrel_radius_m,
                                            self.unit,
                                            0.05e-3..=1.0e-3,
                                            active_search_param
                                                == Some(ViaSearchParam::BarrelRadius),
                                            !is_searching,
                                        );
                                        if rb_search {
                                            pending_search_param =
                                                Some(ViaSearchParam::BarrelRadius);
                                        }
                                        ui.add_space(6.0);

                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Pad Diameter ({})",
                                                self.unit.label()
                                            ))
                                            .strong(),
                                        );
                                        egui::Sides::new().shrink_left().show(
                                            ui,
                                            |ui| {
                                                ui.add_sized(
                                                    [36.0, 24.0],
                                                    egui::Label::new(
                                                        egui::RichText::new("Dp")
                                                            .weak(),
                                                    ),
                                                );
                                                let mut d = self
                                                    .unit
                                                    .from_m(self.draft_config.pad_diameter_m);
                                                let input_w = ui.available_width().max(54.0);
                                                if ui
                                                    .add_sized(
                                                        [input_w, 24.0],
                                                        egui::DragValue::new(&mut d)
                                                            .speed(self.unit.drag_speed_in_unit())
                                                            .range(
                                                                self.unit.from_m(0.2e-3)
                                                                    ..=self.unit.from_m(2.5e-3),
                                                            ),
                                                    )
                                                    .changed()
                                                {
                                                    self.draft_config.pad_diameter_m =
                                                        self.unit.to_m(d);
                                                }
                                            },
                                            |_| {},
                                        );
                                        ui.add_space(6.0);

                                        ui.label(
                                            egui::RichText::new(format!(
                                                "Antipad Radius ({})",
                                                self.unit.label()
                                            ))
                                            .strong(),
                                        );
                                        let (_, ra_search) = param_length_row(
                                            ui,
                                            "Ra",
                                            &mut self.draft_config.antipad_radius_m,
                                            self.unit,
                                            0.15e-3..=2.5e-3,
                                            active_search_param
                                                == Some(ViaSearchParam::AntipadRadius),
                                            !is_searching,
                                        );
                                        if ra_search {
                                            pending_search_param =
                                                Some(ViaSearchParam::AntipadRadius);
                                        }
                                        ui.add_space(6.0);

                                        if let Some(ring) = &mut self.draft_config.return_vias {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Return Ring Radius ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let (_, rc_search) = param_length_row(
                                                ui,
                                                "Rc",
                                                &mut ring.radius_m,
                                                self.unit,
                                                0.3e-3..=3.0e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::RingRadius),
                                                !is_searching,
                                            );
                                            if rc_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::RingRadius);
                                            }
                                            ui.add_space(6.0);

                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Return Via Radius ({})",
                                                    self.unit.label()
                                                ))
                                                .strong(),
                                            );
                                            let (_, rr_search) = param_length_row(
                                                ui,
                                                "Rr",
                                                &mut ring.via.radius_m,
                                                self.unit,
                                                0.05e-3..=0.5e-3,
                                                active_search_param
                                                    == Some(ViaSearchParam::ReturnViaRadius),
                                                !is_searching,
                                            );
                                            if rr_search {
                                                pending_search_param =
                                                    Some(ViaSearchParam::ReturnViaRadius);
                                            }
                                            ui.add_space(6.0);
                                        }
                                    }
                                });

                                // Layers, drilling, pour and return vias, full width.
                                ui.add_space(4.0);
                                ui.separator();
                                if layers::via_layers_ui(ui, &mut self.draft_config, self.unit) {
                                    self.search.sync_with_config(&self.draft_config);
                                }
                                ui.add_space(4.0);
                                ui.separator();
                                if layers::return_vias_ui(ui, &mut self.draft_config) {
                                    self.search.sync_with_config(&self.draft_config);
                                }
                                });

                                ui::foldable_card(ui, "via_3d:mesher", "Mesher", false, |ui| {
                                    ui::mesher_3d_form(
                                        ui,
                                        self.unit,
                                        mesher_fields(&mut self.draft_config),
                                        None,
                                    );
                                    ui.add_space(4.0);
                                    ui.separator();
                                    let profile = ui::setting_row(
                                        ui,
                                        "Profile runs",
                                        "Records how long each part of a run takes, for the Profiler tab.",
                                        |ui| ui::checkbox(ui, &mut self.live.profile_runs, ""),
                                    );
                                    if profile.changed() {
                                        self.live.sync_profile_session();
                                    }
                                });
                            });
                });

                // =====================================================================
                // COLUMN 3: IMPEDANCE (Z0 target + Key-Value Readout + Calculate)
                // =====================================================================
                strip.cell(|ui| {
                    self.impedance_card_ui(ui, actions);
                });
            });

        if let Some(param) = pending_search_param {
            self.trigger_param_search(Some(param));
        }
    }

    fn impedance_card_ui(&mut self, ui: &mut egui::Ui, actions: &mut Actions) {
        let is_searching = self.is_searching();
        let validation = self.draft_config.validate();
        let simulated = self.simulated_draft().is_some();
        let outdated =
            !simulated && !self.live.is_running() && !is_searching && self.live.results().complete;

        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Impedance");
                },
                |ui| {
                    let badge = if is_searching {
                        "Searching (FDTD)"
                    } else if self.live.is_running() {
                        "Simulating..."
                    } else if simulated {
                        "Simulated (3D FDTD)"
                    } else if outdated {
                        "Design changed"
                    } else {
                        "Not simulated"
                    };
                    ui::chip(ui, badge);
                },
            );
            ui.add_space(6.0);

            // Z0 / Zdiff target input (syncs port_ohms, Auto feed width, and inline 🔍 buttons!)
            ui.horizontal(|ui| {
                let target_lbl = if self.draft_config.is_differential() {
                    "Zdiff target"
                } else {
                    "Z0 target"
                };
                ui.label(egui::RichText::new(target_lbl).weak());
                let mut target = self.search.form.target_value;
                if ui
                    .add_sized(
                        [ui.available_width(), 24.0],
                        egui::DragValue::new(&mut target)
                            .speed(0.5)
                            .range(10.0..=200.0)
                            .suffix(" Ω"),
                    )
                    .changed()
                {
                    self.set_target_ohms(target);
                }
            });
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);

            let readout = self.build_impedance_readout();
            egui::ScrollArea::vertical()
                .id_salt("via_3d:impedance_rows")
                .auto_shrink([false, true])
                .max_height((ui.available_height() - 96.0).max(120.0))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui::section_header(ui, "3D simulation (FDTD)");
                        if let Some(source) = &readout.source {
                            ui.weak(source);
                        }
                    });
                    ui.add_space(2.0);
                    readout_rows_ui(ui, &readout.simulated, false);
                    if outdated {
                        ui.colored_label(
                            ui::Tone::Warn.in_ui(ui),
                            "Design changed. Click Calculate to update.",
                        );
                    }

                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(4.0);
                    ui::section_header(ui, "Quick estimates (not simulated)").on_hover_text(
                        "Via: 2D field solve of the core cross-section. Traces: closed-form \
                         formulas. Neither includes the pads, antipads or layer transitions.",
                    );
                    ui.add_space(2.0);
                    readout_rows_ui(ui, &readout.estimates, true);

                    ui.add_space(4.0);
                    ui.separator();
                    ui.add_space(4.0);
                    ui::section_header(ui, "Geometry and mesh");
                    ui.add_space(2.0);
                    readout_rows_ui(ui, &readout.geometry, false);
                });

            if let Err(msg) = &validation {
                ui.add_space(4.0);
                ui.colored_label(ui.visuals().error_fg_color, msg);
            }

            ui.add_space(8.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                let dirty = self.draft_config != *self.active_config();
                if ui
                    .add_enabled(
                        dirty && validation.is_ok() && !is_searching,
                        egui::Button::new("Preview 3D"),
                    )
                    .on_hover_text("Bake into the 3D Workbench without starting FDTD")
                    .clicked()
                {
                    let next = self.draft_config.clone();
                    self.rebake_paused(next);
                }
            });
            ui.add_space(4.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                if ui
                    .button(ui::icon_text(icons::ICON_TUNE, "Go to Optimiser"))
                    .on_hover_text(
                        "Opens the Optimiser tab to tune the traces and via body together. \
                         Nothing runs until you start it there.",
                    )
                    .clicked()
                {
                    actions.push(Action::FocusTab(OPTIMISER_TAB));
                }
            });
        });
    }

    fn draft_2d_estimate(&mut self) -> CachedVia2dEstimate {
        let needs_recompute = self
            .cached_2d_estimate
            .as_ref()
            .is_none_or(|(cfg, _)| cfg != &self.draft_config);
        if needs_recompute {
            let est = if self.draft_config.is_differential() {
                CachedVia2dEstimate::Differential(
                    self.draft_config.diff_coax_2d().and_then(Result::ok),
                )
            } else {
                CachedVia2dEstimate::SingleEnded(
                    self.draft_config.coax_z0_2d().and_then(Result::ok),
                )
            };
            self.cached_2d_estimate = Some((self.draft_config.clone(), est));
        }
        self.cached_2d_estimate.as_ref().unwrap().1.clone()
    }

    /// Completed 3D results of exactly the draft design, and the saved run they came from when the
    /// live simulation holds another design: an applied optimiser or search result is often not
    /// the last one simulated.
    fn simulated_draft(&self) -> Option<(&ViaResults, Option<String>)> {
        let draft = &self.draft_config;
        if self.live.results().complete && *draft == *self.active_config() {
            return Some((self.live.results(), None));
        }
        if let Some((i, point)) = self.optimiser.run_of(draft) {
            return Some((&point.results, Some(format!("Optimiser run {}", i + 1))));
        }
        let i = self.search.points().iter().position(|point| point.config == *draft)?;
        Some((&self.search.points()[i].results, Some(format!("Search point #{}", i + 1))))
    }

    fn build_impedance_readout(&mut self) -> ImpedanceReadout {
        let estimate_2d = self.draft_2d_estimate();
        let cfg = &self.draft_config;
        let is_diff = cfg.is_differential();
        let (results, source) = self.simulated_draft().unzip();

        // Every row is always listed: `—` awaits a run, `n/a` means the run could not give it.
        let missing = if results.is_some() { "n/a" } else { "—" };
        let sim = |value: Option<String>| value.unwrap_or_else(|| missing.to_owned());
        let tdr = results.and_then(|r| r.tdr.as_ref());
        let sparams = results.and_then(|r| r.sparams.as_ref());
        let limit_ghz = s11_limit_ghz(cfg);
        let (z_name, s11_name, s21_name) = if is_diff {
            ("Zdiff", "Sdd11", "Sdd21")
        } else {
            ("Z0", "S11", "S21")
        };
        let simulated = vec![
            (
                format!("Via {z_name}"),
                sim(results
                    .and_then(|r| r.via_impedance.as_ref()?.median_z0_ohms)
                    .map(|z| format!("{z:.2} Ω"))),
            ),
            (
                format!("TDR Core {z_name}"),
                sim(tdr
                    .and_then(|t| t.coax_section_ohms)
                    .map(|z| format!("{z:.2} Ω"))),
            ),
            (
                "TDR Min / Max".to_owned(),
                sim(tdr
                    .and_then(|t| t.z_min_ohms.zip(t.z_max_ohms))
                    .map(|(lo, hi)| format!("{lo:.1} / {hi:.1} Ω"))),
            ),
            (
                format!("Worst |{s11_name}| (≤ {limit_ghz:.0} GHz)"),
                sim(sparams
                    .and_then(|s| s.worst_s11_db_below(limit_ghz))
                    .map(|db| format!("{db:.1} dB"))),
            ),
            (
                format!("Worst |{s21_name}| (≤ {limit_ghz:.0} GHz)"),
                sim(sparams
                    .and_then(|s| s.worst_s21_db_below(limit_ghz))
                    .map(|db| format!("{db:.2} dB"))),
            ),
            (
                "Ring-Down Tail".to_owned(),
                sim(results
                    .and_then(|r| r.tail_pct_of_peak)
                    .map(|pct| format!("{pct:.2} %"))),
            ),
        ];

        let ohms = |z: Option<f64>| z.map_or_else(|| "n/a".to_owned(), |z| format!("≈ {z:.2} Ω"));
        let mut estimates = Vec::new();
        match estimate_2d {
            CachedVia2dEstimate::SingleEnded(z) => {
                estimates.push(("Via Z0 (2D)".to_owned(), ohms(z)))
            }
            CachedVia2dEstimate::Differential(d) => {
                let d = d.as_ref();
                estimates.push(("Via Zdiff (2D)".to_owned(), ohms(d.map(|d| d.z_diff_ohms))));
                estimates.push(("Via Odd Z0 (2D)".to_owned(), ohms(d.map(|d| d.z0_odd_ohms))));
                estimates.push((
                    "Via Even Z0 (2D)".to_owned(),
                    ohms(d.and_then(|d| d.z0_even_ohms)),
                ));
                estimates.push((
                    "Via Common Z (2D)".to_owned(),
                    ohms(d.and_then(|d| d.z_common_ohms)),
                ));
                estimates.push((
                    "Via Coupling (2D)".to_owned(),
                    d.and_then(|d| d.coupling_k)
                        .map_or_else(|| "n/a".to_owned(), |k| format!("≈ {:.1} %", 100.0 * k)),
                ));
            }
        }
        // One row for both traces when they are the same line.
        let ends = if cfg.feeds_match() { &FeedEnd::ALL[..1] } else { &FeedEnd::ALL[..] };
        for &end in ends {
            let solved = cfg.has_auto_width(end).then(|| cfg.solved_feed(end));
            let source = match &solved {
                Some(Some(Ok(_))) => "2D",
                Some(Some(Err(_))) => "formula; 2D failed",
                Some(None) if self.feed_solving() => "formula; 2D solving…",
                _ => "formula",
            };
            let name = match ends.len() {
                1 => "Trace".to_owned(),
                _ => format!("Trace {}", end.port()),
            };
            let z = cfg.feed_line_analytics(end).ok().map(|(z, _)| z);
            estimates.push((format!("{name} {z_name} ({source})"), ohms(z)));
            if let Some(Some(Err(e))) = solved {
                estimates.push((format!("{name} 2D solve"), e));
            }
        }

        let mut geometry = vec![(
            "Via Type".to_owned(),
            match (is_diff, cfg.return_vias.is_some()) {
                (false, true) => "Single-Ended, Return Vias",
                (false, false) => "Single-Ended, No Return Vias",
                (true, true) => "Differential, Return Vias",
                (true, false) => "Differential, No Return Vias",
            }
            .to_owned(),
        )];
        geometry.push((
            "Drill".to_owned(),
            format!(
                "{} · L{} → L{}",
                cfg.via_kind().label(),
                cfg.entry_layer + 1,
                cfg.exit_layer + 1
            ),
        ));
        if !cfg.pour_layer_indices().is_empty() {
            let pour = cfg.pour;
            geometry.push((
                "Ground Pour".to_owned(),
                // Short enough for the readout column; the gaps are in the pour's settings.
                match (pour.fence, cfg.fence_layout()) {
                        (Some(_), Ok(Some(l))) if l.vias().count() > 0 => format!(
                            "{} fence vias at {}",
                            l.vias().count(),
                            self.unit.format(l.pitch_m)
                        ),
                        (Some(_), Err(_)) => "fence settings invalid".to_owned(),
                        (Some(_), _) => "no room for a fence".to_owned(),
                        (None, _)
                            if cfg.return_via_span_indices().is_some_and(|(a, b)| {
                                cfg.pour_layer_indices().iter().any(|i| (a..=b).contains(i))
                            }) =>
                        {
                            "tied by the return vias".to_owned()
                        }
                        (None, _) => "floating".to_owned(),
                    },
            ));
        }
        for stub in cfg.stubs() {
            geometry.push((
                format!("Stub ({})", stub.side.label()),
                format!(
                    "{} · λ/4 ≈ {:.1} GHz",
                    self.unit.format(stub.length_m),
                    stub.quarter_wave_hz * 1e-9
                ),
            ));
        }
        match (
            cfg.trace_width_at(FeedEnd::Entry),
            cfg.trace_width_at(FeedEnd::Exit),
        ) {
            (Ok(a), Ok(b)) if (a - b).abs() > 1e-9 => {
                geometry.push(("Trace Width W1".to_owned(), self.unit.format(a)));
                geometry.push(("Trace Width W2".to_owned(), self.unit.format(b)));
            }
            (Ok(w), _) => geometry.push(("Trace Width".to_owned(), self.unit.format(w))),
            _ => {}
        }
        if is_diff && let Ok(dx) = cfg.dogbone_dx_m() {
            geometry.push((
                "Dogbone Fanout".to_owned(),
                if dx > 1e-9 {
                    format!("45° ({})", self.unit.format(dx))
                } else {
                    "Straight".to_owned()
                },
            ));
        }
        let cutoff = cfg.core_cutoff_hz();
        geometry.push((
            "Core Cavity Cutoff".to_owned(),
            if cutoff.is_finite() {
                format!("{:.1} GHz", cutoff * 1e-9)
            } else {
                "none".to_owned()
            },
        ));
        geometry.push((
            "Mesh Density".to_owned(),
            format!("{:.1} cells / Ø", cfg.cells_across_barrel()),
        ));

        ImpedanceReadout {
            simulated,
            source: source.flatten(),
            estimates,
            geometry,
        }
    }

    fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        let step = self.live.sim().current_step();
        let progress = format!("step {step}/{}", self.live.run().total_steps());
        let view = SearchView {
            unit: self.unit,
            can_run: self.draft_config.validate().is_ok(),
            is_busy: self.is_searching(),
            progress: Some(&progress),
        };
        let inspected = self.search.inspected().map(|(i, _)| i);
        match self.search.ui(ui, &self.draft_config, view) {
            Some(SearchAction::Run) => self.trigger_param_search(None),
            Some(SearchAction::Stop) => self.stop_search(),
            Some(SearchAction::Apply(i)) => {
                self.draft_config = self.search.points()[i].config.clone();
            }
            None => {}
        }
        let now_inspected = self.search.inspected().map(|(i, _)| i);
        if now_inspected.is_some() && now_inspected != inspected {
            self.optimiser.inspected = None;
        }
    }

    fn plots_ui(&mut self, ui: &mut egui::Ui) {
        let inspecting = match (self.optimiser.inspected, self.search.inspected()) {
            (Some(i), _) if self.optimiser.inspected_point().is_some() => {
                Some(format!("Inspecting Optimiser Run {}", i + 1))
            }
            (_, Some((i, _))) => Some(format!("Inspecting Search Point #{}", i + 1)),
            _ => None,
        };
        if let Some(label) = inspecting {
            ui.horizontal(|ui| {
                ui::chip(ui, label);
                if ui.small_button("Return to Live Run").clicked() {
                    self.clear_inspection();
                }
            });
            ui.add_space(4.0);
        }

        let plots = self.build_plots();
        let items: Vec<PlotItem<'_>> = plots.iter().map(PlotItem::Cartesian).collect();
        if self.selected_plot_index >= items.len() {
            self.selected_plot_index = 0;
        }

        ui::tab_bar(ui, |ui| {
            ui::tab_strip(
                ui,
                ("via_3d_plots", "tab_strip"),
                items.iter().map(PlotItem::title),
                &mut self.selected_plot_index,
                true,
            );
        });

        if self.selected_plot_index == 1 {
            let tdr = self.displayed_results().tdr.clone();
            let dark = ui.visuals().dark_mode;
            let view = tdr.as_ref().map(|tdr| TdrView {
                id: "via_3d_plots",
                lines: vec![TdrLine {
                    name: "FDTD Z".to_owned(),
                    tdr,
                    color: theme::series(0, dark),
                    width: 1.9,
                }],
                shaded: tdr,
                compare: None,
                target_ohms: None,
            });
            tdr_view_ui(ui, &mut self.tdr_view, view);
        } else {
            ui::plot_view(
                ui,
                "via_3d_plots",
                items[self.selected_plot_index],
                &mut self.polar_state,
            );
        }
    }

    fn live_summary_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("via_3d:live_summary_scroll")
            .show(ui, |ui| {
                ui.heading("Simulation");
                let m = &self.live.run().mesh;
                ui.weak(format!(
                    "Grid: {}×{}×{} ({} cells)  |  dt = {:.1} fs",
                    m.grid_size[0],
                    m.grid_size[1],
                    m.grid_size[2],
                    m.cells,
                    m.dt_s * 1e15
                ));
                ui.separator();
                let metrics = self.build_metrics();
                ui::metrics_table(
                    ui,
                    "via_3d_live_metrics",
                    "Metric",
                    metrics.iter().map(MetricRow::from),
                );
            });
    }
}

fn param_length_row(
    ui: &mut egui::Ui,
    symbol: &str,
    value_m: &mut f64,
    unit: LengthUnit,
    range_m: std::ops::RangeInclusive<f64>,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    pcb_stackup::ui::param_length_row(
        ui,
        symbol,
        value_m,
        unit,
        range_m,
        is_active_search,
        search_enabled,
        None,
    )
}

/// How `W2` is chosen, as its dropdown shows it: an exit trace without a setting of its own is
/// solved for the same target as an automatic `W1`, or has a fixed one's width.
fn exit_width_mode(config: &ViaConfig) -> TraceWidth {
    match (config.exit_trace_width, config.trace_width) {
        (Some(width), _) => width,
        (None, auto @ TraceWidth::AutoTargetOhms(_)) => auto,
        (None, _) => TraceWidth::SameAsEntry,
    }
}

/// The widths of the port 1 and port 2 traces: `W1` automatic or fixed, and `W2` the same as `W1`,
/// automatic or fixed.
fn trace_widths_ui(ui: &mut egui::Ui, config: &mut ViaConfig, unit: LengthUnit) {
    const AUTO_HINT: &str = "Solve the width for the target impedance on this trace's layer";
    ui.label(egui::RichText::new(format!("Trace Width ({})", unit.label())).strong());
    for end in FeedEnd::ALL {
        let width_m = config.trace_width_at(end).unwrap_or(0.75e-3);
        let auto = TraceWidth::AutoTargetOhms(config.port_ohms);
        let (before, layer) = match end {
            FeedEnd::Entry => (config.trace_width, config.entry_layer + 1),
            FeedEnd::Exit => (exit_width_mode(config), config.exit_layer + 1),
        };
        // Shared by both sides of the row.
        let setting = std::cell::Cell::new(before);
        egui::Sides::new().shrink_left().show(
            ui,
            |ui| {
                let symbol = egui::RichText::new(format!("W{}", end.port())).weak();
                ui.add_sized([36.0, 24.0], egui::Label::new(symbol))
                    .on_hover_text(format!("Port {} trace, on L{layer}", end.port()));
                let size = [ui.available_width().max(54.0), 24.0];
                let mut value = unit.from_m(width_m);
                if matches!(before, TraceWidth::FixedM(_)) {
                    let field = egui::DragValue::new(&mut value)
                        .speed(unit.drag_speed_in_unit())
                        .range(unit.from_m(0.05e-3)..=unit.from_m(4.0e-3));
                    if ui.add_sized(size, field).changed() {
                        setting.set(TraceWidth::FixedM(unit.to_m(value)));
                    }
                } else {
                    ui.add_sized(size, egui::Label::new(unit.format(width_m)));
                }
            },
            |ui| match end {
                FeedEnd::Entry => {
                    let mut is_auto = matches!(before, TraceWidth::AutoTargetOhms(_));
                    if ui::checkbox(ui, &mut is_auto, "Auto").on_hover_text(AUTO_HINT).changed() {
                        setting.set(if is_auto { auto } else { TraceWidth::FixedM(width_m) });
                    }
                }
                FeedEnd::Exit => {
                    let modes = [
                        (TraceWidth::SameAsEntry, "Same as W1", "W1's width, whatever impedance that gives here"),
                        (auto, "Auto", AUTO_HINT),
                        (TraceWidth::FixedM(width_m), "Custom", "Set the width yourself"),
                    ];
                    let is = |mode: &TraceWidth| std::mem::discriminant(mode) == std::mem::discriminant(&before);
                    let shown = modes.iter().find(|(mode, ..)| is(mode)).map_or("", |m| m.1);
                    egui::ComboBox::from_id_salt("via_3d:exit_trace_width")
                        .width(110.0)
                        .selected_text(shown)
                        .show_ui(ui, |ui| {
                            for (mode, label, hint) in &modes {
                                let item = ui.selectable_label(is(mode), *label).on_hover_text(*hint);
                                if item.clicked() && !is(mode) {
                                    setting.set(*mode);
                                }
                            }
                        });
                }
            },
        );
        ui.add_space(3.0);
        if setting.get() != before {
            match end {
                FeedEnd::Entry => {
                    // W2 keeps the choice its dropdown shows.
                    config.exit_trace_width = Some(exit_width_mode(config));
                    config.trace_width = setting.get();
                }
                FeedEnd::Exit => config.exit_trace_width = Some(setting.get()),
            }
        }
    }
}

/// Thickness of copper layer `n` (`0` = L1), in µm whatever the page's unit.
fn copper_thickness_row(ui: &mut egui::Ui, n: usize, name: &str, thickness_m: &mut f64) {
    const UNIT: LengthUnit = LengthUnit::Um;
    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            let symbol = egui::RichText::new(format!("T{n}")).weak();
            ui.add_sized([36.0, 24.0], egui::Label::new(symbol)).on_hover_text(name);
            let mut value = UNIT.from_m(*thickness_m);
            let input_w = ui.available_width().max(54.0);
            let field = egui::DragValue::new(&mut value).speed(0.5).range(0.0..=210.0);
            if ui.add_sized([input_w, 24.0], field).changed() {
                *thickness_m = UNIT.to_m(value);
            }
        },
        |_| {},
    );
}

fn param_dielectric_er_row(
    ui: &mut egui::Ui,
    symbol: &str,
    epsilon_r: &mut f32,
    material_name: &mut String,
    is_active_search: bool,
    search_enabled: bool,
) -> (bool, bool) {
    pcb_stackup::ui::param_dielectric_er_row(
        ui,
        symbol,
        epsilon_r,
        material_name,
        is_active_search,
        search_enabled,
        None,
    )
}

/// Host-agnostic 3D Via Designer page wrapping [`VisualiserUi<Via3dDriver>`].
pub struct Via3dPage {
    ui_app: VisualiserUi<Via3dDriver>,
}

impl Via3dPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Result<Self, String> {
        let driver = Via3dDriver::new(render_state.device.clone(), render_state.queue.clone())?;
        let gpu = driver.gpu_context().clone();
        crate::preview3d::install(render_state);
        let mut ui_app = VisualiserUi::with_driver(render_state.device.clone(), driver);
        ui_app.set_inspector_gpu(gpu);
        ui_app.on_egui_init(
            &mut render_state.renderer.write(),
            render_state.target_format,
        );
        Ok(Self { ui_app })
    }

    /// Offers the host's profiler as a tab beside the workspace.
    pub fn set_profiler(&mut self, profiler: visualiser_ui::profiler_panel::SharedProfiler) {
        self.ui_app.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        self.ui_app.render_ui(ui);
        if let Some(render_state) = render_state {
            self.ui_app
                .sync_renderer(&mut render_state.renderer.write());
        }
    }
}

#[cfg(test)]
mod tests {
    use gpu_common::tests::get_test_context;

    use super::*;

    #[pollster::test]
    async fn gpu_driver_starts_paused_serves_scene_geometry_and_rebakes() {
        let ctx = get_test_context().await;
        let mut driver = Via3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        assert!(
            !driver.status().is_running,
            "via driver should start paused in design/preview mode"
        );

        let first = driver
            .scene_geometry()
            .expect("via driver serves its declared scene");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));

        let mut next = driver.active_config().clone();
        next.return_vias = None;
        driver.rebake(next);
        assert_eq!(driver.live.last_error, None);
        assert!(driver.status().is_running);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
    }

    #[pollster::test]
    async fn gpu_calculator_solves_the_feed_width_in_the_background() {
        use egui_kittest::{Harness, kittest::Queryable as _};
        use visualiser_ui::ui::theme;

        let ctx = get_test_context().await;
        let mut driver = Via3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();
        // A target no other test asks for, so nothing is cached yet.
        driver.draft_config.trace_width = TraceWidth::AutoTargetOhms(47.0);
        driver.draft_config = driver.draft_config.clone().with_poured_feeds();
        assert!(driver.draft_config.solved_feed(FeedEnd::Entry).is_none());

        let mut h = Harness::builder()
            .with_size([1280.0, 800.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, drv: &mut Via3dDriver| {
                    let mut actions = Actions::default();
                    egui::CentralPanel::default()
                        .show(ui, |ui| drv.tab_ui(CALCULATOR_TAB, ui, &mut actions));
                },
                driver,
            );
        h.run();
        h.get_by_label_contains("2D solving");
        let solved = |h: &Harness<'_, Via3dDriver>| {
            let cfg = &h.state().draft_config;
            [FeedEnd::Entry, FeedEnd::Exit]
                .iter()
                .all(|&end| matches!(cfg.solved_feed(end), Some(Ok(_))))
        };
        let start = std::time::Instant::now();
        while !solved(&h) {
            assert!(start.elapsed().as_secs() < 120, "the feed solve never finished");
            h.step();
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        h.run();
        let cfg = h.state().draft_config.clone();
        let entry = cfg.solved_feed(FeedEnd::Entry).unwrap().unwrap();
        assert!((entry.z_ohms - 47.0).abs() <= 2.0 * crate::FEED_WIDTH_TOLERANCE_OHMS);
        assert_eq!(cfg.trace_width_at(FeedEnd::Entry).unwrap(), entry.width_m);
        h.get_by_label_contains("Trace Z0 (2D)");
        assert!(!h.state().feed_solving());
    }

    #[test]
    fn trace_widths_are_set_apart_or_together() {
        use egui_kittest::{Harness, kittest::Queryable as _};

        let config = ViaConfig::from_preset(crate::ViaPreset::FourLayerToInner);
        let mut h = Harness::builder().with_size([320.0, 240.0]).with_accessibility_check(false).build_ui_state(
            |ui, config: &mut ViaConfig| trace_widths_ui(ui, config, LengthUnit::Mm),
            config.clone(),
        );
        h.run();
        let widths = |c: &ViaConfig| FeedEnd::ALL.map(|end| c.trace_width_at(end).unwrap());
        let start = widths(&config);
        assert!(start[1] < start[0], "the stripline is narrower: {start:?}");

        let pick = |h: &mut Harness<'_, ViaConfig>, from: &str, to: &str| {
            h.get_by_value(from).click();
            h.run();
            h.get_by_role_and_label(egui::accesskit::Role::Button, to).click();
            h.run();
        };
        // The preset solves each trace on its own layer.
        pick(&mut h, "Auto", "Same as W1");
        assert_eq!(h.state().exit_trace_width, Some(TraceWidth::SameAsEntry));
        assert_eq!(widths(h.state()), [start[0]; 2], "the very same width");
        pick(&mut h, "Same as W1", "Custom");
        assert_eq!(h.state().exit_trace_width, Some(TraceWidth::FixedM(start[0])));
        pick(&mut h, "Custom", "Auto");
        assert_eq!(h.state().exit_trace_width, Some(TraceWidth::AutoTargetOhms(50.0)));
        assert_eq!(widths(h.state()), start);

        // Fixing W1 leaves W2 on Auto, also when it had no setting of its own.
        h.state_mut().exit_trace_width = None;
        h.run();
        h.get_by_role_and_label(egui::accesskit::Role::CheckBox, "Auto").click();
        h.run();
        assert_eq!(h.state().trace_width, TraceWidth::FixedM(start[0]));
        assert_eq!(h.state().exit_trace_width, Some(TraceWidth::AutoTargetOhms(50.0)));
        assert_eq!(widths(h.state()), start);
        // "Same as W1" goes along with a changed W1.
        pick(&mut h, "Auto", "Same as W1");
        h.state_mut().trace_width = TraceWidth::FixedM(0.5e-3);
        assert_eq!(widths(h.state()), [0.5e-3; 2]);
    }

    #[pollster::test]
    async fn gpu_calculator_and_search_tabs_render_cache_2d_bem_and_bind_to_draft_config() {
        use egui_kittest::{Harness, kittest::Queryable as _};
        use visualiser_ui::ui::theme;

        let ctx = get_test_context().await;
        // The single via with its buried ring, whose settings fit the window.
        let config = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
        let driver = Via3dDriver::with_config(ctx.device.clone(), ctx.queue.clone(), config).unwrap();

        let mut h = Harness::builder()
            .with_size([1280.0, 1080.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, (drv, tab): &mut (Via3dDriver, TabId)| {
                    let mut actions = Actions::default();
                    egui::CentralPanel::default().show(ui, |ui| drv.tab_ui(*tab, ui, &mut actions));
                },
                (driver, CALCULATOR_TAB),
            );
        h.run();
        assert!(!h.state().0.live.is_running(), "must stay paused on mount");
        assert!(
            h.state().0.cached_2d_estimate.is_some(),
            "2D BEM estimate should be cached after first Calculator render"
        );

        h.get_by_label_contains("Go to Optimiser").click();
        h.run();
        assert!(
            !h.state().0.is_searching() && !h.state().0.live.is_running(),
            "opening the optimiser must not start it"
        );

        // Turn the return vias off
        h.get_by_label("Return vias").click();
        h.run();
        assert!(h.state().0.draft_config.return_vias.is_none());
        h.state()
            .0
            .draft_config
            .validate()
            .expect("unstitched via 3D config valid");

        // Smoke-render Parameter Search and Measurements tabs
        h.state_mut().1 = SEARCH_TAB;
        h.run();
        h.state_mut().1 = OPTIMISER_TAB;
        h.run();
        h.state_mut().1 = PLOTS_TAB;
        h.run();
    }

    #[pollster::test]
    async fn gpu_impedance_card_shows_dashes_until_the_draft_itself_is_simulated() {
        let ctx = get_test_context().await;
        let config = ViaConfig {
            duration_s: 0.4e-9,
            ..ViaConfig::coax_4layer(ViaConfig::SWEEP_M[0])
        };
        let mut driver =
            Via3dDriver::with_config(ctx.device.clone(), ctx.queue.clone(), config.clone())
                .unwrap();
        let labels = |rows: &[(String, String)]| -> Vec<String> {
            rows.iter().map(|(label, _)| label.clone()).collect()
        };
        let waiting = |r: &ImpedanceReadout| r.simulated.iter().all(|(_, v)| v == "—");

        let before = driver.build_impedance_readout();
        assert!(waiting(&before), "{:?}", before.simulated);
        assert!(before.estimates.iter().all(|(_, v)| v.starts_with('≈')));

        driver.rebake(config.clone());
        let started = std::time::Instant::now();
        while driver.live.is_running() {
            assert!(started.elapsed().as_secs() < 300, "run did not finish");
            driver.step(1000);
            driver.poll();
        }
        while !driver.results().complete {
            assert!(started.elapsed().as_secs() < 300, "readback did not finish");
            driver.poll();
        }
        let after = driver.build_impedance_readout();
        assert_eq!(labels(&after.simulated), labels(&before.simulated));
        assert!(
            after.simulated.iter().all(|(_, v)| v != "—"),
            "{:?}",
            after.simulated
        );
        assert!(after.simulated.iter().any(|(_, v)| v.ends_with('Ω')));
        assert_eq!(after.source, None);
        assert_eq!(after.estimates, before.estimates);

        driver.draft_config.antipad_radius_m *= 0.95;
        assert!(
            waiting(&driver.build_impedance_readout()),
            "stale results must not be shown"
        );
        driver.draft_config = config;
        assert_eq!(driver.build_impedance_readout().simulated, after.simulated);
    }

    /// The toolbar's button simulates the design as edited, and the workbench keeps playback.
    #[pollster::test]
    async fn gpu_toolbar_calculates_the_draft_and_names_the_run() {
        use egui_kittest::{Harness, kittest::Queryable as _};

        let ctx = get_test_context().await;
        let config = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[0]);
        let driver = Via3dDriver::with_config(ctx.device.clone(), ctx.queue.clone(), config).unwrap();
        assert_eq!(driver.run_progress().text, "Not simulated");
        let mut h = Harness::builder()
            .with_size([900.0, 40.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, drv: &mut Via3dDriver| {
                    assert!(drv.toolbar_ui(ui, &mut Actions::default()));
                },
                driver,
            );
        h.run();
        h.state_mut().draft_config.antipad_radius_m *= 0.95;
        h.get_by_label_contains("Calculate").click();
        h.run();
        let drv = h.state_mut();
        assert!(drv.live.is_running() && drv.draft_config == *drv.active_config());
        drv.step(10);
        assert!(drv.run_progress().text.starts_with("Simulating — 10/"), "{:?}", drv.run_progress());
        h.get_by_label_contains("Stop").click();
        h.run();
        assert!(h.state().run_progress().text.starts_with("Paused — 10/"));

        let drv = h.state_mut();
        drv.start_optimiser();
        assert!(drv.run_progress().text.starts_with("Run 1: Original — "), "{:?}", drv.run_progress());
        h.run();
        h.get_by_label_contains("Stop").click();
        h.run();
        assert!(!h.state().is_searching() && !h.state().live.is_running());

        h.state_mut().draft_config.antipad_radius_m = 1.0;
        h.run();
        h.get_by_label_contains("Calculate").click();
        h.run();
        assert!(!h.state().live.is_running(), "an impossible design can't be started");
    }

    #[pollster::test]
    async fn gpu_optimiser_drives_the_live_simulation_and_waits_for_apply() {
        let ctx = get_test_context().await;
        // Coarsest mesh, short record, no return vias (so no 2D core solves, slow in debug builds) and
        // few runs: this checks the run loop, not the fit.
        let config = ViaConfig {
            duration_s: 0.4e-9,
            return_vias: None,
            ..ViaConfig::coax_4layer(ViaConfig::SWEEP_M[0])
        };
        let mut driver =
            Via3dDriver::with_config(ctx.device.clone(), ctx.queue.clone(), config.clone())
                .unwrap();
        driver.optimiser.confirm = false;
        driver.optimiser.max_runs = 3;
        driver.start_optimiser();
        assert!(driver.is_searching() && driver.live.is_running());

        let started = std::time::Instant::now();
        while driver.optimiser.is_running() {
            assert!(started.elapsed().as_secs() < 600, "optimiser did not finish");
            if driver.live.is_running() {
                driver.step(1000);
            }
            driver.poll();
        }
        assert_eq!(driver.live.last_error, None);
        assert!(!driver.live.is_running());
        let points = driver.optimiser.points();
        assert_eq!(points.len(), 4, "the original and three tuning runs");
        let best = driver
            .optimiser
            .inspected_point()
            .expect("best is inspected")
            .clone();
        assert!(best.metrics.score_ohms < points[0].metrics.score_ohms);
        assert_eq!(*driver.displayed_results(), best.results);
        assert_eq!(driver.draft_config, config, "the draft waits for Apply");
        let source = |driver: &Via3dDriver| driver.simulated_draft().unwrap().1;
        assert_eq!(source(&driver).as_deref(), Some("Optimiser run 1"));

        use egui_kittest::{Harness, kittest::Queryable as _};
        let mut h = Harness::builder()
            .with_size([1280.0, 1600.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, drv: &mut Via3dDriver| {
                    let mut actions = Actions::default();
                    egui::CentralPanel::default()
                        .show(ui, |ui| drv.tab_ui(OPTIMISER_TAB, ui, &mut actions));
                },
                driver,
            );
        h.run();
        for graph in ["S-parameters", "Score per Run", "TDR"] {
            h.get_by_label(graph).click();
            h.run();
        }
        h.get_by_label("1. Original").click();
        h.run();
        assert_eq!(h.state().optimiser.inspected, Some(0));
        h.get_by_label("Apply Best Design").click();
        h.run();
        assert_eq!(h.state().draft_config, best.config);
        assert_eq!(*h.state().simulated_draft().unwrap().0, best.results);
        h.get_by_label("Restore Original").click();
        h.run();
        assert_eq!(h.state().draft_config, config);

        // The original is already simulated, so starting again goes straight to tuning.
        let driver = h.state_mut();
        driver.start_optimiser();
        assert_eq!(driver.optimiser.points().len(), 1);
        assert!(driver.is_searching() && driver.live.is_running());
        driver.stop_search();
        assert!(!driver.is_searching() && !driver.live.is_running());
        assert_eq!(driver.draft_config, config);
    }

    /// The preset picker draws each preset in 3D, once, and starts the design from the one clicked.
    #[pollster::test]
    async fn gpu_preset_picker_draws_every_preset_and_applies_the_one_clicked() {
        use egui_kittest::{Harness, kittest::Queryable as _};

        let ctx = get_test_context().await;
        let rs = visualiser_ui::kittest::shared_render_state();
        crate::preview3d::install(&rs);
        let driver = Via3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();
        let mut h = Harness::builder()
            .with_size([1280.0, 900.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(visualiser_ui::ui::theme::install)
            .renderer(egui_kittest::wgpu::WgpuTestRenderer::from_render_state(rs.clone()))
            .build_ui_state(
                |ui, drv: &mut Via3dDriver| {
                    let mut actions = Actions::default();
                    egui::CentralPanel::default().show(ui, |ui| drv.tab_ui(CALCULATOR_TAB, ui, &mut actions));
                },
                driver,
            );
        h.run();
        let presets = ViaConfig::presets();
        let (first, _) = &presets[0];
        h.get_by_label(first).click();
        h.run();
        h.render().unwrap();
        let tiles = &h.state().preset_tiles;
        assert_eq!(tiles.len(), presets.len(), "a picture per preset");
        for (tile, (name, _)) in tiles.iter().zip(&presets) {
            assert_eq!(crate::preview3d::render_count(&rs, tile.id()), Some(1), "{name}");
            assert!(tile.preview().is_ok(), "{name}");
        }
        // Drawn again, unchanged: not rendered again.
        h.run();
        h.render().unwrap();
        let id = h.state().preset_tiles[1].id();
        assert_eq!(crate::preview3d::render_count(&rs, id), Some(1));

        let (name, preset) = &presets[5];
        h.get_by_label(name).click();
        h.run();
        let res = h.state().draft_config.resolution_m;
        assert_eq!(h.state().draft_config, ViaConfig { resolution_m: res, ..preset.clone() });
        // The picker closed, and its button names the preset now in use.
        h.get_by_label(name);
    }
}
