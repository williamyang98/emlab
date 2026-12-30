//! Interactive real-time steerable 2D planar microstrip patch phased array page
//! (`PhasedArray3dDriver` + `PhasedArray3dPage`), enabled by the `ui` feature.
//!
//! Features:
//! - Live elevation (`theta_0`) and azimuth (`phi_0`) beam steering without rebaking the grid.
//! - Leaky (exponentially decaying) GPU NTFF DFT accumulator so the 3D radiation lobe and
//!   elevation/azimuth polar cuts smoothly track the steered beam in real time.
//! - Configurable `M × N` array dimensions (`M >= 2, N >= 2`, rebaking on demand).
//! - Live vs. theoretical Balanis pattern plots and real-time pointing / RMS / correlation
//!   error metrics.

use std::sync::Arc;

use ec_fdtd_3d::{FarFieldResult, FarFieldTicket, grid::FieldData};
use gpu_common::{GpuContext, PollMode};
use rf_math::ArrayTaper;
use visualiser_ui::{
    app::VisualiserUi,
    driver::{SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    plot_panel::{PolarPlotState, render_polar_plot},
    report::{InfoRow, MetricCheck, MetricStatus, PolarPlotData, PolarPlotSeries, RadiationPattern3D},
    solver_report::{SolverReport, SolverState, Starts, report_solver},
    ui::{
        self, Actions, Dock, LengthSetting, LengthUnit, Mesher3dFields, MetricRow, TabId, TabSpec,
        ViewId, ViewSpec, icons,
    },
};

use crate::{
    MAX_RMS_ERROR_DB, PATTERN_FLOOR_DB, PhasedArrayConfig, PhasedArrayResults, PhasedArraySimulation,
    analytical_cuts,
};

const CUT_SAMPLES: usize = 181;
const SPHERE_N_THETA: usize = 37;
const SPHERE_N_PHI: usize = 73;
const RAMP_CYCLES: f64 = 1.5;
const DEFAULT_NTFF_DECAY_CYCLES: f64 = 3.0;
const AUTO_STOP_SETTLE_CYCLES: f64 = 10.0;
const NTFF_EVAL_STEP_INTERVAL: usize = 24;
/// Where the analytical pattern peaks until there is a simulated one to put it on.
const DEFAULT_PEAK_DBI: f64 = 12.0;

struct BuiltPhasedArray {
    runner: PhasedArraySimulation,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
}

fn build_phased_array_sim(
    ctx: &GpuContext,
    config: &PhasedArrayConfig,
    decay_cycles: f64,
) -> Result<BuiltPhasedArray, String> {
    let leaky_cfg = config.clone().with_ntff_decay_cycles(Some(decay_cycles));
    let stream = ctx.stream(Some("phased_array_3d"));
    let (runner, scene, discrete, report) = PhasedArraySimulation::from_config(stream, leaky_cfg)?;
    let overlay = SceneOverlay::from_simulation(runner.sim());
    let geometry = Arc::new(SceneGeometry {
        scene,
        discrete,
        report,
    });
    Ok(BuiltPhasedArray {
        runner,
        geometry,
        overlay,
    })
}

/// Interactive [`WorkbenchPage`] for the real-time steerable 2D planar phased array.
pub struct PhasedArray3dDriver {
    ctx: GpuContext,
    /// The array's size and mesher settings as edited, for the next rebake. Its steering is not used:
    /// that is edited live, in the runner's config.
    draft: PhasedArrayConfig,
    decay_cycles: f64,
    runner: PhasedArraySimulation,
    geometry: Arc<SceneGeometry>,
    is_running: bool,
    auto_stop_on_settle: bool,
    manually_paused: bool,
    steps_until_auto_stop: usize,
    last_error: Option<String>,
    overlay: SceneOverlay,
    pending_ntff: Vec<(Option<FarFieldTicket>, Option<FarFieldResult>)>,
    last_ntff_eval_step: usize,
    /// The pattern of the last evaluation, compared with the array as it is steered now.
    results: Option<PhasedArrayResults>,
    elev_plot_state: PolarPlotState,
    azim_plot_state: PolarPlotState,
    selected_plot_index: usize,
    /// Set when a rebake replaced the simulation grid; reported once by `poll`.
    grid_replaced: bool,
    /// Whether to automatically open a profiler session while the array is running/settling.
    profile_runs: bool,
    profile_session: Option<gpu_common::profiler::ProfileSession>,
}

/// What the shared mesher form edits.
fn mesher_fields(config: &mut PhasedArrayConfig) -> Mesher3dFields<'_> {
    Mesher3dFields {
        resolution_m: &mut config.resolution_m,
        resolution_range_m: 0.5e-3..=1.5e-3,
        presets_m: &[],
        min_z_step_m: None,
        f_max_hz: None,
        domain: vec![
            LengthSetting {
                label: "Ground margin",
                help: "Ground plane and board past the outer patches.",
                value_m: &mut config.gnd_margin_m,
                range_m: 0.0..=30.0e-3,
            },
            LengthSetting {
                label: "Air at the sides",
                help: "Air between the board and the absorbing layers in x and y.",
                value_m: &mut config.air_side_m,
                range_m: 1.0e-3..=30.0e-3,
            },
            LengthSetting {
                label: "Air above",
                help: "Air between the patches and the top absorbing layer.",
                value_m: &mut config.air_above_m,
                range_m: 1.0e-3..=40.0e-3,
            },
            LengthSetting {
                label: "Air below",
                help: "Air between the ground plane and the bottom absorbing layer.",
                value_m: &mut config.air_below_m,
                range_m: 1.0e-3..=30.0e-3,
            },
        ],
        pml_cells: std::slice::from_mut(&mut config.pml_cells),
    }
}

impl PhasedArray3dDriver {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let config = PhasedArrayConfig::broadside_4x4();
        let decay_cycles = DEFAULT_NTFF_DECAY_CYCLES;
        let BuiltPhasedArray {
            runner,
            geometry,
            overlay,
        } = build_phased_array_sim(&ctx, &config, decay_cycles)?;
        let draft = runner.config().clone();
        let settle_steps = Self::compute_settle_steps(runner.config().freq_hz, runner.sim().dt());

        Ok(Self {
            ctx,
            draft,
            decay_cycles,
            runner,
            geometry,
            is_running: true,
            auto_stop_on_settle: true,
            manually_paused: false,
            steps_until_auto_stop: settle_steps,
            last_error: None,
            overlay,
            pending_ntff: Vec::new(),
            last_ntff_eval_step: 0,
            results: None,
            elev_plot_state: PolarPlotState::default(),
            azim_plot_state: PolarPlotState::default(),
            selected_plot_index: 0,
            grid_replaced: false,
            profile_runs: true,
            profile_session: None,
        })
    }

    /// The GPU context the phased array simulation runs on.
    pub fn gpu_context(&self) -> &GpuContext {
        &self.ctx
    }

    fn sync_profile_session(&mut self) {
        let active = self.profile_runs && (self.is_running || !self.pending_ntff.is_empty());
        if !active {
            self.profile_session = None;
        } else if self.profile_session.is_none() {
            let name = self.status().title;
            self.profile_session = Some(gpu_common::profiler::session(name));
        }
    }

    fn compute_settle_steps(freq_hz: f64, dt: f64) -> usize {
        ((AUTO_STOP_SETTLE_CYCLES / (freq_hz * dt)).ceil() as usize).max(NTFF_EVAL_STEP_INTERVAL)
    }

    fn settle_steps(&self) -> usize {
        Self::compute_settle_steps(self.runner.config().freq_hz, self.runner.sim().dt())
    }

    fn mark_dirty(&mut self) {
        self.steps_until_auto_stop = self.settle_steps();
        if self.auto_stop_on_settle && !self.manually_paused {
            self.is_running = true;
            self.last_error = None;
        }
    }

    /// Without auto-pause it never ends, so there is nothing to wait for.
    fn report(&self) -> SolverReport {
        let left = self.steps_until_auto_stop as f32 / self.settle_steps() as f32;
        let running = |is_paused| SolverState::Running {
            fraction: self.auto_stop_on_settle.then_some((1.0 - left).clamp(0.0, 1.0)),
            is_paused,
            other: None,
        };
        let state = match &self.last_error {
            Some(why) => SolverState::Failed(why.clone()),
            None if self.is_running => running(false),
            // The last pattern is still being worked out
            None if !self.pending_ntff.is_empty() => running(false),
            None if self.auto_stop_on_settle && self.steps_until_auto_stop == 0 => SolverState::Done,
            None => running(true),
        };
        SolverReport { name: "3D", is_quick: self.auto_stop_on_settle, starts: Starts::ByItself, state }
    }

    /// Compares the last pattern with the new direction, and runs until the array settles on it.
    fn steering_changed(&mut self) {
        if let Some(results) = &mut self.results {
            results.compare_with(self.runner.config());
        }
        self.mark_dirty();
    }

    /// Rebuilds the simulation for an `nx × ny` array, replacing the grid on success.
    pub fn rebake_array(&mut self, nx: usize, ny: usize) {
        self.draft.nx_elements = nx.clamp(1, 6);
        self.draft.ny_elements = ny.clamp(1, 6);
        self.rebake_draft();
    }

    /// The draft, steered like the running array.
    fn next_config(&self) -> PhasedArrayConfig {
        let current = self.runner.config();
        PhasedArrayConfig {
            label: current.label.clone(),
            taper: current.taper,
            steer_theta_deg: current.steer_theta_deg,
            steer_phi_deg: current.steer_phi_deg,
            ..self.draft.clone()
        }
    }

    fn rebake_draft(&mut self) {
        let mut next_cfg = self.next_config();
        if next_cfg.nx_elements * next_cfg.ny_elements < 2 {
            next_cfg.nx_elements = 2;
        }
        next_cfg.label = format!(
            "{}×{} Planar Patch Array (θ₀ = {:.0}°, φ₀ = {:.0}°)",
            next_cfg.nx_elements,
            next_cfg.ny_elements,
            next_cfg.steer_theta_deg,
            next_cfg.steer_phi_deg
        );
        match build_phased_array_sim(&self.ctx, &next_cfg, self.decay_cycles) {
            Ok(BuiltPhasedArray {
                runner,
                geometry,
                overlay,
            }) => {
                self.draft = runner.config().clone();
                self.overlay = overlay;
                self.runner = runner;
                self.geometry = geometry;
                self.pending_ntff.clear();
                self.last_ntff_eval_step = 0;
                self.results = None;
                self.last_error = None;
                self.mark_dirty();
                self.grid_replaced = true;
            }
            Err(err) => {
                self.last_error = Some(err);
            }
        }
    }

    fn enqueue_ntff_eval(&mut self) {
        if !self.pending_ntff.is_empty() || self.runner.sim().current_step() == 0 {
            return;
        }
        let tickets = self.runner.enqueue_ntff_eval(CUT_SAMPLES, SPHERE_N_THETA, SPHERE_N_PHI);
        if tickets.len() == 3 {
            self.pending_ntff = tickets.into_iter().map(|ticket| (Some(ticket), None)).collect();
            self.last_ntff_eval_step = self.runner.sim().current_step();
        }
    }

    fn poll_ntff(&mut self) -> bool {
        if self.pending_ntff.is_empty() {
            return false;
        }
        let mut any_pending = false;
        for (ticket_slot, res_slot) in &mut self.pending_ntff {
            if let Some(ticket) = ticket_slot.as_mut() {
                match ticket.try_take() {
                    Ok(Some(res)) => {
                        *res_slot = Some(res);
                        *ticket_slot = None;
                    }
                    Ok(None) => {
                        any_pending = true;
                    }
                    Err(err) => {
                        self.last_error = Some(err.to_string());
                        *ticket_slot = None;
                    }
                }
            }
        }
        if any_pending {
            return true;
        }
        let finished: Vec<FarFieldResult> = self
            .pending_ntff
            .drain(..)
            .filter_map(|(_, res)| res)
            .collect();
        if let Ok([elev_cut, azim_cut, sphere]) = <[FarFieldResult; 3]>::try_from(finished) {
            self.results = Some(PhasedArrayResults::from_ntff(
                self.runner.config(),
                elev_cut,
                azim_cut,
                sphere,
                SPHERE_N_THETA,
                SPHERE_N_PHI,
            ));
        }
        true
    }

    fn build_plots(&self) -> (PolarPlotData, PolarPlotData) {
        let cfg = self.runner.config();
        let points = |angles: &[f64], dbi: &[f64]| -> Vec<[f64; 2]> {
            angles.iter().zip(dbi).map(|(&a, &d)| [a, d]).collect()
        };
        let peak_dbi = self.results.as_ref().map_or(DEFAULT_PEAK_DBI, |r| r.d_max_dbi);
        let (elev_theory, azim_theory) = match &self.results {
            Some(r) => (
                points(&r.elevation_deg, &r.elevation_ref_dbi),
                points(&r.azimuth_deg, &r.azimuth_ref_dbi),
            ),
            None => analytical_cuts(cfg, CUT_SAMPLES, peak_dbi),
        };
        let plot = |title: String,
                    live: Option<Vec<[f64; 2]>>,
                    theory_name: &str,
                    theory: Vec<[f64; 2]>| {
            let live = live.map(|points_deg_dbi| PolarPlotSeries {
                name: "Live EC-FDTD (NTFF)".to_owned(),
                points_deg_dbi,
                dashed: false,
            });
            let theory = PolarPlotSeries {
                name: theory_name.to_owned(),
                points_deg_dbi: theory,
                dashed: true,
            };
            PolarPlotData {
                title,
                unit_label: "dBi".to_owned(),
                floor_db: PATTERN_FLOOR_DB,
                ceil_db: Some((peak_dbi + 3.0).ceil()),
                series: live.into_iter().chain([theory]).collect(),
            }
        };
        (
            plot(
                format!("Elevation Cut (φ = {:.0}°)", cfg.steer_phi_deg),
                self.results.as_ref().map(PhasedArrayResults::full_elevation_cut),
                "Theoretical (Balanis, |θ| ≤ 90°)",
                elev_theory,
            ),
            plot(
                format!("Azimuth Cut (θ = {:.0}°)", cfg.azimuth_cut_theta_deg()),
                self.results.as_ref().map(|r| points(&r.azimuth_deg, &r.azimuth_dbi)),
                "Theoretical (Balanis AF×EF)",
                azim_theory,
            ),
        )
    }

    fn build_metrics(&self) -> Vec<MetricCheck> {
        let cfg = self.runner.config();
        let Some(r) = &self.results else {
            return vec![MetricCheck {
                name: "Live NTFF Pattern".to_owned(),
                measured: "Warming up…".to_owned(),
                expected: "Active CW".to_owned(),
                error: "—".to_owned(),
                status: MetricStatus::Pending,
            }];
        };
        let mut metrics = Vec::new();
        let mut check = |name: &str, measured: String, expected: String, error: String, ok: bool| {
            metrics.push(MetricCheck {
                name: name.to_owned(),
                measured,
                expected,
                error,
                status: if ok { MetricStatus::Pass } else { MetricStatus::Fail },
            });
        };
        let theta_error = (r.theta_peak_deg - cfg.steer_theta_deg).abs();
        check(
            "Elevation Peak θ",
            format!("{:+.1}°", r.theta_peak_deg),
            format!("{:+.1}°", cfg.steer_theta_deg),
            format!("{theta_error:.1}°"),
            theta_error <= 5.0,
        );
        if cfg.steer_theta_deg >= 8.0 {
            let phi_peak = if r.phi_peak_deg > 180.0 { r.phi_peak_deg - 360.0 } else { r.phi_peak_deg };
            check(
                "Azimuth Peak φ",
                format!("{phi_peak:+.1}°"),
                format!("{:+.1}°", cfg.steer_phi_deg),
                format!("{:.1}°", r.phi_peak_error_deg),
                r.phi_peak_error_deg <= 8.0,
            );
        }
        let rms = format!("{:.2} dB", r.elevation_rms_error_db);
        check(
            "Elevation RMS Error",
            rms.clone(),
            format!("< {MAX_RMS_ERROR_DB:.1} dB"),
            rms,
            r.elevation_rms_error_db < MAX_RMS_ERROR_DB,
        );
        check(
            "Pattern Correlation",
            format!("{:.3}", r.elevation_corr),
            "≥ 0.900".to_owned(),
            format!("{:.3}", (1.0 - r.elevation_corr).max(0.0)),
            r.elevation_corr >= 0.90,
        );
        check(
            "Peak Directivity",
            format!("{:.2} dBi", r.d_max_dbi),
            "—".to_owned(),
            "—".to_owned(),
            true,
        );
        check(
            "Front-to-Back (FBR)",
            format!("{:.1} dB", r.front_to_back_db),
            "Finite GND".to_owned(),
            "—".to_owned(),
            true,
        );
        metrics
    }
}

impl SimSource for PhasedArray3dDriver {
    fn field_data(&self) -> FieldData {
        self.runner.sim().field_data()
    }

    fn status(&self) -> SourceStatus {
        let cfg = self.runner.config();
        SourceStatus {
            title: format!(
                "{}×{} Phased Array (θ₀={:.0}°, φ₀={:.0}°)",
                cfg.nx_elements, cfg.ny_elements, cfg.steer_theta_deg, cfg.steer_phi_deg
            ),
            current_step: self.runner.sim().current_step(),
            is_running: self.is_running,
            pml_enabled: self.runner.sim().pml().is_enabled(),
            grid_size: self.runner.sim().size(),
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.runner.handles().z_patch + 2
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        Some(self.geometry.clone())
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        let results = self.results.as_ref()?;
        let (sphere, n_theta, n_phi) =
            (&results.sphere, results.sphere_n_theta, results.sphere_n_phi);
        let directivity_dbi = sphere.directivity_dbi.clone();
        if directivity_dbi.len() != n_theta * n_phi {
            return None;
        }
        let theta_rad = (0..n_theta).map(|it| sphere.theta_rad[it * n_phi]).collect();
        let phi_rad = sphere.phi_rad[..n_phi].to_vec();
        let gs = self.runner.sim().size();
        let cfg = self.runner.config();
        let origin = [
            0.5 * (gs.x as f32),
            0.5 * (gs.y as f32),
            self.runner.handles().z_patch as f32,
        ];
        Some(RadiationPattern3D {
            title: format!(
                "3D Lobe ({}×{}, θ₀={:.0}°, φ₀={:.0}°)",
                cfg.nx_elements, cfg.ny_elements, cfg.steer_theta_deg, cfg.steer_phi_deg
            ),
            freq_hz: cfg.freq_hz,
            n_theta,
            n_phi,
            theta_rad,
            phi_rad,
            directivity_dbi,
            radiated_power_w: sphere.radiated_power.first().copied().unwrap_or(0.0),
            origin: Some(origin),
        })
    }

    fn set_running(&mut self, running: bool) {
        if running {
            self.last_error = None;
            self.manually_paused = false;
            if self.auto_stop_on_settle && self.steps_until_auto_stop == 0 {
                self.steps_until_auto_stop = self.settle_steps();
            }
        } else {
            self.manually_paused = true;
        }
        self.is_running = running;
    }

    fn step(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        self.sync_profile_session();
        if let Err(err) = self.runner.step_live(steps, RAMP_CYCLES) {
            self.is_running = false;
            self.last_error = Some(err);
            return;
        }

        let mut settled_now = false;
        if self.auto_stop_on_settle {
            self.steps_until_auto_stop = self.steps_until_auto_stop.saturating_sub(steps);
            if self.steps_until_auto_stop == 0 {
                self.is_running = false;
                settled_now = true;
            }
        }

        if settled_now
            || self
                .runner
                .sim()
                .current_step()
                .saturating_sub(self.last_ntff_eval_step)
                >= NTFF_EVAL_STEP_INTERVAL
        {
            self.enqueue_ntff_eval();
        }
    }

    fn reset(&mut self) {
        self.runner.sim_mut().reset_fields();
        self.pending_ntff.clear();
        self.last_ntff_eval_step = 0;
        self.results = None;
        self.last_error = None;
        self.manually_paused = false;
        self.mark_dirty();
    }

    fn poll(&mut self) -> SourceEvents {
        let repaint = self.poll_ntff();
        self.sync_profile_session();
        SourceEvents {
            repaint,
            grid_replaced: std::mem::take(&mut self.grid_replaced),
        }
    }
}

/// The phased array's page-specific view: controls, polar radiation patterns, and error metrics.
pub const PHASED_ARRAY_VIEW: ViewId = ViewId("phased_array:view");
/// Array controls (playback, steering, taper, M×N rebake) in the left dock of [`PHASED_ARRAY_VIEW`].
pub const CONTROLS_TAB: TabId = TabId("phased_array:controls");
/// Live vs. theoretical error metrics and description in the right dock of [`PHASED_ARRAY_VIEW`].
pub const METRICS_TAB: TabId = TabId("phased_array:metrics");
/// Elevation and azimuth polar radiation patterns in the centre of [`PHASED_ARRAY_VIEW`].
pub const PATTERN_TAB: TabId = TabId("phased_array:pattern");
/// Compact live beam steering controls pinned in [`ViewId::WORKBENCH`]'s right dock beside the 3D scene.
pub const LIVE_STEERING_TAB: TabId = TabId("phased_array:live_steering");

impl WorkbenchPage for PhasedArray3dDriver {
    fn views(&self) -> Vec<ViewSpec> {
        vec![
            ViewSpec::new(
                PHASED_ARRAY_VIEW,
                icons::ICON_SETTINGS_INPUT_ANTENNA,
                "Phased Array",
            )
            .hover("Array controls, elevation & azimuth polar patterns, and theoretical error metrics"),
        ]
    }

    fn tabs(&self) -> Vec<TabSpec> {
        vec![
            TabSpec::new(CONTROLS_TAB, "Array Controls", Dock::Left)
                .in_view(PHASED_ARRAY_VIEW)
                .with_panels(),
            TabSpec::new(METRICS_TAB, "Error Metrics", Dock::Right)
                .in_view(PHASED_ARRAY_VIEW)
                .with_panels(),
            TabSpec::new(PATTERN_TAB, "Radiation Pattern", Dock::Center)
                .in_view(PHASED_ARRAY_VIEW)
                .with_panels(),
            TabSpec::new(LIVE_STEERING_TAB, "Beam Steering", Dock::Right).with_panels(),
        ]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        match id {
            CONTROLS_TAB => self.controls_ui(ui),
            METRICS_TAB => self.metrics_ui(ui),
            PATTERN_TAB => self.pattern_ui(ui),
            LIVE_STEERING_TAB => self.live_steering_ui(ui),
            _ => {}
        }
    }
}

impl PhasedArray3dDriver {
    fn steering_controls_ui(&mut self, ui: &mut egui::Ui) {
        let mut steering_changed = false;
        {
            let cfg = self.runner.config_mut();
            steering_changed |= ui
                .add(
                    ui::slider(&mut cfg.steer_theta_deg, 0.0..=60.0)
                        .text("Elevation θ₀ (°)")
                        .step_by(1.0),
                )
                .changed();
            steering_changed |= ui
                .add(
                    ui::slider(&mut cfg.steer_phi_deg, -180.0..=180.0)
                        .text("Azimuth φ₀ (°)")
                        .step_by(1.0),
                )
                .changed();

            ui.horizontal(|ui| {
                ui.label("Taper:");
                steering_changed |= ui
                    .selectable_value(&mut cfg.taper, ArrayTaper::Uniform, "Uniform")
                    .changed();
                steering_changed |= ui
                    .selectable_value(&mut cfg.taper, ArrayTaper::Binomial, "Binomial")
                    .changed();
            });

            let (bx, by) = cfg.progressive_phases_rad();
            ui.weak(format!(
                "Phase shift: βx = {:+.1}°, βy = {:+.1}°",
                bx.to_degrees(),
                by.to_degrees()
            ));

            ui.horizontal(|ui| {
                if ui.button("Broadside (0°, 0°)").clicked() {
                    cfg.steer_theta_deg = 0.0;
                    cfg.steer_phi_deg = 0.0;
                    steering_changed = true;
                }
                if ui.button("30°, 45°").clicked() {
                    cfg.steer_theta_deg = 30.0;
                    cfg.steer_phi_deg = 45.0;
                    steering_changed = true;
                }
            });
        }
        if steering_changed {
            self.steering_changed();
        }
    }

    fn live_steering_ui(&mut self, ui: &mut egui::Ui) {
        // The selected tab is the title of this panel
        ui::panel_stack(ui, "phased_array:live_steering_scroll", |ui| {
            ui::panel_body(ui, |ui| self.steering_controls_ui(ui));
        });
    }

    fn controls_ui(&mut self, ui: &mut egui::Ui) {
        // In view whichever settings are changed, as it applies those of two panels
        ui::pinned_panel(ui, "phased_array:grid", |ui| {
            ui::panel(ui, "Grid", |ui| {
                let gs = self.runner.sim().size();
                ui.label(format!(
                    "{}×{}×{} cells  |  f₀ = {:.1} GHz  |  Leaky NTFF τ = {:.1} cycles",
                    gs.x,
                    gs.y,
                    gs.z,
                    self.runner.config().freq_hz * 1e-9,
                    self.decay_cycles
                ));
                let next = self.next_config();
                let valid = next.validate();
                if ui
                    .add_enabled(
                        valid.is_ok() && next != *self.runner.config(),
                        ui::filled_button(format!(
                            "Apply & Rebake {}×{} Array",
                            next.nx_elements, next.ny_elements
                        )),
                    )
                    .on_disabled_hover_text("Change the array or the mesher settings first")
                    .clicked()
                {
                    self.rebake_draft();
                }
                if let Err(message) = valid {
                    ui.colored_label(ui.visuals().error_fg_color, message);
                }
            });
        });
        ui::panel_stack(ui, "phased_array:controls_scroll", |ui| {
            ui::panel(ui, "Playback", |ui| {
                ui.horizontal(|ui| {
                    let label = if self.is_running {
                        ui::icon_text(ui::icons::ICON_PAUSE, "Pause")
                    } else {
                        ui::icon_text(ui::icons::ICON_PLAY_ARROW, "Play")
                    };
                    let help = "Runs the simulation, or holds it where it is";
                    if ui.button(label).on_hover_text(help).clicked() {
                        self.set_running(!self.is_running);
                    }
                    if ui
                        .button(ui::icon_text(ui::icons::ICON_RESTART_ALT, "Reset"))
                        .on_hover_text("Back to step 0, without fields and results")
                        .clicked()
                    {
                        self.reset();
                    }
                });
                if ui::checkbox(ui, &mut self.auto_stop_on_settle, "Auto-pause when settled")
                    .changed()
                    && self.auto_stop_on_settle
                    && self.is_running
                    && self.steps_until_auto_stop == 0
                {
                    self.steps_until_auto_stop = self.settle_steps();
                }
                if ui::checkbox(ui, &mut self.profile_runs, "Profile runs")
                    .on_hover_text("Automatically start and stop the profiler while settling/running")
                    .changed()
                {
                    self.sync_profile_session();
                }
                let status_hint = if self.is_running {
                    if self.auto_stop_on_settle {
                        format!("Settling ({} steps left)", self.steps_until_auto_stop)
                    } else {
                        "Running continuously".to_owned()
                    }
                } else if self.auto_stop_on_settle
                    && !self.manually_paused
                    && self.steps_until_auto_stop == 0
                {
                    "Settled (auto-paused)".to_owned()
                } else {
                    "Paused".to_owned()
                };
                ui.label(format!(
                    "Step: {}  |  dt = {:.3} ps  |  {}",
                    self.runner.sim().current_step(),
                    self.runner.sim().dt() * 1e12,
                    status_hint
                ));
            });
            ui::panel(ui, "Beam Steering", |ui| self.steering_controls_ui(ui));
            ui::panel(ui, "Array Geometry", |ui| {
                ui.add(ui::slider(&mut self.draft.nx_elements, 1..=6).text("M (X elements)"));
                ui.add(ui::slider(&mut self.draft.ny_elements, 1..=6).text("N (Y elements)"));
            });
            ui::foldable_panel(ui, "phased_array:mesher", "Mesher", false, |ui| {
                ui::mesher_3d_form(ui, LengthUnit::Mm, mesher_fields(&mut self.draft), None);
            });
        });
    }

    fn metrics_ui(&mut self, ui: &mut egui::Ui) {
        let metrics = self.build_metrics();
        ui::panel_stack(ui, "phased_array:metrics_scroll", |ui| {
            ui::title_bar(ui, "Live vs. Theory", |ui| {
                ui::overall_badge(ui, metrics.iter().map(|m| m.status));
            });
            ui::panel_body(ui, |ui| {
                ui::metrics_table(
                    ui,
                    "phased_array_3d_metrics",
                    "Metric",
                    metrics.iter().map(MetricRow::from),
                );
            });
            ui::panel(ui, "Model Notes", |ui| {
                ui.label(
                    "Solid: live leaky-NTFF (finite ground plane, includes back-lobe edge \
                     diffraction). Dashed: analytical Balanis AF × patch EF (infinite ground \
                     plane, |θ| ≤ 90°).",
                );
            });
        });
    }

    fn pattern_ui(&mut self, ui: &mut egui::Ui) {
        let (elev_plot, azim_plot) = self.build_plots();
        let cfg = self.runner.config();
        let context = [
            InfoRow::new(
                "Array",
                format!("{} × {} patches, {} λ apart", cfg.nx_elements, cfg.ny_elements, cfg.spacing_wavelengths),
            ),
            InfoRow::new("Frequency", format!("{} GHz", cfg.freq_hz * 1e-9)),
            InfoRow::new("Steered to", format!("θ = {}°, φ = {}°", cfg.steer_theta_deg, cfg.steer_phi_deg)),
            InfoRow::new("Taper", format!("{:?}", cfg.taper)),
        ];
        ui::page_tabs(ui, |ui| {
            ui::tab_strip(
                ui,
                "polar_plots_tab_strip",
                ["Elevation", "Azimuth"],
                &mut self.selected_plot_index,
                true,
            );
        });
        ui::padded(ui, |ui| match self.selected_plot_index {
            0 => render_polar_plot(ui, &elev_plot, &context, &mut self.elev_plot_state),
            _ => render_polar_plot(ui, &azim_plot, &context, &mut self.azim_plot_state),
        });
    }
}

/// Host-agnostic Phased Array 3D page wrapping [`VisualiserUi<PhasedArray3dDriver>`].
pub struct PhasedArray3dPage {
    ui_app: VisualiserUi<PhasedArray3dDriver>,
}

impl PhasedArray3dPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Result<Self, String> {
        let driver =
            PhasedArray3dDriver::new(render_state.device.clone(), render_state.queue.clone())?;
        let gpu = driver.gpu_context().clone();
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
        report_solver(ui.ctx(), || self.ui_app.driver().report());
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

    /// The page hands the Geometry tab the scene it baked, and a new one after a rebake.
    #[pollster::test]
    async fn gpu_serves_the_baked_scene_geometry() {
        let ctx = get_test_context().await;
        let mut driver = PhasedArray3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

        let first = driver
            .scene_geometry()
            .expect("the page declares its scene");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));
        let patches = |g: &SceneGeometry| {
            g.scene
                .shape_ids()
                .filter(|&id| {
                    g.scene
                        .label_of(id)
                        .is_some_and(|l| l.starts_with("patch_"))
                })
                .count()
        };
        assert_eq!(patches(&first), 16);
        assert!(first.discrete.far_fields[0].decay < 1.0);

        driver.rebake_array(3, 2);
        assert_eq!(driver.last_error, None);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
        assert_eq!(patches(&second), 6);

        // Mesher settings wait for a rebake, and steering in the meantime survives it
        driver.draft.resolution_m = 1.0e-3;
        driver.runner.config_mut().steer_theta_deg = 20.0;
        driver.rebake_draft();
        assert_eq!(driver.last_error, None);
        let config = driver.runner.config();
        assert_eq!((config.resolution_m, config.steer_theta_deg), (1.0e-3, 20.0));
        assert_eq!(driver.next_config(), *config, "nothing left to apply");
    }

    /// Steering compares the pattern already measured with the new direction straight away.
    #[pollster::test]
    async fn gpu_metrics_and_plots_come_from_the_results() {
        let ctx = get_test_context().await;
        let mut driver = PhasedArray3dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();
        assert_eq!(driver.build_metrics().len(), 1);
        assert_eq!(driver.build_plots().0.series.len(), 1);

        driver.step(600);
        while driver.results.is_none() {
            assert_eq!(driver.last_error, None);
            driver.poll();
            std::thread::yield_now();
        }
        let measured = driver.results.clone().unwrap();
        let (elevation, azimuth) = driver.build_plots();
        assert_eq!((elevation.series.len(), azimuth.series.len()), (2, 2));
        assert_eq!(elevation.series[0].points_deg_dbi.len(), 2 * (CUT_SAMPLES - 1));
        assert_eq!(driver.build_metrics().len(), 5);

        driver.runner.config_mut().steer_theta_deg = 40.0;
        driver.steering_changed();
        let compared = driver.results.as_ref().unwrap();
        assert_eq!(compared.elevation_dbi, measured.elevation_dbi);
        assert!(compared.elevation_corr < measured.elevation_corr);
        assert_eq!(driver.build_metrics().len(), 6);
    }
}
