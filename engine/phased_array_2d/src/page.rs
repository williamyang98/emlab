//! Interactive real-time steerable 2D planar microstrip patch phased array page
//! (`PhasedArray2dDriver` + `PhasedArray2dPage`), enabled by the `ui` feature.
//!
//! Features:
//! - Live elevation (`theta_0`) and azimuth (`phi_0`) beam steering without rebaking the grid.
//! - Leaky (exponentially decaying) GPU NTFF DFT accumulator so the 3D radiation lobe and
//!   elevation/azimuth polar cuts smoothly track the steered beam in real time.
//! - Configurable `M × N` array dimensions (`M >= 2, N >= 2`, rebaking on demand).
//! - Live vs. theoretical Balanis pattern plots and real-time pointing / RMS / correlation
//!   error metrics.

use std::{f64::consts::PI, sync::Arc};

use ec_fdtd_3d::{FarFieldResult, FarFieldTicket, grid::FieldData};
use gpu_common::{GpuContext, PollMode};
use rf_math::{ArrayTaper, pearson_correlation, wrap_angle_diff_deg};
use visualiser_ui::{
    app::VisualiserUi,
    driver::{SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    plot_panel::{PolarPlotState, render_polar_plot},
    report::{MetricCheck, MetricStatus, PolarPlotData, PolarPlotSeries, RadiationPattern3D},
    ui::{self, Actions, Dock, MetricRow, TabId, TabSpec, ViewId, ViewSpec, icons},
};

use crate::{
    PATTERN_FLOOR_DB, PhasedArrayConfig, PhasedArraySimulation, analytical_cut_dbi,
};

const CUT_SAMPLES: usize = 181;
const SPHERE_N_THETA: usize = 37;
const SPHERE_N_PHI: usize = 73;
const RAMP_CYCLES: f64 = 1.5;
const DEFAULT_NTFF_DECAY_CYCLES: f64 = 3.0;
const AUTO_STOP_SETTLE_CYCLES: f64 = 10.0;
const NTFF_EVAL_STEP_INTERVAL: usize = 24;

#[derive(Clone, Debug)]
struct CachedNtff {
    elev_cut: FarFieldResult,
    azim_cut: FarFieldResult,
    sphere: FarFieldResult,
}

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
    let stream = ctx.stream(Some("phased_array_2d"));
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
pub struct PhasedArray2dDriver {
    ctx: GpuContext,
    pending_nx: usize,
    pending_ny: usize,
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
    cached_ntff: Option<CachedNtff>,
    elev_plot_state: PolarPlotState,
    azim_plot_state: PolarPlotState,
    selected_plot_index: usize,
    /// Set when a rebake replaced the simulation grid; reported once by `poll`.
    grid_replaced: bool,
    /// Whether to automatically open a profiler session while the array is running/settling.
    profile_runs: bool,
    profile_session: Option<gpu_common::profiler::ProfileSession>,
}

impl PhasedArray2dDriver {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let config = PhasedArrayConfig::broadside_4x4();
        let decay_cycles = DEFAULT_NTFF_DECAY_CYCLES;
        let BuiltPhasedArray {
            runner,
            geometry,
            overlay,
        } = build_phased_array_sim(&ctx, &config, decay_cycles)?;
        let pending_nx = runner.config().nx_elements;
        let pending_ny = runner.config().ny_elements;
        let settle_steps = Self::compute_settle_steps(runner.config().freq_hz, runner.sim().dt());

        Ok(Self {
            ctx,
            pending_nx,
            pending_ny,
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
            cached_ntff: None,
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

    /// Rebuilds the simulation for an `nx × ny` array, replacing the grid on success.
    pub fn rebake_array(&mut self, nx: usize, ny: usize) {
        let mut next_cfg = self.runner.config().clone();
        next_cfg.nx_elements = nx.clamp(1, 6);
        next_cfg.ny_elements = ny.clamp(1, 6);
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
                self.pending_nx = runner.config().nx_elements;
                self.pending_ny = runner.config().ny_elements;
                self.overlay = overlay;
                self.runner = runner;
                self.geometry = geometry;
                self.pending_ntff.clear();
                self.last_ntff_eval_step = 0;
                self.cached_ntff = None;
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
        let phi0_rad = self.runner.config().steer_phi_deg.to_radians();
        let theta_cut_rad = self.runner.config().azimuth_cut_theta_deg().to_radians();
        let ntff_probe = self.runner.handles().ntff_probe.clone();
        let sim = self.runner.sim_mut();
        let mut tickets = Vec::with_capacity(3);
        if let Ok(t) = sim.eval_ntff_full_phi_cut(&ntff_probe, phi0_rad, CUT_SAMPLES, Some(&[0])) {
            tickets.push((Some(t), None));
        }
        if let Ok(t) =
            sim.eval_ntff_theta_cut(&ntff_probe, theta_cut_rad, CUT_SAMPLES, Some(&[0]))
        {
            tickets.push((Some(t), None));
        }
        if let Ok(t) =
            sim.eval_ntff_sphere(&ntff_probe, SPHERE_N_THETA, SPHERE_N_PHI, Some(&[0]))
        {
            tickets.push((Some(t), None));
        }
        if tickets.len() == 3 {
            sim.flush();
            self.pending_ntff = tickets;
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
        if finished.len() >= 3 {
            let mut it = finished.into_iter();
            let elev_cut = it.next().unwrap();
            let azim_cut = it.next().unwrap();
            let sphere = it.next().unwrap();
            self.cached_ntff = Some(CachedNtff {
                elev_cut,
                azim_cut,
                sphere,
            });
        }
        true
    }

    fn build_plots_and_metrics(&self) -> (PolarPlotData, PolarPlotData, Vec<MetricCheck>) {
        let cfg = self.runner.config();
        let phi0_deg = cfg.steer_phi_deg;
        let phi0_rad = phi0_deg.to_radians();
        let theta_cut_deg = cfg.azimuth_cut_theta_deg();
        let theta_cut_rad = theta_cut_deg.to_radians();

        let default_signed_theta: Vec<f64> = (0..CUT_SAMPLES)
            .map(|i| -180.0 + 360.0 * (i as f64) / ((CUT_SAMPLES - 1) as f64))
            .collect();

        let (elev_angles_deg, elev_live_dbi, peak_ref_dbi, azim_angles_deg, azim_live_dbi) =
            if let Some(ntff) = &self.cached_ntff {
                let d_sphere = &ntff.sphere.directivity_dbi;
                let peak_dbi = d_sphere.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let peak_ref = if peak_dbi.is_finite() { peak_dbi } else { 12.0 };

                let elev_d = &ntff.elev_cut.directivity_dbi;
                let n_elev = ntff.elev_cut.theta_rad.len();
                let mut signed_pairs: Vec<(f64, f64)> = Vec::with_capacity(n_elev);
                for i in 0..n_elev {
                    let th_deg = ntff.elev_cut.theta_rad[i].to_degrees();
                    let ph_deg = ntff.elev_cut.phi_rad[i].to_degrees();
                    let signed_th = if wrap_angle_diff_deg(ph_deg, phi0_deg) < 90.0 {
                        th_deg
                    } else {
                        -th_deg
                    };
                    signed_pairs.push((signed_th, elev_d[i].max(PATTERN_FLOOR_DB)));
                }
                signed_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
                let e_ang: Vec<f64> = signed_pairs.iter().map(|p| p.0).collect();
                let e_db: Vec<f64> = signed_pairs.iter().map(|p| p.1).collect();

                let azim_d = &ntff.azim_cut.directivity_dbi;
                let a_ang: Vec<f64> = ntff
                    .azim_cut
                    .phi_rad
                    .iter()
                    .map(|&p| p.to_degrees())
                    .collect();
                let a_db: Vec<f64> = azim_d.iter().map(|&v| v.max(PATTERN_FLOOR_DB)).collect();

                (e_ang, Some(e_db), peak_ref, a_ang, Some(a_db))
            } else {
                let a_ang: Vec<f64> = (0..CUT_SAMPLES)
                    .map(|i| 360.0 * (i as f64) / ((CUT_SAMPLES - 1) as f64))
                    .collect();
                (default_signed_theta, None, 12.0, a_ang, None)
            };

        let elev_th_rad: Vec<f64> = elev_angles_deg.iter().map(|a| a.abs().to_radians()).collect();
        let elev_ph_rad: Vec<f64> = elev_angles_deg
            .iter()
            .map(|&a| if a >= 0.0 { phi0_rad } else { phi0_rad + PI })
            .collect();
        let elev_theory = analytical_cut_dbi(cfg, &elev_th_rad, &elev_ph_rad, peak_ref_dbi);

        let azim_th_rad = vec![theta_cut_rad; azim_angles_deg.len()];
        let azim_ph_rad: Vec<f64> = azim_angles_deg.iter().map(|&p| p.to_radians()).collect();
        let azim_theory = analytical_cut_dbi(cfg, &azim_th_rad, &azim_ph_rad, peak_ref_dbi);

        let mut elev_series = Vec::new();
        if let Some(ref live) = elev_live_dbi {
            elev_series.push(PolarPlotSeries {
                name: "Live EC-FDTD (NTFF)".to_owned(),
                points_deg_dbi: elev_angles_deg
                    .iter()
                    .zip(live.iter())
                    .map(|(&a, &v)| [a, v])
                    .collect(),
                dashed: false,
            });
        }
        elev_series.push(PolarPlotSeries {
            name: "Theoretical (Balanis, |θ| ≤ 90°)".to_owned(),
            points_deg_dbi: elev_angles_deg
                .iter()
                .zip(elev_theory.iter())
                .filter(|&(&a, _)| (-90.0..=90.0).contains(&a))
                .map(|(&a, &v)| [a, v])
                .collect(),
            dashed: true,
        });

        let mut azim_series = Vec::new();
        if let Some(ref live) = azim_live_dbi {
            azim_series.push(PolarPlotSeries {
                name: "Live EC-FDTD (NTFF)".to_owned(),
                points_deg_dbi: azim_angles_deg
                    .iter()
                    .zip(live.iter())
                    .map(|(&a, &v)| [a, v])
                    .collect(),
                dashed: false,
            });
        }
        azim_series.push(PolarPlotSeries {
            name: "Theoretical (Balanis AF×EF)".to_owned(),
            points_deg_dbi: azim_angles_deg
                .iter()
                .zip(azim_theory.iter())
                .map(|(&a, &v)| [a, v])
                .collect(),
            dashed: true,
        });

        let elev_plot = PolarPlotData {
            title: format!("Elevation Cut (φ = {:.0}°)", phi0_deg),
            unit_label: "dBi".to_owned(),
            floor_db: PATTERN_FLOOR_DB,
            ceil_db: Some((peak_ref_dbi + 3.0).ceil()),
            series: elev_series,
        };
        let azim_plot = PolarPlotData {
            title: format!("Azimuth Cut (θ = {:.0}°)", theta_cut_deg),
            unit_label: "dBi".to_owned(),
            floor_db: PATTERN_FLOOR_DB,
            ceil_db: Some((peak_ref_dbi + 3.0).ceil()),
            series: azim_series,
        };

        let mut metrics = Vec::new();
        if let (Some(elev_live), Some(azim_live)) = (elev_live_dbi.as_ref(), azim_live_dbi.as_ref())
        {
            let mut live_upper = Vec::new();
            let mut theory_upper = Vec::new();
            let mut peak_theta_live = 0.0_f64;
            let mut peak_val_live = f64::NEG_INFINITY;
            for ((&ang, &lv), &tv) in elev_angles_deg
                .iter()
                .zip(elev_live.iter())
                .zip(elev_theory.iter())
            {
                if (-75.0..=75.0).contains(&ang) {
                    live_upper.push(lv);
                    theory_upper.push(tv);
                    if lv > peak_val_live {
                        peak_val_live = lv;
                        peak_theta_live = ang;
                    }
                }
            }
            let theta_err = (peak_theta_live - cfg.steer_theta_deg).abs();
            metrics.push(MetricCheck {
                name: "Elevation Peak θ".to_owned(),
                measured: format!("{peak_theta_live:+.1}°"),
                expected: format!("{:+.1}°", cfg.steer_theta_deg),
                error: format!("{theta_err:.1}°"),
                status: if theta_err <= 5.0 {
                    MetricStatus::Pass
                } else {
                    MetricStatus::Fail
                },
            });

            let mut peak_phi_live = 0.0_f64;
            let mut peak_az_val = f64::NEG_INFINITY;
            for (&ang, &lv) in azim_angles_deg.iter().zip(azim_live.iter()) {
                if lv > peak_az_val {
                    peak_az_val = lv;
                    peak_phi_live = ang;
                }
            }
            if peak_phi_live > 180.0 {
                peak_phi_live -= 360.0;
            }
            if cfg.steer_theta_deg >= 8.0 {
                let phi_err = wrap_angle_diff_deg(peak_phi_live, phi0_deg);
                metrics.push(MetricCheck {
                    name: "Azimuth Peak φ".to_owned(),
                    measured: format!("{peak_phi_live:+.1}°"),
                    expected: format!("{phi0_deg:+.1}°"),
                    error: format!("{phi_err:.1}°"),
                    status: if phi_err <= 8.0 {
                        MetricStatus::Pass
                    } else {
                        MetricStatus::Fail
                    },
                });
            }

            let rms_db = if !live_upper.is_empty() {
                let sum_sq: f64 = live_upper
                    .iter()
                    .zip(theory_upper.iter())
                    .map(|(&a, &b)| (a - b).powi(2))
                    .sum();
                (sum_sq / (live_upper.len() as f64)).sqrt()
            } else {
                0.0
            };
            metrics.push(MetricCheck {
                name: "Elevation RMS Error".to_owned(),
                measured: format!("{rms_db:.2} dB"),
                expected: "< 4.0 dB".to_owned(),
                error: format!("{rms_db:.2} dB"),
                status: if rms_db <= 4.0 {
                    MetricStatus::Pass
                } else {
                    MetricStatus::Fail
                },
            });

            let corr = pearson_correlation(&live_upper, &theory_upper);
            metrics.push(MetricCheck {
                name: "Pattern Correlation".to_owned(),
                measured: format!("{corr:.3}"),
                expected: "≥ 0.900".to_owned(),
                error: format!("{:.3}", (1.0 - corr).max(0.0)),
                status: if corr >= 0.90 {
                    MetricStatus::Pass
                } else {
                    MetricStatus::Fail
                },
            });

            let back_lobe_max = elev_angles_deg
                .iter()
                .zip(elev_live.iter())
                .filter(|&(&a, _)| a.abs() > 90.0)
                .map(|(_, &v)| v)
                .fold(PATTERN_FLOOR_DB, f64::max);
            let fbr_db = (peak_val_live - back_lobe_max).max(0.0);

            metrics.push(MetricCheck {
                name: "Peak Directivity".to_owned(),
                measured: format!("{peak_ref_dbi:.2} dBi"),
                expected: "—".to_owned(),
                error: "—".to_owned(),
                status: MetricStatus::Pass,
            });
            metrics.push(MetricCheck {
                name: "Front-to-Back (FBR)".to_owned(),
                measured: format!("{fbr_db:.1} dB"),
                expected: "Finite GND".to_owned(),
                error: "—".to_owned(),
                status: MetricStatus::Pass,
            });
        } else {
            metrics.push(MetricCheck {
                name: "Live NTFF Pattern".to_owned(),
                measured: "Warming up…".to_owned(),
                expected: "Active CW".to_owned(),
                error: "—".to_owned(),
                status: MetricStatus::Pending,
            });
        }

        (elev_plot, azim_plot, metrics)
    }
}

impl SimSource for PhasedArray2dDriver {
    fn field_data(&self) -> FieldData {
        self.runner.sim().field_data()
    }

    fn status(&self) -> SourceStatus {
        let cfg = self.runner.config();
        SourceStatus {
            title: format!(
                "{}×{} 2D Phased Array (θ₀={:.0}°, φ₀={:.0}°)",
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
        let ntff = self.cached_ntff.as_ref()?;
        let directivity_dbi = ntff.sphere.directivity_dbi.clone();
        let n_theta = SPHERE_N_THETA;
        let n_phi = SPHERE_N_PHI;
        if directivity_dbi.len() != n_theta * n_phi {
            return None;
        }
        let theta_rad: Vec<f64> = (0..n_theta)
            .map(|it| ntff.sphere.theta_rad[it * n_phi])
            .collect();
        let phi_rad: Vec<f64> = (0..n_phi).map(|ip| ntff.sphere.phi_rad[ip]).collect();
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
            radiated_power_w: ntff.sphere.radiated_power.first().copied().unwrap_or(0.0),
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
        self.cached_ntff = None;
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

impl WorkbenchPage for PhasedArray2dDriver {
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
            TabSpec::new(CONTROLS_TAB, "Array Controls", Dock::Left).in_view(PHASED_ARRAY_VIEW),
            TabSpec::new(METRICS_TAB, "Error Metrics", Dock::Right).in_view(PHASED_ARRAY_VIEW),
            TabSpec::new(PATTERN_TAB, "Radiation Pattern", Dock::Center).in_view(PHASED_ARRAY_VIEW),
            TabSpec::new(LIVE_STEERING_TAB, "Beam Steering", Dock::Right),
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

impl PhasedArray2dDriver {
    fn steering_controls_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Live Beam Steering (No Rebake)");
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
            ui.small(format!(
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
            self.mark_dirty();
        }
    }

    fn live_steering_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("phased_array:live_steering_scroll")
            .show(ui, |ui| {
                self.steering_controls_ui(ui);
            });
    }

    fn controls_ui(&mut self, ui: &mut egui::Ui) {
        egui::ScrollArea::vertical()
            .id_salt("phased_array:controls_scroll")
            .show(ui, |ui| {
                ui.heading("Playback");
                ui.horizontal(|ui| {
                    let label = if self.is_running {
                        ui::icon_text(ui::icons::ICON_PAUSE, "Pause")
                    } else {
                        ui::icon_text(ui::icons::ICON_PLAY_ARROW, "Play")
                    };
                    if ui.button(label).clicked() {
                        self.set_running(!self.is_running);
                    }
                    if ui
                        .button(ui::icon_text(ui::icons::ICON_RESTART_ALT, "Reset"))
                        .clicked()
                    {
                        self.reset();
                    }
                });
                if ui
                    .checkbox(&mut self.auto_stop_on_settle, "Auto-pause when settled")
                    .changed()
                    && self.auto_stop_on_settle
                    && self.is_running
                    && self.steps_until_auto_stop == 0
                {
                    self.steps_until_auto_stop = self.settle_steps();
                }
                if ui
                    .checkbox(&mut self.profile_runs, "Profile runs")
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

                ui.separator();
                self.steering_controls_ui(ui);

                ui.separator();
                ui.heading("Array Geometry (Rebakes Grid)");
                ui.add(ui::slider(&mut self.pending_nx, 1..=6).text("M (X elements)"));
                ui.add(ui::slider(&mut self.pending_ny, 1..=6).text("N (Y elements)"));
                let size_valid = self.pending_nx * self.pending_ny >= 2;
                let size_changed = self.pending_nx != self.runner.config().nx_elements
                    || self.pending_ny != self.runner.config().ny_elements;
                if ui
                    .add_enabled(
                        size_changed && size_valid,
                        egui::Button::new(format!(
                            "Apply & Rebake {}×{} Array",
                            self.pending_nx, self.pending_ny
                        )),
                    )
                    .clicked()
                {
                    self.rebake_array(self.pending_nx, self.pending_ny);
                }
                let gs = self.runner.sim().size();
                ui.small(format!(
                    "Grid: {}×{}×{}  |  f₀ = {:.1} GHz  |  Leaky NTFF τ = {:.1} cycles",
                    gs.x,
                    gs.y,
                    gs.z,
                    self.runner.config().freq_hz * 1e-9,
                    self.decay_cycles
                ));
            });
    }

    fn metrics_ui(&mut self, ui: &mut egui::Ui) {
        let (_, _, metrics) = self.build_plots_and_metrics();
        egui::ScrollArea::vertical()
            .id_salt("phased_array:metrics_scroll")
            .show(ui, |ui| {
                ui::card(ui, None, |ui| {
                    egui::Sides::new().shrink_left().show(
                        ui,
                        |ui| {
                            ui::section_header(ui, "Live vs. Theoretical Errors");
                        },
                        |ui| {
                            ui::overall_badge(ui, metrics.iter().map(|m| m.status));
                        },
                    );
                    ui.add_space(4.0);
                    ui::metrics_table(
                        ui,
                        "phased_array_2d_metrics",
                        "Metric",
                        metrics.iter().map(MetricRow::from),
                    );
                });
                ui::card(ui, Some("Model Notes"), |ui| {
                    ui.small(
                        "Solid: live leaky-NTFF (finite ground plane, includes back-lobe edge \
                         diffraction). Dashed: analytical Balanis AF × patch EF (infinite ground \
                         plane, |θ| ≤ 90°).",
                    );
                });
            });
    }

    fn pattern_ui(&mut self, ui: &mut egui::Ui) {
        let (elev_plot, azim_plot, _) = self.build_plots_and_metrics();
        ui.horizontal(|ui| {
            ui::tab_strip(
                ui,
                "polar_plots_tab_strip",
                ["Elevation", "Azimuth"],
                &mut self.selected_plot_index,
                true,
            );
        });
        match self.selected_plot_index {
            0 => render_polar_plot(ui, &elev_plot, &mut self.elev_plot_state),
            1 | _ => render_polar_plot(ui, &azim_plot, &mut self.azim_plot_state),
        };
    }
}

/// Host-agnostic 2D Phased Array page wrapping [`VisualiserUi<PhasedArray2dDriver>`].
pub struct PhasedArray2dPage {
    ui_app: VisualiserUi<PhasedArray2dDriver>,
}

impl PhasedArray2dPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Result<Self, String> {
        let driver =
            PhasedArray2dDriver::new(render_state.device.clone(), render_state.queue.clone())?;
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
    async fn serves_the_baked_scene_geometry() {
        let ctx = get_test_context().await;
        let mut driver = PhasedArray2dDriver::new(ctx.device.clone(), ctx.queue.clone()).unwrap();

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
    }
}
