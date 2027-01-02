//! The 3D run of a phased array. It takes steps until the fields have settled, and can be steered without starting again.

use std::sync::Arc;

use design_runs::{Fit, Going, RUN_3D, short_list};
use ec_fdtd_3d::{FarFieldResult, FarFieldTicket, grid::FieldData};
use gpu_common::{GpuContext, PollMode, profiler::{self, ProfileSession}};
use pcb_stackup::LengthUnit;
use phased_array_3d::{ArrayTaper, PhasedArrayConfig, PhasedArrayResults, PhasedArraySimulation};
use visualiser_ui::{
    driver::{RunProgress, SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    report::RadiationPattern3D,
    solver_report::{SolverReport, SolverState, Starts},
    ui::{self, Actions, Dock, TabId, TabSpec},
};

use crate::design::{array_changes, unsteered};

const CUT_SAMPLES: usize = 181;
const SPHERE_N_THETA: usize = 37;
const SPHERE_N_PHI: usize = 73;
/// How slowly the feeds are turned up, in periods.
const RAMP_CYCLES: f64 = 1.5;
/// The far field forgets the beam before within some periods.
const DECAY_CYCLES: f64 = 3.0;
/// The fields have settled after this many periods.
const SETTLE_CYCLES: f64 = 10.0;
/// How often the pattern is worked out on the way there.
const STEPS_PER_PATTERN: usize = 24;
const STEERING_TAB: TabId = TabId("antenna:steering");

struct Baked {
    runner: PhasedArraySimulation,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
}

fn bake(ctx: &GpuContext, design: &PhasedArrayConfig) -> Result<Baked, String> {
    let config = design.clone().with_ntff_decay_cycles(Some(DECAY_CYCLES));
    let (runner, scene, discrete, report) = PhasedArraySimulation::from_config(ctx.stream(Some("antenna_page_array")), config)?;
    let overlay = SceneOverlay::from_simulation(runner.sim());
    Ok(Baked { runner, overlay, geometry: Arc::new(SceneGeometry { scene, discrete, report }) })
}

/// See the [module](self).
pub struct ArrayDriver {
    ctx: GpuContext,
    /// What the next start runs. Its steering goes to the array that runs at once.
    design: PhasedArrayConfig,
    runner: PhasedArraySimulation,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
    is_running: bool,
    /// Held by the user, so that steering doesn't start it.
    is_held: bool,
    pauses_once_settled: bool,
    steps_left: usize,
    last_error: Option<String>,
    /// Each part of the pattern that is being worked out, or what came of it.
    pending: Vec<Result<FarFieldResult, FarFieldTicket>>,
    /// The step of the last pattern that was asked for.
    pattern_step: usize,
    results: Option<PhasedArrayResults>,
    grid_replaced: bool,
    pub profile_runs: bool,
    profile_session: Option<ProfileSession>,
}

impl ArrayDriver {
    /// Holds `design` at step 0.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, design: PhasedArrayConfig) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let Baked { runner, geometry, overlay } = bake(&ctx, &design)?;
        let mut driver = Self {
            ctx,
            design,
            runner,
            geometry,
            overlay,
            is_running: false,
            is_held: false,
            pauses_once_settled: true,
            steps_left: 0,
            last_error: None,
            pending: Vec::new(),
            pattern_step: 0,
            results: None,
            grid_replaced: false,
            profile_runs: false,
            profile_session: None,
        };
        driver.steps_left = driver.settle_steps();
        Ok(driver)
    }

    pub fn gpu_context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn design(&self) -> &PhasedArrayConfig {
        &self.design
    }

    /// The array whose fields the workbench shows, as it is steered now.
    pub fn live_design(&self) -> &PhasedArrayConfig {
        self.runner.config()
    }

    pub fn error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    /// The last pattern, which is of [`Self::live_design`].
    pub fn results(&self) -> Option<&PhasedArrayResults> {
        self.results.as_ref()
    }

    /// Takes what the next start runs. If only its steering is new, the array that runs is steered.
    pub fn set_design(&mut self, design: &PhasedArrayConfig) {
        if self.design == *design {
            return;
        }
        self.design = design.clone();
        if design.validate().is_ok() && self.is_of(design) {
            self.steer();
        }
    }

    /// Whether the live array only differs from `design` in how it is steered.
    fn is_of(&self, design: &PhasedArrayConfig) -> bool {
        unsteered(self.live_design()) == unsteered(design)
    }

    /// Steers the live array as the design is. One that has started then runs until it has settled again.
    fn steer(&mut self) {
        let to = &self.design;
        let (taper, theta, phi) = (to.taper, to.steer_theta_deg, to.steer_phi_deg);
        let live = self.runner.config_mut();
        if (live.taper, live.steer_theta_deg, live.steer_phi_deg) == (taper, theta, phi) {
            return;
        }
        (live.taper, live.steer_theta_deg, live.steer_phi_deg) = (taper, theta, phi);
        if let Some(results) = &mut self.results {
            results.compare_with(self.runner.config());
        }
        self.steps_left = self.settle_steps();
        self.is_running |= self.runner.sim().current_step() > 0 && !self.is_held;
    }

    fn settle_steps(&self) -> usize {
        let step_cycles = self.runner.config().freq_hz * self.runner.sim().dt();
        ((SETTLE_CYCLES / step_cycles).ceil() as usize).max(STEPS_PER_PATTERN)
    }

    /// Whether the last pattern is of the fields as they are.
    fn has_pattern(&self) -> bool {
        self.pending.is_empty() && self.pattern_step == self.runner.sim().current_step()
    }

    /// How far it is until the fields have settled, or `None` if they have, or it hasn't started.
    pub fn going(&self) -> Option<Going> {
        let has_started = self.is_running || self.runner.sim().current_step() > 0;
        let is_settled = self.steps_left == 0 && (self.is_running || self.has_pattern());
        let has_failed = !self.is_running && self.last_error.is_some();
        (has_started && !is_settled && !has_failed).then(|| Going {
            fraction: 1.0 - self.steps_left as f32 / self.settle_steps() as f32,
            is_paused: !self.is_running && self.steps_left > 0,
            is_optimiser: false,
        })
    }

    pub fn fit(&self, design: &PhasedArrayConfig) -> Fit {
        let has_results = self.results.is_some();
        Fit::new(has_results, has_results && self.is_of(design) && self.going().is_none())
    }

    /// Shows the geometry and mesh of the design, unless there are fields to look at.
    pub fn show_design(&mut self) {
        if !self.is_running && self.runner.sim().current_step() == 0 {
            self.load_design();
        }
    }

    /// Puts the design at step 0, unless the live array is of it. Returns whether there is one to run.
    fn load_design(&mut self) -> bool {
        if self.is_of(&self.design) {
            self.steer();
            return true;
        }
        match bake(&self.ctx, &self.design) {
            Ok(Baked { runner, geometry, overlay }) => {
                (self.runner, self.geometry, self.overlay) = (runner, geometry, overlay);
                self.grid_replaced = true;
                self.forget_results();
                true
            }
            Err(why) => {
                self.last_error = Some(why);
                self.is_running = false;
                false
            }
        }
    }

    fn forget_results(&mut self) {
        self.pending.clear();
        self.pattern_step = 0;
        self.results = None;
        self.last_error = None;
        self.is_held = false;
        self.steps_left = self.settle_steps();
    }

    fn ask_for_pattern(&mut self) {
        if self.pending.is_empty() && self.runner.sim().current_step() > 0 {
            let tickets = self.runner.enqueue_ntff_eval(CUT_SAMPLES, SPHERE_N_THETA, SPHERE_N_PHI);
            self.pending = tickets.into_iter().map(Err).collect();
            self.pattern_step = self.runner.sim().current_step();
        }
    }

    /// Collects what has arrived of the pattern.
    fn poll_pattern(&mut self) -> Result<(), String> {
        for part in &mut self.pending {
            if let Err(ticket) = part
                && let Some(result) = ticket.try_take().map_err(|e| e.to_string())?
            {
                *part = Ok(result);
            }
        }
        if self.pending.iter().any(Result::is_err) {
            return Ok(());
        }
        let parts: Vec<_> = self.pending.drain(..).filter_map(Result::ok).collect();
        if let Ok([elevation, azimuth, sphere]) = <[FarFieldResult; 3]>::try_from(parts) {
            let config = self.runner.config();
            let results = PhasedArrayResults::from_ntff(config, elevation, azimuth, sphere, SPHERE_N_THETA, SPHERE_N_PHI);
            self.results = Some(results);
        }
        Ok(())
    }

    fn sync_profile_session(&mut self) {
        let is_active = self.profile_runs && (self.is_running || !self.pending.is_empty());
        if !is_active {
            self.profile_session = None;
        } else if self.profile_session.is_none() {
            self.profile_session = Some(profiler::session(self.status().title));
        }
    }
}

/// How 3D does for an array: `driver`, if it was needed so far, and why not if it `failed`.
pub fn report(
    driver: Option<&ArrayDriver>,
    failed: Option<&str>,
    design: &PhasedArrayConfig,
    unit: LengthUnit,
) -> SolverReport {
    let changes = |driver: &ArrayDriver| short_list(&array_changes(driver.live_design(), design, unit));
    let is_live = driver.is_some_and(|driver| driver.is_of(design) && driver.runner.sim().current_step() > 0);
    let going = driver.and_then(|driver| Some((driver, driver.going()?)));
    let state = match (going, driver) {
        (Some((driver, going)), _) => SolverState::Running {
            fraction: Some(going.fraction),
            is_paused: going.is_paused,
            other: (!is_live).then(|| format!("a design before. Changed since: {}", changes(driver))),
        },
        (None, Some(driver)) if driver.fit(design) == Fit::Current => SolverState::Done,
        _ => match (design.validate(), failed.or(driver.and_then(ArrayDriver::error)), driver) {
            (Err(why), ..) => SolverState::Impossible(why),
            (Ok(()), Some(why), _) => SolverState::Failed(why.to_owned()),
            (Ok(()), None, Some(driver)) if driver.results.is_some() => SolverState::Outdated(changes(driver)),
            _ => SolverState::NotStarted,
        },
    };
    // Once it was started, it follows the steering
    let starts = if is_live { Starts::ByItself } else { Starts::With(RUN_3D) };
    SolverReport { name: "3D", is_quick: is_live, starts, state }
}

impl SimSource for ArrayDriver {
    fn field_data(&self) -> FieldData {
        self.runner.sim().field_data()
    }

    fn status(&self) -> SourceStatus {
        let (config, sim) = (self.live_design(), self.runner.sim());
        SourceStatus {
            title: format!("3D Array of {} × {} Patches", config.nx_elements, config.ny_elements),
            current_step: sim.current_step(),
            is_running: self.is_running,
            pml_enabled: sim.pml().is_enabled(),
            grid_size: sim.size(),
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn cannot_start(&self) -> Option<String> {
        self.design.validate().err()
    }

    fn run_progress(&self) -> RunProgress {
        let step = self.runner.sim().current_step();
        match self.going() {
            Some(going) => {
                let what = if going.is_paused { "Paused" } else { "Settling" };
                let text = format!("{what} — {:.0} %", (100.0 * going.fraction).floor());
                RunProgress { text, fraction: Some(going.fraction) }
            }
            None if step == 0 => RunProgress { text: "Not simulated".to_owned(), fraction: None },
            None => RunProgress { text: format!("Settled — step {step}"), fraction: Some(1.0) },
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
        let (sphere, n_phi) = (&results.sphere, results.sphere_n_phi);
        let (size, config) = (self.runner.sim().size(), self.live_design());
        Some(RadiationPattern3D {
            title: format!("3D Lobe (θ₀={:.0}°, φ₀={:.0}°)", config.steer_theta_deg, config.steer_phi_deg),
            freq_hz: config.freq_hz,
            n_theta: results.sphere_n_theta,
            n_phi,
            theta_rad: sphere.theta_rad.iter().copied().step_by(n_phi).collect(),
            phi_rad: sphere.phi_rad.get(..n_phi)?.to_vec(),
            directivity_dbi: sphere.directivity_dbi.clone(),
            radiated_power_w: sphere.radiated_power.first().copied().unwrap_or(0.0),
            origin: Some([0.5 * size.x as f32, 0.5 * size.y as f32, self.runner.handles().z_patch as f32]),
        })
    }

    /// Starts the design if it was changed, and otherwise carries on.
    fn set_running(&mut self, running: bool) {
        if running && !self.load_design() {
            return;
        }
        if running {
            self.last_error = None;
            if self.steps_left == 0 {
                self.steps_left = self.settle_steps();
            }
        }
        (self.is_running, self.is_held) = (running, !running);
    }

    fn step(&mut self, steps: usize) {
        if steps == 0 || (!self.is_running && !self.load_design()) {
            return;
        }
        self.sync_profile_session();
        if let Err(why) = self.runner.step_live(steps, RAMP_CYCLES) {
            self.is_running = false;
            self.last_error = Some(why);
            return;
        }
        self.steps_left = self.steps_left.saturating_sub(steps);
        if self.steps_left == 0 && self.pauses_once_settled {
            self.is_running = false;
        }
        if self.runner.sim().current_step() >= self.pattern_step + STEPS_PER_PATTERN {
            self.ask_for_pattern();
        }
    }

    /// Back to step 0, paused.
    fn reset(&mut self) {
        self.runner.sim_mut().reset_fields();
        self.is_running = false;
        self.forget_results();
    }

    fn poll(&mut self) -> SourceEvents {
        if let Err(why) = self.poll_pattern() {
            self.pending.clear();
            self.is_running = false;
            self.last_error = Some(why);
        }
        // The one of the last steps, which may have had to wait for the one before
        if !self.is_running && self.last_error.is_none() && !self.has_pattern() {
            self.ask_for_pattern();
        }
        self.sync_profile_session();
        let repaint = self.is_running || !self.pending.is_empty();
        SourceEvents { repaint, grid_replaced: std::mem::take(&mut self.grid_replaced) }
    }
}

impl WorkbenchPage for ArrayDriver {
    fn tabs(&self) -> Vec<TabSpec> {
        vec![TabSpec::new(STEERING_TAB, "Beam Steering", Dock::Right).with_panels()]
    }

    /// The page takes the steering back from [`Self::design`].
    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        if id != STEERING_TAB {
            return;
        }
        // The selected tab is the title of this panel
        ui::panel_stack(ui, "antenna:steering_scroll", |ui| {
            ui::panel_body(ui, |ui| {
                let changes = array_changes(self.live_design(), &self.design, LengthUnit::Mm);
                if !changes.is_empty() {
                    let text = format!("Fields of the design before: {}. Start runs the new one.", short_list(&changes));
                    ui.colored_label(ui::Tone::Warn.in_ui(ui), text);
                    ui.separator();
                }
                let mut design = self.design.clone();
                steering_ui(ui, &mut design);
                self.set_design(&design);
                let help = "Otherwise it goes on, so that you can watch the waves. Steering always starts it again.";
                ui::checkbox(ui, &mut self.pauses_once_settled, "Pause once settled").on_hover_text(help);
            });
        });
    }
}

/// Where the beam goes, and how strongly the outer patches are driven.
pub fn steering_ui(ui: &mut egui::Ui, config: &mut PhasedArrayConfig) {
    let theta = ui::slider(&mut config.steer_theta_deg, 0.0..=60.0).text("Elevation θ₀ (°)").step_by(1.0);
    ui.add(theta).on_hover_text("How far the beam leans away from straight up");
    let phi = ui::slider(&mut config.steer_phi_deg, -180.0..=180.0).text("Azimuth φ₀ (°)").step_by(1.0);
    ui.add(phi).on_hover_text("Where it leans to, seen from above: 0° is along x, and 90° along y");
    ui.horizontal(|ui| {
        ui.label("Taper:");
        let uniform = "All patches are driven alike, which gives the narrowest beam";
        ui.selectable_value(&mut config.taper, ArrayTaper::Uniform, "Uniform").on_hover_text(uniform);
        let binomial = "The outer patches are driven less. There are no side lobes, but the beam is wider";
        ui.selectable_value(&mut config.taper, ArrayTaper::Binomial, "Binomial").on_hover_text(binomial);
    });
    // No "-0.0"
    let degrees = |rad: f64| (10.0 * rad.to_degrees()).round() / 10.0 + 0.0;
    let (x, y) = config.progressive_phases_rad();
    ui.weak(format!("From patch to patch: {:.1}° along x, {:.1}° along y", degrees(x), degrees(y)));
    ui.horizontal(|ui| {
        for (name, to) in [("Straight up", (0.0, 0.0)), ("30°, 45°", (30.0, 45.0))] {
            if ui.button(name).on_hover_text("Steers the beam there").clicked() {
                (config.steer_theta_deg, config.steer_phi_deg) = to;
            }
        }
    });
}
