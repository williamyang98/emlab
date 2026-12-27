//! The 3D run of the design or of the optimiser, and the results of the runs before it. The page of the 3D Workbench.

use std::sync::Arc;

use ec_fdtd_3d::{PulsedRun as _, grid::FieldData};
use gpu_common::{GpuContext, PollMode};
use pcb_stackup::LengthUnit;
use via_3d::{ViaProbeSet, ViaSimulation};
use via_design::{ViaConfig, ViaResults};
use visualiser_ui::{
    driver::{RunProgress, SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    pulsed_driver::{PulsedBake, PulsedDriver},
    ui::{self, Actions, Dock, TabId, TabSpec},
};

use crate::run_summary::run_summary_ui;

const RUN_TAB: TabId = TabId("via:run");
/// How many designs keep their results.
const MAX_KEPT: usize = 32;

/// A run that has started and has not finished.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Going {
    /// From 0 to 1.
    pub fraction: f32,
    pub is_paused: bool,
    /// It is one of the runs of the optimiser.
    pub is_optimiser: bool,
}

/// The simulation of `config` at step 0, with what the workbench shows of it.
pub fn bake(ctx: &GpuContext, config: &ViaConfig) -> Result<PulsedBake<ViaProbeSet>, String> {
    let stream = ctx.stream(Some("via_page"));
    let (simulation, scene, discrete, report) = ViaSimulation::from_config(stream, config.clone())?;
    let (sim, run) = simulation.into_parts();
    Ok(PulsedBake {
        title: format!("3D Via ({})", config.label()),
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

/// A saved run that is looked at in place of the live one.
pub struct InspectedRun {
    pub name: String,
    pub config: ViaConfig,
    pub results: ViaResults,
}

/// Runs of other designs, one after the other, for the optimiser.
struct Job {
    /// What it is doing, for the progress bar.
    label: String,
    /// Also holds between two runs.
    is_paused: bool,
    run: JobRun,
}

enum JobRun {
    /// For the next design.
    Waiting,
    Running,
    Done(Result<Box<ViaResults>, String>),
}

pub struct FdtdDriver {
    live: PulsedDriver<ViaProbeSet>,
    /// What Start and Step run. The live run can still be of another design.
    design: ViaConfig,
    unit: LengthUnit,
    /// Results by their design, the newest last.
    finished: Vec<(ViaConfig, ViaResults)>,
    job: Option<Job>,
    /// The live run is, or was, one of a [`Job`].
    is_live_of_job: bool,
    /// The results of the live run are in `finished`.
    is_live_kept: bool,
    /// The checks are of this run. The fields and the mesh stay those of the live run, as those aren't saved.
    pub inspected: Option<InspectedRun>,
}

impl FdtdDriver {
    /// Holds `design` at step 0.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, design: ViaConfig) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let baked = bake(&ctx, &design)?;
        Ok(Self {
            live: PulsedDriver::new(ctx, baked),
            design,
            unit: LengthUnit::Mm,
            finished: Vec::new(),
            job: None,
            is_live_of_job: false,
            is_live_kept: false,
            inspected: None,
        })
    }

    pub fn gpu_context(&self) -> &GpuContext {
        self.live.gpu_context()
    }

    /// The design that the next start runs. Nothing is made of it yet.
    pub fn set_design(&mut self, design: &ViaConfig, unit: LengthUnit) {
        self.unit = unit;
        // A run stays that of the design when only settings of 2.5D change
        if !self.design.is_same_in_3d(design) {
            self.design = design.clone();
        }
    }

    /// The design whose fields the workbench shows.
    pub fn live_design(&self) -> &ViaConfig {
        &self.live.run().config
    }

    /// The live run with what it has measured so far, while it is going.
    pub fn live_results(&self) -> Option<(&ViaConfig, &ViaResults)> {
        self.going().map(|_| (self.live_design(), self.live.results()))
    }

    /// The step that the live run is at, and how many it takes.
    pub fn steps(&self) -> (usize, usize) {
        (self.live.sim().current_step(), self.live.run().total_steps())
    }

    /// Starts to run other designs than the page's, until [`Self::end_job`] or a reset. `label` says what for.
    pub fn begin_job(&mut self, label: &str) {
        self.live.halt();
        self.job = Some(Job { label: label.to_owned(), is_paused: false, run: JobRun::Waiting });
    }

    pub fn has_job(&self) -> bool {
        self.job.is_some()
    }

    /// Runs `config`, once the job isn't paused. [`Self::take_job_results`] has what comes of it.
    pub fn run_in_job(&mut self, config: &ViaConfig, label: String) {
        let Some(job) = &mut self.job else {
            return;
        };
        let baked = bake(self.live.gpu_context(), config);
        let is_started = self.live.replace(baked, !job.is_paused);
        job.label = label;
        job.run = if is_started {
            self.is_live_of_job = true;
            JobRun::Running
        } else {
            JobRun::Done(Err(self.live.last_error.clone().unwrap_or_default()))
        };
    }

    /// The results of [`Self::run_in_job`], once.
    pub fn take_job_results(&mut self) -> Option<Result<ViaResults, String>> {
        let run = &mut self.job.as_mut()?.run;
        match std::mem::replace(run, JobRun::Waiting) {
            JobRun::Done(results) => Some(results.map(|results| *results)),
            other => {
                *run = other;
                None
            }
        }
    }

    /// The simulation stays at the last run.
    pub fn end_job(&mut self) {
        if self.job.take().is_some() {
            self.live.halt();
        }
    }

    pub fn going(&self) -> Option<Going> {
        let step = self.live.status().current_step;
        if let Some(job) = &self.job {
            let fraction = match job.run {
                JobRun::Waiting => 0.0,
                _ => (step as f32 / self.live.run().total_steps().max(1) as f32).min(1.0),
            };
            return Some(Going { fraction, is_paused: job.is_paused, is_optimiser: true });
        }
        // The last samples can still be on their way after the last step
        let is_going = self.live.is_running() || (step > 0 && !self.live.results().complete);
        is_going.then(|| Going {
            fraction: (step as f32 / self.live.run().total_steps().max(1) as f32).min(1.0),
            is_paused: !self.live.is_running() && !self.live.is_finished(),
            is_optimiser: false,
        })
    }

    /// The results of `design`, also of an earlier run. Its settings that only 2.5D uses don't matter.
    pub fn results_of(&self, design: &ViaConfig) -> Option<&ViaResults> {
        self.finished.iter().find(|(config, _)| config.is_same_in_3d(design)).map(|(_, results)| results)
    }

    /// The last run that finished, and its design.
    pub fn latest(&self) -> Option<(&ViaConfig, &ViaResults)> {
        self.finished.last().map(|(config, results)| (config, results))
    }

    /// Shows the geometry and mesh of the design, unless there are fields to look at.
    pub fn show_design(&mut self) {
        if self.job.is_none() && !self.live.is_running() && self.live.status().current_step == 0 {
            self.load_design();
        }
    }

    pub fn profile_runs_mut(&mut self) -> &mut bool {
        &mut self.live.profile_runs
    }

    pub fn error(&self) -> Option<&str> {
        self.live.last_error.as_deref()
    }

    /// Puts the design at step 0, unless the live run is of it. Returns whether there is one to run.
    fn load_design(&mut self) -> bool {
        if self.design.is_same_in_3d(self.live_design()) {
            return true;
        }
        let baked = self.design.validate().and_then(|()| bake(self.live.gpu_context(), &self.design));
        self.is_live_of_job = false;
        self.live.replace(baked, false)
    }

    /// Takes the results of a run into those that [`Self::results_of`] finds, as the [latest](Self::latest).
    pub fn keep(&mut self, config: &ViaConfig, results: &ViaResults) {
        if self.finished.last().is_some_and(|(last, _)| last.is_same_in_3d(config)) {
            return;
        }
        self.finished.retain(|(kept, _)| !kept.is_same_in_3d(config));
        self.finished.push((config.clone(), results.clone()));
        if self.finished.len() > MAX_KEPT {
            self.finished.remove(0);
        }
    }
}

impl SimSource for FdtdDriver {
    fn field_data(&self) -> FieldData {
        self.live.field_data()
    }

    fn status(&self) -> SourceStatus {
        let mut status = self.live.status();
        if let Some(job) = &self.job {
            // Between two runs too
            status.is_running = !job.is_paused;
        }
        status
    }

    /// The optimiser goes on whatever the design is.
    fn cannot_start(&self) -> Option<String> {
        if self.job.is_some() {
            return None;
        }
        self.design.validate().err()
    }

    fn run_progress(&self) -> RunProgress {
        match &self.job {
            Some(Job { label, run: JobRun::Waiting, .. }) => RunProgress { text: label.clone(), fraction: None },
            job => self.live.progress_of(job.as_ref().map(|job| job.label.as_str())),
        }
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

    /// Starts the design if it was changed, and otherwise carries on. The optimiser is paused and resumed instead.
    fn set_running(&mut self, running: bool) {
        if let Some(job) = &mut self.job {
            job.is_paused = !running;
            // A finished run only waits for its results, and starting it would run it again
            if matches!(job.run, JobRun::Running) && !self.live.is_finished() {
                self.live.set_running(running);
            }
        } else if !running || self.load_design() {
            self.live.set_running(running);
        }
    }

    fn step(&mut self, steps: usize) {
        if let Some(job) = &mut self.job {
            if matches!(job.run, JobRun::Running)
                && (self.live.is_running() || job.is_paused)
                && let Err(why) = self.live.try_step(steps)
            {
                job.run = JobRun::Done(Err(why));
            }
        } else if self.live.is_running() || self.load_design() {
            self.live.step(steps);
        }
    }

    /// Back to step 0, paused. Ends the optimiser.
    fn reset(&mut self) {
        self.job = None;
        self.live.reset();
    }

    fn poll(&mut self) -> SourceEvents {
        let readback = self.live.poll_readback();
        let is_complete = readback.drained && self.live.results().complete;
        self.is_live_kept &= is_complete;
        if let Some(job) = &mut self.job {
            if is_complete && matches!(job.run, JobRun::Running) {
                job.run = JobRun::Done(Ok(Box::new(self.live.results().clone())));
            }
        } else if is_complete && !self.is_live_of_job && !self.is_live_kept {
            self.is_live_kept = true;
            let (config, results) = (self.live_design().clone(), self.live.results().clone());
            self.keep(&config, &results);
        }
        self.live.take_events(readback.updated || !readback.drained || self.job.is_some())
    }
}

impl WorkbenchPage for FdtdDriver {
    fn has_pcb_layers(&self) -> bool {
        true
    }

    fn tabs(&self) -> Vec<TabSpec> {
        vec![TabSpec::new(RUN_TAB, "Via Run", Dock::Right).with_panels()]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        if id != RUN_TAB {
            return;
        }
        // The selected tab is the title of this panel
        ui::panel_stack(ui, "via:run_scroll", |ui| {
            ui::panel_body(ui, |ui| {
                let changes = self.design.changes_since(self.live_design(), self.unit);
                if !changes.is_empty() {
                    let changes = changes.join(", ");
                    let text = if self.is_live_of_job {
                        format!("Fields of a run of the optimiser. Your design differs: {changes}.")
                    } else {
                        format!("Fields of the design before: {changes}. Start runs the new one.")
                    };
                    ui.colored_label(ui::Tone::Warn.in_ui(ui), text);
                    ui.separator();
                }
                let mut shown = (self.live_design(), self.live.results());
                if let Some(InspectedRun { name, config, results }) = &self.inspected {
                    ui.label(format!("The checks are of {name}. The mesh and fields are of the last run."));
                    ui.separator();
                    shown = (config, results);
                }
                run_summary_ui(ui, self.live.run(), shown);
            });
        });
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
    use visualiser_ui::{kittest::shared_render_state, ui::{Action, theme}};

    use super::*;

    /// A driver below the toolbar of the 3D Workbench.
    fn harness() -> Harness<'static, FdtdDriver> {
        let rs = shared_render_state();
        let design = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[0]);
        let driver = FdtdDriver::new(rs.device.clone(), rs.queue.clone(), design).unwrap();
        Harness::builder()
            .with_size([900.0, 200.0])
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, driver: &mut FdtdDriver| {
                    let mut actions = Actions::default();
                    let (status, blocked) = (driver.status(), driver.cannot_start());
                    ui.horizontal(|ui| {
                        ui::playback_bar(ui, &status, blocked.as_deref(), &mut 1, false, &mut actions);
                    });
                    for action in actions {
                        match action {
                            Action::SetRunning(running) => driver.set_running(running),
                            Action::Step(steps) => driver.step(steps),
                            Action::Reset => driver.reset(),
                            _ => {}
                        }
                    }
                },
                driver,
            )
    }

    fn click(h: &mut Harness<'_, FdtdDriver>, label: &str) {
        h.run();
        // The first match: "Step" is also in "Steps/frame"
        h.get_all_by_label_contains(label).next().unwrap().click();
        h.run();
    }

    fn text(h: &Harness<'_, FdtdDriver>) -> String {
        h.state().run_progress().text
    }

    /// Changes the antipad of the design, which the page does before each frame.
    fn edit(h: &mut Harness<'_, FdtdDriver>, antipad_diameter_m: f64) {
        let design = ViaConfig { antipad_diameter_m, ..h.state().design.clone() };
        h.state_mut().set_design(&design, LengthUnit::Mm);
    }

    #[test]
    fn gpu_the_scene_fits_the_fields_of_every_run() {
        let mut h = harness();
        let driver = h.state_mut();
        assert!(!driver.status().is_running, "it waits to be started");
        let first = driver.scene_geometry().expect("the scene of the design");
        first.check_matches(&driver.field_data()).unwrap();
        assert!(Arc::ptr_eq(&first, &driver.scene_geometry().unwrap()));
        edit(&mut h, 1.2e-3);
        let driver = h.state_mut();
        driver.set_running(true);
        assert_eq!(driver.error(), None);
        let second = driver.scene_geometry().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        second.check_matches(&driver.field_data()).unwrap();
    }

    #[test]
    fn gpu_the_toolbar_runs_the_design_as_it_is_now() {
        let mut h = harness();
        assert_eq!(text(&h), "Not simulated");
        let good = h.state().design.antipad_diameter_m;

        // Start takes the edit, then pauses and resumes the same run
        edit(&mut h, 0.95 * good);
        click(&mut h, "Start");
        assert!(h.state().live.is_running() && h.state().design == *h.state().live_design());
        h.state_mut().step(10);
        assert!(text(&h).starts_with("Simulating — 10/"), "{}", text(&h));
        click(&mut h, "Pause");
        assert!(text(&h).starts_with("Paused — 10/"), "{}", text(&h));
        click(&mut h, "Start");
        assert!(text(&h).starts_with("Simulating — 10/"), "it carries on: {}", text(&h));
        // Reset goes back to the start and waits there
        click(&mut h, "Reset");
        assert_eq!(text(&h), "Not simulated");
        click(&mut h, "Step");
        assert!(text(&h).starts_with("Paused — 1/"), "{}", text(&h));
        edit(&mut h, 0.9 * good);
        click(&mut h, "Step");
        assert!(text(&h).starts_with("Paused — 1/"), "an edit is stepped from the start: {}", text(&h));
        assert!(h.state().design == *h.state().live_design());

        // An impossible design can't be started
        let loaded = h.state().live_design().clone();
        edit(&mut h, 1.0);
        for label in ["Start", "Step"] {
            h.run();
            let is_disabled = h.get_all_by_label_contains(label).next().unwrap().accesskit_node().is_disabled();
            assert!(is_disabled, "{label}");
        }
        h.state_mut().set_running(true);
        assert!(!h.state().live.is_running() && h.state().error().is_some());
        assert_eq!(*h.state().live_design(), loaded);
        // But a run can be paused meanwhile
        edit(&mut h, good);
        click(&mut h, "Start");
        assert!(h.state().live.is_running());
        edit(&mut h, 1.0);
        click(&mut h, "Pause");
        assert!(!h.state().live.is_running());
    }

    #[test]
    fn gpu_a_paused_optimiser_holds_between_its_runs_whatever_the_design_is() {
        let mut h = harness();
        let design = h.state().design.clone();
        h.state_mut().begin_job("Preparing");
        h.state_mut().run_in_job(&design, "Run 1".to_owned());
        assert!(text(&h).starts_with("Run 1 — "), "{}", text(&h));
        click(&mut h, "Pause");
        assert!(text(&h).starts_with("Paused, Run 1 — "), "{}", text(&h));
        h.state_mut().run_in_job(&design, "Run 2".to_owned());
        assert!(!h.state().live.is_running() && !h.state().status().is_running);
        edit(&mut h, 1.0);
        click(&mut h, "Start");
        assert!(h.state().live.is_running() && h.state().has_job());
        // Its results are its own, also when it can't run what it is given
        assert!(h.state_mut().take_job_results().is_none());
        let impossible = h.state().design.clone();
        h.state_mut().run_in_job(&impossible, "Run 3".to_owned());
        assert!(h.state_mut().take_job_results().unwrap().is_err());
        click(&mut h, "Reset");
        assert!(!h.state().has_job() && !h.state().status().is_running);
    }
}
