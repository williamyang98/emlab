//! The 3D run of the design or of an optimiser, and the results of the runs before it. The page of the 3D Workbench.

use std::sync::Arc;

use ec_fdtd_3d::{PulsedRun, grid::FieldData};
use gpu_common::{GpuContext, PollMode};
use pcb_stackup::LengthUnit;
use visualiser_ui::{
    driver::{RunProgress, SimSource, SourceEvents, SourceStatus, WorkbenchPage},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    pulsed_driver::{PulsedBake, PulsedDriver},
    report::RadiationPattern3D,
    ui::{self, Actions, Dock, TabId, TabSpec},
};

const RUN_TAB: TabId = TabId("design:run");
/// How many designs keep their results.
const MAX_KEPT: usize = 32;

/// How a page's design is simulated in 3D.
pub trait Solver3d: 'static {
    type Design: Clone;
    type Results: Clone;
    type Run: PulsedRun<Results = Self::Results>;

    /// The name of the tab beside the fields, with the checks of the run.
    const RUN_TITLE: &'static str;
    /// What runs other designs than the page's, in a sentence. See [`FdtdDriver::begin_job`].
    const JOB: &'static str = "the optimiser";

    /// The simulation of `design` at step 0, with what the workbench shows of it.
    fn bake(ctx: &GpuContext, design: &Self::Design) -> Result<PulsedBake<Self::Run>, String>;

    fn validate(design: &Self::Design) -> Result<(), String>;

    /// Whether both have the same results, as they only differ in what 3D doesn't use.
    fn gives_the_same(a: &Self::Design, b: &Self::Design) -> bool;

    fn is_complete(results: &Self::Results) -> bool;

    /// Whether the results of one say something about the other, as they are designs of the same kind. Old results are
    /// only shown beside such a design.
    fn is_alike(_a: &Self::Design, _b: &Self::Design) -> bool {
        true
    }

    /// What was changed from `from` to `to`, such as "W 0.30 → 0.34 mm".
    fn changes(from: &Self::Design, to: &Self::Design, unit: LengthUnit) -> Vec<String>;

    /// Where the structure radiates to, for the 3D scene. `design` is that of `run`. `None` if that isn't known, or not yet.
    fn radiation_pattern(_run: &Self::Run, _design: &Self::Design, _results: &Self::Results) -> Option<RadiationPattern3D> {
        None
    }

    /// The checks of the results. `run` is the live one, whose fields are shown.
    fn checks_ui(ui: &mut egui::Ui, run: &Self::Run, design: &Self::Design, results: &Self::Results);
}

/// A run that has started and has not finished.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Going {
    /// From 0 to 1.
    pub fraction: f32,
    pub is_paused: bool,
    /// It is one of the runs of a [job](FdtdDriver::begin_job), such as the optimiser.
    pub is_optimiser: bool,
}

/// A saved run that is looked at in place of the live one.
pub struct InspectedRun<S: Solver3d> {
    pub name: String,
    pub config: S::Design,
    pub results: S::Results,
}

/// Runs of other designs, one after the other, for the optimiser.
struct Job<R> {
    /// What it is doing, for the progress bar.
    label: String,
    /// Also holds between two runs.
    is_paused: bool,
    run: JobRun<R>,
}

enum JobRun<R> {
    /// For the next design.
    Waiting,
    Running,
    Done(Result<Box<R>, String>),
}

pub struct FdtdDriver<S: Solver3d> {
    live: PulsedDriver<S::Run>,
    /// What the live run is of.
    live_design: S::Design,
    /// What Start and Step run. The live run can still be of another design.
    design: S::Design,
    unit: LengthUnit,
    /// Results by their design, the newest last.
    finished: Vec<(S::Design, S::Results)>,
    job: Option<Job<S::Results>>,
    /// The live run is, or was, one of a [`Job`].
    is_live_of_job: bool,
    /// The results of the live run are in `finished`.
    is_live_kept: bool,
    /// The checks are of this run. The fields and the mesh stay those of the live run, as those aren't saved.
    pub inspected: Option<InspectedRun<S>>,
}

impl<S: Solver3d> FdtdDriver<S> {
    /// Holds `design` at step 0.
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, design: S::Design) -> Result<Self, String> {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        let baked = S::bake(&ctx, &design)?;
        Ok(Self {
            live: PulsedDriver::new(ctx, baked),
            live_design: design.clone(),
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
    pub fn set_design(&mut self, design: &S::Design, unit: LengthUnit) {
        self.unit = unit;
        // A run stays that of the design when only settings of the other solver change
        if !S::gives_the_same(&self.design, design) {
            self.design = design.clone();
        }
    }

    /// What the next start runs.
    pub fn design(&self) -> &S::Design {
        &self.design
    }

    /// The design whose fields the workbench shows.
    pub fn live_design(&self) -> &S::Design {
        &self.live_design
    }

    /// Whether the simulation takes steps. The [status](SimSource::status) of a job is also running between two runs.
    pub fn is_stepping(&self) -> bool {
        self.live.is_running()
    }

    /// The live run with what it has measured so far, while it is going.
    pub fn live_results(&self) -> Option<(&S::Design, &S::Results)> {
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
    pub fn run_in_job(&mut self, config: &S::Design, label: String) {
        let Some(job) = &mut self.job else {
            return;
        };
        let baked = S::bake(self.live.gpu_context(), config);
        let is_started = self.live.replace(baked, !job.is_paused);
        if is_started {
            self.live_design = config.clone();
        }
        job.label = label;
        job.run = if is_started {
            self.is_live_of_job = true;
            JobRun::Running
        } else {
            JobRun::Done(Err(self.live.last_error.clone().unwrap_or_default()))
        };
    }

    /// The results of [`Self::run_in_job`], once.
    pub fn take_job_results(&mut self) -> Option<Result<S::Results, String>> {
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
        // The last samples can still be on their way after the last step, unless something went wrong with them
        let has_failed = self.live.is_finished() && self.error().is_some();
        let is_going = self.live.is_running() || (step > 0 && !has_failed && !S::is_complete(self.live.results()));
        is_going.then(|| Going {
            fraction: (step as f32 / self.live.run().total_steps().max(1) as f32).min(1.0),
            is_paused: !self.live.is_running() && !self.live.is_finished(),
            is_optimiser: false,
        })
    }

    /// The results of `design`, also of an earlier run. Its settings that only the other solver uses don't matter.
    pub fn results_of(&self, design: &S::Design) -> Option<&S::Results> {
        self.finished.iter().find(|(config, _)| S::gives_the_same(config, design)).map(|(_, results)| results)
    }

    /// The last run that finished, and its design.
    pub fn latest(&self) -> Option<(&S::Design, &S::Results)> {
        self.finished.last().map(|(config, results)| (config, results))
    }

    /// The last run that finished of a design [like](Solver3d::is_alike) `design`.
    pub fn latest_like(&self, design: &S::Design) -> Option<(&S::Design, &S::Results)> {
        let mut newest_first = self.finished.iter().rev();
        newest_first.find(|(config, _)| S::is_alike(config, design)).map(|(config, results)| (config, results))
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
        if S::gives_the_same(&self.design, self.live_design()) {
            return true;
        }
        let baked = S::validate(&self.design).and_then(|()| S::bake(self.live.gpu_context(), &self.design));
        self.is_live_of_job = false;
        let is_loaded = self.live.replace(baked, false);
        if is_loaded {
            self.live_design = self.design.clone();
        }
        is_loaded
    }

    /// Takes the results of a run into those that [`Self::results_of`] finds, as the [latest](Self::latest).
    pub fn keep(&mut self, config: &S::Design, results: &S::Results) {
        if self.finished.last().is_some_and(|(last, _)| S::gives_the_same(last, config)) {
            return;
        }
        self.finished.retain(|(kept, _)| !S::gives_the_same(kept, config));
        self.finished.push((config.clone(), results.clone()));
        if self.finished.len() > MAX_KEPT {
            self.finished.remove(0);
        }
    }
}

impl<S: Solver3d> SimSource for FdtdDriver<S> {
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
        S::validate(&self.design).err()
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

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        S::radiation_pattern(self.live.run(), &self.live_design, self.live.results())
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
        let is_complete = readback.drained && S::is_complete(self.live.results());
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

impl<S: Solver3d> WorkbenchPage for FdtdDriver<S> {
    fn has_pcb_layers(&self) -> bool {
        true
    }

    fn tabs(&self) -> Vec<TabSpec> {
        vec![TabSpec::new(RUN_TAB, S::RUN_TITLE, Dock::Right).with_panels()]
    }

    fn tab_ui(&mut self, id: TabId, ui: &mut egui::Ui, _actions: &mut Actions) {
        if id != RUN_TAB {
            return;
        }
        // The selected tab is the title of this panel
        ui::panel_stack(ui, "design:run_scroll", |ui| {
            ui::panel_body(ui, |ui| {
                let changes = S::changes(self.live_design(), &self.design, self.unit);
                if !changes.is_empty() {
                    let changes = changes.join(", ");
                    let text = if self.is_live_of_job {
                        format!("Fields of a run of {}. Your design differs: {changes}.", S::JOB)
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
                S::checks_ui(ui, self.live.run(), shown.0, shown.1);
            });
        });
    }
}
