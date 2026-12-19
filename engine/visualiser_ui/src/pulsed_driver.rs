//! [`PulsedDriver`]: the live run behind a page whose design is a [`PulsedRun`].

use std::sync::Arc;

use ec_fdtd_3d::{PulsedRun, grid::FieldData, simulation::Simulation};
use gpu_common::{GpuContext, profiler::ProfileSession};

use crate::{
    driver::{RunProgress, SimSource, SourceEvents, SourceStatus},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    probe_readback::ProbeReadback,
};

/// A design baked into a simulation, ready for a [`PulsedDriver`] to run.
pub struct PulsedBake<R> {
    pub title: String,
    pub sim: Simulation,
    pub run: R,
    pub geometry: SceneGeometry,
    /// The slice the 3D scene shows first.
    pub z_slice: usize,
}

/// What [`PulsedDriver::poll_readback`] found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Readback {
    /// [`PulsedDriver::results`] changed.
    pub updated: bool,
    /// Every sample that was taken has been read back.
    pub drained: bool,
}

/// Steps a [`PulsedRun`] without blocking the UI, reads its probes back and keeps its results up
/// to date. Stops by itself after [`PulsedRun::total_steps`].
///
/// A page owns one and forwards its [`SimSource`] calls to it. A page that starts further runs
/// itself, such as a search, implements `poll` with [`Self::poll_readback`] and
/// [`Self::take_events`], and starts the next run between the two.
pub struct PulsedDriver<R: PulsedRun> {
    ctx: GpuContext,
    title: String,
    sim: Simulation,
    run: R,
    geometry: Arc<SceneGeometry>,
    overlay: SceneOverlay,
    z_slice: usize,
    results: R::Results,
    is_running: bool,
    /// Shown by the workbench. Cleared when a run starts.
    pub last_error: Option<String>,
    /// Whether to keep a profiler session open during a run.
    pub profile_runs: bool,
    profile_session: Option<ProfileSession>,
    readback: ProbeReadback,
    /// Set when [`Self::replace`] changed the grid; reported once by [`Self::take_events`].
    grid_replaced: bool,
}

impl<R: PulsedRun> PulsedDriver<R> {
    /// Starts paused, so the design can be edited before it is simulated.
    pub fn new(ctx: GpuContext, baked: PulsedBake<R>) -> Self {
        let PulsedBake {
            title,
            sim,
            run,
            geometry,
            z_slice,
        } = baked;
        Self {
            ctx,
            title,
            overlay: SceneOverlay::from_simulation(&sim),
            results: run.results(sim.current_step()),
            sim,
            run,
            geometry: Arc::new(geometry),
            z_slice,
            is_running: false,
            last_error: None,
            profile_runs: true,
            profile_session: None,
            readback: ProbeReadback::default(),
            grid_replaced: false,
        }
    }

    /// Replaces the simulation. If it could not be baked, keeps the old one, pauses it and shows
    /// the error. Returns whether it was replaced.
    pub fn replace(&mut self, baked: Result<PulsedBake<R>, String>, start_running: bool) -> bool {
        match baked {
            Ok(baked) => {
                let next = Self::new(self.ctx.clone(), baked);
                *self = Self {
                    is_running: start_running,
                    profile_runs: self.profile_runs,
                    profile_session: self.profile_session.take(),
                    grid_replaced: true,
                    ..next
                };
                true
            }
            Err(err) => {
                self.last_error = Some(err);
                self.is_running = false;
                false
            }
        }
    }

    pub fn gpu_context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn sim(&self) -> &Simulation {
        &self.sim
    }

    pub fn run(&self) -> &R {
        &self.run
    }

    /// The results so far, from the samples that have been read back.
    pub fn results(&self) -> &R::Results {
        &self.results
    }

    pub fn is_running(&self) -> bool {
        self.is_running
    }

    /// Whether every step has been taken. The last results may still be on their way.
    pub fn is_finished(&self) -> bool {
        self.sim.current_step() >= self.run.total_steps()
    }

    /// Stops stepping without reading back the last samples, for a run whose results are no
    /// longer wanted. [`SimSource::set_running`] reads them back.
    pub fn halt(&mut self) {
        self.is_running = false;
    }

    /// [`SimSource::step`], also returning the error that it shows.
    pub fn try_step(&mut self, steps: usize) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        // Before stepping, so a run's first steps land inside its profiler session.
        self.sync_profile_session();

        let target = self.run.total_steps();
        let current = self.sim.current_step();
        if self.is_running && current >= target {
            self.finish_stepping();
            return Ok(());
        }
        let steps = if self.is_running {
            steps.min(target - current)
        } else {
            steps
        };

        // While running, take only as many steps as the probes' readback rings have room for, and
        // let the next frames drain them. A browser can never block.
        let stepped = if self.is_running || cfg!(target_arch = "wasm32") {
            self.run.step_nonblocking(&mut self.sim, steps)
        } else {
            self.run.step(&mut self.sim, steps).map(|()| steps)
        };
        match stepped {
            Ok(0) => {
                self.poll_readback();
            }
            Ok(_) => {}
            Err(err) => {
                self.is_running = false;
                self.last_error = Some(err.clone());
                return Err(err);
            }
        }

        if self.is_running && self.sim.current_step() >= target {
            self.finish_stepping();
        }
        Ok(())
    }

    fn finish_stepping(&mut self) {
        self.is_running = false;
        self.flush_probes();
    }

    /// Starts reading back the samples that do not fill a batch yet.
    fn flush_probes(&mut self) {
        if let Err(err) = self.readback.flush(&mut self.sim, &self.run.probes()) {
            self.last_error = Some(err.to_string());
        }
    }

    /// Collects the samples that have arrived, and updates the results if there are any.
    pub fn poll_readback(&mut self) -> Readback {
        self.ctx.poll_once();
        if self.readback.needs_flush() {
            self.flush_probes();
        }
        let (probes, step) = (self.run.probes(), self.sim.current_step());
        let drained = self.readback.poll(&probes);
        let updated = self.readback.take_update(step, &probes, drained);
        if updated {
            self.results = self.run.results(step);
        }
        Readback { updated, drained }
    }

    /// What [`SimSource::poll`] returns, once a page has started any further run.
    pub fn take_events(&mut self, repaint: bool) -> SourceEvents {
        self.sync_profile_session();
        SourceEvents {
            repaint,
            grid_replaced: std::mem::take(&mut self.grid_replaced),
        }
    }

    /// Opens or closes the profiler session. Call it after changing [`Self::profile_runs`].
    pub fn sync_profile_session(&mut self) {
        let active = self.profile_runs && (self.is_running || self.readback.is_flushing());
        if !active {
            self.profile_session = None;
        } else if self.profile_session.is_none() {
            self.profile_session = Some(gpu_common::profiler::session(self.title.clone()));
        }
    }
}

impl<R: PulsedRun> PulsedDriver<R> {
    /// The progress of this run, with the `name` of the search it is part of, if any.
    pub fn progress_of(&self, name: Option<&str>) -> RunProgress {
        let (step, total) = (self.sim.current_step(), self.run.total_steps().max(1));
        let text = match (step, name) {
            (_, Some(name)) if self.is_running => format!("{name} — {step}/{total} steps"),
            (_, None) if self.is_running => format!("Simulating — {step}/{total} steps"),
            (_, Some(name)) if step < total => format!("Paused, {name} — {step}/{total} steps"),
            (0, _) => "Not simulated".to_owned(),
            _ if step >= total => format!("Done — {total} steps"),
            _ => format!("Paused — {step}/{total} steps"),
        };
        RunProgress { text, fraction: Some((step as f32 / total as f32).clamp(0.0, 1.0)) }
    }
}

impl<R: PulsedRun> SimSource for PulsedDriver<R> {
    fn run_progress(&self) -> RunProgress {
        self.progress_of(None)
    }

    fn field_data(&self) -> FieldData {
        self.sim.field_data()
    }

    fn status(&self) -> SourceStatus {
        SourceStatus {
            title: self.title.clone(),
            current_step: self.sim.current_step(),
            is_running: self.is_running,
            pml_enabled: self.sim.pml().is_enabled(),
            grid_size: self.sim.size(),
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.z_slice
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        Some(self.geometry.clone())
    }

    /// Starting a finished run starts it over.
    fn set_running(&mut self, running: bool) {
        if running {
            self.last_error = None;
            if self.is_finished() {
                self.reset();
            }
        }
        self.is_running = running;
        if !running {
            self.flush_probes();
        }
    }

    fn step(&mut self, steps: usize) {
        // The error is in `last_error`.
        let _ = self.try_step(steps);
    }

    /// Back to step 0, paused.
    fn reset(&mut self) {
        self.run.reset(&mut self.sim);
        self.readback = ProbeReadback::default();
        self.results = self.run.results(self.sim.current_step());
        self.last_error = None;
        self.is_running = false;
    }

    fn poll(&mut self) -> SourceEvents {
        let readback = self.poll_readback();
        self.take_events(readback.updated || !readback.drained)
    }
}
