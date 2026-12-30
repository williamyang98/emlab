//! The scenario as a [`SimSource`]: its fields, stepping towards the target, and readback polling.

use std::sync::Arc;

use ec_fdtd_3d::grid::FieldData;
use visualiser_ui::{
    driver::{SimSource, SourceEvents, SourceStatus},
    geometry_inspector::SceneGeometry,
    overlays::SceneOverlay,
    probe_readback::ProbeReadback,
    report::RadiationPattern3D,
    solver_report::{SolverReport, SolverState, Starts},
};

use super::{
    LIVE_NTFF_FRAME_INTERVAL, LIVE_NTFF_MIN_STEP, LIVE_NTFF_STEP_INTERVAL,
    SUITE_MIN_STEPS_PER_FRAME, ScenarioDriver, ScenarioRunState, scenario_index, scene_overlay,
};

impl SimSource for ScenarioDriver {
    fn field_data(&self) -> FieldData {
        self.built.sim.field_data()
    }

    fn status(&self) -> SourceStatus {
        let title = if let Some((idx, total, _)) = self.suite_progress() {
            format!("[Suite {idx}/{total}] {}", self.built.scenario.title())
        } else {
            self.built.scenario.title()
        };
        SourceStatus {
            title,
            current_step: self.built.sim.current_step(),
            is_running: self.is_running,
            pml_enabled: self.built.sim.pml().is_enabled(),
            grid_size: self.built.sim.size(),
            can_step: true,
            can_reset: true,
            last_error: self.last_error.clone(),
        }
    }

    fn suggested_z_slice(&self) -> usize {
        self.built
            .scenario
            .suggested_z_slice()
            .min(self.built.sim.size().z.saturating_sub(1))
    }

    fn scene_overlay(&self) -> Option<&SceneOverlay> {
        Some(&self.overlay)
    }

    fn scene_geometry(&mut self) -> Option<Arc<SceneGeometry>> {
        if let Some((config, geometry)) = &self.scene_geometry
            && *config == self.active_config
        {
            return geometry.clone();
        }
        let geometry = match self.active_config.compile_scene() {
            Some(Ok((scene, discrete, report))) => Some(Arc::new(SceneGeometry {
                scene,
                discrete,
                report,
            })),
            Some(Err(err)) => {
                log::warn!("Failed to compile the scene for the geometry inspector: {err}");
                None
            }
            None => None,
        };
        self.scene_geometry = Some((self.active_config.clone(), geometry.clone()));
        geometry
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        self.last_radiation_pattern.clone()
    }

    fn set_running(&mut self, running: bool) {
        if !running && self.suite_runner.is_some() {
            self.stop_suite();
            self.flush_probes();
            return;
        }
        if running {
            self.last_error = None;
            if self.auto_stop_at_target && self.is_done() {
                self.auto_stop_at_target = false;
            }
        }
        self.is_running = running;
        if !running {
            self.flush_probes();
        }
    }

    fn step(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        // Before stepping, so a run's first steps land inside its profiler session.
        self.sync_profile_session();

        // The next scenario of the suite is not built yet
        if self.suite_runner.as_ref().is_some_and(|runner| runner.frames_until_launch > 0) {
            return;
        }

        // In suite mode, wait cleanly for the final readback of the current scenario before
        // advancing to the next scenario.
        if let Some(runner) = self.suite_runner.as_ref()
            && runner.awaiting_final_readback
        {
            let _ = self.poll_readback();
            return;
        }

        let in_suite = self.suite_runner.is_some();
        let effective_steps = if in_suite {
            steps.max(SUITE_MIN_STEPS_PER_FRAME)
        } else {
            steps
        };

        let stops_at_end = self.stops_at_end();
        if self.finish_if_done() {
            return;
        }

        // Backpressure-aware step during interactive playback (and always on wasm32): if all
        // circular probe ring slots are currently in flight, yield cleanly this frame and let
        // `mapAsync` drain a slot. When paused on native (e.g. a synchronous `driver.step(N)`
        // call in tests), execute all requested steps directly.
        if self.is_running || cfg!(target_arch = "wasm32") {
            let stepped = self.built.step_run_nonblocking(&mut self.run, effective_steps, !stops_at_end);
            if stepped == 0 {
                let _ = self.poll_readback();
                return;
            }
        } else {
            self.built.step_run(&mut self.run, effective_steps);
        }

        let new_step = self.built.sim.current_step();
        let target = self.target_steps();
        {
            let rec = &mut self.records[scenario_index(self.selected_id)];
            rec.steps_completed = new_step;
            rec.target_steps = target;
            if self.is_running {
                rec.state = ScenarioRunState::Running {
                    current_step: new_step,
                    target_steps: target,
                };
            }
        }

        if !self.finish_if_done() {
            if !self.is_running {
                self.flush_probes();
            } else if !in_suite {
                self.live_ntff_frame_counter += 1;
                if self.pending_ntff_tickets.is_empty()
                    && new_step >= LIVE_NTFF_MIN_STEP
                    && new_step >= self.last_ntff_eval_step + LIVE_NTFF_STEP_INTERVAL
                    && self.live_ntff_frame_counter >= LIVE_NTFF_FRAME_INTERVAL
                {
                    let ntff_tickets = self.built.scenario.enqueue_ntff_eval(&mut self.built.sim);
                    if !ntff_tickets.is_empty() {
                        self.pending_ntff_results = (0..ntff_tickets.len()).map(|_| None).collect();
                        self.pending_ntff_tickets = ntff_tickets.into_iter().map(Some).collect();
                        self.last_ntff_eval_step = new_step;
                        self.live_ntff_frame_counter = 0;
                        self.built.sim.flush();
                    }
                }
            }
            let _ = self.poll_readback();
        }
    }

    fn reset(&mut self) {
        self.stop_suite();
        self.is_running = false;
        self.last_error = None;
        self.readback = ProbeReadback::default();
        self.pending_ntff_tickets.clear();
        self.pending_ntff_results.clear();
        self.last_ntff_eval_step = 0;
        self.live_ntff_frame_counter = 0;
        self.built.reset();
        self.run.restart();
        self.overlay = scene_overlay(&self.built, &self.run);
        self.last_report = self.built.evaluate();
        self.last_polar_plots = self.built.polar_plots();
        self.last_radiation_pattern = self.built.radiation_pattern_3d();
    }

    fn poll(&mut self) -> SourceEvents {
        let updated = self.poll_readback();
        self.sync_profile_session();
        let awaiting_suite_readback = self
            .suite_runner
            .as_ref()
            .is_some_and(|r| r.awaiting_final_readback);
        SourceEvents {
            repaint: updated || awaiting_suite_readback,
            grid_replaced: std::mem::take(&mut self.grid_rebind_needed),
        }
    }
}

impl ScenarioDriver {
    fn stops_at_end(&self) -> bool {
        self.is_running && (self.auto_stop_at_target || self.suite_runner.is_some())
    }

    /// Ends the run once it has gone far enough, and starts reading back its last samples.
    pub(super) fn finish_if_done(&mut self) -> bool {
        if !self.stops_at_end() || !self.is_done() {
            return false;
        }
        if let Some(runner) = self.suite_runner.as_mut() {
            if runner.awaiting_final_readback {
                return true;
            }
            runner.awaiting_final_readback = true;
        } else {
            self.is_running = false;
        }
        self.flush_probes();
        true
    }

    /// Whether a run is in progress: stepping, or waiting for its final probe and far-field
    /// readbacks.
    fn run_active(&self) -> bool {
        self.is_running
            || self.readback.is_flushing()
            || !self.pending_ntff_tickets.is_empty()
            || self
                .suite_runner
                .as_ref()
                .is_some_and(|r| r.awaiting_final_readback)
    }

    /// How the focused test is doing, or all of a suite.
    pub(crate) fn solver_report(&self) -> SolverReport {
        let step = self.built.sim.current_step();
        let part = (step as f32 / self.target_steps().max(1) as f32).clamp(0.0, 1.0);
        let record = self.record_for(self.selected_id);
        // An edited one leaves the record of the test as it is
        let is_declared = self.active_config == self.selected_id.default_config();
        let has_result = matches!(record.state, ScenarioRunState::Passed | ScenarioRunState::Failed);
        let state = if let Some((at, count, _)) = self.suite_progress() {
            SolverState::Running {
                fraction: Some(((at - 1) as f32 + part) / count as f32),
                is_paused: false,
                other: Some(format!("{count} tests")),
            }
        } else if self.run_active() {
            let fraction = self.auto_stop_at_target.then_some(part);
            SolverState::Running { fraction, is_paused: false, other: None }
        } else if let Some(why) = &self.last_error {
            SolverState::Failed(why.clone())
        } else if self.is_done() || (step == 0 && is_declared && has_result) {
            match self.draft_config == self.active_config {
                true => SolverState::Done,
                false => SolverState::Outdated("parameters that need \"Bake & Apply\"".to_owned()),
            }
        } else if step > 0 {
            SolverState::Running { fraction: Some(part), is_paused: true, other: None }
        } else {
            SolverState::NotStarted
        };
        SolverReport { name: "3D", is_quick: false, starts: Starts::With("Run to Target"), state }
    }

    /// Keeps one profiler session open per run (when `profile_runs` is checked), so the profiler
    /// panel can keep each run's capture and record only during runs. A suite opens one per
    /// scenario.
    fn sync_profile_session(&mut self) {
        let active = self.profile_runs && self.run_active();
        let current = self.profile_session.as_ref().map(|(id, _)| *id);
        if current.is_some() && (!active || current != Some(self.selected_id)) {
            self.profile_session = None;
        }
        if active && self.profile_session.is_none() {
            let name = self.status().title;
            self.profile_session = Some((self.selected_id, gpu_common::profiler::session(name)));
        }
    }
}
