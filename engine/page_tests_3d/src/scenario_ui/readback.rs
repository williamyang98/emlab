//! Non-blocking probe readback: flushing samples, draining tickets, and re-evaluating the report.

use ec_fdtd_3d::FarFieldResult;
use ec_fdtd_scenarios::report::Report;

use visualiser_ui::probe_readback::ProbeReadback;

use super::{ScenarioDriver, ScenarioRunState, scenario_index};

impl ScenarioDriver {
    pub(super) fn recorded_samples(&self) -> usize {
        self.built
            .scenario
            .probes()
            .into_iter()
            .map(|p| p.history().len())
            .max()
            .unwrap_or(0)
    }

    /// Asynchronously flushes and reads GPU probes, refreshing [`Report`].
    pub async fn refresh_report(&mut self) -> &Report {
        self.readback = ProbeReadback::default();
        self.pending_ntff_tickets.clear();
        self.pending_ntff_results.clear();
        let report = self.built.flush_and_evaluate().await;
        let step = self.built.sim.current_step();
        self.readback
            .take_update(step, &self.built.scenario.probes(), true);
        self.apply_evaluated_report(report, true);
        &self.last_report
    }

    pub(super) fn apply_evaluated_report(&mut self, report: Report, allow_finalize: bool) {
        let cur_step = self.built.sim.current_step();
        self.last_report = report;
        self.last_polar_plots = self.built.polar_plots();
        self.last_radiation_pattern = self.built.radiation_pattern_3d();
        let total_plots = self.last_report.plots.len() + self.last_polar_plots.len();
        if self.selected_plot_idx >= total_plots {
            self.selected_plot_idx = 0;
        }

        let target = self.target_steps();
        let is_done = self.is_done();
        let converged = self.run.converged();
        let mesh_point = self.built.mesh_convergence();
        let rec = &mut self.records[scenario_index(self.selected_id)];
        rec.steps_completed = cur_step;
        rec.target_steps = target;
        rec.report = Some(self.last_report.clone());
        rec.is_as_declared = self.active_config == self.selected_id.default_config();
        rec.mesh_convergence = mesh_point;
        rec.polar_plots = self.last_polar_plots.clone();
        rec.radiation_pattern = self.last_radiation_pattern.clone();

        if allow_finalize && is_done {
            rec.state = if converged && self.last_report.all_passed() {
                ScenarioRunState::Passed
            } else {
                ScenarioRunState::Failed
            };
            if !converged {
                self.last_error = Some("The run ended before its energy had decayed.".to_owned());
            }
        } else if self.is_running {
            rec.state = ScenarioRunState::Running {
                current_step: cur_step,
                target_steps: target,
            };
        }
    }

    /// Starts reading back the samples that do not fill a batch yet, and the far field.
    pub(super) fn flush_probes(&mut self) {
        let probes = self.built.scenario.probes();
        if probes.is_empty() {
            return;
        }
        match self.readback.flush(&mut self.built.sim, &probes) {
            Ok(true) if self.pending_ntff_tickets.is_empty() => {
                let ntff_tickets = self.built.scenario.enqueue_ntff_eval(&mut self.built.sim);
                if !ntff_tickets.is_empty() {
                    self.pending_ntff_results = (0..ntff_tickets.len()).map(|_| None).collect();
                    self.pending_ntff_tickets = ntff_tickets.into_iter().map(Some).collect();
                    self.built.sim.flush();
                }
            }
            Ok(_) => {}
            Err(err) => self.last_error = Some(err.to_string()),
        }
    }

    pub(super) fn poll_readback(&mut self) -> bool {
        self.ctx.poll_once();
        if self.suite_runner.as_ref().is_some_and(|runner| runner.frames_until_launch > 0) {
            self.launch_when_memory_is_free();
            return true;
        }
        self.run.poll();
        // Before the report is evaluated: it only counts with the last samples
        self.finish_if_done();

        let mut ntff_completed = false;
        if !self.pending_ntff_tickets.is_empty() {
            let mut any_pending = false;
            for (slot, res_slot) in self
                .pending_ntff_tickets
                .iter_mut()
                .zip(self.pending_ntff_results.iter_mut())
            {
                if let Some(ticket) = slot.as_mut() {
                    match ticket.try_take() {
                        Ok(Some(res)) => {
                            *res_slot = Some(res);
                            *slot = None;
                        }
                        Ok(None) => {
                            any_pending = true;
                        }
                        Err(err) => {
                            self.last_error = Some(err.to_string());
                            *slot = None;
                        }
                    }
                }
            }
            if !any_pending {
                let results: Vec<FarFieldResult> =
                    self.pending_ntff_results.drain(..).flatten().collect();
                self.pending_ntff_tickets.clear();
                self.built.scenario.on_ntff_eval_ready(results);
                ntff_completed = true;
            }
        }

        if self.readback.needs_flush() {
            self.flush_probes();
        }

        let probes = self.built.scenario.probes();
        let all_drained = self.readback.poll(&probes) && self.pending_ntff_tickets.is_empty();
        let cur_step = self.built.sim.current_step();
        let has_update = self.readback.take_update(cur_step, &probes, all_drained);
        let mut updated = false;

        // The last samples can arrive after `poll` looked and before `take_update` did. They are then not new any more
        // when everything has drained.
        let needs_verdict = all_drained
            && !self.is_running
            && self.is_done()
            && matches!(self.record_for(self.selected_id).state, ScenarioRunState::Running { .. });
        if ntff_completed || has_update || needs_verdict {
            let report = self.built.evaluate();
            self.apply_evaluated_report(report, all_drained);
            updated = true;
        }

        if all_drained
            && self
                .suite_runner
                .as_ref()
                .is_some_and(|r| r.awaiting_final_readback)
        {
            if !updated {
                let report = self.built.evaluate();
                self.apply_evaluated_report(report, true);
            }
            if let Some(runner) = self.suite_runner.as_mut() {
                runner.current_pos += 1;
                runner.awaiting_final_readback = false;
            }
            self.launch_next_suite_item();
            return true;
        }

        updated || !all_drained
    }
}
