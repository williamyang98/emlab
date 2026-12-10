//! Non-blocking probe readback: flushing samples, draining tickets, and re-evaluating the report.

use ec_fdtd_3d::FarFieldResult;
use ec_fdtd_scenarios::report::{MetricStatus, ScenarioReport};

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

    pub(super) fn has_in_flight_batches(&self) -> bool {
        self.built
            .scenario
            .probes()
            .into_iter()
            .any(|p| p.in_flight_batches() > 0)
    }

    /// Asynchronously flushes and reads GPU probes, refreshing [`ScenarioReport`].
    pub async fn refresh_report(&mut self) -> &ScenarioReport {
        self.pending_flush_tickets.clear();
        self.pending_ntff_tickets.clear();
        self.pending_ntff_results.clear();
        let report = self.built.flush_and_evaluate().await;
        self.apply_evaluated_report(report, true);
        &self.last_report
    }

    pub(super) fn apply_evaluated_report(&mut self, report: ScenarioReport, allow_finalize: bool) {
        let samples = self.recorded_samples();
        let cur_step = self.built.sim.current_step();
        self.last_readback_samples = samples;
        self.last_readback_step = cur_step;
        self.last_report = report;
        self.last_polar_plots = self.built.polar_plots();
        self.last_radiation_pattern = self.built.radiation_pattern_3d();
        let total_plots = self.last_report.plots.len() + self.last_polar_plots.len();
        if self.selected_plot_idx >= total_plots {
            self.selected_plot_idx = 0;
        }

        let target = self.built.target_steps();
        let mesh_point = self.built.mesh_convergence();
        let rec = &mut self.records[scenario_index(self.selected_id)];
        rec.steps_completed = cur_step;
        rec.target_steps = target;
        rec.report = Some(self.last_report.clone());
        rec.mesh_convergence = mesh_point;
        rec.polar_plots = self.last_polar_plots.clone();
        rec.radiation_pattern = self.last_radiation_pattern.clone();

        let reached_target = cur_step >= target;
        let all_evaluated = !self.last_report.metrics.is_empty()
            && self
                .last_report
                .metrics
                .iter()
                .all(|m| m.status != MetricStatus::Pending);

        if allow_finalize && (reached_target || (!self.is_running && all_evaluated)) {
            rec.state = if self.last_report.all_passed() {
                ScenarioRunState::Passed
            } else {
                ScenarioRunState::Failed
            };
        } else if self.is_running {
            rec.state = ScenarioRunState::Running {
                current_step: cur_step,
                target_steps: target,
            };
        }
    }

    pub(super) fn flush_probes_nonblocking(&mut self) -> bool {
        let probes: Vec<_> = self.built.scenario.probes().into_iter().cloned().collect();
        let refs: Vec<_> = probes.iter().collect();
        if refs.is_empty() {
            self.needs_final_flush = false;
            return true;
        }
        match self.built.sim.flush_probes(&refs) {
            Ok(tickets) => {
                for t in tickets {
                    if !t.is_empty() {
                        self.pending_flush_tickets.push(t);
                    }
                }
                if self.pending_ntff_tickets.is_empty() {
                    let ntff_tickets = self.built.scenario.enqueue_ntff_eval(&mut self.built.sim);
                    if !ntff_tickets.is_empty() {
                        self.pending_ntff_results = (0..ntff_tickets.len()).map(|_| None).collect();
                        self.pending_ntff_tickets = ntff_tickets.into_iter().map(Some).collect();
                    }
                }
                self.built.sim.flush();
                self.needs_final_flush = false;
                true
            }
            Err(gpu_common::GpuError::RingFull(_)) => {
                // On wasm32, browser mapAsync resolves on the next microtask/frame; flush any
                // pending work and retry on the next poll_readback() without losing samples.
                self.built.sim.flush();
                self.needs_final_flush = true;
                false
            }
            Err(err) => {
                self.last_error = Some(err.to_string());
                self.needs_final_flush = false;
                false
            }
        }
    }

    pub(super) fn poll_readback(&mut self) -> bool {
        self.ctx.poll_once();

        let mut remaining = Vec::new();
        for mut ticket in self.pending_flush_tickets.drain(..) {
            if let Ok(None) = ticket.try_take() {
                remaining.push(ticket);
            }
        }
        self.pending_flush_tickets = remaining;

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

        if self.needs_final_flush {
            let _ = self.flush_probes_nonblocking();
        }

        let samples = self.recorded_samples();
        let all_drained = !self.needs_final_flush
            && self.pending_flush_tickets.is_empty()
            && self.pending_ntff_tickets.is_empty()
            && !self.has_in_flight_batches();
        let cur_step = self.built.sim.current_step();
        let mut updated = false;

        if ntff_completed
            || samples > self.last_readback_samples
            || (all_drained && cur_step > self.last_readback_step)
        {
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
            self.launch_current_suite_item();
            return true;
        }

        updated || !all_drained
    }
}
