//! [`PulsedRun`]: stepping a [`Simulation`] that is driven by a finite pulse and read through
//! scalar probes, shared by the designs that measure a network's response.

use gpu_common::GpuError;

use crate::{
    probes::{ProbeHandle, ProbeTicket},
    runner::SourceHandle,
    simulation::Simulation,
};

/// What drives and what records one run of a [`Simulation`]. It does not own the simulation, so
/// the caller can also render it, stream its fields or step it some other way.
pub trait PulsedRun {
    /// What the probes' samples are turned into.
    type Results;

    fn sources(&self) -> &[SourceHandle];

    /// Drive of `sources()[source_idx]` during `step`: zero after the pulse.
    fn source_sample(&self, step: usize, source_idx: usize) -> f32;

    /// Every probe that the results need. They must be sampled after every step.
    fn probes(&self) -> Vec<&ProbeHandle>;

    /// Steps for the response to die down.
    fn total_steps(&self) -> usize;

    /// The results after `steps_completed` steps, from the samples that have been read back.
    fn results(&self, steps_completed: usize) -> Self::Results;

    /// Queues `steps` steps from wherever `sim` is, with their source updates and probe samples,
    /// and submits them. Blocks while the probes' readback rings are full; where that is not
    /// possible (`wasm32`), use [`Self::step_nonblocking`].
    fn step(&self, sim: &mut Simulation, steps: usize) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let probes = self.probes();
        let mut updates = Vec::with_capacity(self.sources().len());
        for _ in 0..steps {
            stage_drive(self, sim.current_step(), &mut updates);
            sim.update_sources(&updates).map_err(|e| e.to_string())?;
            sim.step();
            sim.sample_probes(&probes).map_err(|e| e.to_string())?;
        }
        sim.flush();
        Ok(())
    }

    /// Queues as many of `max_steps` as fit the probes' readback rings, and returns how many.
    fn step_nonblocking(&self, sim: &mut Simulation, max_steps: usize) -> Result<usize, String> {
        let steps = max_steps.min(sim.max_probe_samples_before_ring_full(&self.probes()));
        if steps == 0 {
            sim.flush();
            return Ok(0);
        }
        self.step(sim, steps)?;
        Ok(steps)
    }

    /// Starts reading back the samples that do not fill a batch yet. Their tickets resolve once
    /// the samples are in the probes' histories.
    fn flush_probes(&self, sim: &mut Simulation) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        let tickets = sim.flush_probes(&self.probes())?;
        sim.flush();
        Ok(tickets)
    }

    /// Clears the fields and probe histories, ready for step 0.
    fn reset(&self, sim: &mut Simulation) {
        sim.reset_fields();
        let mut updates = Vec::new();
        stage_drive(self, 0, &mut updates);
        let _ = sim.update_sources(&updates);
        sim.flush();
    }
}

/// Replaces `updates` with every source's drive during `step`.
fn stage_drive<R: PulsedRun + ?Sized>(
    run: &R,
    step: usize,
    updates: &mut Vec<(SourceHandle, f32)>,
) {
    updates.clear();
    let sources = run.sources().iter().enumerate();
    updates.extend(sources.map(|(idx, &handle)| (handle, run.source_sample(step, idx))));
}

/// Queues what is left of `run`'s [`PulsedRun::total_steps`] and waits until every sample is in
/// the probes' histories.
pub async fn run_to_completion(run: &impl PulsedRun, sim: &mut Simulation) -> Result<(), String> {
    let remaining = run.total_steps().saturating_sub(sim.current_step());
    run.step(sim, remaining)?;
    run.flush_probes(sim).map_err(|e| e.to_string())?;
    for probe in run.probes() {
        probe.read_history().await.map_err(|e| e.to_string())?;
    }
    Ok(())
}
