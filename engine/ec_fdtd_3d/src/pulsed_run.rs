//! [`PulsedRun`]: stepping a [`Simulation`] that is driven by a finite pulse and read through
//! scalar probes and far-field boxes, shared by the designs that measure a network's response or an antenna.

use std::sync::{Mutex, MutexGuard};

use gpu_common::GpuError;

use crate::{
    ntff::{FarFieldResult, FarFieldTicket, NtffProbeHandle},
    probes::{ProbeHandle, ProbeTicket},
    runner::SourceHandle,
    simulation::Simulation,
};

/// What drives and what records one run of a [`Simulation`]. It does not own the simulation, so
/// the caller can also render it, stream its fields or step it some other way.
pub trait PulsedRun: Sized {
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

    /// The boxes that record the far field. They are sampled after every step, too.
    fn far_field_boxes(&self) -> Vec<&NtffProbeHandle> {
        Vec::new()
    }

    /// Queues the evaluation of what the boxes have recorded so far, once the samples of the probes are back. Flush
    /// `sim`, and hand what comes back to [`Self::set_far_field`]. [`run_to_completion`] does all of that.
    fn eval_far_field(&self, _sim: &mut Simulation) -> Result<Vec<FarFieldTicket>, String> {
        Ok(Vec::new())
    }

    /// Keeps the far field for the next [`Self::results`]: one for each ticket of [`Self::eval_far_field`], in their
    /// order, or none to forget it.
    fn set_far_field(&self, _evaluated: Vec<FarFieldResult>) {}

    /// A second simulation that takes the same steps, if the results compare the two. It can have one of its own.
    ///
    /// @design(solver/transmission_line#loss-in-3d)
    fn alongside(&self) -> Option<&Alongside<Self>> {
        None
    }

    /// Queues `steps` steps from wherever `sim` is, with their source updates and probe samples,
    /// and submits them. Blocks while the probes' readback rings are full; where that is not
    /// possible (`wasm32`), use [`Self::step_nonblocking`].
    fn step(&self, sim: &mut Simulation, steps: usize) -> Result<(), String> {
        // First, so that its samples are back before those of `sim`
        if let Some(other) = self.alongside() {
            other.step_to(sim.current_step() + steps)?;
        }
        if steps == 0 {
            return Ok(());
        }
        let (probes, boxes) = (self.probes(), self.far_field_boxes());
        let mut updates = Vec::with_capacity(self.sources().len());
        for _ in 0..steps {
            stage_drive(self, sim.current_step(), &mut updates);
            sim.update_sources(&updates).map_err(|e| e.to_string())?;
            sim.step();
            sim.sample_probes(&probes).map_err(|e| e.to_string())?;
            for &at in &boxes {
                sim.sample_probe(at).map_err(|e| e.to_string())?;
            }
        }
        sim.flush();
        Ok(())
    }

    /// Queues as many of `max_steps` as fit the probes' readback rings, and returns how many.
    fn step_nonblocking(&self, sim: &mut Simulation, max_steps: usize) -> Result<usize, String> {
        let mut steps = max_steps.min(sim.max_probe_samples_before_ring_full(&self.probes()));
        if let Some(other) = self.alongside() {
            steps = steps.min(other.room_from(sim.current_step())?);
        }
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

    /// Clears the fields, the probe histories and the far field, ready for step 0.
    fn reset(&self, sim: &mut Simulation) {
        self.set_far_field(Vec::new());
        if let Some(other) = self.alongside() {
            other.run.reset(&mut other.sim());
        }
        sim.reset_fields();
        let mut updates = Vec::new();
        stage_drive(self, 0, &mut updates);
        let _ = sim.update_sources(&updates);
        sim.flush();
    }
}

/// A [`Simulation`] that follows the one of a [`PulsedRun`], step by step. Whoever steps the run only has to know about
/// the first one.
pub struct Alongside<R> {
    sim: Mutex<Simulation>,
    run: R,
}

impl<R: PulsedRun> Alongside<R> {
    pub fn new(sim: Simulation, run: R) -> Self {
        Self { sim: Mutex::new(sim), run }
    }

    pub fn run(&self) -> &R {
        &self.run
    }

    fn sim(&self) -> MutexGuard<'_, Simulation> {
        self.sim.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Steps up to `target`. The last step of the run also sends the samples that don't fill a batch.
    fn step_to(&self, target: usize) -> Result<(), String> {
        let mut sim = self.sim();
        let steps = target.saturating_sub(sim.current_step());
        if steps == 0 {
            return Ok(());
        }
        self.run.step(&mut sim, steps)?;
        if sim.current_step() >= self.run.total_steps() {
            // The samples also arrive without their tickets
            drop(self.run.flush_probes(&mut sim).map_err(|e| e.to_string())?);
        }
        Ok(())
    }

    /// How many steps after `step` it can take without blocking. Catches up with `step` as far as it can.
    fn room_from(&self, step: usize) -> Result<usize, String> {
        // One that follows this one catches up with it first
        let others_room = match self.run.alongside() {
            Some(other) => {
                let step = self.sim().current_step();
                other.room_from(step)?
            }
            None => usize::MAX,
        };
        let (behind, room) = {
            let (sim, probes) = (self.sim(), self.run.probes());
            // The samples that don't fill the last batch need a place too
            let batch = probes.iter().map(|probe| probe.spec().batch_size).max().unwrap_or(0);
            let room = sim.max_probe_samples_before_ring_full(&probes).saturating_sub(batch);
            (step.saturating_sub(sim.current_step()), room.min(others_room))
        };
        let caught_up = behind.min(room);
        self.step_to(step - (behind - caught_up))?;
        Ok(if caught_up < behind { 0 } else { room - caught_up })
    }

    /// Waits for the samples of all steps so far.
    async fn read_probes(&self) -> Result<(), String> {
        drop(self.run.flush_probes(&mut self.sim()).map_err(|e| e.to_string())?);
        for probe in self.run.probes() {
            probe.read_history().await.map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

/// Replaces `updates` with every source's drive during `step`.
fn stage_drive<R: PulsedRun>(
    run: &R,
    step: usize,
    updates: &mut Vec<(SourceHandle, f32)>,
) {
    updates.clear();
    let sources = run.sources().iter().enumerate();
    updates.extend(sources.map(|(idx, &handle)| (handle, run.source_sample(step, idx))));
}

/// Queues what is left of `run`'s [`PulsedRun::total_steps`] and waits until every sample is in
/// the probes' histories, and the far field is evaluated.
pub async fn run_to_completion(run: &impl PulsedRun, sim: &mut Simulation) -> Result<(), String> {
    let remaining = run.total_steps().saturating_sub(sim.current_step());
    run.step(sim, remaining)?;
    read_so_far(run, sim).await
}

/// Waits until the samples of all steps so far are in the probes' histories, and evaluates the far field of these steps. The
/// run can go on after that.
pub async fn read_so_far(run: &impl PulsedRun, sim: &mut Simulation) -> Result<(), String> {
    run.flush_probes(sim).map_err(|e| e.to_string())?;
    for probe in run.probes() {
        probe.read_history().await.map_err(|e| e.to_string())?;
    }
    let tickets = run.eval_far_field(sim)?;
    if !tickets.is_empty() {
        sim.flush();
        let mut evaluated = Vec::with_capacity(tickets.len());
        for ticket in tickets {
            evaluated.push(ticket.await.map_err(|e| e.to_string())?);
        }
        run.set_far_field(evaluated);
    }
    let mut next = run.alongside();
    while let Some(other) = next {
        other.read_probes().await?;
        next = other.run.alongside();
    }
    Ok(())
}
