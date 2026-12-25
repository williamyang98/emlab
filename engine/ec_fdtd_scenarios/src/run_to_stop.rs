//! Where a run stops, for runs that wait for the GPU and for ones that are stepped a frame at a time.
//!
//! [`RunToStop`] says how many steps may be run next, and learns from the energy it reads back when to stop. The step it
//! stops at only depends on the simulation, not on how the steps were divided or when the readbacks arrived. So a
//! scenario ends at the same step in a test, in the bench and in the workbench.

use std::collections::VecDeque;

use cgmath::Vector3;
use ec_fdtd_3d::{
    field_component::FieldVector,
    probes::{ProbeTicket, VectorProbeHandle, VectorProbeSpec},
    simulation::Simulation,
};

use crate::{DecayRunConfig, DecayRunResult, Scenario, StopRule, steps_for};

/// How many energy checks can be on their way back. With two, the GPU has the next steps to do while the CPU reads the
/// last check.
const CHECKS_IN_FLIGHT: usize = 2;

/// When the energy has decayed, from its checks alone.
struct Decay {
    interval: usize,
    min_steps: usize,
    max_steps: usize,
    ratio: f64,
    consecutive_checks: usize,
    peak_energy: f64,
    last_energy: f64,
    quiet_checks: usize,
    /// The step to stop at and whether the energy has decayed, once known.
    end: Option<(usize, bool)>,
}

impl Decay {
    fn new(config: DecayRunConfig, dt: f64) -> Self {
        Self {
            interval: steps_for(config.check_interval_s, dt).max(1),
            min_steps: steps_for(config.min_time_s, dt),
            max_steps: steps_for(config.max_time_s, dt),
            ratio: 10.0_f64.powf(config.decay_db / 10.0),
            consecutive_checks: config.consecutive_checks,
            peak_energy: 0.0,
            last_energy: 0.0,
            quiet_checks: 0,
            end: None,
        }
    }

    fn restart(&mut self) {
        (self.peak_energy, self.last_energy, self.quiet_checks, self.end) = (0.0, 0.0, 0, None);
    }

    /// The first step after `step` that has a check.
    fn next_check(&self, step: usize) -> usize {
        let next = (step / self.interval + 1) * self.interval;
        if step < self.max_steps { next.min(self.max_steps) } else { next }
    }

    fn has_check(&self, step: usize) -> bool {
        step > 0 && (step.is_multiple_of(self.interval) || step == self.max_steps)
    }

    fn add(&mut self, step: usize, energy: f64) {
        if self.end.is_some() {
            return;
        }
        self.last_energy = energy;
        self.peak_energy = self.peak_energy.max(energy);
        let is_quiet = step >= self.min_steps && self.peak_energy > 0.0 && energy <= self.peak_energy * self.ratio;
        self.quiet_checks = if is_quiet { self.quiet_checks + 1 } else { 0 };
        if self.quiet_checks >= self.consecutive_checks {
            // The steps up to the next check may be on the GPU already. So they always count.
            self.end = Some(((step + self.interval).min(self.max_steps).max(step), true));
        } else if step >= self.max_steps {
            self.end = Some((step, false));
        }
    }
}

struct DecayChecks {
    decay: Decay,
    probe: VectorProbeHandle,
    in_flight: VecDeque<(usize, ProbeTicket<Vector3<f32>>)>,
}

impl DecayChecks {
    fn add(&mut self, step: usize, energy: Vector3<f32>) {
        self.decay.add(step, f64::from(energy.x) + f64::from(energy.y) + f64::from(energy.z));
    }
}

/// A run of one simulation to its [`StopRule`].
///
/// Run up to [`Self::steps_allowed`] steps, call [`Self::sample`], and collect what comes back with [`Self::poll`] or
/// [`Self::wait`], until [`Self::is_done`].
pub struct RunToStop {
    /// The step to stop at, unless the energy decides.
    end: usize,
    checks: Option<DecayChecks>,
}

impl RunToStop {
    /// Adds a probe for the energy to `sim` if `rule` needs one.
    pub fn new<S: Scenario + ?Sized>(sim: &mut Simulation, scenario: &S, rule: StopRule) -> Self {
        match rule {
            StopRule::RecommendedSteps => Self { end: scenario.recommended_steps(), checks: None },
            StopRule::Steps(steps) => Self { end: steps, checks: None },
            StopRule::EnergyDecay { decay_db, max_time_s } => {
                let pulse_s = scenario.pulse_duration_s(sim.dt()).unwrap_or(0.0);
                let config = DecayRunConfig::after(pulse_s, decay_db, max_time_s);
                Self { end: scenario.recommended_steps(), ..Self::until_decayed(sim, config) }
            }
        }
    }

    pub(crate) fn until_decayed(sim: &mut Simulation, config: DecayRunConfig) -> Self {
        let spec = VectorProbeSpec::domain_energy("decay_energy", FieldVector::Voltage)
            .with_batch_size(1)
            .with_ring_slots(4)
            .with_retain_history(false);
        let probe = sim.add_probe(spec).expect("valid domain energy probe");
        let decay = Decay::new(config, sim.dt());
        Self { end: decay.max_steps, checks: Some(DecayChecks { decay, probe, in_flight: VecDeque::new() }) }
    }

    /// Starts again, after the simulation was reset.
    pub fn restart(&mut self) {
        if let Some(checks) = &mut self.checks {
            checks.in_flight.clear();
            checks.decay.restart();
        }
    }

    /// The step to stop at, once it is known.
    pub fn end(&self) -> Option<usize> {
        match &self.checks {
            Some(checks) => checks.decay.end.map(|(step, _)| step),
            None => Some(self.end),
        }
    }

    /// The step to stop at, or a guess that is never behind `step`.
    pub fn expected_end(&self, step: usize) -> usize {
        self.end().unwrap_or_else(|| {
            let decay = self.checks.as_ref().map(|checks| &checks.decay);
            decay.map_or(self.end, |decay| self.end.max(decay.next_check(step)).min(decay.max_steps.max(step)))
        })
    }

    /// Whether `step` is as far as the run goes.
    pub fn is_done(&self, step: usize) -> bool {
        self.end().is_some_and(|end| step >= end)
    }

    /// `false` if the energy had not decayed when the time was up.
    pub fn converged(&self) -> bool {
        self.checks.as_ref().is_none_or(|checks| checks.decay.end.is_none_or(|(_, converged)| converged))
    }

    /// Whether `probe` is only there to know when to stop.
    pub fn owns_probe(&self, probe: usize) -> bool {
        let checks = self.checks.as_ref();
        checks.is_some_and(|checks| [&checks.probe.x, &checks.probe.y, &checks.probe.z].iter().any(|p| p.id() == probe))
    }

    /// How many steps can follow `step`: up to the next check or the end. 0 while a check has to come back first, and
    /// at the end.
    pub fn steps_allowed(&self, step: usize) -> usize {
        let until = match (&self.checks, self.end()) {
            (_, Some(end)) => end,
            (Some(checks), None) if checks.in_flight.len() < CHECKS_IN_FLIGHT && step < checks.decay.max_steps => {
                checks.decay.next_check(step)
            }
            _ => step,
        };
        until.saturating_sub(step)
    }

    /// How many steps can follow `step` without passing a check, wherever the run should end.
    pub(crate) fn steps_to_check(&self, step: usize) -> usize {
        self.checks.as_ref().map_or(usize::MAX, |checks| checks.decay.next_check(step) - step)
    }

    /// Samples the energy if the simulation is at a check. Call it whenever [`Self::steps_allowed`] steps have run.
    ///
    /// Someone who steps on without waiting can have too many checks on their way. Then this one is left out.
    pub fn sample(&mut self, sim: &mut Simulation) {
        let step = sim.current_step();
        if let Some(checks) = &mut self.checks
            && checks.decay.end.is_none()
            && checks.decay.has_check(step)
            && checks.in_flight.len() < CHECKS_IN_FLIGHT
        {
            let ticket = sim.sample_probe(&checks.probe).expect("valid energy probe sample");
            sim.flush();
            checks.in_flight.push_back((step, ticket));
        }
    }

    /// Takes the checks that have come back, without waiting.
    pub fn poll(&mut self) {
        let Some(checks) = &mut self.checks else { return };
        while let Some((step, ticket)) = checks.in_flight.front_mut() {
            let step = *step;
            let energy = match ticket.try_take() {
                Ok(None) => return,
                Ok(Some(batch)) => batch.last().map(|sample| sample.value),
                Err(_) => None,
            };
            checks.in_flight.pop_front();
            if let Some(energy) = energy {
                checks.add(step, energy);
            }
        }
    }

    /// Waits for the oldest check. `false` if there is none.
    pub async fn wait(&mut self) -> bool {
        let Some(checks) = &mut self.checks else { return false };
        let Some((step, ticket)) = checks.in_flight.pop_front() else { return false };
        let _scope = gpu_common::profiler::CpuScope::enter("energy decay check");
        if let Ok(Some(batch)) = ticket.await
            && let Some(sample) = batch.last()
        {
            checks.add(step, sample.value);
        }
        true
    }

    /// How a run until the energy has decayed ended, `None` for one of a fixed length.
    pub(crate) fn decay_result(&self, sim: &Simulation) -> Option<DecayRunResult> {
        let decay = &self.checks.as_ref()?.decay;
        let steps_run = sim.current_step();
        Some(DecayRunResult {
            steps_run,
            time_s: steps_run as f64 * sim.dt(),
            peak_energy: decay.peak_energy,
            final_energy: decay.last_energy,
            converged: decay.end.is_some_and(|(_, converged)| converged),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks every 10 steps after a pulse of 30, for at most 95.
    fn decay() -> Decay {
        let config = DecayRunConfig { check_interval_s: 10.0, ..DecayRunConfig::after(30.0, -20.0, 95.0) };
        Decay::new(config, 1.0)
    }

    #[test]
    fn it_stops_one_check_after_the_third_quiet_one() {
        let mut decay = decay();
        // Quiet during the pulse doesn't count, and neither do two in a row
        for (step, energy) in [(10, 1.0), (20, 0.0), (30, 0.001), (40, 0.001), (50, 0.5), (60, 0.01), (70, 0.01)] {
            decay.add(step, energy);
            assert_eq!(decay.end, None, "{step}");
        }
        decay.add(80, 0.01);
        assert_eq!(decay.end, Some((90, true)));
        // What was already on the GPU changes nothing
        decay.add(90, 1.0);
        assert_eq!((decay.end, decay.last_energy), (Some((90, true)), 0.01));
        decay.restart();
        assert_eq!((decay.end, decay.peak_energy), (None, 0.0));
    }

    #[test]
    fn it_gives_up_when_the_time_is_up() {
        let mut decay = decay();
        let mut step = 0;
        while decay.end.is_none() {
            step = decay.next_check(step);
            assert!(decay.has_check(step));
            decay.add(step, 1.0);
        }
        assert_eq!(decay.end, Some((95, false)));
    }
}
