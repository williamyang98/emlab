//! [`ProbeReadback`]: reading a live simulation's probes without blocking the UI.

use ec_fdtd_3d::{
    probes::{ProbeHandle, ProbeTicket},
    simulation::Simulation,
};
use gpu_common::GpuError;

/// What has been read back of a set of probes, for a page that shows results during a run.
///
/// Once per frame, after [`GpuContext::poll_once`](gpu_common::GpuContext::poll_once): call
/// [`Self::flush`] if it [`needs_flush`](Self::needs_flush), then [`Self::poll`], then
/// [`Self::take_update`] to know whether to evaluate the results again.
#[derive(Default)]
pub struct ProbeReadback {
    tickets: Vec<ProbeTicket<f32>>,
    needs_flush: bool,
    /// Samples at the last update, of all probes together: one probe's can arrive before another's.
    samples: usize,
    step: usize,
}

impl ProbeReadback {
    /// Starts reading back the samples that do not fill a batch yet. `false` if the readback rings
    /// are full (in a browser, which cannot wait for them): try again in the next frame.
    pub fn flush(
        &mut self,
        sim: &mut Simulation,
        probes: &[&ProbeHandle],
    ) -> Result<bool, GpuError> {
        let flushed = sim.flush_probes(probes);
        self.needs_flush = matches!(flushed, Err(GpuError::RingFull(_)));
        if self.needs_flush {
            sim.flush();
            return Ok(false);
        }
        let tickets = flushed?.into_iter().filter(|ticket| !ticket.is_empty());
        self.tickets.extend(tickets);
        sim.flush();
        Ok(true)
    }

    /// Whether the last [`Self::flush`] has to be tried again.
    pub fn needs_flush(&self) -> bool {
        self.needs_flush
    }

    /// Whether a flush has not finished yet.
    pub fn is_flushing(&self) -> bool {
        self.needs_flush || !self.tickets.is_empty()
    }

    /// Collects the samples that have arrived. Returns whether none are on their way any more.
    pub fn poll(&mut self, probes: &[&ProbeHandle]) -> bool {
        self.tickets
            .retain_mut(|ticket| matches!(ticket.try_take(), Ok(None)));
        !self.is_flushing() && probes.iter().all(|p| p.in_flight_batches() == 0)
    }

    /// Whether there is something new since the last call that returned `true`: samples, or, if
    /// `drained`, steps. Pass what [`Self::poll`] returned: samples that arrive in between are
    /// then counted here or by the next call.
    pub fn take_update(&mut self, step: usize, probes: &[&ProbeHandle], drained: bool) -> bool {
        let samples = probes.iter().map(|p| p.history().len()).sum();
        let updated = samples > self.samples || (drained && step > self.step);
        if updated {
            self.samples = samples;
            self.step = step;
        }
        updated
    }
}
