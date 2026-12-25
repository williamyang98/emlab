//! What the app hands to the [`job_pool`], as scenarios: how well it uses the threads is a matter of which jobs there
//! are and what they wait for, which a solve on its own doesn't show.
//!
//! They run as the pages do, without the user interface.

use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::mpsc;

use job_pool::{Job, JobContext, JobError, JobHandle, Shared};
use pcb_import::{
    BadFiles, CrossSectionConfig, PcbBoard, PlanTrace, TraceAnalysis, TracePlan, load_gerber_dir,
};
use serde::{Deserialize, Serialize};
use sim_report::{MetricCheck, Tier};
use via_25d::{RunningVia25d, Via25dConfig};
use via_design::ViaPreset;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PoolScenarioId {
    /// A pair with one via on a small board with two layers.
    TraceTwoLayerPair,
    /// The USB pair of the Olimex ESP32-PoE, a dense board with four layers.
    TraceOlimexUsb,
    /// What the Via page calculates in 2.5D.
    ViaFourLayer,
}

impl PoolScenarioId {
    pub const ALL: [Self; 3] = [Self::TraceTwoLayerPair, Self::TraceOlimexUsb, Self::ViaFourLayer];

    pub fn slug(self) -> &'static str {
        match self {
            Self::TraceTwoLayerPair => "pool_trace/two_layer_pair",
            Self::TraceOlimexUsb => "pool_trace/olimex_usb_pair",
            Self::ViaFourLayer => "pool_via/four_layer",
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::TraceTwoLayerPair => "Trace impedance of a pair with a via, 2 layers",
            Self::TraceOlimexUsb => "Trace impedance of the USB pair of an ESP32-PoE",
            Self::ViaFourLayer => "2.5D via, 4 layers",
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::TraceTwoLayerPair | Self::TraceOlimexUsb => "Traces on boards",
            Self::ViaFourLayer => "Vias (2.5D)",
        }
    }

    pub fn tier(self) -> Tier {
        match self {
            // On one thread, to compare
            Self::TraceOlimexUsb => Tier::Standard,
            Self::TraceTwoLayerPair | Self::ViaFourLayer => Tier::Quick,
        }
    }

    /// Whether [`Self::build`] reads a board from the repository.
    pub fn needs_repository(self) -> bool {
        matches!(self, Self::TraceTwoLayerPair | Self::TraceOlimexUsb)
    }

    /// Whether the files that it needs are there.
    pub fn is_available(self) -> bool {
        !self.needs_repository() || (cfg!(not(target_arch = "wasm32")) && boards_dir().is_dir())
    }

    pub fn namespace(self) -> &'static str {
        self.slug().split_once('/').map_or(self.slug(), |(namespace, _)| namespace)
    }

    /// Forgets what the solvers keep, so that a repetition does all of the work again. Nothing else in the program may
    /// be solving a via: it would lose the widths of its traces.
    pub fn forget(self) {
        via_design::forget_solutions();
    }

    /// Reads the board.
    pub fn build(self) -> Result<PoolScenario, String> {
        let trace = |files: &str| {
            let dir = boards_dir().join(files);
            let board = load_gerber_dir(&dir, None, BadFiles::Reject).map_err(|e| e.to_string())?;
            Ok(PoolScenario::Trace { board: board.into(), nets: ["/D+", "/D-"], config: CrossSectionConfig::default() })
        };
        match self {
            Self::TraceTwoLayerPair => trace("via_2_layer_differential/output"),
            Self::TraceOlimexUsb => trace("olimex_esp32_poe_m2/gerbers"),
            Self::ViaFourLayer => {
                Ok(PoolScenario::Via(Box::new(Via25dConfig::from_preset(ViaPreset::FourLayer))))
            }
        }
    }
}

fn boards_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards")
}

/// What a scenario solves.
pub enum PoolScenario {
    Trace { board: Shared<PcbBoard>, nets: [&'static str; 2], config: CrossSectionConfig },
    Via(Box<Via25dConfig>),
}

/// The TDR, which everything that was solved has a part in.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PoolResult {
    tdr: Vec<[f64; 2]>,
}

impl PoolScenario {
    /// Everything on this thread, one thing after the other.
    pub fn run_here(&self) -> Result<PoolResult, String> {
        let tdr = match self {
            Self::Trace { board, nets: [pos, neg], config } => {
                let plan = TracePlan::differential(board.clone(), pos, neg, config).map_err(|e| e.to_string())?;
                TraceAnalysis::new(plan).run_here().map_err(|e| e.to_string())?.tdr_by_time_ps
            }
            Self::Via(config) => via_25d::run_sync(config)?.tdr.by_time_ps,
        };
        Ok(PoolResult { tdr })
    }

    /// Runs in the pool as its page does. `on_progress` is called when it is worth polling again.
    pub fn start(&self, on_progress: impl Fn() + Clone + Send + 'static) -> Result<RunningPool, String> {
        Ok(match self {
            Self::Trace { board, nets, config } => {
                let nets = nets.map(String::from).to_vec();
                let plan = PlanTrace { board: board.clone(), nets, config: config.clone() };
                RunningPool::Planning(job_pool::submit(plan).on_done(on_progress))
            }
            Self::Via(config) => RunningPool::Via(Box::new(config.start(on_progress)?)),
        })
    }

    /// [`Self::start`], waiting for the result.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn run_in_pool(&self) -> Result<PoolResult, String> {
        let (sender, progress) = mpsc::channel();
        let on_progress = move || {
            // Nobody listens any more after an error
            let _ = sender.send(());
        };
        let mut running = self.start(on_progress.clone())?;
        loop {
            if let Some(result) = running.poll(&on_progress) {
                return result;
            }
            progress.recv().map_err(|_| "the jobs ended without a result".to_owned())?;
        }
    }
}

/// A [`PoolScenario`] in the pool. Dropping it stops it.
pub enum RunningPool {
    Planning(JobHandle<PlanTrace>),
    Solving(Box<TraceAnalysis>),
    Via(Box<RunningVia25d>),
    Done,
}

impl RunningPool {
    /// The result once it is there, and `None` before and after that. Never blocks.
    pub fn poll(&mut self, on_progress: &(impl Fn() + Clone + Send + 'static)) -> Option<Result<PoolResult, String>> {
        let result = self.poll_tdr(on_progress).transpose()?;
        *self = Self::Done;
        Some(result.map(|tdr| PoolResult { tdr }))
    }

    fn poll_tdr(
        &mut self,
        on_progress: &(impl Fn() + Clone + Send + 'static),
    ) -> Result<Option<Vec<[f64; 2]>>, String> {
        if let Self::Planning(plan) = self {
            let Some(plan) = plan.try_take() else { return Ok(None) };
            *self = Self::Solving(Box::new(TraceAnalysis::new(plan.map_err(|e| e.to_string())?)));
        }
        match self {
            Self::Solving(analysis) => {
                if !analysis.poll(on_progress.clone()).map_err(|e| e.to_string())? {
                    return Ok(None);
                }
                let Self::Solving(analysis) = std::mem::replace(self, Self::Done) else { return Ok(None) };
                Ok(Some(analysis.finish().map_err(|e| e.to_string())?.tdr_by_time_ps))
            }
            Self::Via(via) => via.poll().transpose().map(|results| results.map(|r| r.tdr.by_time_ps)),
            Self::Planning(_) | Self::Done => Ok(None),
        }
    }
}

/// [`PoolScenario::run_here`] as one job, so that nobody has to wait for it.
#[derive(Serialize, Deserialize)]
pub(crate) struct SolveOnOneThread {
    pub id: PoolScenarioId,
}

impl Job for SolveOnOneThread {
    const NAME: &'static str = "solve a test on one thread";
    type Output = PoolResult;
    type Error = String;

    fn run(self, _context: &JobContext) -> Result<PoolResult, JobError<String>> {
        self.id.build().and_then(|scenario| scenario.run_here()).map_err(JobError::Failed)
    }
}

impl PoolResult {
    /// Jobs only do the same work elsewhere, so the result has to be the same as on one thread.
    pub fn compare(&self, alone: &Self) -> MetricCheck {
        const TOLERANCE_OHMS: f64 = 1.0e-9;
        let differences = self.tdr.iter().zip(&alone.tdr).map(|(a, b)| (a[1] - b[1]).abs());
        let worst_ohms = differences.fold(0.0, f64::max);
        let is_same = !self.tdr.is_empty() && self.tdr.len() == alone.tdr.len() && worst_ohms <= TOLERANCE_OHMS;
        MetricCheck::evaluated(
            "TDR in the pool",
            if is_same { "the same" } else { "another one" },
            "that of one thread",
            format!("{worst_ohms:.1e} Ω, {} and {} points", self.tdr.len(), alone.tdr.len()),
            is_same,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_scenario_can_be_built() {
        for id in PoolScenarioId::ALL {
            id.build().unwrap_or_else(|e| panic!("{}: {e}", id.slug()));
            assert!(id.namespace().starts_with("pool_"));
        }
    }

    #[test]
    fn another_result_fails() {
        let expected = PoolResult { tdr: vec![[0.0, 50.0], [1.0, 60.0]] };
        assert_eq!(expected.compare(&expected).status, sim_report::MetricStatus::Pass);
        for tdr in [vec![[0.0, 50.0], [1.0, 60.1]], vec![[0.0, 50.0]], Vec::new()] {
            assert_eq!(PoolResult { tdr }.compare(&expected).status, sim_report::MetricStatus::Fail);
        }
    }
}
