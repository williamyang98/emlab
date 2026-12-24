//! What the app hands to the [`job_pool`], as scenarios: how well it uses the threads is a matter of which jobs there
//! are and what they wait for, which a solve on its own doesn't show.
//!
//! They run as the pages do, without the user interface.

use std::{path::Path, sync::mpsc};

use job_pool::Shared;
use pcb_import::{
    BadFiles, CrossSectionConfig, PcbBoard, PlanTrace, TraceAnalysis, TracePlan, load_gerber_dir,
};
use sim_report::MetricCheck;
use via_25d::Via25dConfig;
use via_design::ViaPreset;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolScenarioId {
    /// A pair with one via on a small board with two layers.
    TraceTwoLayerPair,
    /// The USB pair of the Olimex ESP32-PoE, a dense board with four layers.
    TraceOlimexUsb,
    /// What the Via 2.5D page calculates.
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

    pub fn namespace(self) -> &'static str {
        self.slug().split_once('/').map_or(self.slug(), |(namespace, _)| namespace)
    }

    /// Forgets what the solvers keep, so that a repetition does all of the work again.
    pub fn forget(self) {
        via_design::forget_solutions();
    }

    /// Reads the board.
    pub fn build(self) -> Result<PoolScenario, String> {
        let trace = |files: &str| {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../pcb_import/tests/fixtures").join(files);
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

/// What a scenario solves.
pub enum PoolScenario {
    Trace { board: Shared<PcbBoard>, nets: [&'static str; 2], config: CrossSectionConfig },
    Via(Box<Via25dConfig>),
}

/// The TDR, which everything that was solved has a part in.
#[derive(Clone, Debug, PartialEq)]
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

    /// As its page does.
    pub fn run_in_pool(&self) -> Result<PoolResult, String> {
        let tdr = match self {
            Self::Trace { board, nets, config } => {
                let nets = nets.map(String::from).to_vec();
                let plan = PlanTrace { board: board.clone(), nets, config: config.clone() };
                let plan = job_pool::submit(plan).wait().map_err(|e| e.to_string())?;
                TraceAnalysis::new(plan).run().map_err(|e| e.to_string())?.tdr_by_time_ps
            }
            Self::Via(config) => {
                let (sender, progress) = mpsc::channel();
                let mut running = config.start(move || {
                    // Nobody listens any more after an error
                    let _ = sender.send(());
                })?;
                loop {
                    if let Some(results) = running.poll() {
                        break results?.tdr.by_time_ps;
                    }
                    progress.recv().map_err(|_| "the jobs ended without a result".to_owned())?;
                }
            }
        };
        Ok(PoolResult { tdr })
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
