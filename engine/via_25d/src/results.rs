//! Pure-CPU result structures for a 2.5D via solve, including all solved 2D electrostatic slices
//! for the multi-slice `Workbench` inspector and `via_design`-compatible TDR & S-parameters.

use serde::{Deserialize, Serialize};
use electrostatic_2d::{
    ContinuousScene2d, DiscreteScene2d, MeshReport2d, Solution2d, SolveProfile, TemResults2d,
};
use via_design::{
    FeedSolution, PortVoltages, SParamResult, TdrResult, ViaImpedanceResult,
};

use crate::{Via25dConfig, cascade::ViaNetworkModel};

/// One solved 2D electrostatic cross-section of the via, ready for `electrostatic_2d_ui::Viewport2d`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SolvedSlice2d {
    pub name: String,
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    pub solutions: Vec<(String, Solution2d)>,
}

/// Complete output of a 2.5D hybrid electrostatic + cascaded ABCD via solve.
#[derive(Clone, Debug)]
pub struct Via25dResults {
    pub config: Via25dConfig,
    /// Extracted equivalent microwave circuit (feeds, core T-lines, excess caps, stubs).
    pub network: ViaNetworkModel,
    /// Synthesized time-domain port waveforms (`V1`, `V2`, incident, reflected).
    pub port_voltages: PortVoltages,
    /// Synthesized Port-1 TDR profile (identical format to `via_3d`).
    pub tdr: TdrResult,
    /// Core impedance summary & reference curves (when the drill crosses $\ge 2$ planes).
    pub via_impedance: Option<ViaImpedanceResult>,
    /// 2-port S-parameters (`S11`, `S21`) across `0.25 GHz ..= f_max_hz`.
    pub sparams: SParamResult,
    /// 2D solved entry and exit feed lines.
    pub entry_feed: FeedSolution,
    pub exit_feed: FeedSolution,
    /// Solved Cartesian Top Core (X–Y) TEM results (barrel(s) + return vias).
    pub top_core_tem: TemResults2d,
    /// Solved Cartesian Ground-Plane Antipad (X–Y) TEM results, when the drill crosses a plane.
    pub top_antipad_tem: Option<TemResults2d>,
    /// Total axisymmetric single-barrel capacitance from the Side (R–Z) solve (Farads).
    pub total_side_capacitance_f: f64,
    /// All solved 2D slices for the multi-slice `Workbench` inspector.
    pub slices: Vec<SolvedSlice2d>,
    /// Honest model-assumption caveats (e.g. sparse return vias, parallel-plate leakage, 2-layer).
    pub caveats: Vec<String>,
    /// Worker timing profiles for `SharedProfiler`.
    pub profiles: Vec<SolveProfile>,
}
