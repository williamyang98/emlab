//! Solved 2D Cartesian top cross-section via parameters (`ViaTop2dResults`), retaining the
//! [`ContinuousScene2d`], [`DiscreteScene2d`], [`MeshReport2d`], [`TemParameters`], field plots,
//! analytical reference, and worker [`SolveProfile`].

use electrostatic_2d::{
    ContinuousScene2d, DiscreteScene2d, MeshReport2d, Solution2d, SolveProfile, TemParameters,
};

use rf_math::LineModes;

use crate::ViaTopAnalytics2d;

/// Complete output of a 2D top cross-section via solve.
#[derive(Clone, Debug)]
pub struct ViaTop2dResults {
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    pub analytics: Option<ViaTopAnalytics2d>,
    pub tem: TemParameters,
    /// Solved field snapshots for visualisation (`Signal (+1 V)` or `Differential` + `Common`).
    pub solutions: Vec<(String, Solution2d)>,
    pub profile: SolveProfile,
}

impl ViaTop2dResults {
    pub fn is_differential(&self) -> bool {
        self.tem.capacitance.len() == 2
    }

    /// Impedance, permittivity, and everything per length of each mode.
    pub fn modes(&self) -> LineModes {
        self.tem.modes()
    }
}
