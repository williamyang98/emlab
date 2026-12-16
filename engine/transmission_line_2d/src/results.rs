//! Pure-CPU result structures for 2D electrostatic transmission-line solves.

use electrostatic_2d::{
    ContinuousScene2d, DiscreteScene2d, MeshReport2d, Solution2d, SolveProfile, TemParameters,
};

use rf_math::{LineAnalytics, LineModes};

/// Complete output of a 2D quasi-TEM transmission-line electrostatic solve.
#[derive(Clone, Debug)]
pub struct TransmissionLine2dResults {
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    pub analytics: Option<LineAnalytics>,
    pub tem: TemParameters,
    /// Named 2D field solutions for visualisation (e.g. `("Signal (1 V)", sol)` or
    /// `("Differential (+0.5 / -0.5 V)", sol_odd)` and `("Common (+1 / +1 V)", sol_even)`).
    pub solutions: Vec<(String, Solution2d)>,
    /// Worker-side timing breakdown for `SharedProfiler`.
    pub profile: SolveProfile,
}

impl TransmissionLine2dResults {
    /// Impedance, permittivity, and everything per length of each mode.
    pub fn modes(&self) -> LineModes {
        self.tem.modes()
    }
}
