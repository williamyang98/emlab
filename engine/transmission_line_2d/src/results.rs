//! Pure-CPU result structures for 2D electrostatic transmission-line solves.

use electrostatic_2d::{
    ContinuousScene2d, DiscreteScene2d, MeshReport2d, Solution2d, SolveProfile, TemParameters,
};

use crate::config::LineAnalytics2d;

/// Complete output of a 2D quasi-TEM transmission-line electrostatic solve.
#[derive(Clone, Debug)]
pub struct TransmissionLine2dResults {
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    pub analytics: Option<LineAnalytics2d>,
    pub tem: TemParameters,
    /// Named 2D field solutions for visualisation (e.g. `("Signal (1 V)", sol)` or
    /// `("Differential (+0.5 / -0.5 V)", sol_odd)` and `("Common (+1 / +1 V)", sol_even)`).
    pub solutions: Vec<(String, Solution2d)>,
    /// Worker-side timing breakdown for `SharedProfiler`.
    pub profile: SolveProfile,
}

impl TransmissionLine2dResults {
    pub fn z0_ohms(&self) -> Option<f64> {
        self.tem.z0_single()
    }

    pub fn eps_eff(&self) -> Option<f64> {
        self.tem.eps_eff_single()
    }

    pub fn z_even_ohms(&self) -> Option<f64> {
        self.tem.z_even()
    }

    pub fn z_odd_ohms(&self) -> Option<f64> {
        self.tem.z_odd()
    }

    pub fn z_diff_ohms(&self) -> Option<f64> {
        self.tem.z_diff()
    }

    pub fn z_comm_ohms(&self) -> Option<f64> {
        self.tem.z_common()
    }

    pub fn eps_eff_even(&self) -> Option<f64> {
        self.tem.eps_eff_even()
    }

    pub fn eps_eff_odd(&self) -> Option<f64> {
        self.tem.eps_eff_odd()
    }

    /// Inductive/capacitive coupling coefficient $k = (Z_{\text{even}} - Z_{\text{odd}}) / (Z_{\text{even}} + Z_{\text{odd}})$.
    pub fn coupling_k(&self) -> Option<f64> {
        let ze = self.z_even_ohms()?;
        let zo = self.z_odd_ohms()?;
        Some((ze - zo) / (ze + zo))
    }

    /// Single-ended self-capacitance in pF/m.
    pub fn c_pf_per_m(&self) -> Option<f64> {
        (!self.tem.is_empty()).then(|| self.tem.capacitance.get(0, 0) * 1e12)
    }

    /// Single-ended self-inductance in nH/m.
    pub fn l_nh_per_m(&self) -> Option<f64> {
        (!self.tem.is_empty()).then(|| self.tem.inductance(0, 0) * 1e9)
    }
}
