//! Solved 2D Cartesian top cross-section via parameters (`ViaTop2dResults`), retaining the
//! [`ContinuousScene2d`], [`DiscreteScene2d`], [`MeshReport2d`], [`TemParameters`], field plots,
//! analytical reference, and worker [`SolveProfile`].

use electrostatic_2d::{
    ContinuousScene2d, DiscreteScene2d, MeshReport2d, Solution2d, SolveProfile, TemParameters,
};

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

    pub fn z0_ohms(&self) -> Option<f64> {
        self.tem.z0_single()
    }

    pub fn z_diff_ohms(&self) -> Option<f64> {
        self.tem.z_diff()
    }

    pub fn z_comm_ohms(&self) -> Option<f64> {
        self.tem.z_common()
    }

    pub fn z_odd_ohms(&self) -> Option<f64> {
        self.tem.z_odd()
    }

    pub fn z_even_ohms(&self) -> Option<f64> {
        self.tem.z_even()
    }

    pub fn eps_eff(&self) -> Option<f64> {
        self.tem.eps_eff_single()
    }

    pub fn eps_eff_odd(&self) -> Option<f64> {
        self.tem.eps_eff_odd()
    }

    pub fn eps_eff_even(&self) -> Option<f64> {
        self.tem.eps_eff_even()
    }

    /// Inductive/capacitive coupling coefficient $k = (Z_{\text{even}} - Z_{\text{odd}}) / (Z_{\text{even}} + Z_{\text{odd}})$.
    pub fn coupling_k(&self) -> Option<f64> {
        let ze = self.z_even_ohms()?;
        let zo = self.z_odd_ohms()?;
        Some((ze - zo) / (ze + zo))
    }

    /// Per-unit-length capacitance (single-ended `C11` or differential `C_diff = (C11 - C12)/2`, F/m).
    pub fn c_per_m(&self) -> Option<f64> {
        if self.is_differential() {
            let c11 = self.tem.capacitance.get(0, 0);
            let c12 = self.tem.capacitance.get(0, 1);
            Some(0.5 * (c11 - c12))
        } else if self.tem.capacitance.len() == 1 {
            Some(self.tem.capacitance.get(0, 0))
        } else {
            None
        }
    }

    /// Per-unit-length inductance (single-ended `L11` or differential `L_diff = 2*(L11 - L12)`, H/m).
    pub fn l_per_m(&self) -> Option<f64> {
        if self.is_differential() {
            let l11 = self.tem.inductance(0, 0);
            let l12 = self.tem.inductance(0, 1);
            Some(2.0 * (l11 - l12))
        } else if self.tem.capacitance.len() == 1 {
            Some(self.tem.inductance(0, 0))
        } else {
            None
        }
    }
}
