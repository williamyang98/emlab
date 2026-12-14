//! Pure-CPU result structures and derived via metrics (`Z0`, `C`, `L`, `t_d`, `f_res`, `R_DC`, `eps_eff`).

use std::f64::consts::PI;

use electrostatic_2d::{
    C_0, ContinuousScene2d, DiscreteScene2d, MU_0, MeshReport2d, Solution2d, SolveProfile,
};

use crate::config::{COPPER_SIGMA_S_M, InductanceModel, SingleEndedVia2dConfig};

/// Complete post-processed output of a 2D axisymmetric single-ended via solve.
#[derive(Clone, Debug)]
pub struct SingleEndedVia2dResults {
    pub scene: ContinuousScene2d,
    pub discrete: DiscreteScene2d,
    pub mesh: MeshReport2d,
    /// Total via capacitance $C$ in Farads ($\mathrm{F}$).
    pub capacitance_f: f64,
    /// Vacuum ($\varepsilon_r = 1$) via capacitance $C_0$ in Farads ($\mathrm{F}$).
    pub capacitance_vacuum_f: f64,
    /// Via barrel inductance $L$ in Henries ($\mathrm{H}$).
    pub inductance_h: f64,
    /// Effective characteristic impedance $Z_0 = \sqrt{L / C}$ in Ohms ($\Omega$).
    pub z0_ohms: f64,
    /// Propagation delay $t_d = \sqrt{L C}$ in seconds ($\mathrm{s}$).
    pub propagation_delay_s: f64,
    /// Self-resonant frequency $f_{\text{res}} = \frac{1}{2\pi \sqrt{LC}}$ in Hz.
    pub resonant_freq_hz: f64,
    /// Hollow copper barrel DC resistance $R_{\text{DC}}$ in Ohms ($\Omega$).
    pub dc_resistance_ohms: f64,
    /// Effective relative permittivity $\varepsilon_{\text{eff}} = C / C_0$.
    pub eps_eff: f64,
    /// Solved axisymmetric 2D potential field $V(r, z)$ for `via = 1 V`, `gnd = 0 V`.
    pub solution: Solution2d,
    /// Named solutions slice for the shared 2D Workbench viewport.
    pub solutions: Vec<(String, Solution2d)>,
    /// Worker-side timing profiles (dielectric + vacuum solves) for `SharedProfiler`.
    pub profiles: Vec<SolveProfile>,
}

/// Computes via barrel inductance in Henries using `model`.
pub fn compute_via_inductance_h(
    height_m: f64,
    outer_diameter_m: f64,
    c0_vacuum_f: f64,
    model: InductanceModel,
) -> f64 {
    let h = height_m;
    let r = 0.5 * outer_diameter_m;
    match model {
        InductanceModel::GoldfarbPucel => {
            // Goldfarb & Pucel (1991), IEEE MGWL:
            //   L = (mu_0 / (2*pi)) * [h * ln((h + sqrt(r^2 + h^2)) / r) + 1.5 * (r - sqrt(r^2 + h^2))]
            let hyp = r.hypot(h);
            (MU_0 / (2.0 * PI)) * (h * ((h + hyp) / r).ln() + 1.5 * (r - hyp))
        }
        InductanceModel::Grover => {
            // Grover (1946) finite cylinder self-inductance (including 1/4 internal term):
            //   L = (mu_0 * h / (2*pi)) * [ln((h + sqrt(h^2 + r^2)) / r) - sqrt(1 + (r/h)^2) + r/h + 0.25]
            let hyp = r.hypot(h);
            (MU_0 * h / (2.0 * PI)) * (((h + hyp) / r).ln() - (hyp / h) + (r / h) + 0.25)
        }
        InductanceModel::QuasiTemVacuum => {
            // Pure quasi-TEM relation from cylindrical vacuum capacitance: L = h^2 / (c_0^2 * C_0)
            (h * h) / (C_0 * C_0 * c0_vacuum_f.max(1e-30))
        }
    }
}

/// Computes hollow copper barrel DC resistance $R_{\text{DC}} = L_{\text{via}} / (\sigma_{\text{Cu}} \pi (r_o^2 - r_i^2))$.
pub fn compute_barrel_dc_resistance_ohms(
    height_m: f64,
    outer_diameter_m: f64,
    inner_diameter_m: f64,
) -> f64 {
    let ro = 0.5 * outer_diameter_m;
    let ri = 0.5 * inner_diameter_m.min(outer_diameter_m);
    let area = PI * (ro * ro - ri * ri);
    if area <= 0.0 {
        return f64::INFINITY;
    }
    height_m / (COPPER_SIGMA_S_M * area)
}

impl SingleEndedVia2dResults {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_solves(
        config: &SingleEndedVia2dConfig,
        scene: ContinuousScene2d,
        discrete: DiscreteScene2d,
        mesh: MeshReport2d,
        capacitance_f: f64,
        capacitance_vacuum_f: f64,
        solution: Solution2d,
        profiles: Vec<SolveProfile>,
    ) -> Self {
        let height_m = config.barrel_height_m();
        let inductance_h = compute_via_inductance_h(
            height_m,
            config.barrel_diameter_m,
            capacitance_vacuum_f,
            config.inductance_model,
        );
        let z0_ohms = (inductance_h / capacitance_f).sqrt();
        let propagation_delay_s = (inductance_h * capacitance_f).sqrt();
        let resonant_freq_hz = 1.0 / (2.0 * PI * propagation_delay_s);
        let dc_resistance_ohms = compute_barrel_dc_resistance_ohms(
            height_m,
            config.barrel_diameter_m,
            config.inner_barrel_diameter_m(),
        );
        let eps_eff = capacitance_f / capacitance_vacuum_f;
        let solutions = vec![("Via (+1 V)".to_owned(), solution.clone())];

        Self {
            scene,
            discrete,
            mesh,
            capacitance_f,
            capacitance_vacuum_f,
            inductance_h,
            z0_ohms,
            propagation_delay_s,
            resonant_freq_hz,
            dc_resistance_ohms,
            eps_eff,
            solution,
            solutions,
            profiles,
        }
    }
}
