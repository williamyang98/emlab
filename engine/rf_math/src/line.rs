//! What a uniform line does to one wave travelling along it ([`LineMode`]), and the set of waves a
//! single trace or a pair supports ([`LineModes`]). Formulas and solvers both give
//! their answers in these, so everything per length is calculated here and nowhere else.

use crate::{
    C0_SI, CoupledMicrostripAnalytics, CoupledStriplineAnalytics, MicrostripAnalytics,
    StriplineAnalytics,
};

/// One TEM or quasi-TEM wave on a lossless line. Its impedance and effective permittivity fix
/// everything else.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineMode {
    pub z0_ohms: f64,
    pub eps_eff: f64,
}

impl LineMode {
    pub fn phase_velocity_m_s(&self) -> f64 {
        C0_SI / self.eps_eff.sqrt()
    }

    pub fn delay_s_per_m(&self) -> f64 {
        self.eps_eff.sqrt() / C0_SI
    }

    pub fn inductance_h_per_m(&self) -> f64 {
        self.z0_ohms * self.delay_s_per_m()
    }

    pub fn capacitance_f_per_m(&self) -> f64 {
        self.delay_s_per_m() / self.z0_ohms
    }
}

/// The modes of a line: `single` for one trace, or `even` and `odd` for a pair. Those
/// that do not apply, or were not measured, are `None`: a pair without ground has no `even` mode.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LineModes {
    pub single: Option<LineMode>,
    /// Each trace of a pair against ground, with both driven alike.
    pub even: Option<LineMode>,
    /// Each trace of a pair against the voltage halfway between them, with the two driven against
    /// each other.
    pub odd: Option<LineMode>,
}

impl LineModes {
    pub fn single(mode: LineMode) -> Self {
        Self { single: Some(mode), ..Self::default() }
    }

    pub fn pair(even: LineMode, odd: LineMode) -> Self {
        Self { even: Some(even), odd: Some(odd), ..Self::default() }
    }

    /// The odd mode seen between the two traces: twice its impedance.
    pub fn differential(&self) -> Option<LineMode> {
        self.odd.map(|odd| LineMode { z0_ohms: 2.0 * odd.z0_ohms, ..odd })
    }

    /// The even mode seen from both traces in parallel: half its impedance.
    pub fn common(&self) -> Option<LineMode> {
        self.even.map(|even| LineMode { z0_ohms: 0.5 * even.z0_ohms, ..even })
    }

    /// Voltage coupling coefficient `(Z_even - Z_odd) / (Z_even + Z_odd)`.
    pub fn coupling_k(&self) -> Option<f64> {
        let (even, odd) = (self.even?.z0_ohms, self.odd?.z0_ohms);
        Some((even - odd) / (even + odd))
    }
}

/// The textbook formula for a trace or pair, when one applies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LineAnalytics {
    Microstrip(MicrostripAnalytics),
    CoupledMicrostrip(CoupledMicrostripAnalytics),
    Stripline(StriplineAnalytics),
    CoupledStripline(CoupledStriplineAnalytics),
}

impl LineAnalytics {
    pub fn modes(&self) -> LineModes {
        let mode = |z0_ohms, eps_eff| LineMode { z0_ohms, eps_eff };
        match *self {
            Self::Microstrip(m) => LineModes::single(mode(m.z0_ohms, m.eps_eff)),
            Self::Stripline(s) => LineModes::single(mode(s.z0_ohms, s.eps_eff)),
            Self::CoupledMicrostrip(m) => LineModes::pair(
                mode(m.z0_even_ohms, m.eps_eff_even),
                mode(m.z0_odd_ohms, m.eps_eff_odd),
            ),
            Self::CoupledStripline(s) => LineModes::pair(
                mode(s.z0_even_ohms, s.eps_eff),
                mode(s.z0_odd_ohms, s.eps_eff),
            ),
        }
    }

    pub fn eps_eff_max(&self) -> f64 {
        match *self {
            Self::Microstrip(m) => m.eps_eff,
            Self::CoupledMicrostrip(m) => m.eps_eff_even.max(m.eps_eff_odd),
            Self::Stripline(s) => s.eps_eff,
            Self::CoupledStripline(s) => s.eps_eff,
        }
    }

    /// Impedance of a single trace, or the differential impedance of a pair.
    pub fn nominal_z0_ohms(&self) -> f64 {
        match *self {
            Self::Microstrip(m) => m.z0_ohms,
            Self::CoupledMicrostrip(m) => m.z_diff_ohms,
            Self::Stripline(s) => s.z0_ohms,
            Self::CoupledStripline(s) => s.z_diff_ohms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{coupled_microstrip_kirschning_jensen, microstrip_hammerstad_jensen};

    fn close(a: f64, b: f64) -> bool {
        (a / b - 1.0).abs() < 1e-12
    }

    #[test]
    fn a_mode_agrees_with_the_line_equations() {
        let mode = LineMode { z0_ohms: 50.0, eps_eff: 4.0 };
        let (l, c) = (mode.inductance_h_per_m(), mode.capacitance_f_per_m());
        assert!(close((l / c).sqrt(), 50.0));
        assert!(close((l * c).sqrt(), mode.delay_s_per_m()));
        assert!(close(mode.phase_velocity_m_s(), 0.5 * C0_SI));
    }

    #[test]
    fn modes_agree_with_the_formulas_own_derived_fields() {
        let pair = coupled_microstrip_kirschning_jensen(0.3e-3, 0.2e-3, 0.2e-3, 4.4, 0.0).unwrap();
        let modes = LineAnalytics::CoupledMicrostrip(pair).modes();
        assert!(close(modes.differential().unwrap().z0_ohms, pair.z_diff_ohms));
        assert!(close(modes.common().unwrap().z0_ohms, pair.z_common_ohms));
        assert!(close(modes.coupling_k().unwrap(), pair.coupling_k));
        assert!(close(modes.even.unwrap().phase_velocity_m_s(), pair.vp_even_m_s));
        assert_eq!(modes.single, None);

        let trace = microstrip_hammerstad_jensen(0.4e-3, 0.2e-3, 4.4, 0.0).unwrap();
        let modes = LineAnalytics::Microstrip(trace).modes();
        assert!(close(modes.single.unwrap().phase_velocity_m_s(), trace.phase_velocity_m_s));
        assert_eq!((modes.differential(), modes.coupling_k()), (None, None));
    }
}
