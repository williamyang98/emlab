//! What turns some of a wave on a line into heat: its dielectrics, and the skin of its copper.

use std::f64::consts::{LN_10, PI};

use crate::{Complex64, CopperSurface, LineMode, loss_shape};

/// The square roots of how much bigger the loss makes the inductance and the capacitance of a line at a frequency. The
/// wave number of a line without loss, times both, is that with loss, and its impedance goes with their ratio.
///
/// - `reactance_ohms_per_m` is that of the inductance without loss.
/// - `loss_tangent` is that of the line as a whole, at [`crate::LOSS_REFERENCE_HZ`].
/// - `copper_ohms_per_m` is in series. Its imaginary part is the field inside the copper.
pub fn loss_factors(
    reactance_ohms_per_m: f64,
    loss_tangent: f64,
    copper_ohms_per_m: Complex64,
    freq_hz: f64,
) -> [Complex64; 2] {
    [
        (1.0 + copper_ohms_per_m / (Complex64::i() * reactance_ohms_per_m)).sqrt(),
        (1.0 + loss_tangent * loss_shape(freq_hz)).sqrt(),
    ]
}

/// The copper of a line, the ground too.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineCopper {
    pub surface: CopperSurface,
    /// How many squares of the surface follow each other in a metre of the line.
    pub squares_per_m: f64,
}

/// A wave on a line with loss.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineLoss {
    /// Without loss, between the two conductors that carry the current out and back: the differential mode of a pair.
    pub mode: LineMode,
    /// Of the dielectrics and the air as a whole.
    pub loss_tangent: f64,
    /// `None` for perfect copper.
    pub copper: Option<LineCopper>,
}

/// How much weaker a wave gets for each metre of a line (dB/m).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DbPerM {
    pub dielectric: f64,
    pub copper: f64,
}

impl DbPerM {
    pub fn total(&self) -> f64 {
        self.dielectric + self.copper
    }
}

impl LineLoss {
    /// How a wave changes along the line, as `exp(-x)` for each metre: the real part is how it fades, and the imaginary
    /// part how it turns.
    pub fn propagation_per_m(&self, freq_hz: f64) -> Complex64 {
        self.propagation_with(self.copper, freq_hz)
    }

    fn propagation_with(&self, copper: Option<LineCopper>, freq_hz: f64) -> Complex64 {
        if freq_hz <= 0.0 {
            return Complex64::ZERO;
        }
        let radians_per_m = 2.0 * PI * freq_hz / self.mode.phase_velocity_m_s();
        let copper = copper.map_or(Complex64::ZERO, |c| c.surface.impedance_ohms(freq_hz) * c.squares_per_m);
        let [l, c] = loss_factors(self.mode.z0_ohms * radians_per_m, self.loss_tangent, copper, freq_hz);
        Complex64::i() * radians_per_m * l * c
    }

    /// What the dielectrics take alone, and what the copper takes on top.
    pub fn db_per_m(&self, freq_hz: f64) -> DbPerM {
        let db = |copper| 20.0 / LN_10 * self.propagation_with(copper, freq_hz).re;
        let dielectric = db(None);
        DbPerM { dielectric, copper: if self.copper.is_some() { db(self.copper) - dielectric } else { 0.0 } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::C0_SI;

    const MODE: LineMode = LineMode { z0_ohms: 50.0, eps_eff: 4.0 };
    const SMOOTH: CopperSurface = CopperSurface { conductivity_s_m: 5.8e7, roughness_m: 0.0 };

    /// `pi f sqrt(er) tan / c` and `R / 2 Z0`, which are exact for little loss.
    #[test]
    fn little_loss_is_that_of_the_textbook() {
        let copper = LineCopper { surface: SMOOTH, squares_per_m: 5000.0 };
        let line = LineLoss { mode: MODE, loss_tangent: 0.002, copper: Some(copper) };
        let db = 20.0 / LN_10;
        let dielectric = db * PI * 10e9 * 2.0 * 0.002 / C0_SI;
        let resistance = 5000.0 * SMOOTH.impedance_ohms(10e9).re;
        let found = line.db_per_m(10e9);
        assert!((found.dielectric / dielectric - 1.0).abs() < 1e-3, "{found:?}, {dielectric}");
        assert!((found.copper / (db * resistance / 100.0) - 1.0).abs() < 0.02, "{found:?}");
        assert!((found.total() / db - line.propagation_per_m(10e9).re).abs() < 1e-12);
    }

    #[test]
    fn a_line_without_loss_keeps_the_whole_wave() {
        let line = LineLoss { mode: MODE, loss_tangent: 0.0, copper: None };
        assert_eq!(line.db_per_m(10e9), DbPerM::default());
        let turns = line.propagation_per_m(10e9);
        assert!((turns.im - 2.0 * PI * 10e9 * MODE.delay_s_per_m()).abs() < 1e-9 && turns.re == 0.0);
        let copper = LineCopper { surface: SMOOTH, squares_per_m: 5e3 };
        let lossy = LineLoss { loss_tangent: 0.02, copper: Some(copper), ..line };
        assert_eq!(lossy.db_per_m(0.0), DbPerM::default());
    }
}
