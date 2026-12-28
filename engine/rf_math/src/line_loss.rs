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

impl From<LineMode> for LineLoss {
    /// Without loss.
    fn from(mode: LineMode) -> Self {
        Self { mode, loss_tangent: 0.0, copper: None }
    }
}

impl LineLoss {
    /// How a wave changes along the line, as `exp(-x)` for each metre: the real part is how it fades, and the imaginary
    /// part how it turns.
    pub fn propagation_per_m(&self, freq_hz: f64) -> Complex64 {
        self.propagation_with(self.copper, freq_hz)
    }

    fn propagation_with(&self, copper: Option<LineCopper>, freq_hz: f64) -> Complex64 {
        let [l, c] = self.factors(copper, freq_hz);
        Complex64::i() * self.radians_per_m(freq_hz) * l * c
    }

    /// Without loss.
    fn radians_per_m(&self, freq_hz: f64) -> f64 {
        2.0 * PI * freq_hz / self.mode.phase_velocity_m_s()
    }

    /// See [`loss_factors`].
    fn factors(&self, copper: Option<LineCopper>, freq_hz: f64) -> [Complex64; 2] {
        if freq_hz <= 0.0 {
            return [Complex64::ONE; 2];
        }
        let copper = copper.map_or(Complex64::ZERO, |c| c.surface.impedance_ohms(freq_hz) * c.squares_per_m);
        loss_factors(self.mode.z0_ohms * self.radians_per_m(freq_hz), self.loss_tangent, copper, freq_hz)
    }

    /// `S11` and `S21` of `length_m` of the line between two ports of `port_ohms`: how much of a wave comes back, and
    /// how much arrives.
    pub fn s_parameters(&self, freq_hz: f64, length_m: f64, port_ohms: f64) -> [Complex64; 2] {
        let [l, c] = self.factors(self.copper, freq_hz);
        let ratio = self.mode.z0_ohms * l / c / port_ohms;
        let through = (-self.propagation_per_m(freq_hz) * length_m).exp();
        // What each end sends back, seen from inside the line
        let end = (ratio - 1.0) / (ratio + 1.0);
        let bounced = 1.0 - end * end * through * through;
        [end * (1.0 - through * through) / bounced, (1.0 - end * end) * through / bounced]
    }

    /// The line whose dielectrics make a wave fade by `nepers_per_m` at a frequency, with perfect copper.
    pub fn fading_by(mode: LineMode, nepers_per_m: f64, freq_hz: f64) -> Self {
        let mut line = Self::from(mode);
        // As for little loss, and then what the rest of the formula makes of it
        line.loss_tangent = (-2.0 * nepers_per_m / (line.radians_per_m(freq_hz) * loss_shape(freq_hz).im)).max(0.0);
        for _ in 0..3 {
            let fades = line.propagation_per_m(freq_hz).re;
            if fades > 0.0 {
                line.loss_tangent *= nepers_per_m / fades;
            }
        }
        line
    }

    /// The same line with copper that makes a wave fade by `nepers_per_m` more at a frequency.
    pub fn with_copper_fading_by(self, surface: CopperSurface, nepers_per_m: f64, freq_hz: f64) -> Self {
        let with = |squares_per_m| Self { copper: Some(LineCopper { surface, squares_per_m }), ..self };
        let without = self.propagation_with(None, freq_hz).re;
        // As for little loss, and then what the rest of the formula makes of it
        let mut squares_per_m =
            (2.0 * self.mode.z0_ohms * nepers_per_m / surface.impedance_ohms(freq_hz).re).max(0.0);
        for _ in 0..3 {
            let fades = with(squares_per_m).propagation_per_m(freq_hz).re - without;
            if fades > 0.0 {
                squares_per_m *= nepers_per_m / fades;
            }
        }
        with(squares_per_m)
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
    fn a_line_is_found_from_how_it_fades() {
        for (loss_tangent, hz) in [(0.0, 5e9), (0.002, 1e9), (0.02, 10e9), (0.1, 40e9)] {
            let line = LineLoss { loss_tangent, ..LineLoss::from(MODE) };
            let found = LineLoss::fading_by(MODE, line.propagation_per_m(hz).re, hz);
            assert!((found.loss_tangent - loss_tangent).abs() < 1e-5, "{loss_tangent}, {found:?}");
        }
        assert_eq!(LineLoss::fading_by(MODE, -0.1, 1e9).loss_tangent, 0.0);

        let fr4 = LineLoss { loss_tangent: 0.02, ..LineLoss::from(MODE) };
        for (squares_per_m, hz) in [(0.0, 5e9), (5e3, 1e9), (5e3, 40e9), (3e4, 0.5e9)] {
            let line = LineLoss { copper: Some(LineCopper { surface: SMOOTH, squares_per_m }), ..fr4 };
            let of_copper = line.propagation_per_m(hz).re - fr4.propagation_per_m(hz).re;
            let found = fr4.with_copper_fading_by(SMOOTH, of_copper, hz).copper.unwrap().squares_per_m;
            assert!((found - squares_per_m).abs() < 1e-3 * squares_per_m.max(1.0), "{squares_per_m}, {found}");
        }
    }

    /// A quarter of a wave between ports that it doesn't match, half of one, and a line that matches.
    #[test]
    fn s_parameters_are_those_of_the_textbook() {
        let line = LineLoss::from(LineMode { z0_ohms: 60.0, eps_eff: 4.0 });
        let quarter_hz = C0_SI / 2.0 / 0.05 / 4.0;
        let [s11, s21] = line.s_parameters(quarter_hz, 0.05, 50.0);
        // It looks like 60² / 50 from the first port
        let seen = 60.0 * 60.0 / 50.0;
        assert!((s11.re - (seen - 50.0) / (seen + 50.0)).abs() < 1e-9 && s11.im.abs() < 1e-9, "{s11}");
        assert!((s11.norm_sqr() + s21.norm_sqr() - 1.0).abs() < 1e-12, "nothing is lost");
        let [s11, s21] = line.s_parameters(2.0 * quarter_hz, 0.05, 50.0);
        assert!(s11.norm() < 1e-9 && (s21 + 1.0).norm() < 1e-9, "{s11}, {s21}");

        let copper = LineCopper { surface: SMOOTH, squares_per_m: 5000.0 };
        let lossy = LineLoss { mode: MODE, loss_tangent: 0.02, copper: Some(copper) };
        let [s11, s21] = lossy.s_parameters(10e9, 0.05, 50.0);
        assert!((20.0 * s21.norm().log10() + 0.05 * lossy.db_per_m(10e9).total()).abs() < 0.01, "{s21}");
        assert!(s11.norm() < 0.02, "loss changes the impedance a little: {s11}");
        // However much is lost
        let [s11, s21] = lossy.s_parameters(40e9, 100.0, 50.0);
        assert!(s11.is_finite() && s21.norm() < 1e-12);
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
