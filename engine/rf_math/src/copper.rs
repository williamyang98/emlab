//! The surface of copper at high frequency: smooth, or roughened as fabs do so that it sticks to the board.
//!
//! Current only flows in a thin skin. So the inside doesn't matter, and the surface has an impedance: the voltage along
//! it for each ampere that crosses a metre of its width. This holds while the skin is much thinner than the copper,
//! which is above about 50 MHz for 35 µm.
//!
//! @design(solver/via_25d#loss-in-the-copper)

use std::f64::consts::PI;

use crate::{Complex64, MU_0_SI};

/// Radius of the spheres that act like the bumps, for each metre of roughness (Rz). They are a pile of 14 as high as
/// the RMS height of a triangular profile, `Rz / (2 sqrt(3)) = 2 r (1 + sqrt(2))`.
const SPHERE_RADIUS_PER_RZ: f64 = 0.06;
/// 1.5 times the surface of the 14 spheres over that of their base, a square of 6 radii. Where the skin is much thinner
/// than the bumps, they add this many times the loss of smooth copper.
const SPHERES_LOSS: f64 = 1.5 * 14.0 * 4.0 * PI / 36.0;

/// The surface of copper, or of another good conductor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopperSurface {
    pub conductivity_s_m: f64,
    /// Rz, the height from the valleys to the peaks that data sheets of foils list (metres). 0 for smooth copper.
    pub roughness_m: f64,
}

impl CopperSurface {
    /// More than any copper foil has.
    pub const MAX_ROUGHNESS_M: f64 = 20e-6;

    /// How deep the current flows: at this depth, it is 1/e of that at the surface.
    pub fn skin_depth_m(&self, freq_hz: f64) -> f64 {
        (PI * freq_hz * MU_0_SI * self.conductivity_s_m).sqrt().recip()
    }

    /// Impedance of a square of the surface (ohms). The real part is the loss, and the imaginary part the magnetic
    /// field inside the copper. 0 at 0 Hz, where the skin would be thicker than any copper.
    ///
    /// Roughness is that of Huray with Simonovich's "cannonballs". Its usual form only has the loss,
    /// `1 + SPHERES_LOSS / (1 + d/r + d^2/2r^2)` for a skin of `d`. This has the same loss, and the inductance that has
    /// to go with it.
    pub fn impedance_ohms(&self, freq_hz: f64) -> Complex64 {
        if freq_hz <= 0.0 {
            return Complex64::ZERO;
        }
        let depth_m = self.skin_depth_m(freq_hz);
        let smooth = Complex64::new(1.0, 1.0) / (self.conductivity_s_m * depth_m);
        let radius = Complex64::new(1.0, 1.0) * (SPHERE_RADIUS_PER_RZ * self.roughness_m / depth_m);
        smooth * (1.0 + SPHERES_LOSS * radius / (1.0 + radius))
    }
}

/// How many [`SkinTerm`]s there are.
pub const SKIN_TERMS: usize = 8;
/// Where the first one takes over (Hz), and how much further up each of the next ones does.
const FIRST_TERM_HZ: f64 = 0.03e9;
const TERMS_APART: f64 = 5.0;

/// A resistor with an inductor across it. At low frequencies the current goes through the inductor, and loses nothing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkinTerm {
    pub resistance_ohms: f64,
    /// How long the current takes to move over to the inductor.
    pub delay_s: f64,
}

/// [`CopperSurface::impedance_ohms`] as a circuit of a few parts in series, for solvers that go step by step in time.
/// Every part only takes energy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinCircuit {
    pub terms: [SkinTerm; SKIN_TERMS],
    /// What the terms leave out at the highest frequencies (H).
    pub inductance_h: f64,
}

impl SkinCircuit {
    /// Good to 1.5 % from 0.5 to 200 GHz.
    pub fn impedance_ohms(&self, freq_hz: f64) -> Complex64 {
        let jw = Complex64::new(0.0, 2.0 * PI * freq_hz);
        let of_term = |term: &SkinTerm| term.resistance_ohms * jw * term.delay_s / (1.0 + jw * term.delay_s);
        self.terms.iter().map(of_term).sum::<Complex64>() + jw * self.inductance_h
    }
}

impl CopperSurface {
    /// The root of a frequency is a sum of [`SkinTerm`]s that are spread over all frequencies, and so is what roughness
    /// adds. This takes one for each stretch of them.
    ///
    /// @equation(8.1.1)
    pub fn circuit(&self) -> SkinCircuit {
        let bump = (SPHERE_RADIUS_PER_RZ * self.roughness_m).powi(2) * MU_0_SI * self.conductivity_s_m;
        // For each stretch of `x`, which is a frequency (rad/s)
        let density = |x: f64| {
            let rough = SPHERES_LOSS * bump * x / (1.0 + bump * x);
            (MU_0_SI / (self.conductivity_s_m * x)).sqrt() / PI * (1.0 + rough)
        };
        let at = |term: f64| 2.0 * PI * FIRST_TERM_HZ * TERMS_APART.powf(term);
        let mut terms = std::array::from_fn(|term| {
            let x = at(term as f64);
            SkinTerm { resistance_ohms: density(x) * x * TERMS_APART.ln(), delay_s: 1.0 / x }
        });
        // Everything below the first stretch goes to its term
        let lowest = at(-0.5);
        terms[0].resistance_ohms += 2.0 * density(lowest) * lowest;
        SkinCircuit { terms, inductance_h: 2.0 * density(at(SKIN_TERMS as f64 - 0.5)) }
    }

    /// Why no solver can take it, if so.
    pub fn validate(&self) -> Result<(), String> {
        if !(self.conductivity_s_m.is_finite() && self.conductivity_s_m > 0.0) {
            return Err(format!("the conductivity of copper must be positive (got {} S/m)", self.conductivity_s_m));
        }
        if !(0.0..=Self::MAX_ROUGHNESS_M).contains(&self.roughness_m) {
            let max = Self::MAX_ROUGHNESS_M * 1e6;
            return Err(format!("the roughness of copper must be 0 to {max} um (got {} um)", self.roughness_m * 1e6));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMOOTH: CopperSurface = CopperSurface { conductivity_s_m: 5.8e7, roughness_m: 0.0 };

    #[test]
    fn the_circuit_acts_like_the_surface() {
        for roughness_m in [0.0, 1e-6, 5e-6, 20e-6] {
            let surface = CopperSurface { roughness_m, ..SMOOTH };
            let circuit = surface.circuit();
            assert!(circuit.terms.iter().all(|term| term.resistance_ohms > 0.0 && term.delay_s > 0.0));
            for step in 0..=60 {
                let freq_hz = 0.5e9 * 400f64.powf(f64::from(step) / 60.0);
                let ratio = circuit.impedance_ohms(freq_hz) / surface.impedance_ohms(freq_hz);
                assert!((ratio - 1.0).norm() < 0.015, "{ratio} at {freq_hz:.2e} Hz with {roughness_m} m");
            }
        }
    }

    #[test]
    fn smooth_copper_has_the_textbook_values() {
        assert!((SMOOTH.skin_depth_m(1e9) - 2.09e-6).abs() < 0.01e-6);
        let z = SMOOTH.impedance_ohms(1e9);
        assert!((z.re - 8.25e-3).abs() < 0.01e-3 && (z.re - z.im).abs() < 1e-12, "{z}");
        // It grows with the square root of the frequency
        assert!((SMOOTH.impedance_ohms(4e9) / z - 2.0).norm() < 1e-12);
        assert_eq!(SMOOTH.impedance_ohms(0.0), Complex64::ZERO);
    }

    #[test]
    fn rough_copper_loses_what_hurays_formula_says() {
        for rz in [0.5e-6, 2e-6, 8e-6] {
            let rough = CopperSurface { roughness_m: rz, ..SMOOTH };
            for freq_hz in [1e6, 1e8, 1e9, 1e10, 4e10, 1e12] {
                let in_radii = SMOOTH.skin_depth_m(freq_hz) / (0.06 * rz);
                let formula = 1.0 + 84.0 * PI / 36.0 / (1.0 + in_radii + 0.5 * in_radii * in_radii);
                let found = rough.impedance_ohms(freq_hz).re / SMOOTH.impedance_ohms(freq_hz).re;
                assert!((found / formula - 1.0).abs() < 1e-9, "{found} instead of {formula} at {freq_hz:e} Hz");
            }
        }
    }

    /// An impedance that only answers after the current has some real part for each imaginary part.
    #[test]
    fn the_inductance_of_rough_copper_fits_its_loss() {
        let rough = CopperSurface { roughness_m: 4e-6, ..SMOOTH };
        // Kramers and Kronig: X(w) = 2w/pi * integral of (R(u) - R(w)) / (u^2 - w^2) over u. Here over the log of u/w
        let freq_hz = 5e9;
        let own = rough.impedance_ohms(freq_hz);
        let steps = 400_000;
        let span = 1e8_f64.ln();
        let mut sum = 0.0;
        for k in 0..steps {
            let log = -span + 2.0 * span * (f64::from(k) + 0.5) / f64::from(steps);
            let ratio = log.exp();
            sum += (rough.impedance_ohms(freq_hz * ratio).re - own.re) * ratio / (ratio * ratio - 1.0);
        }
        let expected = 2.0 / PI * sum * 2.0 * span / f64::from(steps);
        assert!((own.im / expected - 1.0).abs() < 2e-3, "{} instead of {expected}", own.im);
    }
}
