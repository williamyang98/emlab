//! The surface of copper at high frequency: smooth, or roughened as fabs do so that it sticks to the board.
//!
//! Current only flows in a thin skin. So the inside doesn't matter, and the surface has an impedance: the voltage along
//! it for each ampere that crosses a metre of its width. This holds while the skin is much thinner than the copper,
//! which is above about 50 MHz for 35 µm.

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

#[cfg(test)]
mod tests {
    use super::*;

    const SMOOTH: CopperSurface = CopperSurface { conductivity_s_m: 5.8e7, roughness_m: 0.0 };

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
