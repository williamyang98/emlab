//! A dielectric with loss, given by its permittivity and its loss tangent at 10 GHz. Every solver takes the material from
//! here, so a difference between two of them can't come from it. The derivation is in
//! `web_app/docs/derivations/3d_ec_fdtd.md`.

use std::f64::consts::PI;

use crate::Complex64;

/// Where the permittivity and the loss tangent of a material are given, and exact (Hz).
pub const LOSS_REFERENCE_HZ: f64 = 10.0e9;

/// Charges in the material that follow the field with a delay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DebyeTerm {
    /// Its share of the permittivity at low frequencies, in units of `epsilon_r * loss_tangent`.
    pub weight: f64,
    /// Where it loses the most (Hz).
    pub relaxation_hz: f64,
}

impl DebyeTerm {
    /// How far the charges are behind the field.
    pub fn delay_s(&self) -> f64 {
        1.0 / (2.0 * PI * self.relaxation_hz)
    }
}

/// The same for every material. Fitted for a loss that is as even as possible from 1 to 40 GHz.
pub const LOSS_TERMS: [DebyeTerm; 2] = [
    DebyeTerm { weight: 1.878, relaxation_hz: 1.53e9 },
    DebyeTerm { weight: 1.932_182, relaxation_hz: 22.4e9 },
];

/// What is left of [`loss_shape`] at frequencies that no charge can follow. It makes [`loss_shape`] exactly `-j` at
/// [`LOSS_REFERENCE_HZ`].
pub const LOSS_SHAPE_AT_INFINITY: f64 = -1.654_050;

/// How the permittivity of any material changes with frequency, in units of its loss tangent. For `exp(jwt)`, so loss is
/// a negative imaginary part. A wave that fades has a complex frequency.
///
/// @equation(7.1.1)
pub fn loss_shape(freq_hz: impl Into<Complex64>) -> Complex64 {
    let jf = Complex64::i() * freq_hz.into();
    let terms = LOSS_TERMS.iter().map(|term| term.weight / (1.0 + jf / term.relaxation_hz));
    LOSS_SHAPE_AT_INFINITY + terms.sum::<Complex64>()
}

/// Relative permittivity of a material that has `epsilon_r` and `loss_tangent` at [`LOSS_REFERENCE_HZ`].
///
/// @equation(7.1.2)
pub fn permittivity_with_loss(epsilon_r: f64, loss_tangent: f64, freq_hz: impl Into<Complex64>) -> Complex64 {
    epsilon_r * (1.0 + loss_tangent * loss_shape(freq_hz))
}

/// The largest loss tangent at which waves in a material are never faster than in vacuum, whatever their frequency.
pub fn max_loss_tangent(epsilon_r: f64) -> f64 {
    ((1.0 - 1.0 / epsilon_r) / -LOSS_SHAPE_AT_INFINITY).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::C0_SI;

    fn loss_tangent(epsilon: Complex64) -> f64 {
        -epsilon.im / epsilon.re
    }

    #[test]
    fn a_material_is_as_given_at_10_ghz() {
        let epsilon = permittivity_with_loss(4.4, 0.02, LOSS_REFERENCE_HZ);
        assert!((epsilon.re / 4.4 - 1.0).abs() < 1e-7, "{epsilon}");
        assert!((loss_tangent(epsilon) / 0.02 - 1.0).abs() < 1e-5, "{epsilon}");
    }

    #[test]
    fn the_loss_tangent_is_nearly_even_from_1_to_40_ghz() {
        for given in [0.002, 0.02] {
            for step in 0..=100 {
                let freq_hz = 1.0e9 * 40f64.powf(f64::from(step) / 100.0);
                let found = loss_tangent(permittivity_with_loss(4.4, given, freq_hz));
                assert!((found / given - 1.0).abs() < 0.12, "{found} instead of {given} at {freq_hz:.3e} Hz");
            }
        }
    }

    #[test]
    fn it_only_takes_energy_and_the_permittivity_only_falls() {
        let mut before = permittivity_with_loss(4.4, 0.02, 0.0);
        assert_eq!(before.im, 0.0);
        for step in 0..=120 {
            let epsilon = permittivity_with_loss(4.4, 0.02, 1.0e6 * 10f64.powf(f64::from(step) / 15.0));
            assert!(epsilon.im < 0.0 && epsilon.re < before.re, "{before} then {epsilon}");
            before = epsilon;
        }
        assert_eq!(permittivity_with_loss(4.4, 0.0, 5.0e9), Complex64::from(4.4));
    }

    #[test]
    fn no_wave_is_faster_than_in_vacuum_up_to_the_largest_loss_tangent() {
        let max = max_loss_tangent(4.4);
        assert!((max - 0.467).abs() < 1e-3, "{max}");
        assert!((permittivity_with_loss(4.4, max, 1e18).re - 1.0).abs() < 1e-6);
        assert_eq!((max_loss_tangent(1.0), max_loss_tangent(0.5)), (0.0, 0.0));
    }

    #[test]
    fn a_line_inside_fr4_loses_what_its_loss_tangent_says() {
        // For little loss: pi * f * sqrt(er) * tan(delta) / c0, in nepers per metre
        let neper_to_db = 20.0 / std::f64::consts::LN_10;
        let expected_db = PI * LOSS_REFERENCE_HZ * 4.4f64.sqrt() * 0.02 / C0_SI * 14e-3 * neper_to_db;
        let n = permittivity_with_loss(4.4, 0.02, LOSS_REFERENCE_HZ).sqrt();
        let found_db = -n.im * 2.0 * PI * LOSS_REFERENCE_HZ / C0_SI * 14e-3 * neper_to_db;
        assert!((found_db / expected_db - 1.0).abs() < 1e-3, "{found_db} instead of {expected_db} dB");
        assert!((found_db - 0.53).abs() < 0.01, "{found_db} dB");
    }
}
