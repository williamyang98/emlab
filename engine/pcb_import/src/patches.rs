//! Capacitance of flat copper on one layer over a plane, or between two, whatever its outline.
//!
//! The copper is cut into square patches of even charge. Mirror images stand for the planes and the surface of
//! the board. The copper has no thickness, and everything else on the layer is left out.
//!
//! @design(trace_impedance)

use std::f64::consts::PI;

use rf_math::EPSILON_0_SI;

/// Images on each side. Their charges fall off by `(er - 1) / (er + 1)`, or cancel in pairs.
const N_IMAGES: i32 = 24;
/// More patches than this take too long.
const MAX_PATCHES: usize = 1200;

/// What is above and below the copper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Surroundings {
    /// On the surface of a board, with a plane at `height_m`.
    Surface { height_m: f64, epsilon_r: f64 },
    /// Inside the board, with planes at these distances.
    Between { heights_m: [f64; 2], epsilon_r: f64 },
}

impl Surroundings {
    /// The sources of the field at a distance from a charge on the copper: strength (V m / C) and height (m).
    fn images(self) -> Vec<(f64, f64)> {
        match self {
            Self::Surface { height_m, epsilon_r } => {
                let unit = 1.0 / (2.0 * PI * EPSILON_0_SI * (1.0 + epsilon_r));
                let k = (epsilon_r - 1.0) / (epsilon_r + 1.0);
                let image = |n: i32| (-unit * (1.0 + k) * (-k).powi(n - 1), 2.0 * f64::from(n) * height_m);
                std::iter::once((unit, 0.0)).chain((1..=N_IMAGES).map(image)).collect()
            }
            Self::Between { heights_m: [below, above], epsilon_r } => {
                let unit = 1.0 / (4.0 * PI * EPSILON_0_SI * epsilon_r);
                let period = 2.0 * (below + above);
                let mut out = vec![(unit, 0.0), (-unit, 2.0 * below)];
                for n in 1..=N_IMAGES {
                    let shift = f64::from(n) * period;
                    out.extend([(unit, shift), (unit, shift), (-unit, shift - 2.0 * below), (-unit, shift + 2.0 * below)]);
                }
                out
            }
        }
    }
}

/// Square patches with a voltage each.
#[derive(Clone, Debug, Default)]
pub(crate) struct Patches {
    side_m: f64,
    at: Vec<[f64; 2]>,
    volts: Vec<f64>,
}

impl Patches {
    /// Covers the copper from `min` to `max` where `volts_at` gives a voltage. The patches are no larger than
    /// `side_m`, unless there would be too many.
    pub fn new(min: [f64; 2], max: [f64; 2], side_m: f64, volts_at: impl Fn([f64; 2]) -> Option<f64>) -> Self {
        gpu_common::profile_scope!("Patches::new");
        let mut side_m = side_m;
        loop {
            let count = [0, 1].map(|i| ((max[i] - min[i]) / side_m).ceil() as usize);
            let mut out = Self { side_m, ..Default::default() };
            for i in 0..count[0] {
                for j in 0..count[1] {
                    let p = [min[0] + (i as f64 + 0.5) * side_m, min[1] + (j as f64 + 0.5) * side_m];
                    if let Some(volts) = volts_at(p) {
                        out.at.push(p);
                        out.volts.push(volts);
                    }
                }
            }
            if out.at.len() <= MAX_PATCHES {
                return out;
            }
            side_m *= 1.05 * (out.at.len() as f64 / MAX_PATCHES as f64).sqrt();
        }
    }

    pub fn side_m(&self) -> f64 {
        self.side_m
    }

    /// The sum of charge times voltage (joules). With 1 V between two conductors, it is the capacitance between
    /// them (farads).
    pub fn charge_times_volts(&self, surroundings: Surroundings) -> f64 {
        gpu_common::profile_scope!("Patches::charge_times_volts");
        let images = surroundings.images();
        let n = self.at.len();
        // The mean of 1/r over a square, from its middle, is that of a distance of side / 3.525
        let own_m = self.side_m / (4.0 * 1f64.asinh());
        let potential = |a: [f64; 2], b: [f64; 2]| {
            let flat2 = (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2);
            let from = |&(strength, height): &(f64, f64)| {
                let r2 = flat2 + height * height;
                strength / if r2 > 0.0 { r2.sqrt() } else { own_m }
            };
            images.iter().map(from).sum::<f64>()
        };
        // Cholesky: lower * lower^T = potentials
        let mut lower = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let (row_i, row_j) = (&lower[i * n..i * n + j], &lower[j * n..j * n + j]);
                let known: f64 = row_i.iter().zip(row_j).map(|(a, b)| a * b).sum();
                let left = potential(self.at[i], self.at[j]) - known;
                lower[i * n + j] = if i == j { left.max(f64::MIN_POSITIVE).sqrt() } else { left / lower[j * n + j] };
            }
        }
        // volts . potentials^-1 . volts = |lower^-1 volts|^2
        let mut out = 0.0;
        let mut solved: Vec<f64> = Vec::with_capacity(n);
        for i in 0..n {
            let known: f64 = lower[i * n..i * n + i].iter().zip(&solved).map(|(a, b)| a * b).sum();
            let value = (self.volts[i] - known) / lower[i * n + i];
            out += value * value;
            solved.push(value);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square(size_m: f64, surroundings: Surroundings) -> f64 {
        let patches = Patches::new([0.0; 2], [size_m; 2], size_m / 30.0, |_| Some(1.0));
        patches.charge_times_volts(surroundings)
    }

    /// Far from any plane, a square of 1 m has 0.367 * 4 pi e0, or 40.8 pF.
    #[test]
    fn a_square_in_free_space_has_the_known_capacitance() {
        let far = Surroundings::Surface { height_m: 1.0e3, epsilon_r: 1.0 };
        let c = square(1.0, far);
        assert!((c / 40.8e-12 - 1.0).abs() < 0.02, "{c:e}");
    }

    /// Between two close planes it is two plate capacitors and a little more at the edges.
    #[test]
    fn a_wide_square_is_a_plate_capacitor() {
        let one = Surroundings::Surface { height_m: 0.02, epsilon_r: 4.0 };
        let two = Surroundings::Between { heights_m: [0.02; 2], epsilon_r: 4.0 };
        let plate = 4.0 * EPSILON_0_SI / 0.02;
        for (c, plates) in [(square(1.0, one), plate), (square(1.0, two), 2.0 * plate)] {
            assert!((1.0..1.15).contains(&(c / plates)), "{c:e} {plates:e}");
        }
    }

    /// A long strip has the capacitance per length of a microstrip: 50 ohms at 1.9 times as wide as high, er 4.4.
    #[test]
    fn a_long_strip_is_a_microstrip() {
        let on = Surroundings::Surface { height_m: 0.2e-3, epsilon_r: 4.4 };
        let of_length = |length: f64| {
            Patches::new([0.0; 2], [length, 0.382e-3], 0.0382e-3, |_| Some(1.0)).charge_times_volts(on)
        };
        let per_m = (of_length(4.0e-3) - of_length(2.0e-3)) / 2.0e-3;
        let expected = 3.33f64.sqrt() / (50.0 * rf_math::C0_SI);
        assert!((per_m / expected - 1.0).abs() < 0.03, "{per_m:e} {expected:e}");
    }
}
