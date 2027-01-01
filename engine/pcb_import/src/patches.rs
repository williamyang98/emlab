//! Capacitance of flat copper on one layer over a plane, or between two, whatever its outline.
//!
//! The copper is cut into square patches of even charge. Mirror images stand for the planes and the surface of
//! the board. The copper has no thickness, and everything else on the layer is left out.
//!
//! @design(analysis/trace_impedance#pass-pads-and-branches)

use std::f64::consts::PI;

use rf_math::EPSILON_0_SI;

use crate::dense::{Cholesky, dot};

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

/// What a patch is of.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Copper<const N: usize> {
    /// In each of the `N` cases that are asked for.
    pub volts: [f64; N],
    /// Whether [`Patches::added_energy`] is about it.
    pub is_added: bool,
}

/// Square patches on a grid.
#[derive(Clone, Debug)]
pub(crate) struct Patches<const N: usize> {
    side_m: f64,
    /// Place in the grid. Those that [`Copper::is_added`] are the last.
    at: Vec<[usize; 2]>,
    volts: Vec<[f64; N]>,
    /// How many are not [`Copper::is_added`].
    n_before: usize,
}

impl<const N: usize> Patches<N> {
    /// Covers the copper that `copper_at` gives from `min` to `max`. The patches are no larger than `side_m`, unless
    /// there would be too many.
    pub fn new(
        min: [f64; 2],
        max: [f64; 2],
        side_m: f64,
        copper_at: impl Fn([f64; 2]) -> Option<Copper<N>>,
    ) -> Self {
        gpu_common::profile_scope!("Patches::new");
        let mut side_m = side_m;
        loop {
            let count = [0, 1].map(|i| ((max[i] - min[i]) / side_m).ceil() as usize);
            let cells = (0..count[0]).flat_map(|i| (0..count[1]).map(move |j| [i, j]));
            let middle = |at: [usize; 2]| [0, 1].map(|k| min[k] + (at[k] as f64 + 0.5) * side_m);
            let copper = cells.filter_map(|at| Some((at, copper_at(middle(at))?)));
            let (added, before): (Vec<_>, Vec<_>) = copper.partition(|(_, copper)| copper.is_added);
            let n = before.len() + added.len();
            if n <= MAX_PATCHES {
                let n_before = before.len();
                let (at, volts) = before.into_iter().chain(added).map(|(at, copper)| (at, copper.volts)).unzip();
                return Self { side_m, at, volts, n_before };
            }
            side_m *= 1.05 * (n as f64 / MAX_PATCHES as f64).sqrt();
        }
    }

    /// The sum of charge times voltage in each of the `N` cases (joules), less that of the copper that isn't
    /// [`Copper::is_added`] on its own. With 1 V between two conductors, it is a capacitance (farads).
    pub fn added_energy(&self, surroundings: Surroundings) -> [f64; N] {
        gpu_common::profile_scope!("Patches::added_energy");
        // The potential of a charge depends on how many patches away it is, so there are few different ones
        let count = [0, 1].map(|k| self.at.iter().map(|at| at[k] + 1).max().unwrap_or(0));
        let images = surroundings.images();
        // The mean of 1/r over a square, from its middle, is that of a distance of side / 3.525
        let own_m = self.side_m / (4.0 * 1f64.asinh());
        let potential = |i: usize, j: usize| {
            let flat2 = (i * i + j * j) as f64 * self.side_m * self.side_m;
            let from = |&(strength, height): &(f64, f64)| {
                let r2 = flat2 + height * height;
                strength / if r2 > 0.0 { r2.sqrt() } else { own_m }
            };
            images.iter().map(from).sum::<f64>()
        };
        let potentials: Vec<f64> =
            (0..count[0]).flat_map(|i| (0..count[1]).map(move |j| [i, j])).map(|[i, j]| potential(i, j)).collect();
        let lower = Cholesky::new(self.at.len(), |i, j| {
            let (a, b) = (self.at[i], self.at[j]);
            potentials[a[0].abs_diff(b[0]) * count[1] + a[1].abs_diff(b[1])]
        });
        // volts . potentials^-1 . volts = |lower^-1 volts|^2. As the added patches are the last, the others alone
        // have the first part of the sum.
        std::array::from_fn(|case| {
            let volts: Vec<f64> = self.volts.iter().map(|volts| volts[case]).collect();
            let half = lower.solve_lower(&volts);
            let added = &half[self.n_before..];
            dot(added, added)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The capacitance of a rectangle.
    fn capacitance(size_m: [f64; 2], side_m: f64, surroundings: Surroundings) -> f64 {
        let copper = |_| Some(Copper { volts: [1.0], is_added: true });
        let [energy] = Patches::new([0.0; 2], size_m, side_m, copper).added_energy(surroundings);
        energy
    }

    fn square(size_m: f64, surroundings: Surroundings) -> f64 {
        capacitance([size_m; 2], size_m / 30.0, surroundings)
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
        let of_length = |length: f64| capacitance([length, 0.382e-3], 0.0382e-3, on);
        let per_m = (of_length(4.0e-3) - of_length(2.0e-3)) / 2.0e-3;
        let expected = 3.33f64.sqrt() / (50.0 * rf_math::C0_SI);
        assert!((per_m / expected - 1.0).abs() < 0.03, "{per_m:e} {expected:e}");
    }

    /// What copper adds is the difference from a solve without it, for any voltages.
    #[test]
    fn added_copper_is_the_difference_from_a_solve_without_it() {
        let around = Surroundings::Between { heights_m: [0.2e-3, 0.5e-3], epsilon_r: 4.2 };
        // Two strips with a gap, and a pad on one of them
        let copper_at = |[x, y]: [f64; 2]| {
            let volts = if y < 0.4e-3 { [0.5, 0.5] } else { [-0.5, 0.5] };
            let on_strip = !(0.2e-3..0.6e-3).contains(&y);
            let on_pad = (0.4e-3..0.9e-3).contains(&x) && y < 0.5e-3;
            (on_strip || on_pad).then_some(Copper { volts, is_added: !on_strip })
        };
        let of = |copper_at: &dyn Fn([f64; 2]) -> Option<Copper<2>>| {
            Patches::new([0.0; 2], [1.6e-3, 0.8e-3], 0.05e-3, copper_at).added_energy(around)
        };
        // All copper counts as added if everything is
        let whole = |copper: Copper<2>| Copper { is_added: true, ..copper };
        let all = of(&|p| copper_at(p).map(whole));
        let without = of(&|p| copper_at(p).filter(|copper| !copper.is_added).map(whole));
        for (case, added) in of(&copper_at).into_iter().enumerate() {
            assert!(added > 0.01 * all[case], "{added:e} {all:?}");
            assert!(((all[case] - without[case]) / added - 1.0).abs() < 1e-9, "{added:e} {all:?} {without:?}");
        }
        assert!(all[0] > all[1], "opposite voltages store more");
    }
}
