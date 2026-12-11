//! The graded mesh the transmission-line scenarios share.
//!
//! A microstrip's fields vary fastest at its conductors: across the substrate, at the trace
//! edges, just above the traces, and near launches and discontinuities along the line. There the
//! cells are the scenario's `resolution` wide. Everywhere else (along the line, out to the board
//! edges, and through the air above and below) they grow at the mesher's grading ratio up to the
//! wavelength limit: [`LINE_CELLS_PER_WAVELENGTH`] cells per wavelength at the pulse's highest
//! frequency, in whatever material is there: the mesher's recommended density, which the
//! scenarios read their results well below. Coarser cells save little more and leave the PML
//! (which extrudes the outermost cells) reflecting the top of the pulse back into the board.
//!
//! A pulse broad enough to need `resolution` cells everywhere keeps them: the wavelength limit is
//! never finer than `resolution`, so such lines grade only into the air.
//!
//! The edges of 2D PEC traces and planes get straddling cells by the thirds rule, and the boards
//! run into the `x` and `y` PML on purpose, so those faces are declared `pml_through`
//! (@pitfall(PIT-007)).

use ec_fdtd_3d::{Aabb, Mesher};
use gpu_common::primitives::Axis3D;

use crate::rf_math::C0_SI;

/// Cells per wavelength at the pulse's highest frequency, away from the conductors.
pub const LINE_CELLS_PER_WAVELENGTH: f64 = 15.0;

/// Where a transmission line's fields vary fastest.
#[derive(Clone, Copy, Debug)]
pub struct LineFeatures<'a> {
    /// `z` from the bottom of the ground to the top of the traces.
    pub stack_z: (f64, f64),
    /// Each trace's `y` span.
    pub traces_y: &'a [(f64, f64)],
    /// Launches, steps, and terminations along the line (`x`).
    pub along_x: &'a [f64],
    /// How far past the traces' edges and tops, and either side of `along_x`, the fields stay
    /// sharp: about the substrate height.
    pub reach_m: f64,
}

/// A mesher with `resolution_m` cells at `features` and graded cells elsewhere (see the module
/// docs), for a line on a substrate of `epsilon_r` excited up to `f_max_hz`, with the thirds rule
/// on and the `x` and `y` faces declared `pml_through`. Padding, PML, and solver settings are
/// left to the caller.
pub fn line_mesher(
    f_max_hz: f64,
    epsilon_r: f32,
    resolution_m: f64,
    features: &LineFeatures,
) -> Mesher {
    let n = f64::from(epsilon_r).max(1.0).sqrt();
    let at_resolution = C0_SI / (f_max_hz * n * resolution_m);
    let r = resolution_m;
    let reach = features.reach_m;
    let span = |axis: Axis3D, (lo, hi): (f64, f64)| {
        let (mut a, mut b) = ([0.0; 3], [0.0; 3]);
        a[axis as usize] = lo;
        b[axis as usize] = hi;
        Aabb::cuboid(a, b)
    };
    let (z0, z1) = features.stack_z;
    let mut mesher = Mesher::new(f_max_hz)
        .cells_per_wavelength(LINE_CELLS_PER_WAVELENGTH.min(at_resolution))
        .max_step(span(Axis3D::Z, (z0, z1 + reach)), Axis3D::Z, r)
        .thirds_rule(true)
        .pml_through_axis(Axis3D::X, true, true)
        .pml_through_axis(Axis3D::Y, true, true);
    for &(y0, y1) in features.traces_y {
        mesher = mesher.max_step(span(Axis3D::Y, (y0 - reach, y1 + reach)), Axis3D::Y, r);
    }
    for &x in features.along_x {
        mesher = mesher.max_step(span(Axis3D::X, (x - reach, x + reach)), Axis3D::X, r);
    }
    mesher
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fine_cells_follow_the_features_and_never_undercut_the_resolution() {
        let traces = [(1.0e-3, 2.0e-3)];
        let features = LineFeatures {
            stack_z: (-0.2e-3, 1.0e-3),
            traces_y: &traces,
            along_x: &[5.0e-3],
            reach_m: 0.8e-3,
        };
        // 30 cells per wavelength at the resolution: the far cells may double.
        let r = 0.2e-3;
        let f = C0_SI / (30.0 * 2.0 * r);
        let mesher = line_mesher(f, 4.0, r, &features);
        assert_eq!(mesher.cells_per_wavelength, LINE_CELLS_PER_WAVELENGTH);
        assert_eq!(mesher.refinements.len(), 3);
        // A pulse that already needs `r` everywhere keeps it.
        let broad = line_mesher(4.0 * f, 4.0, r, &features);
        assert!((broad.cells_per_wavelength - 7.5).abs() < 1e-9);
    }
}
