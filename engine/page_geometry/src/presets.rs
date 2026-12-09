//! The page's example scenes, as plain functions of their parameters. Each returns the scene and
//! the page's mesher with the preset's local refinements added.

use cgmath::{Deg, Quaternion, Rotation3, Vector3};
use ec_fdtd_3d::{
    Aabb, ContinuousScene, FarFieldRegion, LumpedKind, Material, Measure, Mesher, Shape,
};
use gpu_common::primitives::Axis3D;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryPreset {
    InsetPatchAntenna,
    DifferentialMicrostrip,
    CoaxialViaTransition,
    CsgBooleanShowcase,
}

impl GeometryPreset {
    pub const ALL: &'static [Self] = &[
        Self::InsetPatchAntenna,
        Self::DifferentialMicrostrip,
        Self::CoaxialViaTransition,
        Self::CsgBooleanShowcase,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::InsetPatchAntenna => "Inset-Fed Patch Antenna",
            Self::DifferentialMicrostrip => "Differential Microstrip Pair",
            Self::CoaxialViaTransition => "Coaxial Via Transition",
            Self::CsgBooleanShowcase => "CSG Boolean Showcase",
        }
    }

    /// The preset's scene, and `mesher` with its refinements: at least `n_feat` cells across
    /// substrates, traces and vias.
    pub fn build(self, n_feat: usize, mesher: Mesher) -> (ContinuousScene, Mesher) {
        let n_feat = n_feat.max(1);
        match self {
            Self::InsetPatchAntenna => inset_patch(n_feat, mesher),
            Self::DifferentialMicrostrip => differential_microstrip(n_feat, mesher),
            Self::CoaxialViaTransition => coaxial_via(n_feat, mesher),
            Self::CsgBooleanShowcase => (csg_showcase(), mesher),
        }
    }
}

fn region(lo: [f64; 3], hi: [f64; 3]) -> Aabb {
    Aabb::new(Vector3::from(lo), Vector3::from(hi))
}

fn x_span(lo: f64, hi: f64) -> Aabb {
    region([lo, 0.0, 0.0], [hi, 0.0, 0.0])
}

/// A 20 mm Rogers patch antenna with an inset microstrip feed, a 50 Ω port at the feed's open
/// end and a far-field box just inside the PML.
pub fn inset_patch(n_feat: usize, mesher: Mesher) -> (ContinuousScene, Mesher) {
    let mut s = ContinuousScene::new();
    let sub = s.add(
        Material::rogers_ro4350b(),
        Shape::cuboid([0.0, 0.0, 0.0], [20e-3, 20e-3, 0.8e-3]),
    );
    let ground = s.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 20e-3), (0.0, 20e-3)),
    );
    let patch = s.add(
        Material::pec(),
        Shape::sheet_xy(0.8e-3, (5e-3, 15e-3), (6e-3, 16e-3)),
    );
    // Two inset notches either side of the 1.8 mm feedline, cut from PEC only.
    s.remove_from(
        Material::pec(),
        Shape::cuboid([8.1e-3, 6e-3, 0.6e-3], [9.1e-3, 9.2e-3, 1.0e-3]),
    );
    s.remove_from(
        Material::pec(),
        Shape::cuboid([10.9e-3, 6e-3, 0.6e-3], [11.9e-3, 9.2e-3, 1.0e-3]),
    );
    let feed = s.add(
        Material::pec(),
        Shape::sheet_xy(0.8e-3, (9.1e-3, 10.9e-3), (0.0, 9.2e-3)),
    );
    let port = s.add_port(
        region([9.1e-3, 0.0, 0.0], [10.9e-3, 0.0, 0.8e-3]),
        Axis3D::Z,
        50.0,
    );
    let ff = s.add_far_field(FarFieldRegion::Inset(2), vec![7.5e9]);
    s.label(sub, "substrate")
        .label(ground, "ground")
        .label(patch, "patch")
        .label(feed, "feed line")
        .label(port, "feed")
        .label(ff, "pattern");
    let mesher = mesher.min_cells(sub, Axis3D::Z, n_feat).min_cells(
        x_span(9.1e-3, 10.9e-3),
        Axis3D::X,
        n_feat,
    );
    (s, mesher)
}

/// A 16 × 24 mm FR-4 differential pair: a port at the near end of each trace, a 50 Ω
/// termination at the far end, and the differential voltage across the gap midway.
pub fn differential_microstrip(n_feat: usize, mesher: Mesher) -> (ContinuousScene, Mesher) {
    let mut s = ContinuousScene::new();
    let sub = s.add(
        Material::fr4(),
        Shape::cuboid([0.0, 0.0, 0.0], [16e-3, 24e-3, 1.2e-3]),
    );
    let ground = s.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 16e-3), (0.0, 24e-3)),
    );
    s.label(sub, "substrate").label(ground, "ground");
    for (name, x0, x1) in [("p", 6.0e-3, 7.6e-3), ("n", 8.4e-3, 10.0e-3)] {
        let trace = s.add(
            Material::pec(),
            Shape::sheet_xy(1.2e-3, (x0, x1), (0.0, 24e-3)),
        );
        let gap = |y: f64| region([x0, y, 0.0], [x1, y, 1.2e-3]);
        let port = s.add_port(gap(0.0), Axis3D::Z, 50.0);
        let load = s.add_load(gap(24e-3), Axis3D::Z, LumpedKind::Resistor(50.0));
        s.label(trace, format!("trace_{name}"))
            .label(port, format!("port_{name}"))
            .label(load, format!("term_{name}"));
    }
    let v = s.add_probe(
        region([7.6e-3, 12.0e-3, 1.2e-3], [8.4e-3, 12.0e-3, 1.2e-3]),
        Measure::Voltage(Axis3D::X),
    );
    s.label(v, "v_diff");
    let mesher = mesher
        .min_cells(sub, Axis3D::Z, n_feat)
        .min_cells(x_span(6.0e-3, 7.6e-3), Axis3D::X, n_feat)
        .min_cells(x_span(7.6e-3, 8.4e-3), Axis3D::X, (n_feat / 2).max(2))
        .min_cells(x_span(8.4e-3, 10.0e-3), Axis3D::X, n_feat);
    (s, mesher)
}

/// A copper via through 1.6 mm FR-4, with a circular antipad in the ground and a top trace.
pub fn coaxial_via(n_feat: usize, mesher: Mesher) -> (ContinuousScene, Mesher) {
    let mut s = ContinuousScene::new();
    let sub = s.add(
        Material::fr4(),
        Shape::cuboid([0.0, 0.0, 0.0], [12e-3, 12e-3, 1.6e-3]),
    );
    let ground = s.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 12e-3), (0.0, 12e-3)),
    );
    let antipad = s.remove_from(
        Material::pec(),
        Shape::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.0], 1.8e-3, 0.6e-3),
    );
    let via = s.add(
        Material::copper(),
        Shape::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.8e-3], 0.7e-3, 2.2e-3),
    );
    let trace = s.add(
        Material::pec(),
        Shape::sheet_xy(1.6e-3, (5.2e-3, 6.8e-3), (6.0e-3, 12e-3)),
    );
    s.label(sub, "substrate")
        .label(ground, "ground")
        .label(antipad, "antipad")
        .label(via, "via")
        .label(trace, "trace");
    let mesher = mesher
        .min_cells(sub, Axis3D::Z, n_feat)
        .min_cells(via, Axis3D::X, n_feat)
        .min_cells(via, Axis3D::Y, n_feat);
    (s, mesher)
}

/// A dielectric cube with a sphere carved out of one corner, a rotated copper bar and a cone.
pub fn csg_showcase() -> ContinuousScene {
    let mut s = ContinuousScene::new();
    let diel = Material::dielectric("Dielectric", 4.2, 0.0, 1.0, [0.25, 0.62, 0.85, 0.55]);
    s.add(diel, Shape::cuboid([0.0; 3], [12e-3; 3]));
    s.remove(Shape::sphere([12e-3; 3], 6.5e-3));
    s.add(
        Material::copper(),
        Shape::cuboid([-4.5e-3, -1.2e-3, -1.2e-3], [4.5e-3, 1.2e-3, 1.2e-3])
            .transformed([6e-3; 3], Quaternion::from_angle_z(Deg(35.0))),
    );
    s.add(
        Material::copper(),
        Shape::frustum(Axis3D::Z, [3.5e-3, 3.5e-3, 13.5e-3], 2.2e-3, 0.6e-3, 3.0e-3),
    );
    s
}
