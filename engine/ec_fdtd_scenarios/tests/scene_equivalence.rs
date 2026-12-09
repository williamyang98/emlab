//! The safety net for deleting `em_geom` / `ec_fdtd_geom`: every geometry page preset (and a
//! scene using every feature kind) is built with the old `GeometryScene` → `CompiledScene`
//! pipeline and with `ContinuousScene` → `Mesher::mesh`, and both must give identical grids,
//! materials, owners, PEC sheets, lumped elements, ports, sources, probes and far fields.

use cgmath::{Deg, Quaternion, Rotation3, Vector3};
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FarFieldRegion, LumpedKind, Material, Measure,
    MeshReport, Mesher, ProbeReduction, Shape,
};
use ec_fdtd_geom::{CompileConfig, CompiledScene, LoweredFeature, RasteriseConfig};
use em_geom::{
    AxisIntervalOverride, Coord, Excitation, Extent, FaceSpec, FarFieldSurface, FieldQuantity,
    GeometryScene, Load, Locus, LumpedLoad, MeshConfig, Observable, Observe, Port, Primitive,
    PrimitiveMeshHint, RasterConfig, Reduction, Side, ThirdsRuleConfig,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

const MM: f64 = 1e-3;
const N_FEAT: usize = 4;

/// Page-style settings, applied to both pipelines.
#[derive(Clone, Copy, Debug)]
struct Settings {
    subcell_samples: usize,
    quarter_wave: bool,
    thirds: bool,
}

const SETTINGS: [Settings; 2] = [
    Settings {
        subcell_samples: 1,
        quarter_wave: false,
        thirds: true,
    },
    Settings {
        subcell_samples: 2,
        quarter_wave: true,
        thirds: false,
    },
];

fn old_mesh(s: Settings, overrides: Vec<AxisIntervalOverride>) -> MeshConfig {
    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.policy.f_min_hz = Some(5e9);
    cfg.policy.cells_per_wavelength = 15.0;
    cfg.grid.max_grading_ratio = 1.25;
    cfg.grid.padding = FaceSpec::uniform(3.0 * MM);
    cfg.policy.auto_pml_quarter_wave_padding = s.quarter_wave;
    cfg.policy.pml_cells = FaceSpec::uniform(4);
    cfg.policy.thirds_rule = ThirdsRuleConfig {
        enabled: s.thirds,
        edge_resolution: None,
    };
    cfg.grid.overrides = overrides;
    cfg
}

fn new_mesh(s: Settings) -> Mesher {
    Mesher::new(10e9)
        .min_frequency(5e9)
        .max_ratio(1.25)
        .padding(3.0 * MM)
        .quarter_wave_padding(s.quarter_wave)
        .pml(4)
        .thirds_rule(s.thirds)
        .subcell_samples(s.subcell_samples)
}

fn hint_z() -> Option<PrimitiveMeshHint> {
    Some(PrimitiveMeshHint::new().with_min_cells(Axis3D::Z, N_FEAT))
}

fn x_span(lo: f64, hi: f64) -> Aabb {
    Aabb::new(Vector3::new(lo, 0.0, 0.0), Vector3::new(hi, 0.0, 0.0))
}

fn region(lo: [f64; 3], hi: [f64; 3]) -> Aabb {
    Aabb::new(Vector3::from(lo), Vector3::from(hi))
}

type Case = (
    GeometryScene,
    Vec<AxisIntervalOverride>,
    ContinuousScene,
    Mesher,
);
type Builder = fn(Settings) -> Case;

fn inset_patch(s: Settings) -> Case {
    let mut old = GeometryScene::new();
    let rogers = old
        .add_material(em_geom::Material::rogers_ro4350b())
        .unwrap();
    let pec = old.add_material(em_geom::Material::pec()).unwrap();
    old.add_labeled(
        "substrate",
        Primitive::cuboid([0.0, 0.0, 0.0], [20e-3, 20e-3, 0.8e-3]),
        rogers,
        hint_z(),
    );
    let ground = old.add(Primitive::sheet_xy(0.0, (0.0, 20e-3), (0.0, 20e-3)), pec);
    old.add(
        Primitive::sheet_xy(0.8e-3, (5e-3, 15e-3), (6e-3, 16e-3)),
        pec,
    );
    old.subtract_from(
        Primitive::cuboid([8.1e-3, 6e-3, 0.6e-3], [9.1e-3, 9.2e-3, 1.0e-3]),
        pec,
    );
    old.subtract_from(
        Primitive::cuboid([10.9e-3, 6e-3, 0.6e-3], [11.9e-3, 9.2e-3, 1.0e-3]),
        pec,
    );
    let feed = old.add(
        Primitive::sheet_xy(0.8e-3, (9.1e-3, 10.9e-3), (0.0, 9.2e-3)),
        pec,
    );
    old.add_feature(Port::new(
        "feed",
        Locus::new(
            Extent::Op(feed),
            Extent::At(Coord::face(feed, Side::Neg)),
            Extent::Between(Coord::face(ground, Side::Pos), Coord::face(feed, Side::Neg)),
        ),
        Axis3D::Z,
        50.0,
    ));
    old.add_feature(Observable::far_field(
        "pattern",
        FarFieldSurface::InsetFromBoundary { cells: 2 },
        vec![7.5e9],
    ));
    let overrides = vec![AxisIntervalOverride::min_cells(
        Axis3D::X,
        9.1e-3,
        10.9e-3,
        N_FEAT,
    )];

    let mut new = ContinuousScene::new();
    let sub = new.add(
        Material::rogers_ro4350b(),
        Shape::cuboid([0.0, 0.0, 0.0], [20e-3, 20e-3, 0.8e-3]),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 20e-3), (0.0, 20e-3)),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(0.8e-3, (5e-3, 15e-3), (6e-3, 16e-3)),
    );
    new.remove_from(
        Material::pec(),
        Shape::cuboid([8.1e-3, 6e-3, 0.6e-3], [9.1e-3, 9.2e-3, 1.0e-3]),
    );
    new.remove_from(
        Material::pec(),
        Shape::cuboid([10.9e-3, 6e-3, 0.6e-3], [11.9e-3, 9.2e-3, 1.0e-3]),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(0.8e-3, (9.1e-3, 10.9e-3), (0.0, 9.2e-3)),
    );
    let port = new.add_port(
        region([9.1e-3, 0.0, 0.0], [10.9e-3, 0.0, 0.8e-3]),
        Axis3D::Z,
        50.0,
    );
    let ff = new.add_far_field(FarFieldRegion::Inset(2), vec![7.5e9]);
    new.label(port, "feed").label(ff, "pattern");
    let mesher = new_mesh(s).min_cells(sub, Axis3D::Z, N_FEAT).min_cells(
        x_span(9.1e-3, 10.9e-3),
        Axis3D::X,
        N_FEAT,
    );
    (old, overrides, new, mesher)
}

fn differential_microstrip(s: Settings) -> Case {
    let mut old = GeometryScene::new();
    let fr4 = old.add_material(em_geom::Material::fr4()).unwrap();
    let pec = old.add_material(em_geom::Material::pec()).unwrap();
    old.add_labeled(
        "substrate",
        Primitive::cuboid([0.0, 0.0, 0.0], [16e-3, 24e-3, 1.2e-3]),
        fr4,
        hint_z(),
    );
    let ground = old.add(Primitive::sheet_xy(0.0, (0.0, 16e-3), (0.0, 24e-3)), pec);
    let p = old.add(
        Primitive::sheet_xy(1.2e-3, (6.0e-3, 7.6e-3), (0.0, 24e-3)),
        pec,
    );
    let n = old.add(
        Primitive::sheet_xy(1.2e-3, (8.4e-3, 10.0e-3), (0.0, 24e-3)),
        pec,
    );
    for (name, trace) in [("p", p), ("n", n)] {
        let gap = |side| {
            Locus::new(
                Extent::Op(trace),
                Extent::At(Coord::face(trace, side)),
                Extent::Between(
                    Coord::face(ground, Side::Pos),
                    Coord::face(trace, Side::Neg),
                ),
            )
        };
        old.add_feature(Port::new(
            format!("port_{name}"),
            gap(Side::Neg),
            Axis3D::Z,
            50.0,
        ));
        old.add_feature(LumpedLoad::new(
            format!("term_{name}"),
            gap(Side::Pos),
            Axis3D::Z,
            Load::resistor(50.0),
        ));
    }
    old.add_feature(Observable::voltage(
        "v_diff",
        Locus::new(
            Extent::Between(Coord::face(p, Side::Pos), Coord::face(n, Side::Neg)),
            Extent::At(Coord::Abs(12e-3)),
            Extent::At(Coord::face(p, Side::Pos)),
        ),
        Axis3D::X,
    ));
    let overrides = vec![
        AxisIntervalOverride::min_cells(Axis3D::X, 6.0e-3, 7.6e-3, N_FEAT),
        AxisIntervalOverride::min_cells(Axis3D::X, 7.6e-3, 8.4e-3, (N_FEAT / 2).max(2)),
        AxisIntervalOverride::min_cells(Axis3D::X, 8.4e-3, 10.0e-3, N_FEAT),
    ];

    let mut new = ContinuousScene::new();
    let sub = new.add(
        Material::fr4(),
        Shape::cuboid([0.0, 0.0, 0.0], [16e-3, 24e-3, 1.2e-3]),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 16e-3), (0.0, 24e-3)),
    );
    for (name, x0, x1) in [("p", 6.0e-3, 7.6e-3), ("n", 8.4e-3, 10.0e-3)] {
        new.add(
            Material::pec(),
            Shape::sheet_xy(1.2e-3, (x0, x1), (0.0, 24e-3)),
        );
        let gap = |y: f64| region([x0, y, 0.0], [x1, y, 1.2e-3]);
        let port = new.add_port(gap(0.0), Axis3D::Z, 50.0);
        let load = new.add_load(gap(24e-3), Axis3D::Z, LumpedKind::Resistor(50.0));
        new.label(port, format!("port_{name}"))
            .label(load, format!("term_{name}"));
    }
    // The old scene adds its two ports and loads interleaved; ids follow declaration per kind.
    let v = new.add_probe(
        region([7.6e-3, 12.0e-3, 1.2e-3], [8.4e-3, 12.0e-3, 1.2e-3]),
        Measure::Voltage(Axis3D::X),
    );
    new.label(v, "v_diff");
    let mesher = new_mesh(s)
        .min_cells(sub, Axis3D::Z, N_FEAT)
        .min_cells(x_span(6.0e-3, 7.6e-3), Axis3D::X, N_FEAT)
        .min_cells(x_span(7.6e-3, 8.4e-3), Axis3D::X, (N_FEAT / 2).max(2))
        .min_cells(x_span(8.4e-3, 10.0e-3), Axis3D::X, N_FEAT);
    (old, overrides, new, mesher)
}

fn coaxial_via(s: Settings) -> Case {
    let mut old = GeometryScene::new();
    let fr4 = old.add_material(em_geom::Material::fr4()).unwrap();
    let copper = old.add_material(em_geom::Material::copper()).unwrap();
    let pec = old.add_material(em_geom::Material::pec()).unwrap();
    old.add_labeled(
        "substrate",
        Primitive::cuboid([0.0, 0.0, 0.0], [12e-3, 12e-3, 1.6e-3]),
        fr4,
        hint_z(),
    );
    old.add(Primitive::sheet_xy(0.0, (0.0, 12e-3), (0.0, 12e-3)), pec);
    old.subtract_from(
        Primitive::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.0], 1.8e-3, 0.6e-3),
        pec,
    );
    old.add_labeled(
        "via",
        Primitive::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.8e-3], 0.7e-3, 2.2e-3),
        copper,
        Some(
            PrimitiveMeshHint::new()
                .with_min_cells(Axis3D::X, N_FEAT)
                .with_min_cells(Axis3D::Y, N_FEAT),
        ),
    );
    old.add(
        Primitive::sheet_xy(1.6e-3, (5.2e-3, 6.8e-3), (6.0e-3, 12e-3)),
        pec,
    );

    let mut new = ContinuousScene::new();
    let sub = new.add(
        Material::fr4(),
        Shape::cuboid([0.0, 0.0, 0.0], [12e-3, 12e-3, 1.6e-3]),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 12e-3), (0.0, 12e-3)),
    );
    new.remove_from(
        Material::pec(),
        Shape::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.0], 1.8e-3, 0.6e-3),
    );
    let via = new.add(
        Material::copper(),
        Shape::cylinder(Axis3D::Z, [6e-3, 6e-3, 0.8e-3], 0.7e-3, 2.2e-3),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(1.6e-3, (5.2e-3, 6.8e-3), (6.0e-3, 12e-3)),
    );
    let mesher = new_mesh(s)
        .min_cells(sub, Axis3D::Z, N_FEAT)
        .min_cells(via, Axis3D::X, N_FEAT)
        .min_cells(via, Axis3D::Y, N_FEAT);
    (old, Vec::new(), new, mesher)
}

fn csg_showcase(s: Settings) -> Case {
    let diel = |name| em_geom::Material::dielectric(name, 4.2, 0.0, 1.0, [0.25, 0.62, 0.85, 0.55]);
    let rot = Quaternion::from_angle_z(Deg(35.0));
    let bar = || Primitive::cuboid([-4.5e-3, -1.2e-3, -1.2e-3], [4.5e-3, 1.2e-3, 1.2e-3]);
    let cone = || Primitive::frustum(Axis3D::Z, [3.5e-3, 3.5e-3, 13.5e-3], 2.2e-3, 0.6e-3, 3.0e-3);

    let mut old = GeometryScene::new();
    let d = old.add_material(diel("Dielectric")).unwrap();
    let copper = old.add_material(em_geom::Material::copper()).unwrap();
    old.add(Primitive::cuboid([0.0; 3], [12e-3; 3]), d);
    old.subtract(Primitive::sphere([12e-3; 3], 6.5e-3));
    old.add(bar().transformed([6e-3; 3], rot), copper);
    old.add(cone(), copper);

    let mut new = ContinuousScene::new();
    let diel = Material::dielectric("Dielectric", 4.2, 0.0, 1.0, [0.25, 0.62, 0.85, 0.55]);
    new.add(diel, Shape::cuboid([0.0; 3], [12e-3; 3]));
    new.remove(Shape::sphere([12e-3; 3], 6.5e-3));
    new.add(
        Material::copper(),
        Shape::cuboid([-4.5e-3, -1.2e-3, -1.2e-3], [4.5e-3, 1.2e-3, 1.2e-3])
            .transformed([6e-3; 3], rot),
    );
    new.add(
        Material::copper(),
        Shape::frustum(Axis3D::Z, [3.5e-3, 3.5e-3, 13.5e-3], 2.2e-3, 0.6e-3, 3.0e-3),
    );
    (old, Vec::new(), new, new_mesh(s))
}

/// Every feature kind: a microstrip with a source, field probes, a current probe and a far-field
/// box, plus a volumetric PEC block (PEC edges).
fn feature_zoo(s: Settings) -> Case {
    let mut old = GeometryScene::new();
    let fr4 = old.add_material(em_geom::Material::fr4()).unwrap();
    let pec = old.add_material(em_geom::Material::pec()).unwrap();
    let sub = old.add(Primitive::cuboid([0.0; 3], [20e-3, 16e-3, 1.6e-3]), fr4);
    old.add(Primitive::sheet_xy(0.0, (0.0, 20e-3), (0.0, 16e-3)), pec);
    let trace = old.add(Primitive::sheet_xy(1.6e-3, (0.0, 20e-3), (7e-3, 9e-3)), pec);
    old.add(
        Primitive::cuboid([18e-3, 7e-3, 0.0], [19e-3, 9e-3, 1.6e-3]),
        pec,
    );
    let at = |v: f64| Extent::At(Coord::Abs(v));
    old.add_feature(Excitation::new(
        "launch",
        Locus::new(
            at(2e-3),
            Extent::Op(trace),
            Extent::Between(Coord::face(sub, Side::Neg), Coord::face(sub, Side::Pos)),
        ),
        Axis3D::Z,
    ));
    let mid = Locus::new(at(10e-3), at(8e-3), at(0.8e-3));
    old.add_feature(Observable::field(
        "ez",
        mid,
        FieldQuantity::Electric(Axis3D::Z),
    ));
    old.add_feature(Observable::new(
        "hx",
        Observe::Field {
            region: mid,
            quantity: FieldQuantity::Magnetic(Axis3D::X),
            reduction: Reduction::MaxAbs,
        },
    ));
    old.add_feature(Observable::current(
        "i_trace",
        Locus::new(at(12e-3), Extent::Op(trace), at(1.6e-3)),
        Axis3D::X,
    ));
    let ff_box = em_geom::Aabb::new(
        Vector3::new(-1e-3, -1e-3, -1e-3),
        Vector3::new(21e-3, 17e-3, 3e-3),
    );
    old.add_feature(Observable::far_field(
        "ff",
        FarFieldSurface::Box(Locus::aabb(ff_box)),
        vec![6e9, 8e9],
    ));

    let mut new = ContinuousScene::new();
    new.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [20e-3, 16e-3, 1.6e-3]),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 20e-3), (0.0, 16e-3)),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(1.6e-3, (0.0, 20e-3), (7e-3, 9e-3)),
    );
    new.add(
        Material::pec(),
        Shape::cuboid([18e-3, 7e-3, 0.0], [19e-3, 9e-3, 1.6e-3]),
    );
    let src = new.add_source(
        region([2.0e-3, 7.0e-3, 0.0], [2.0e-3, 9.0e-3, 1.6e-3]),
        Axis3D::Z,
    );
    let mid = region([10.0e-3, 8.0e-3, 0.8e-3], [10.0e-3, 8.0e-3, 0.8e-3]);
    let ez = new.add_probe(mid, Measure::Electric(Axis3D::Z, ProbeReduction::Mean));
    let hx = new.add_probe(mid, Measure::Magnetic(Axis3D::X, ProbeReduction::MaxAbs));
    let i = new.add_probe(
        region([12.0e-3, 7.0e-3, 1.6e-3], [12.0e-3, 9.0e-3, 1.6e-3]),
        Measure::Current(Axis3D::X),
    );
    let ff = new.add_far_field(
        Aabb::new(
            Vector3::new(-1e-3, -1e-3, -1e-3),
            Vector3::new(21e-3, 17e-3, 3e-3),
        ),
        vec![6e9, 8e9],
    );
    new.label(src, "launch")
        .label(ez, "ez")
        .label(hx, "hx")
        .label(i, "i_trace")
        .label(ff, "ff");
    (old, Vec::new(), new, new_mesh(s))
}

/// Painter's order with global and scoped removals, and PEC sheets on all three plane normals.
fn notched_patch(s: Settings) -> Case {
    let mut old = GeometryScene::new();
    let fr4 = old.add_material(em_geom::Material::fr4()).unwrap();
    let pec = old.add_material(em_geom::Material::pec()).unwrap();
    old.add(Primitive::cuboid([0.0; 3], [10e-3, 10e-3, 2e-3]), fr4);
    old.subtract(Primitive::cuboid([0.0; 3], [2e-3, 2e-3, 2e-3]));
    old.add(Primitive::sheet_xy(2e-3, (2e-3, 8e-3), (2e-3, 8e-3)), pec);
    old.add(Primitive::sheet_xy(0.0, (0.0, 10e-3), (0.0, 10e-3)), pec);
    old.subtract_from(
        Primitive::cuboid([4e-3, 2e-3, 1.5e-3], [6e-3, 5e-3, 2.5e-3]),
        pec,
    );
    old.add(Primitive::sheet_yz(9e-3, (1e-3, 9e-3), (0.0, 2e-3)), pec);
    old.add(Primitive::sheet_xz(1e-3, (3e-3, 7e-3), (0.0, 2e-3)), pec);

    let mut new = ContinuousScene::new();
    new.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [10e-3, 10e-3, 2e-3]),
    );
    new.remove(Shape::cuboid([0.0; 3], [2e-3, 2e-3, 2e-3]));
    new.add(
        Material::pec(),
        Shape::sheet_xy(2e-3, (2e-3, 8e-3), (2e-3, 8e-3)),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 10e-3), (0.0, 10e-3)),
    );
    new.remove_from(
        Material::pec(),
        Shape::cuboid([4e-3, 2e-3, 1.5e-3], [6e-3, 5e-3, 2.5e-3]),
    );
    new.add(
        Material::pec(),
        Shape::sheet_yz(9e-3, (1e-3, 9e-3), (0.0, 2e-3)),
    );
    new.add(
        Material::pec(),
        Shape::sheet_xz(1e-3, (3e-3, 7e-3), (0.0, 2e-3)),
    );
    (old, Vec::new(), new, new_mesh(s))
}

/// Curved, transformed and volumetric PEC shapes with a scoped spherical removal.
fn mixed_volume(s: Settings) -> Case {
    let rot = Quaternion::from_angle_z(Deg(45.0));
    let mut old = GeometryScene::new();
    let diel = old
        .add_material(em_geom::Material::dielectric(
            "Ceramic",
            5.0,
            0.0,
            1.0,
            [0.8, 0.3, 0.3, 1.0],
        ))
        .unwrap();
    let copper = old.add_material(em_geom::Material::copper()).unwrap();
    let pec = old.add_material(em_geom::Material::pec()).unwrap();
    old.add(Primitive::sphere([0.0; 3], 4e-3), diel);
    old.add(
        Primitive::cuboid([-1e-3; 3], [1e-3; 3]).transformed([6e-3, 0.0, 0.0], rot),
        copper,
    );
    old.add(
        Primitive::cylinder(Axis3D::Z, [-6e-3, 0.0, 0.0], 1.5e-3, 6e-3),
        pec,
    );
    old.add(
        Primitive::cuboid([1e-3, 2e-3, -2e-3], [3e-3, 5e-3, 2e-3]),
        pec,
    );
    old.subtract_from(Primitive::sphere([0.0; 3], 2e-3), diel);

    let mut new = ContinuousScene::new();
    let diel = || Material::dielectric("Ceramic", 5.0, 0.0, 1.0, [0.8, 0.3, 0.3, 1.0]);
    new.add(diel(), Shape::sphere([0.0; 3], 4e-3));
    new.add(
        Material::copper(),
        Shape::cuboid([-1e-3; 3], [1e-3; 3]).transformed([6e-3, 0.0, 0.0], rot),
    );
    new.add(
        Material::pec(),
        Shape::cylinder(Axis3D::Z, [-6e-3, 0.0, 0.0], 1.5e-3, 6e-3),
    );
    new.add(
        Material::pec(),
        Shape::cuboid([1e-3, 2e-3, -2e-3], [3e-3, 5e-3, 2e-3]),
    );
    new.remove_from(diel(), Shape::sphere([0.0; 3], 2e-3));
    (old, Vec::new(), new, new_mesh(s))
}

/// Lumped elements in a canonical order, so ports applied at bake compare with old ports applied
/// in declaration order.
fn sorted_lumped(mut v: Vec<ec_fdtd_3d::LumpedElement>) -> Vec<String> {
    let mut s: Vec<String> = v.drain(..).map(|e| format!("{e:?}")).collect();
    s.sort();
    s
}

fn compare(
    name: &str,
    old: &CompiledScene,
    old_scene: &GeometryScene,
    d: &DiscreteScene,
    r: &MeshReport,
    new_scene: &ContinuousScene,
) {
    let og = old.grid();
    let ng = &r.grid;
    assert_eq!(og.size, ng.size, "{name}: grid size");
    for a in Axis3D::ALL {
        assert_eq!(
            og.lines.get_axis(a),
            ng.lines.get_axis(a),
            "{name}: {} lines",
            a.label()
        );
    }

    let os = &old.setup;
    assert_eq!(os.epsilon_r, d.epsilon_r, "{name}: epsilon_r");
    assert_eq!(os.sigma_k, d.sigma_k, "{name}: sigma_k");
    assert_eq!(os.mu_r, d.mu_r, "{name}: mu_r");
    assert_eq!(os.dt, d.dt, "{name}: dt");
    assert_eq!(os.pml.thickness, d.pml.thickness, "{name}: pml");
    assert_eq!(os.pec_sheets, d.pec_sheets, "{name}: PEC sheets");
    assert_eq!(
        sorted_lumped(os.lumped_elements.clone()),
        sorted_lumped(d.baked_lumped_elements()),
        "{name}: lumped elements"
    );

    // Materials by name (palettes may be ordered differently), and owners by painter position.
    let old_name = |m: u16| old_scene.materials()[m as usize].name.clone();
    let new_name = |m: u16| new_scene.materials()[m as usize].name.clone();
    for (o, n) in old
        .raster
        .cell_materials()
        .iter()
        .zip(r.cell_materials.iter())
    {
        assert_eq!(old_name(*o), new_name(*n), "{name}: cell material");
    }
    for (o, n) in old.raster.raster.cell_owner.iter().zip(r.cell_owner.iter()) {
        let o = o.map(|id| old_scene.op_index(id).unwrap());
        assert_eq!(o, n.map(|id| id.index()), "{name}: cell owner");
    }
    assert_eq!(
        old.raster.pec_sheet_sources.len(),
        r.pec_sheet_sources.len()
    );
    for (o, n) in old
        .raster
        .pec_sheet_sources
        .iter()
        .zip(&r.pec_sheet_sources)
    {
        let o: Vec<usize> = o
            .iter()
            .map(|&id| old_scene.op_index(id).unwrap())
            .collect();
        let n: Vec<usize> = n.iter().map(|id| id.index()).collect();
        assert_eq!(o, n, "{name}: PEC sheet sources");
    }

    // The Yee view's low-face PEC flags, which the new pipeline derives from the PEC sheets.
    let mut flags = ndarray::Array3::<u8>::zeros(old.raster.pec_face_flags.dim());
    for sheet in &d.pec_sheets {
        if sheet.plane_index >= *ng.size.get_axis(sheet.normal) {
            continue;
        }
        let (u, v) = ec_fdtd_3d::scene::sheet_tangential_axes(sheet.normal);
        for iv in sheet.v_range.clone() {
            for iu in sheet.u_range.clone() {
                let mut c = cgmath::Vector3::new(0, 0, 0);
                *c.get_axis_mut(sheet.normal) = sheet.plane_index;
                *c.get_axis_mut(u) = iu;
                *c.get_axis_mut(v) = iv;
                flags[[c.z, c.y, c.x]] |= 1 << sheet.normal as u8;
            }
        }
    }
    assert_eq!(old.raster.pec_face_flags, flags, "{name}: PEC face flags");

    // Subcell composition (the inspector's per-cell readout), materials by name.
    let old_raster = &old.raster.raster;
    assert_eq!(
        old_raster.mixed_cells.len(),
        r.mixed_cells.len(),
        "{name}: mixed cells"
    );
    for &[k, j, i] in old_raster.mixed_cells.keys() {
        let cell = cgmath::Vector3::new(i, j, k);
        let named = |v: Vec<(String, f32)>| {
            let mut v = v;
            v.sort_by(|a, b| a.0.cmp(&b.0));
            v
        };
        let o = ec_fdtd_geom::cell_composition(old_raster, cell)
            .into_iter()
            .map(|(m, f)| (old_name(m.0), f))
            .collect();
        let n = r
            .cell_composition(cell)
            .into_iter()
            .map(|(m, f)| (new_name(m.0), f))
            .collect();
        assert_eq!(named(o), named(n), "{name}: composition of {cell:?}");
    }

    // Features, per kind in declaration order.
    let (mut ports, mut sources, mut probes, mut far) = (0, 0, 0, 0);
    for f in &old.features {
        match &f.lowered {
            LoweredFeature::Port {
                source,
                voltage,
                current,
                ..
            } => {
                let p = &d.ports[ports];
                assert_eq!(p.label, f.label, "{name}: port label");
                assert_eq!(&p.source(), source, "{name}: port source");
                for (new, old) in [(p.voltage_probe(), voltage), (p.current_probe(), current)] {
                    assert_eq!(
                        (new.spec, new.scale),
                        (old.spec.clone(), old.scale),
                        "{name}"
                    );
                }
                ports += 1;
            }
            LoweredFeature::Load { .. } => {}
            LoweredFeature::Excitation { source, .. } => {
                assert_eq!(&d.sources[sources], source, "{name}: source");
                sources += 1;
            }
            LoweredFeature::Probe(p) => {
                let n = &d.probes[probes];
                assert_eq!((&n.spec, n.scale), (&p.spec, p.scale), "{name}: probe");
                probes += 1;
            }
            LoweredFeature::FarField(spec) => {
                assert_eq!(&d.far_fields[far], spec, "{name}: far field");
                far += 1;
            }
        }
    }
    assert_eq!(
        (ports, sources, probes, far),
        (
            d.ports.len(),
            d.sources.len(),
            d.probes.len(),
            d.far_fields.len()
        ),
        "{name}: feature counts"
    );
}

#[test]
fn continuous_scene_matches_the_old_geometry_pipeline() {
    let cases: [(&str, Builder); 7] = [
        ("inset_patch", inset_patch),
        ("differential_microstrip", differential_microstrip),
        ("coaxial_via", coaxial_via),
        ("csg_showcase", csg_showcase),
        ("feature_zoo", feature_zoo),
        ("notched_patch", notched_patch),
        ("mixed_volume", mixed_volume),
    ];
    for s in SETTINGS {
        for (name, build) in cases {
            let name = format!("{name} {s:?}");
            let (old_scene, overrides, new_scene, mesher) = build(s);
            let compile_cfg = CompileConfig {
                raster: RasteriseConfig {
                    raster: RasterConfig {
                        subcell_samples: s.subcell_samples,
                        ..RasterConfig::default()
                    },
                    ..RasteriseConfig::default()
                },
                courant_number: 0.98,
                ..CompileConfig::default()
            };
            let old = CompiledScene::compile(&old_scene, &old_mesh(s, overrides), &compile_cfg)
                .unwrap_or_else(|e| panic!("{name}: old pipeline: {e}"));
            let (d, report) = mesher
                .courant_number(0.98)
                .mesh(&new_scene)
                .unwrap_or_else(|e| panic!("{name}: new pipeline: {e}"));
            compare(&name, &old, &old_scene, &d, &report, &new_scene);
        }
    }
}
