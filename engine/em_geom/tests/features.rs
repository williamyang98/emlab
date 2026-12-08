//! Semantic features: declaration, typed handles, geometry-relative loci, mesh anchors, and
//! resolution to grid index blocks.

use cgmath::Vector3;
use em_geom::{
    AnchorSource, Coord, CsgOp, Excitation, Extent, FaceSpec, FarFieldSurface, FieldQuantity,
    GeometryScene, GradedGrid3D, Load, Locus, LumpedLoad, Material, MeshConfig, Observable,
    OpHandle, Port, Primitive, Side, Snap,
};
use gpu_common::primitives::Axis3D;

const MM: f64 = 1e-3;

struct Microstrip {
    scene: GeometryScene,
    ground: OpHandle,
    trace: OpHandle,
}

fn microstrip() -> Microstrip {
    let mut scene = GeometryScene::new();
    let sub = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let ground = scene.add(
        Primitive::sheet_xy(0.0, (0.0, 20.0 * MM), (0.0, 10.0 * MM)),
        pec,
    );
    scene.add(
        Primitive::cuboid([0.0, 0.0, 0.0], [20.0 * MM, 10.0 * MM, 1.6 * MM]),
        sub,
    );
    let trace = scene.add(
        Primitive::sheet_xy(1.6 * MM, (2.0 * MM, 18.0 * MM), (4.2 * MM, 5.8 * MM)),
        pec,
    );
    Microstrip {
        scene,
        ground,
        trace,
    }
}

/// The feed gap under the trace's `-X` end: one plane in `x`, the trace width in `y`, ground to
/// trace in `z`.
fn feed_locus(m: &Microstrip) -> Locus {
    Locus::new(
        Extent::At(Coord::face(m.trace, Side::Neg)),
        Extent::Op(m.trace),
        Extent::Between(
            Coord::face(m.ground, Side::Pos),
            Coord::face(m.trace, Side::Neg),
        ),
    )
}

fn cfg() -> MeshConfig {
    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.grid.padding = FaceSpec::uniform(3.0 * MM);
    cfg.policy.pml_cells = FaceSpec::uniform(4);
    cfg
}

#[test]
fn port_follows_its_geometry_and_resolves_to_edges() {
    let mut m = microstrip();
    let port = m
        .scene
        .add_feature(Port::new("port1", feed_locus(&m), Axis3D::Z, 50.0));
    assert!(
        port.id() > m.trace.id(),
        "features share the op id allocator"
    );
    assert_eq!(
        m.scene.describe(port),
        format!("{} Port \"port1\"", port.id())
    );
    assert_eq!(m.scene.get(port).unwrap().impedance_ohms, 50.0);

    let grid = GradedGrid3D::generate(&m.scene, &cfg()).unwrap();
    let map = grid.map();
    let b = map.feature_box(&m.scene, port, Snap::Exact).unwrap();
    let phys = map.aabb(&b);
    assert!((phys.min.x - 2.0 * MM).abs() < 1e-12);
    assert!((phys.min.y - 4.2 * MM).abs() < 1e-12 && (phys.max.y - 5.8 * MM).abs() < 1e-12);
    assert!(phys.min.z.abs() < 1e-12 && (phys.max.z - 1.6 * MM).abs() < 1e-12);

    // A Z-directed port: one plane of edges in x, W + 1 nodes across y, H cells up z.
    let edges = b.edges(Axis3D::Z);
    assert_eq!(edges.size.x, 1);
    assert_eq!(edges.size.y, b.extent(Axis3D::Y) + 1);
    assert_eq!(edges.size.z, b.extent(Axis3D::Z));
    assert!(edges.size.z >= 1);

    // The port's faces are mesh anchors tagged with its id (merged with the ops' anchors).
    let x_lines: Vec<usize> = grid
        .anchors_from(Axis3D::X, AnchorSource::Feature(port.id()))
        .map(|a| a.line_index)
        .collect();
    assert_eq!(x_lines, vec![b.lo.x]);
    let shared = grid.anchor_at_line(Axis3D::X, b.lo.x).unwrap();
    assert!(shared.sources.contains(&AnchorSource::Op(m.trace.id())));

    // Shortening the trace moves the port with it.
    if let Some(CsgOp::Add { primitive, .. }) = m.scene.op_mut(m.trace) {
        *primitive = Primitive::sheet_xy(1.6 * MM, (5.0 * MM, 18.0 * MM), (4.2 * MM, 5.8 * MM));
    }
    let moved = feed_locus(&m).resolve(&m.scene).unwrap();
    assert!((moved.min.x - 5.0 * MM).abs() < 1e-12);
    let grid = GradedGrid3D::generate(&m.scene, &cfg()).unwrap();
    let b2 = grid.map().feature_box(&m.scene, port, Snap::Exact).unwrap();
    assert!((grid.map().aabb(&b2).min.x - 5.0 * MM).abs() < 1e-12);
}

#[test]
fn feature_handles_are_typed_and_removable() {
    let mut m = microstrip();
    let load = m.scene.add_feature(LumpedLoad::new(
        "r_term",
        feed_locus(&m).with(Axis3D::X, Extent::At(Coord::face(m.trace, Side::Pos))),
        Axis3D::Z,
        Load::resistor(50.0),
    ));
    let src = m
        .scene
        .add_feature(Excitation::new("drive", feed_locus(&m), Axis3D::Z));
    let probe = m.scene.add_feature(Observable::voltage(
        "v_mid",
        feed_locus(&m).with(Axis3D::X, Extent::At(Coord::Abs(10.0 * MM))),
        Axis3D::Z,
    ));
    assert_eq!(m.scene.features().len(), 3);
    assert_eq!(m.scene.feature_ids(), &[load.id(), src.id(), probe.id()]);
    m.scene.validate().unwrap();

    m.scene.get_mut(load).unwrap().load = Load::parallel(Some(50.0), Some(1e-12), None);
    assert_eq!(m.scene.get(load).unwrap().load.c_farads, Some(1e-12));
    assert_eq!(m.scene.feature(src).unwrap().label(), "drive");

    assert!(m.scene.remove_feature(src).is_some());
    assert!(m.scene.get(src).is_none());
    assert!(m.scene.remove_feature(src).is_none());
    assert_eq!(
        m.scene.describe(src),
        format!("{} (not in scene)", src.id())
    );
    assert_eq!(m.scene.features().len(), 2);

    // An Abs coordinate between ops becomes an anchored grid line, so Exact snapping works.
    let grid = GradedGrid3D::generate(&m.scene, &cfg()).unwrap();
    let map = grid.map();
    let b = map.feature_box(&m.scene, probe, Snap::Exact).unwrap();
    assert!((map.coord(Axis3D::X, b.lo.x) - 10.0 * MM).abs() < 1e-12);
    let lb = map.feature_box(&m.scene, load, Snap::Exact).unwrap();
    assert!((map.coord(Axis3D::X, lb.lo.x) - 18.0 * MM).abs() < 1e-12);
}

#[test]
fn invalid_features_are_rejected_by_validation() {
    let check = |add: &dyn Fn(&mut GeometryScene, &Microstrip)| {
        let m = microstrip();
        let mut scene = m.scene.clone();
        add(&mut scene, &m);
        scene.validate().unwrap_err().to_string()
    };

    // Terminals coincide: the locus is flat along the port's direction.
    let err = check(&|s, m| {
        s.add_feature(Port::new("p", Locus::op(m.trace), Axis3D::Z, 50.0));
    });
    assert!(err.contains("zero length along its direction"), "{err}");

    let err = check(&|s, m| {
        s.add_feature(Port::new("p", feed_locus(m), Axis3D::Z, -1.0));
    });
    assert!(err.contains("impedance"), "{err}");

    let err = check(&|s, m| {
        s.add_feature(LumpedLoad::new(
            "l",
            feed_locus(m),
            Axis3D::Z,
            Load::parallel(None, None, None),
        ));
    });
    assert!(err.contains("at least one"), "{err}");

    let err = check(&|s, m| {
        s.add_feature(Observable::current(
            "i",
            Locus::op(m.ground).with(Axis3D::Z, Extent::Between(Coord::Abs(0.0), Coord::Abs(MM))),
            Axis3D::Z,
        ));
    });
    assert!(err.contains("flat on its normal"), "{err}");

    let err = check(&|s, m| {
        s.add_feature(Observable::far_field(
            "ff",
            FarFieldSurface::Box(Locus::op(m.trace)),
            vec![5e9],
        ));
    });
    assert!(err.contains("thickness on every axis"), "{err}");

    // Removing an op a feature refers to is caught, and the message names both.
    let mut m = microstrip();
    let port = m
        .scene
        .add_feature(Port::new("p", feed_locus(&m), Axis3D::Z, 50.0));
    m.scene.remove(m.trace);
    let err = m.scene.validate().unwrap_err().to_string();
    assert!(err.contains(&port.id().to_string()), "{err}");
    assert!(err.contains(&m.trace.id().to_string()), "{err}");
    assert!(GradedGrid3D::generate(&m.scene, &cfg()).is_err());
}

#[test]
fn observables_resolve_with_their_shapes() {
    let mut m = microstrip();
    let current = m.scene.add_feature(Observable::current(
        "i_trace",
        Locus::new(
            Extent::At(Coord::Abs(10.0 * MM)),
            Extent::Between(
                Coord::face(m.trace, Side::Neg).offset(-MM),
                Coord::face(m.trace, Side::Pos).offset(MM),
            ),
            Extent::Between(Coord::Abs(0.8 * MM), Coord::Abs(2.4 * MM)),
        ),
        Axis3D::X,
    ));
    let point = m.scene.add_feature(Observable::field(
        "ez_probe",
        Locus::point(Vector3::new(10.0 * MM, 5.0 * MM, 0.8 * MM)),
        FieldQuantity::Electric(Axis3D::Z),
    ));
    let ff = m.scene.add_feature(Observable::far_field(
        "ff",
        FarFieldSurface::InsetFromBoundary { cells: 2 },
        vec![5e9, 6e9],
    ));
    let too_deep = m.scene.add_feature(Observable::far_field(
        "ff_deep",
        FarFieldSurface::InsetFromBoundary { cells: 10_000 },
        vec![5e9],
    ));
    let grid = GradedGrid3D::generate(&m.scene, &cfg()).unwrap();
    let map = grid.map();

    let cb = map.feature_box(&m.scene, current, Snap::Exact).unwrap();
    assert!(cb.is_flat(Axis3D::X));
    assert!((map.coord(Axis3D::Y, cb.lo.y) - 3.2 * MM).abs() < 1e-12);

    let pb = map.feature_box(&m.scene, point, Snap::Exact).unwrap();
    assert_eq!(pb.lo, pb.hi);
    let p = map.position(pb.lo);
    assert!((p.x - 10.0 * MM).abs() < 1e-12 && (p.y - 5.0 * MM).abs() < 1e-12);
    assert!((p.z - 0.8 * MM).abs() < 1e-12);

    let fb = map.feature_box(&m.scene, ff, Snap::Exact).unwrap();
    let inner = map.interior();
    assert_eq!(fb.lo, inner.lo + Vector3::new(2, 2, 2));
    assert_eq!(fb.hi, inner.hi - Vector3::new(2, 2, 2));
    assert!(map.feature_box(&m.scene, too_deep, Snap::Exact).is_err());
    // Not a feature at all.
    assert!(map.feature_box(&m.scene, m.trace, Snap::Exact).is_err());
}
