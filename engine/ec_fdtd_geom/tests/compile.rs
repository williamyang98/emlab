//! Compiling a scene's features into an `ec_fdtd_3d::DiscreteScene`, attaching them to a
//! simulation, and the `explain` / `report` debugging views.

use cgmath::Vector3;
use ec_fdtd_3d::{FieldComponent, LumpedKind, LumpedPortSpec, ProbeReduction};
use ec_fdtd_geom::{
    CompileConfig, CompiledScene, LoweredFeature, ObservableRuntime, RasteriseConfig,
    RasterisedScene, pml_config,
};
use em_geom::{
    Coord, Excitation, Extent, FaceSpec, FarFieldSurface, FieldQuantity, GeometryScene,
    GradedGrid3D, Load, Locus, LumpedLoad, Material, MeshConfig, Observable, OpHandle, Port,
    Primitive, Side, Snap,
};
use gpu_common::primitives::Axis3D;

const MM: f64 = 1e-3;

struct Microstrip {
    scene: GeometryScene,
    ground: OpHandle,
    trace: OpHandle,
}

/// Ground sheet at `z = 0`, substrate `0..h`, trace sheet at `z = h` from `x0` to `x1`.
fn microstrip(h: f64, x0: f64, x1: f64, y: (f64, f64)) -> Microstrip {
    let mut scene = GeometryScene::new();
    let sub = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let ground = scene.add(
        Primitive::sheet_xy(0.0, (0.0, 20.0 * MM), (0.0, 10.0 * MM)),
        pec,
    );
    scene.add(
        Primitive::cuboid([0.0, 0.0, 0.0], [20.0 * MM, 10.0 * MM, h]),
        sub,
    );
    let trace = scene.add(Primitive::sheet_xy(h, (x0, x1), y), pec);
    Microstrip {
        scene,
        ground,
        trace,
    }
}

/// Ground to trace in `z`, across the trace in `y`, at the trace's `side` end in `x`.
fn gap(m: &Microstrip, side: Side) -> Locus {
    Locus::new(
        Extent::At(Coord::face(m.trace, side)),
        Extent::Op(m.trace),
        Extent::Between(
            Coord::face(m.ground, Side::Pos),
            Coord::face(m.trace, Side::Neg),
        ),
    )
}

fn mesh() -> MeshConfig {
    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.grid.padding = FaceSpec::uniform(3.0 * MM);
    cfg.policy.pml_cells = FaceSpec::uniform(4);
    cfg
}

#[test]
fn features_lower_into_setup_loads_sources_and_probes() {
    let mut m = microstrip(1.6 * MM, 2.0 * MM, 18.0 * MM, (4.2 * MM, 5.8 * MM));
    let port = m
        .scene
        .add_feature(Port::new("p1", gap(&m, Side::Neg), Axis3D::Z, 50.0));
    let load = m.scene.add_feature(LumpedLoad::new(
        "r_end",
        gap(&m, Side::Pos),
        Axis3D::Z,
        Load::resistor(75.0),
    ));
    let v_mid = m.scene.add_feature(Observable::voltage(
        "v_mid",
        gap(&m, Side::Neg).with(Axis3D::X, Extent::At(Coord::Abs(10.0 * MM))),
        Axis3D::Z,
    ));
    let i_mid = m.scene.add_feature(Observable::current(
        "i_mid",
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
    let ez = m.scene.add_feature(Observable::field(
        "ez",
        Locus::point(Vector3::new(10.0 * MM, 5.0 * MM, 0.8 * MM)),
        FieldQuantity::Electric(Axis3D::Z),
    ));
    let ff = m.scene.add_feature(Observable::far_field(
        "ff",
        FarFieldSurface::InsetFromBoundary { cells: 2 },
        vec![5e9],
    ));

    let c = CompiledScene::compile(&m.scene, &mesh(), &CompileConfig::default()).unwrap();
    let n_pec_lumped = c.raster.pec_lumped.len();

    // Port: a 50 Ω resistor and a Norton source on the same Z edges, plus V and I probes.
    let p = c.port(port).unwrap();
    let LoweredFeature::Port {
        edges,
        lumped_index,
        source,
        source_per_amp,
        voltage,
        current,
        ..
    } = &p.lowered
    else {
        panic!("port lowered to {:?}", p.lowered);
    };
    assert_eq!(*edges, p.node_box.edges(Axis3D::Z));
    assert_eq!(edges.size.x, 1);
    assert_eq!(edges.size.y, p.node_box.extent(Axis3D::Y) + 1);
    assert_eq!(
        *lumped_index, n_pec_lumped,
        "feature loads follow the PEC overrides"
    );
    let r = &c.setup.lumped_elements[*lumped_index];
    assert_eq!(r.kind, LumpedKind::Resistor(50.0));
    assert_eq!(r.direction, Axis3D::Z);
    assert_eq!(r.offset, edges.offset.map(|v| v as u32));
    assert_eq!(r.size, edges.size.map(|v| v as u32));
    let s = source.as_ref().unwrap();
    assert_eq!(
        (s.offset, s.size, s.direction),
        (r.offset, r.size, Axis3D::Z)
    );
    assert_eq!(*source_per_amp, 1.0 / edges.size.y as f64);
    assert_eq!(voltage.spec.field, FieldComponent::Voltage(Axis3D::Z));
    assert_eq!(voltage.spec.reduction, ProbeReduction::Mean);
    assert_eq!(voltage.scale, edges.size.z as f64);
    assert_eq!(current.spec.field, FieldComponent::EdgeCurrent(Axis3D::Z));
    assert_eq!(current.spec.size.z, 1);
    assert_eq!(current.spec.size.y, edges.size.y as u32);

    // Load: the next lumped element.
    let LoweredFeature::Load { lumped_index, .. } = c.load(load).unwrap().lowered else {
        panic!("load did not lower to a Load");
    };
    assert_eq!(lumped_index, n_pec_lumped + 1);
    assert_eq!(
        c.setup.lumped_elements[lumped_index].kind,
        LumpedKind::Resistor(75.0)
    );

    // Observables.
    let LoweredFeature::Probe(v) = &c.observable(v_mid).unwrap().lowered else {
        panic!();
    };
    assert_eq!(v.spec.field, FieldComponent::Voltage(Axis3D::Z));
    let LoweredFeature::Probe(i) = &c.observable(i_mid).unwrap().lowered else {
        panic!();
    };
    assert_eq!(i.spec.field, FieldComponent::EdgeCurrent(Axis3D::X));
    assert_eq!((i.spec.size.x, i.scale), (2, 0.5));
    let ez_feature = c.observable(ez).unwrap();
    let LoweredFeature::Probe(e) = &ez_feature.lowered else {
        panic!();
    };
    assert_eq!(e.spec.size, Vector3::new(1, 1, 1));
    let dz = c.grid().spacing.z[e.spec.offset.z as usize];
    assert!((e.scale - 1.0 / dz).abs() < 1e-9 / dz);
    let LoweredFeature::FarField(spec) = &c.observable(ff).unwrap().lowered else {
        panic!();
    };
    let inner = c.grid().map().interior();
    assert_eq!(
        spec.offset,
        (inner.lo + Vector3::new(2, 2, 2)).map(|v| v as u32)
    );

    // Ops are not features; the debugging views name everything by id.
    assert!(c.feature(m.trace).is_none());
    let report = c.report();
    assert!(report.contains("port (driven)"), "{report}");
    assert!(report.contains(&m.scene.describe(m.trace)), "{report}");
    let explain_port = c.explain(port);
    assert!(
        explain_port.contains("setup.lumped_elements["),
        "{explain_port}"
    );
    assert!(explain_port.contains("p1/v"), "{explain_port}");
    let explain_trace = c.explain(m.trace);
    assert!(
        explain_trace.contains("setup.pec_sheets"),
        "{explain_trace}"
    );
    assert!(
        explain_trace.contains("anchors grid lines"),
        "{explain_trace}"
    );
    let gone = em_geom::EntityId::from_raw(999).unwrap();
    assert!(c.explain(gone).contains("not in the scene"));
}

/// The `lumped_load` scenario's hand-indexed Norton port, reproduced from physical coordinates
/// on an equivalent uniform grid.
/// `ec_fdtd_3d::LumpedPortSpec` on the same edges lowers exactly as the compiled port did, so
/// the scene rewrite can move ports into `DiscreteScene` without changing results.
#[test]
fn lumped_port_spec_matches_the_compiled_port() {
    let mut m = microstrip(1.6 * MM, 2.0 * MM, 18.0 * MM, (4.2 * MM, 5.8 * MM));
    let port = m
        .scene
        .add_feature(Port::new("p1", gap(&m, Side::Neg), Axis3D::Z, 50.0));
    let c = CompiledScene::compile(&m.scene, &mesh(), &CompileConfig::default()).unwrap();
    let LoweredFeature::Port {
        edges,
        lumped_index,
        source,
        source_per_amp,
        voltage,
        current,
        ..
    } = &c.port(port).unwrap().lowered
    else {
        panic!("not a port");
    };
    let spec = LumpedPortSpec::new(
        "p1",
        Axis3D::Z,
        edges.offset.map(|v| v as u32),
        edges.size.map(|v| v as u32),
        50.0,
    );
    assert_eq!(spec.resistor(), c.setup.lumped_elements[*lumped_index]);
    assert_eq!(spec.source(), source.clone());
    assert_eq!(1.0 / f64::from(spec.parallel_edges()), *source_per_amp);
    for (new, old) in [
        (spec.voltage_probe(), voltage),
        (spec.current_probe(), current),
    ] {
        assert_eq!(new.spec, old.spec);
        assert_eq!(new.scale, old.scale);
    }
}

#[test]
fn uniform_grid_compile_reproduces_hand_indexed_port() {
    let dx = 0.25 * MM;
    let pml = 6;
    let (gnd_z, h_cells) = (8usize, 4usize);
    let (source_x, y0, w_cells) = (14usize, 18usize, 6usize);
    let at = |i: usize| i as f64 * dx;

    let mut scene = GeometryScene::new();
    let sub = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let ground = scene.add(
        Primitive::sheet_xy(at(gnd_z), (at(pml), at(80 - pml)), (at(pml), at(44 - pml))),
        pec,
    );
    scene.add(
        Primitive::cuboid(
            [at(pml), at(pml), at(gnd_z)],
            [at(80 - pml), at(44 - pml), at(gnd_z + h_cells)],
        ),
        sub,
    );
    let trace = scene.add(
        Primitive::sheet_xy(
            at(gnd_z + h_cells),
            (at(source_x), at(60)),
            (at(y0), at(y0 + w_cells)),
        ),
        pec,
    );
    let port = scene.add_feature(Port::new(
        "port1",
        Locus::new(
            Extent::At(Coord::face(trace, Side::Neg)),
            Extent::Op(trace),
            Extent::Between(
                Coord::face(ground, Side::Pos),
                Coord::face(trace, Side::Neg),
            ),
        ),
        Axis3D::Z,
        50.0,
    ));

    let grid = GradedGrid3D::uniform(
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(dx, dx, dx),
        Vector3::new(80, 44, 24),
        FaceSpec::uniform(pml),
    )
    .unwrap();
    let raster = RasterisedScene::rasterise_onto(
        &scene,
        grid,
        pml_config(FaceSpec::uniform(pml)),
        &RasteriseConfig::default(),
    )
    .unwrap();
    let c = CompiledScene::from_raster(&scene, raster, &CompileConfig::default()).unwrap();

    let LoweredFeature::Port { lumped_index, .. } = c.port(port).unwrap().lowered else {
        panic!();
    };
    let r = &c.setup.lumped_elements[lumped_index];
    assert_eq!(
        r.offset,
        Vector3::new(source_x as u32, y0 as u32, gnd_z as u32)
    );
    assert_eq!(
        r.size,
        Vector3::new(1, (w_cells + 1) as u32, h_cells as u32)
    );
    assert_eq!(c.setup.size, Vector3::new(80, 44, 24));
}

#[test]
fn snapping_that_collapses_a_port_is_reported_by_id() {
    // On a 1 mm uniform grid, a port spanning z = 0.2..0.4 mm rounds both ends to z = 0.
    let mut m = microstrip(MM, 2.0 * MM, 18.0 * MM, (4.0 * MM, 6.0 * MM));
    let port = m.scene.add_feature(Port::new(
        "thin",
        gap(&m, Side::Neg).with(
            Axis3D::Z,
            Extent::Between(Coord::Abs(0.2 * MM), Coord::Abs(0.4 * MM)),
        ),
        Axis3D::Z,
        50.0,
    ));
    let grid = GradedGrid3D::uniform(
        Vector3::new(-4.0 * MM, -4.0 * MM, -4.0 * MM),
        Vector3::new(MM, MM, MM),
        Vector3::new(28, 18, 9),
        FaceSpec::uniform(2),
    )
    .unwrap();
    let raster = RasterisedScene::rasterise_onto(
        &m.scene,
        grid,
        pml_config(FaceSpec::uniform(2)),
        &RasteriseConfig::default(),
    )
    .unwrap();
    let nearest = CompileConfig {
        snap: Snap::Nearest,
        ..CompileConfig::default()
    };
    let err = CompiledScene::from_raster(&m.scene, raster, &nearest)
        .err()
        .unwrap()
        .to_string();
    assert!(err.contains(&port.id().to_string()), "{err}");
    assert!(err.contains("zero length"), "{err}");
}

#[pollster::test]
async fn attached_features_drive_and_measure_a_running_simulation() {
    let mut m = microstrip(1.6 * MM, 2.0 * MM, 18.0 * MM, (4.2 * MM, 5.8 * MM));
    let port = m
        .scene
        .add_feature(Port::new("p1", gap(&m, Side::Neg), Axis3D::Z, 50.0));
    let term = m
        .scene
        .add_feature(Port::new("p2", gap(&m, Side::Pos), Axis3D::Z, 50.0).passive());
    let kick = m.scene.add_feature(Excitation::new(
        "kick",
        gap(&m, Side::Neg).with(Axis3D::X, Extent::At(Coord::Abs(10.0 * MM))),
        Axis3D::Z,
    ));
    let ez = m.scene.add_feature(Observable::field(
        "ez",
        Locus::point(Vector3::new(4.0 * MM, 5.0 * MM, 0.8 * MM)),
        FieldQuantity::Electric(Axis3D::Z),
    ));
    let ff = m.scene.add_feature(Observable::far_field(
        "ff",
        FarFieldSurface::InsetFromBoundary { cells: 2 },
        vec![5e9],
    ));

    let c = CompiledScene::compile(&m.scene, &mesh(), &CompileConfig::default()).unwrap();
    let ctx = gpu_common::tests::get_test_context().await;
    let mut sim = c
        .setup
        .bake_simulation(ctx.stream(Some("compile_attach")))
        .unwrap();
    let attached = c.attach(&mut sim).unwrap();

    let p1 = attached.port(port).unwrap().clone();
    let p2 = attached.port(term).unwrap().clone();
    assert!(p2.source.is_none());
    assert_eq!(attached.sources().len(), 2, "driven port + excitation");
    assert!(attached.excitation(kick).is_some());
    assert!(matches!(
        attached.observable(ff),
        Some(ObservableRuntime::FarField(_))
    ));
    let Some(ObservableRuntime::Probe(ez_probe)) = attached.observable(ez).cloned() else {
        panic!("ez is not a scalar probe");
    };
    assert!(attached.port(term).is_some() && attached.excitation(kick).is_some());

    let probes = attached.probes();
    assert_eq!(probes.len(), 5, "2 ports × (V, I) + ez");
    let src = p1.source.unwrap();
    for n in 0..80 {
        let t = (n as f64 - 20.0) / 6.0;
        sim.update_source(src, p1.source_value((-t * t).exp()))
            .unwrap();
        sim.step();
        sim.sample_probes(&probes).unwrap();
    }
    sim.flush_probes(&probes).unwrap();
    for p in &probes {
        p.read_history().await.unwrap();
    }

    let (v1, i1) = p1.extract_vi_from_history();
    assert_eq!(v1.len(), 80);
    assert!(v1.iter().chain(&i1).all(|x| x.is_finite()));
    assert!(
        v1.iter().any(|v| v.abs() > 1e-6),
        "driven port voltage stays zero"
    );
    assert!(
        i1.iter().any(|i| i.abs() > 1e-9),
        "driven port current stays zero"
    );
    let ez_hist = ez_probe.history();
    assert!(
        ez_hist.iter().any(|(_, e)| e.abs() > 1e-3),
        "no field near the feed"
    );
}
