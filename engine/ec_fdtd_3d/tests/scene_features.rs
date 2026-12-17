//! Sources, probes, ports, and far-field boxes declared on a `DiscreteScene` are registered at
//! bake, looked up on the `Simulation` by the ids the scene returned, and a lumped port behaves
//! as a Norton source with its resistor.

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FieldComponent, LumpedElement, LumpedPortSpec, Material,
    NtffProbeSpec, ProbeSpec, ScaledProbeSpec, Shape, SourceSpec,
};
use gpu_common::{primitives::Axis3D, tests::get_test_context};

fn scene(size: Vector3<usize>) -> DiscreteScene {
    DiscreteScene::uniform(size, Vector3::new(1e-3, 1e-3, 1e-3)).unwrap()
}

#[pollster::test]
async fn gpu_declared_features_register_at_bake_and_resolve_by_id() {
    let ctx = get_test_context().await;
    let mut s = scene(Vector3::new(16, 16, 16));
    s.add_lumped_element(LumpedElement::resistor(
        Axis3D::X,
        Vector3::new(2, 2, 2),
        Vector3::new(1, 1, 1),
        10.0,
    ))
    .unwrap();

    let src = s
        .add_source(SourceSpec::new(
            "src",
            Vector3::new(4, 4, 4),
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();
    let raw = s
        .add_probe(ProbeSpec::point(
            "vz",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(5, 5, 5),
        ))
        .unwrap();
    let scaled = s
        .add_probe(ScaledProbeSpec {
            spec: ProbeSpec::point(
                "ez",
                FieldComponent::Voltage(Axis3D::Z),
                Vector3::new(6, 6, 6),
            ),
            scale: 1e3,
        })
        .unwrap();
    let driven = s
        .add_port(LumpedPortSpec::new(
            "p1",
            Axis3D::Z,
            Vector3::new(8, 8, 6),
            Vector3::new(2, 1, 3),
            50.0,
        ))
        .unwrap();
    let passive = s
        .add_port(
            LumpedPortSpec::new(
                "p2",
                Axis3D::Y,
                Vector3::new(10, 6, 10),
                Vector3::new(1, 2, 1),
                75.0,
            )
            .passive(),
        )
        .unwrap();
    let ff = s
        .add_far_field(NtffProbeSpec::box_region(
            "ff",
            Vector3::new(3, 3, 3),
            Vector3::new(10, 10, 10),
            vec![1e9],
        ))
        .unwrap();
    assert_eq!((raw.index(), scaled.index()), (0, 1));
    assert_eq!((driven.index(), passive.index()), (0, 1));

    // Out-of-grid declarations are rejected up front.
    let bad = LumpedPortSpec::new(
        "bad",
        Axis3D::Z,
        Vector3::new(15, 15, 15),
        Vector3::new(1, 1, 5),
        50.0,
    );
    assert!(s.add_port(bad).is_err());

    let sim = s
        .bake_simulation(ctx.stream(Some("scene_features")))
        .unwrap();

    // One explicit source plus the driven port's; the passive port has none.
    assert_eq!(sim.num_sources(), 2);
    assert_eq!(sim.source(src).unwrap().index(), 0);
    assert_eq!(sim.source_specs()[0].label, "src");
    // Two probes plus V and I per port.
    assert_eq!(sim.num_probes(), 6);
    assert_eq!(sim.num_ntff_probes(), 1);
    assert_eq!(sim.far_field(ff).unwrap().spec().label, "ff");

    let p_raw = sim.probe(raw).unwrap();
    assert_eq!(
        (p_raw.handle.spec().label.as_str(), p_raw.scale),
        ("vz", 1.0)
    );
    assert_eq!(sim.probe(scaled).unwrap().scale, 1e3);

    // Port resistors are baked after the explicit lumped elements.
    let lumped = sim.lumped_elements();
    assert_eq!(lumped.len(), 3);
    assert_eq!(lumped[1], s.ports[0].resistor());
    assert_eq!(lumped[2], s.ports[1].resistor());

    let p1 = sim.port(driven).unwrap();
    let p1_src = p1.source.expect("driven port has a source");
    assert_eq!(sim.source_specs()[p1_src.index()].label, "p1/source");
    // 2 × 1 edges in parallel, 3 in series.
    assert_eq!(p1.source_per_amp, 0.5);
    assert_eq!(p1.voltage.scale, 3.0);
    let i_spec = p1.current.handle.spec();
    assert_eq!(i_spec.field, FieldComponent::EdgeCurrent(Axis3D::Z));
    assert_eq!(
        (i_spec.offset, i_spec.size),
        (Vector3::new(8, 8, 7), Vector3::new(2, 1, 1))
    );

    let p2 = sim.port(passive).unwrap();
    assert!(p2.source.is_none());
    assert_eq!(p2.impedance_ohms, 75.0);
}

/// A driven 50 Ω port loaded by 50 Ω on the same edges settles at half its open-circuit
/// voltage, read through the port's scaled voltage probe (two edges in series, two in parallel).
#[pollster::test]
async fn gpu_driven_port_divides_against_a_matched_load() {
    let ctx = get_test_context().await;
    let mut s = scene(Vector3::new(8, 8, 8));
    // Suppress the field's inductive paths so only the lumped circuit remains.
    s.mu_r.fill(1e12);
    let offset = Vector3::new(3, 3, 3);
    let size = Vector3::new(2, 1, 2);
    s.add_lumped_element(LumpedElement::resistor(Axis3D::Z, offset, size, 50.0))
        .unwrap();
    let port = s
        .add_port(LumpedPortSpec::new("p", Axis3D::Z, offset, size, 50.0))
        .unwrap();

    let mut sim = s.bake_simulation(ctx.stream(Some("port_divider"))).unwrap();
    let p = sim.port(port).unwrap().clone();
    let v_open = 2.0;
    sim.update_source(p.source.unwrap(), p.source_value(v_open))
        .unwrap();
    for _ in 0..300 {
        sim.step();
        drop(sim.sample_probe(&p.voltage.handle).unwrap());
        drop(sim.sample_probe(&p.current.handle).unwrap());
    }
    let _ = sim
        .flush_probes(&[&p.voltage.handle, &p.current.handle])
        .unwrap();
    p.voltage.handle.read_history().await.unwrap();
    p.current.handle.read_history().await.unwrap();

    let (v, _) = p.extract_vi_from_history();
    assert_eq!(v.len(), 300);
    let v_ss = *v.last().unwrap();
    assert!(
        (v_ss - 0.5 * v_open).abs() < 1e-3 * v_open,
        "port voltage {v_ss} V, expected {}",
        0.5 * v_open
    );
}

#[test]
fn features_are_found_by_kind_and_label() {
    let mut scene = ContinuousScene::new();
    let cell = || Aabb::cuboid([0.0; 3], [1e-3; 3]);
    let shape = scene.add(Material::pec(), Shape::cuboid([0.0; 3], [1e-3; 3]));
    let source = scene.add_source(cell(), Axis3D::Z);
    let _unlabelled = scene.add_source(cell(), Axis3D::Z);
    scene.label(shape, "feed");
    scene.label(source, "feed");

    assert_eq!(scene.find_shape("feed").unwrap(), shape);
    assert_eq!(scene.find_source("feed").unwrap(), source);
    let missing = scene.find_port("feed").unwrap_err().to_string();
    assert!(missing.contains("no port is labelled 'feed'"), "{missing}");
}
