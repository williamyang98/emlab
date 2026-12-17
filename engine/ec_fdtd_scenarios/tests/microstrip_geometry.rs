//! The microstrip declared in metres meshes into the parts it names, and its `LinePort`s lower
//! to exactly the V and I probes `MicrostripPortSpec` builds from the same grid's indices.

use ec_fdtd_3d::{MeshGrid, probes::MicrostripPortSpec};
use ec_fdtd_scenarios::cases::microstrip_z0::MicrostripSpec;
use gpu_common::primitives::Axis3D;

fn presets() -> Vec<MicrostripSpec> {
    vec![
        MicrostripSpec::fr4_low_z_33ohm(),
        MicrostripSpec::fr4_standard_50ohm(),
        MicrostripSpec::fr4_high_z_80ohm(),
        MicrostripSpec::rogers_50ohm_fine_scale(),
        MicrostripSpec::air_microstrip_coarse_scale(),
        MicrostripSpec::pec_sheet_50ohm_fr4(),
        MicrostripSpec::pec_sheet_high_z_85ohm_fr4(),
        // An odd trace width, so the trace is not centred on a whole cell.
        MicrostripSpec::volumetric("w=5", 1.0e-3, 0.6e-3, 4.4, 0.2e-3),
    ]
}

/// The port at `x_m` written by hand from the grid's line indices, as scenarios did before
/// ports were declared on the scene.
fn hand_indexed_port(
    spec: &MicrostripSpec,
    grid: &MeshGrid,
    label: &str,
    x_m: f64,
) -> MicrostripPortSpec {
    let line = |axis, at: f64| {
        let (i, err) = grid.nearest_line(axis, at);
        assert!(err.abs() < 1e-12, "{at} is not on a {axis:?} line");
        i
    };
    let (y0, y1) = (spec.side_margin_m, spec.side_margin_m + spec.trace_width_m);
    let (h, top) = (
        spec.substrate_height_m,
        spec.substrate_height_m + spec.metal_thickness_m,
    );
    let mut p = MicrostripPortSpec::new(
        label,
        line(Axis3D::X, x_m),
        line(Axis3D::Y, y0)..line(Axis3D::Y, y1),
        line(Axis3D::Z, 0.0)..line(Axis3D::Z, h),
        line(Axis3D::Z, top),
    );
    p.loop_margin_y = line(Axis3D::Y, y0) - line(Axis3D::Y, y0 - spec.loop_margin_across_m);
    p.loop_margin_z = line(Axis3D::Z, top + spec.loop_margin_above_m) - line(Axis3D::Z, top);
    p
}

#[test]
fn meshed_microstrip_traces_its_parts() {
    let spec = MicrostripSpec::pec_sheet_50ohm_fr4();
    let (geom, discrete, report) = spec.compile().unwrap();
    let trace = report.trace(geom.trace).unwrap();
    assert!(trace.name.ends_with("\"trace\""), "{trace}");
    assert_eq!(trace.elements.len(), 1, "{trace}");
    assert_eq!(discrete.pec_sheets.len(), 2);
    let launch = report.trace(geom.launch).unwrap();
    assert!(launch.to_string().contains("launch_bottom"), "{launch}");
    assert!(report.trace(geom.substrate).unwrap().owned_cells > 0);
    // The board runs through the x PML: the trace sheet spans the whole grid in x.
    assert!(
        discrete
            .pec_sheets
            .iter()
            .all(|s| s.u_range == (0..report.grid.size.x))
    );
}

/// On the graded mesh, each scene `LinePort` lowers to exactly the probes a hand-indexed
/// `MicrostripPortSpec` builds at the same plane, for every preset (PEC-sheet and volumetric).
#[test]
fn scene_line_ports_match_microstrip_port_specs() {
    for spec in presets() {
        // The hand-indexed port needs grid lines on the trace's edges: with the thirds rule on,
        // a 2D PEC trace's edges get straddling cells instead (PIT-007).
        let geom = spec.geometry().unwrap();
        let (d, report) = spec
            .mesher()
            .thirds_rule(false)
            .mesh(&geom.scene)
            .unwrap();
        for ((id, label), x) in geom
            .ports
            .iter()
            .zip(["port1", "port2"])
            .zip(spec.port_x_m())
        {
            let want = hand_indexed_port(&spec, &report.grid, label, x);
            let got = &d.line_ports[id.index()];
            let (v, i) = want.build_probe_specs(d.size).unwrap();
            assert_eq!(got.plane_index, want.x_index, "{}", spec.label);
            assert_eq!(got.voltage, v, "voltage probe for {}", spec.label);
            assert_eq!(got.current, i, "current probe for {}", spec.label);
        }
    }
}

/// Baked and driven, a scene line port records exactly the `(V, I)` history of the
/// hand-indexed `MicrostripPortSpec` registered at the same plane.
#[pollster::test]
async fn gpu_scene_line_port_records_what_microstrip_port_spec_records() {
    let ctx = gpu_common::tests::get_test_context().await;
    let spec = MicrostripSpec::fr4_standard_50ohm();
    let (geom, d, report) = spec.compile().unwrap();
    let mut sim = d.bake_simulation(ctx.stream(Some("line_port"))).unwrap();
    let scene_port = sim
        .line_port(geom.ports[0])
        .expect("registered at bake")
        .clone();
    let old = hand_indexed_port(&spec, &report.grid, "port1_old", spec.port_x_m()[0]);
    let old_port = sim.add_probe(old).unwrap();
    let src = sim.source(geom.launch).unwrap();

    let steps = 150;
    let probes: Vec<_> = scene_port
        .handles()
        .into_iter()
        .chain(old_port.handles())
        .cloned()
        .collect();
    let refs: Vec<_> = probes.iter().collect();
    for n in 0..steps {
        let t = (n as f32 - 40.0) / 12.0;
        sim.update_source(src, (-t * t).exp()).unwrap();
        sim.step();
        drop(sim.sample_probes(&refs).unwrap());
    }
    drop(sim.flush_probes(&refs).unwrap());
    let (v_new, i_new) = scene_port.read_vi().await.unwrap();
    let (v_old, i_old) = old_port.read_vi().await.unwrap();

    assert_eq!(v_new.len(), steps);
    assert!(
        v_new.iter().any(|&v| v.abs() > 0.0),
        "the launch must reach the port"
    );
    assert!(i_new.iter().any(|&i| i.abs() > 0.0));
    assert_eq!(v_new, v_old);
    assert_eq!(i_new, i_old);
}
