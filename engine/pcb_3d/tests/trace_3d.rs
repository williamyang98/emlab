//! The board that [`Trace3dScene`] makes for a 3D simulation, and where its ports are. How close the profile is to 3D
//! is checked by `board_scenarios`.

use std::{path::PathBuf, sync::Arc};

use pcb_3d::{Trace3dConfig, Trace3dScene};
use pcb_features::{TraceConfig, TraceSetup};
use pcb_impedance::{CrossSectionConfig, TraceAnalysis, TracePlan, TraceProfileResults};
use pcb_import::{BadFiles, CopperFeature, FeatureRole, PcbBoard, load_gerber_dir};

fn olimex() -> PcbBoard {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    load_gerber_dir(&dir, None, BadFiles::Reject).unwrap()
}

fn profile(board: &PcbBoard, setup: &TraceSetup) -> TraceProfileResults {
    TraceAnalysis::new(TracePlan::new(Arc::new(board.clone()), setup, &CrossSectionConfig::default()).unwrap()).run().unwrap()
}

#[test]
fn a_port_is_on_bare_trace_beside_ground() {
    let board = olimex();
    let config = TraceConfig::default();
    let setup = TraceSetup::differential(&board, "/TD+", "/TD-", &config).unwrap();
    // It starts at a through-hole pin of the jack, where no plane is
    let why = setup.ports(&board).unwrap_err().to_string();
    assert!(why.contains("no ground") && why.contains("port 1"), "{why}");

    let fitted = setup.clone().between_ports(&board).unwrap();
    let [from, to] = fitted.config.range_m.unwrap();
    let whole_m = setup.paths[0].total_planar_length_m;
    // The planes begin 7.2 mm from the jack, and at the chip the traces run along the edge of one
    assert!((7.3e-3..8.0e-3).contains(&from) && (18.5e-3..whole_m - 1.0e-3).contains(&to), "{from} {to}");
    let length_m = fitted.paths[0].total_planar_length_m;
    assert!((length_m - (to - from)).abs() < 1e-9);
    let ports = fitted.ports(&board).unwrap();
    let names = ports.clone().map(|port| {
        [port.layer, port.reference_layer].map(|row| board.layer_by_row(row).unwrap().name.clone())
    });
    // A via takes it to the top
    assert_eq!(names, [["B.Cu", "L3"], ["F.Cu", "L2"]]);
    for port in &ports {
        let [p, n] = [port.leads[0].position_m, port.leads[1].position_m];
        let across = [p[0] - n[0], p[1] - n[1]];
        let along = across[0] * port.direction[0] + across[1] * port.direction[1];
        // Level about their mean direction, and at port 2 they are 45 degrees apart
        let off_square_deg = (along / across[0].hypot(across[1])).asin().to_degrees().abs();
        assert!(off_square_deg < 23.0, "{off_square_deg} {port:?}");
    }

    // The profile covers the same stretch, except for what is inside the antipad of the via
    let profile = profile(&board, &fitted);
    let traces_m: f64 = profile.samples.iter().map(|cut| cut.length_m).sum();
    assert!((length_m - traces_m - 0.75e-3).abs() < 0.25e-3, "{traces_m} {length_m}");
    assert!(profile.caveats.iter().any(|caveat| caveat.starts_with("Only ")), "{:?}", profile.caveats);

    // The magnetics have no plane below, and what follows is too short
    let short = TraceSetup::differential(&board, "/RD+", "/RD-", &config).unwrap().between_ports(&board);
    assert!(short.unwrap_err().to_string().contains("no place for a port"));
    let outside = TraceConfig { range_m: Some([0.0, 1.0]), ..config };
    let why = TraceSetup::single_ended(&board, "/TD+", &outside).unwrap_err().to_string();
    assert!(why.contains("isn't on the trace"), "{why}");
}

/// The 3D board has the traces of the setup without their branches, and only neighbours that are close.
#[test]
fn the_simulated_board_has_what_the_profile_has() {
    let board = olimex();
    let vias_of_pair = |branches: bool| {
        let config = TraceConfig { branches, ..Default::default() };
        let setup = TraceSetup::differential(&board, "/D+", "/D-", &config).unwrap();
        let setup = setup.between_ports(&board).unwrap();
        let scene = Trace3dScene::new(&board, &setup, &Trace3dConfig::default()).unwrap().built.scene;
        let bounds = scene.bounds().unwrap();
        assert!(bounds.min.x.abs() < 1e-9 && bounds.min.y.abs() < 1e-9, "nothing reaches out of the crop");
        let is_via = |id| {
            scene.meta(id).is_some_and(|meta| {
                meta.role == ec_fdtd_3d::ShapeRole::Via && meta.net.as_deref().is_some_and(|net| net.starts_with("/D"))
            })
        };
        let nets = scene.net_names();
        assert!(nets.iter().any(|net| net == "GND") && nets.len() < board.net_names().len(), "{nets:?}");
        (scene.shape_ids().filter(|&id| is_via(id)).count(), scene.shapes().len())
    };
    let (modelled, as_built) = (vias_of_pair(false), vias_of_pair(true));
    assert_eq!(modelled.0, 2);
    assert!(as_built.0 >= 2 && as_built.1 > modelled.1, "{modelled:?} {as_built:?}");
}

/// Also as built, the path ends at its ports. Else each port would drive a second line behind it.
#[test]
fn no_trace_goes_on_behind_a_port() {
    let board = olimex();
    for branches in [false, true] {
        let config = TraceConfig { branches, ..Default::default() };
        let setup = TraceSetup::differential(&board, "/TD+", "/TD-", &config).unwrap();
        let setup = setup.between_ports(&board).unwrap();
        let [port, _] = setup.ports(&board).unwrap();
        let built = Trace3dScene::new(&board, &setup, &Trace3dConfig::default()).unwrap().built;
        let is_copper = |along_m: f64| {
            let lead = port.leads[0].position_m;
            let [x, y] = [0, 1].map(|i| lead[i] + along_m * port.direction[i] - built.origin_xy_m[i]);
            built.scene.shapes().any(|(id, op)| {
                let is_there = built.scene.meta(id).is_some_and(|meta| {
                    meta.net.as_deref() == Some("/TD+") && meta.layer.as_deref() == Some("B.Cu")
                });
                let bounds = op.shape().aabb();
                let mut p = bounds.min;
                (p.x, p.y, p.z) = (x, y, 0.5 * (bounds.min.z + bounds.max.z));
                is_there && op.shape().contains_volume(p)
            })
        };
        assert!(is_copper(0.2e-3) && !is_copper(-0.2e-3), "with branches: {branches}");
    }
}

/// A pad past a port isn't on what is tested, but would load it from close by. A branch between the ports stays, and one past
/// them doesn't make the simulated board larger.
#[test]
fn only_pads_and_branches_between_the_ports_stay() {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.drills.clear();
    let line = |a: [f64; 2], b: [f64; 2]| CopperFeature::trace_segment(a, b, 0.3e-3, "SIG1");
    let pad = |x: f64, y: f64| CopperFeature {
        role: FeatureRole::Pad,
        ..CopperFeature::rect_pour([x - 0.4e-3, y - 0.3e-3], [x + 0.4e-3, y + 0.3e-3], "SIG1")
    };
    for layer in &mut board.layers {
        layer.features = match layer.stackup_row {
            0 => vec![
                line([0.0, 0.0], [20.0e-3, 0.0]),
                line([10.0e-3, 0.0], [10.0e-3, 2.0e-3]),
                line([19.0e-3, 0.0], [19.0e-3, 12.0e-3]),
                pad(0.0, 0.0),
                pad(4.4e-3, 0.0),
                pad(10.0e-3, 2.0e-3),
                pad(19.0e-3, 12.0e-3),
                pad(20.0e-3, 0.0),
            ],
            2 => vec![CopperFeature::rect_pour([-9.0e-3; 2], [30.0e-3; 2], "GND")],
            _ => Vec::new(),
        };
    }
    let config = TraceConfig { range_m: Some([5.0e-3, 14.0e-3]), ..Default::default() };
    let setup = TraceSetup::single_ended(&board, "SIG1", &config).unwrap();
    let built = Trace3dScene::new(&board, &setup, &Trace3dConfig::default()).unwrap().built;
    let is_signal = |id| built.scene.meta(id).is_some_and(|meta| meta.net.as_deref() == Some("SIG1"));
    let mut right_ends: Vec<f64> = built
        .scene
        .shapes()
        .filter(|(id, _)| is_signal(*id))
        .map(|(_, op)| ((op.shape().aabb().max.x + built.origin_xy_m[0]) * 1e5).round() / 1e2)
        .collect();
    right_ends.sort_by(f64::total_cmp);
    // The trace up to the branch, the branch, its pad, and the trace from there to port 2. All have round ends
    assert_eq!(right_ends, [10.15, 10.15, 10.4, 14.15]);
    assert!(built.size_m[1] < 11.0e-3, "{:?}", built.size_m);
}
