//! Pure-CPU meshing tests and GPU end-to-end tests for `transmission_line_3d`:
//! microstrip, symmetric/offset stripline, differential pair, and GCPW with stitching vias. How close lines are to the
//! formulas is checked by `ec_fdtd_scenarios`.

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, MaterialKind, MeshReport, PulsedRun as _, pulsed_run::run_to_completion};
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use pcb_stackup::{PcbStackup, StackupLayer};
use rf_math::LineLoss;
use transmission_line_3d::{
    Broadside, CoplanarGuard, CoupledExcitationMode, GuardStitchingVias, HatchAngle, Line3d, LineConfig, LinePreset,
    LineResultKind, LineTopology, PlaneHatch, TransmissionLineResults, TransmissionLineSimulation,
    simulate_transmission_line,
};

fn sheet_has_pec_at(report: &MeshReport, z_m: f64, x_m: f64, y_m: f64) -> bool {
    let (z_line, _) = report.grid.nearest_line(Axis3D::Z, z_m);
    let Some(plane) = report
        .sheet_planes
        .iter()
        .find(|s| s.normal == Axis3D::Z && s.plane_index == z_line)
    else {
        return false;
    };
    let cell = report
        .grid
        .cell_at(Vector3::new(x_m, y_m, z_m))
        .expect("point inside grid");
    plane.get(cell.x, cell.y).is_some()
}

fn is_conductor_at(
    scene: &ec_fdtd_3d::ContinuousScene,
    discrete: &ec_fdtd_3d::DiscreteScene,
    report: &MeshReport,
    x_m: f64,
    y_m: f64,
    z_m: f64,
) -> bool {
    if sheet_has_pec_at(report, z_m, x_m, y_m) {
        return true;
    }
    let cell = report
        .grid
        .cell_at(Vector3::new(x_m, y_m, z_m))
        .expect("point inside grid");
    if discrete.sigma_k[[cell.z, cell.y, cell.x]] > 1e5 {
        return true;
    }
    report.cell_composition(cell).into_iter().any(|(mat_id, frac)| {
        frac > 0.5
            && scene
                .material(mat_id)
                .is_some_and(|m| matches!(m.kind, MaterialKind::Pec))
    })
}

#[test]
fn config_validation_rejects_invalid_stackups_topologies_and_guards() {
    // Out-of-bounds signal_layer_index
    let mut bad = Line3d(LineConfig::microstrip_50ohm_fr4());
    bad.signal_layer_index = 99;
    assert!(bad.validate().is_err());

    // signal_layer_index pointing to a dielectric layer instead of a signal layer
    let mut bad_idx = Line3d(LineConfig::microstrip_50ohm_fr4());
    bad_idx.signal_layer_index = 1;
    assert!(bad_idx.validate().is_err());

    // Missing lower ground plane
    let mut no_gnd = Line3d(LineConfig::microstrip_50ohm_fr4());
    no_gnd.stackup.layers.pop();
    assert!(no_gnd.validate().is_err());

    // Missing dielectric between signal and ground plane (shorted directly together)
    let mut no_diel = Line3d(LineConfig::microstrip_50ohm_fr4());
    no_diel.stackup.layers = vec![
        StackupLayer::signal("Signal", 0.0),
        StackupLayer::plane("GND", 0.0),
    ];
    no_diel.signal_layer_index = 0;
    assert!(no_diel.validate().is_err());

    // Invalid dielectric epsilon_r < 1.0
    let mut bad_er = Line3d(LineConfig::microstrip_50ohm_fr4());
    bad_er.stackup = PcbStackup::microstrip_2layer(0.8e-3, 0.5, 0.0, None);
    assert!(bad_er.validate().is_err());

    // Non-positive trace width / differential gap / f_max_hz / resolution
    let mut bad_w = Line3d(LineConfig::microstrip_50ohm_fr4());
    bad_w.topology = LineTopology::SingleEnded { width_m: 0.0 };
    assert!(bad_w.validate().is_err());

    let mut bad_gap = Line3d(LineConfig::diff_microstrip_100ohm_fr4());
    if let LineTopology::DifferentialPair { gap_m, .. } = &mut bad_gap.topology {
        *gap_m = -0.1e-3;
    }
    assert!(bad_gap.validate().is_err());

    let mut bad_fmax = Line3d(LineConfig::microstrip_50ohm_fr4());
    bad_fmax.settings_3d.f_max_hz = Some(0.0);
    assert!(bad_fmax.validate().is_err());

    let mut bad_res = Line3d(LineConfig::microstrip_50ohm_fr4());
    bad_res.settings_3d.resolution_m = -1e-4;
    assert!(bad_res.validate().is_err());

    // Coplanar guard invalid gap & width
    let mut bad_guard_gap = Line3d(LineConfig::gcpw_50ohm_fr4());
    bad_guard_gap.coplanar_guard.as_mut().unwrap().gap_m = 0.0;
    assert!(bad_guard_gap.validate().is_err());

    let mut bad_guard_w = Line3d(LineConfig::gcpw_50ohm_fr4());
    bad_guard_w.coplanar_guard.as_mut().unwrap().guard_width_m = Some(-0.5e-3);
    assert!(bad_guard_w.validate().is_err());

    // Guard stitching via radius >= inset_from_edge (overflows into signal gap)
    let mut via_overflow_gap = Line3d(LineConfig::gcpw_50ohm_fr4());
    via_overflow_gap.coplanar_guard = Some(CoplanarGuard {
        gap_m: 0.4e-3,
        guard_width_m: Some(1.5e-3),
        stitching: Some(GuardStitchingVias {
            pitch_m: 1.5e-3,
            via_radius_m: 0.4e-3,
            inset_from_edge_m: 0.35e-3,
        }),
    });
    assert!(via_overflow_gap.validate().is_err());

    // Guard stitching vias overlapping along X (pitch <= 2 * via_radius)
    let mut via_overlap_x = Line3d(LineConfig::gcpw_50ohm_fr4());
    via_overlap_x.coplanar_guard = Some(CoplanarGuard {
        gap_m: 0.4e-3,
        guard_width_m: Some(1.5e-3),
        stitching: Some(GuardStitchingVias {
            pitch_m: 0.3e-3,
            via_radius_m: 0.2e-3,
            inset_from_edge_m: 0.5e-3,
        }),
    });
    assert!(via_overlap_x.validate().is_err());

    // Guard stitching via overflowing outer guard_width_m
    let mut via_overflow_outer = Line3d(LineConfig::gcpw_50ohm_fr4());
    via_overflow_outer.coplanar_guard = Some(CoplanarGuard {
        gap_m: 0.4e-3,
        guard_width_m: Some(0.6e-3),
        stitching: Some(GuardStitchingVias {
            pitch_m: 1.5e-3,
            via_radius_m: 0.15e-3,
            inset_from_edge_m: 0.55e-3,
        }),
    });
    assert!(via_overflow_outer.validate().is_err());
}

/// The effective permittivity used to rise with finer cells, up to more than that of the board: they moved
/// the first port closer to the launch and raised the frequency.
#[pollster::test]
async fn gpu_finer_cells_measure_the_same_line() {
    let ctx = get_test_context().await;
    let mut eps_eff = Vec::new();
    for resolution_m in [0.2e-3, 0.1e-3] {
        let mut config = Line3d(LineConfig::microstrip_50ohm_fr4());
        config.settings_3d.resolution_m = resolution_m;
        let results = simulate_transmission_line(&ctx, &config).await.unwrap();
        let LineResultKind::SingleEnded(line) = &results.kind else {
            unreachable!("a single trace")
        };
        eps_eff.push(line.median_eps_eff.unwrap());
    }
    assert!((eps_eff[1] / eps_eff[0] - 1.0).abs() < 0.03, "{eps_eff:?}");
}

/// The ports measure from the plane below. In the middle between two planes, it doesn't matter which one is hatched, so
/// it shows whether they find copper there.
#[pollster::test]
async fn gpu_ports_measure_the_same_from_a_hatched_plane_as_from_a_solid_one() {
    let ctx = get_test_context().await;
    let mut solid = Line3d(LineConfig::from_preset(LinePreset::StriplineSingle));
    solid.settings_3d.resolution_m = 0.05e-3;
    solid.stackup.set_loss_tangent(None);
    let z0 = async |line: &Line3d| {
        let mode = simulate_transmission_line(&ctx, line).await.unwrap().modes().single.unwrap();
        // All of the field is in the same material, up to what goes through the openings
        assert!((mode.eps_eff / 4.4 - 1.0).abs() < 0.03, "{mode:?}");
        mode.z0_ohms
    };
    let of_solid = z0(&solid).await;
    // Over a crossing, and where the ports have to move the most
    for shift_m in [0.0, 0.28e-3] {
        let hatch = Some(PlaneHatch { bar_m: 0.2e-3, gap_m: 0.6e-3, angle: HatchAngle::Diagonal, shift_m });
        let [mut below, mut above] = [solid.clone(), solid.clone()];
        (below.hatch_below, above.hatch_above) = (hatch, hatch);
        let (below, above) = (z0(&below).await, z0(&above).await);
        assert!((below / above - 1.0).abs() < 0.02, "{below:.2} and {above:.2}");
        assert!(below > 1.02 * of_solid && below < 1.10 * of_solid, "{below:.2}, solid {of_solid:.2}");
    }
}

#[test]
fn the_board_and_not_the_cells_sets_the_band_and_the_launch() {
    let presets = [
        Line3d(LineConfig::microstrip_50ohm_fr4()),
        Line3d(LineConfig::diff_microstrip_100ohm_fr4()),
        Line3d(LineConfig::stripline_50ohm_fr4()),
        Line3d(LineConfig::gcpw_50ohm_fr4()),
        Line3d(LineConfig::four_layer_microstrip_50ohm()),
    ];
    for preset in presets {
        let mut finer = preset.clone();
        finer.settings_3d.resolution_m *= 0.25;
        let (fine_run, run) = (finer.run_settings(), preset.run_settings());
        assert_eq!(fine_run.f_max_hz, run.f_max_hz, "{}", preset.label);
        assert_eq!(fine_run.port1_from_launch_m, run.port1_from_launch_m, "{}", preset.label);
        assert!(fine_run.side_margin_m < run.side_margin_m, "{}", preset.label);
    }
    // Cells that are too big for the band lower it
    let mut coarse = Line3d(LineConfig::microstrip_50ohm_fr4());
    let run = coarse.run_settings();
    coarse.settings_3d.resolution_m *= 5.0;
    assert!(coarse.run_settings().f_max_hz < run.f_max_hz);

    // Fixed values stay, until they may follow again
    run.fix_in(&mut coarse.settings_3d);
    assert_eq!(coarse.run_settings(), run);

    // Setting a value to what it already was doesn't change the run
    let follows = Line3d(LineConfig::microstrip_50ohm_fr4());
    let mut fixed = follows.clone();
    run.fix_in(&mut fixed.settings_3d);
    fixed.settings_2d.max_ratio = 1.1;
    assert!(fixed != follows && fixed.runs_like(&follows));
    fixed.settings_3d.side_margin_m = Some(2.0 * run.side_margin_m);
    assert!(!fixed.runs_like(&follows));

    coarse.settings_3d.follow_board();
    assert!(coarse.run_settings().f_max_hz < run.f_max_hz);
}

#[test]
fn lines_that_3d_cannot_do_are_refused() {
    let error = |line: LineConfig| Line3d(line).validate().unwrap_err();
    let broadside = LineConfig::from_preset(LinePreset::StriplineBroadsidePair);
    Line3d(broadside.clone()).validate().unwrap();
    let shifted = LineConfig { broadside: Some(Broadside { offset_m: 0.1e-3 }), ..broadside.clone() };
    assert!(error(shifted).contains("right above each other"));
    assert!(error(LineConfig::from_preset(LinePreset::StriplineBroadsideMirroredPair)).contains("mirrored"));

    // The upper trace gets further from its plane than the lower one
    let mut uneven = broadside;
    uneven.stackup.layers[1].thickness_m *= 2.0;
    assert!(error(uneven).contains("the same layers"));

    let mut no_ground = LineConfig::from_preset(LinePreset::MicrostripBroadsidePair);
    no_ground.settings_3d.excitation = CoupledExcitationMode::EvenCommon;
    assert!(error(no_ground).contains("no common mode"));
}

#[test]
fn broadside_traces_get_ports_from_one_to_the_other() {
    for (preset, ports, sources) in [
        (LinePreset::MicrostripBroadsidePair, 2, vec!["launch_between"]),
        (LinePreset::StriplineBroadsidePair, 4, vec!["launch_between", "launch_a_top", "launch_b_bottom"]),
        (LinePreset::MicrostripBroadsideCoplanarPair, 4, vec!["launch_between", "launch_a_left", "launch_b_right"]),
        (LinePreset::StriplineBroadsideCoplanarPair, 4, vec!["launch_between", "launch_a_top", "launch_b_bottom"]),
    ] {
        let line = Line3d(LineConfig::from_preset(preset));
        let (scene, discrete, report) = line.mesh().unwrap();
        assert_eq!(discrete.line_ports.len(), ports, "{preset:?}");
        for label in sources {
            scene.find_source(label).unwrap();
        }

        // The voltage is measured over all of the board between the traces and nothing else, or over the gap to the guard
        let [upper, lower] = line.signal_layers().unwrap().try_into().unwrap();
        let spans = line.levels().unwrap().layer_spans;
        let height = |z: f64| report.grid.nearest_line(Axis3D::Z, z).0 as u32;
        let port = &discrete.line_ports[scene.find_line_port("port1_a").unwrap().index()];
        let (bottom, top) = (height(spans[lower].1), height(spans[upper].0));
        if preset == LinePreset::MicrostripBroadsideCoplanarPair {
            assert!(port.voltage.offset.z >= top && port.voltage.size.z == 1, "{:?}", port.voltage);
            let gap = line.coplanar_guard.unwrap().gap_m;
            let (from, to) = (port.voltage.offset.y as usize, (port.voltage.offset.y + port.voltage.size.y) as usize);
            assert!(report.grid.lines.y[to] - report.grid.lines.y[from] >= gap);
        } else {
            assert_eq!((port.voltage.offset.z, port.voltage.size.z), (bottom, top - bottom), "{preset:?}");
        }

        // The lower trace is widest at the board, like the upper one
        let y = |id| {
            let bounds = scene.op(scene.find_shape(id).unwrap()).unwrap().shape().aabb();
            (bounds.min.y, bounds.max.y)
        };
        assert_eq!(y("trace_a"), y("trace_b"));
        let copper_at = |z: f64| {
            let row = report.grid.lines.y.iter().zip(&report.grid.spacing.y);
            let x_m = line.port_x_m()[0];
            let (y0, y1) = y("trace_a");
            row.map(|(&line, &width)| line + 0.5 * width)
                .filter(|m| (y0 - 0.1e-3..y1 + 0.1e-3).contains(m))
                .filter(|&y_m| is_conductor_at(&scene, &discrete, &report, x_m, y_m, z))
                .count()
        };
        let (t, inside) = (line.signal_thickness_m(), 3e-6);
        assert!(t > 0.03e-3);
        assert_eq!(copper_at(spans[lower].1 - inside), copper_at(spans[upper].0 + inside), "{preset:?}");
        assert!(copper_at(spans[lower].0 + inside) < copper_at(spans[lower].1 - inside), "{preset:?}");
    }
}

#[test]
fn etched_copper_is_cut_along_its_slope() {
    let line = Line3d(LineConfig::from_preset(LinePreset::MicrostripCoplanarDifferential));
    let lean_m = line.side_lean_m();
    assert!(lean_m > 5e-6);
    let (_, discrete, report) = line.mesh().unwrap();
    let signal = line.levels().unwrap().signal;
    let (traces, _) = line.signal_y_spans();
    let copper: Vec<_> = traces.into_iter().chain(line.guard_y_spans().unwrap()).collect();
    let grid = &report.grid;
    let x = grid.nearest_line(Axis3D::X, line.port_x_m()[0]).0;
    let top = grid.nearest_line(Axis3D::Z, signal.1).0;
    let shape = Axis3D::Y.edge_shape(grid.size);
    let mut cut = 0;
    for y in 0..grid.size.y {
        let (start, width) = (grid.lines.y[y], grid.spacing.y[y]);
        let inside_m = |lean: f64| -> f64 {
            copper.iter().map(|(a, b)| ((start + width).min(b - lean) - start.max(a + lean)).max(0.0)).sum()
        };
        let index = ((top * shape.y + y) * shape.x + x) as u32;
        if let Some(free) = discrete.cut_copper.free_edge(Axis3D::Y, index) {
            let expected = 1.0 - inside_m(lean_m) / width;
            assert!((f64::from(free) - expected).abs() < 0.01, "at {start}: {free}, not {expected}");
            cut += usize::from(free > 0.0 && free < 1.0);
        }
    }
    // Both sides of both traces, and the sides of the guards towards them and away from them
    assert_eq!(cut, 8);
}

/// The εr of the cell at `(y, z)`, halfway between the ports.
fn epsilon_r_at(line: &Line3d, discrete: &DiscreteScene, report: &MeshReport, (y, z): (f64, f64)) -> f32 {
    let x = 0.5 * (line.port_x_m()[0] + line.port_x_m()[1]);
    let cell = report.grid.cell_at(Vector3::new(x, y, z)).unwrap();
    discrete.epsilon_r[[cell.z, cell.y, cell.x]]
}

#[test]
fn resin_and_solder_mask_flow_round_the_copper() {
    // Between the traces of a stripline pair, halfway up the copper
    let buried = Line3d(LineConfig::from_preset(LinePreset::StriplineDifferential));
    let (_, discrete, report) = buried.mesh().unwrap();
    let (traces, _) = buried.signal_y_spans();
    let signal = buried.levels().unwrap().signal;
    let beside = (0.5 * (traces[0].1 + traces[1].0), 0.5 * (signal.0 + signal.1));
    assert!((epsilon_r_at(&buried, &discrete, &report, beside) - 4.4).abs() < 0.01);

    // Solder mask is as thick over the trace as on the board beside it, with air above it there
    let masked = Line3d(LineConfig::from_preset(LinePreset::MicrostripSingle));
    let (_, discrete, report) = masked.mesh().unwrap();
    let (traces, _) = masked.signal_y_spans();
    let (y0, y1) = traces[0];
    let signal = masked.levels().unwrap().signal;
    let mask_m = masked.stackup.layers[0].thickness_m;
    let epsilon_r = |y: f64, z: f64| epsilon_r_at(&masked, &discrete, &report, (y, z));
    let on_board_m = signal.0 + 0.5 * mask_m;
    for (y, z) in [(y1 + 8.0 * mask_m, on_board_m), (y1 + 0.5 * mask_m, on_board_m)] {
        assert!((epsilon_r(y, z) - 3.5).abs() < 0.01, "{}", epsilon_r(y, z));
    }
    assert!((epsilon_r(0.5 * (y0 + y1), signal.1 + 0.5 * mask_m) - 3.5).abs() < 0.01);
    for (y, z) in [(y1 + 8.0 * mask_m, signal.1), (0.5 * (y0 + y1), signal.1 + 3.0 * mask_m)] {
        assert!((epsilon_r(y, z) - 1.0).abs() < 0.01, "{}", epsilon_r(y, z));
    }
}

/// Vias round off nearby grid lines, which must not take the thickness of the copper with it.
#[test]
fn thin_copper_with_vias_stays_with_coarse_cells() {
    let mut line = Line3d(LineConfig::from_preset(LinePreset::StriplineCoplanarSingle));
    line.settings_3d.resolution_m = 0.1e-3;
    let (scene, discrete, report) = line.mesh().unwrap();
    let signal = line.levels().unwrap().signal;
    for z in [signal.0, signal.1] {
        assert!(report.grid.nearest_line(Axis3D::Z, z).1.abs() < 1e-6, "{z}");
    }
    let (traces, _) = line.signal_y_spans();
    let x = 0.5 * (line.port_x_m()[0] + line.port_x_m()[1]);
    let middle = (0.5 * (traces[0].0 + traces[0].1), 0.5 * (signal.0 + signal.1));
    assert!(is_conductor_at(&scene, &discrete, &report, x, middle.0, middle.1));
}

#[test]
fn discrete_scene_verifies_differential_gap_solder_mask_flow_and_gcpw_guards() {
    // 1. Differential microstrip: both traces PEC, gap between them NOT PEC, ground at z=0
    let diff = Line3d(LineConfig::diff_microstrip_100ohm_fr4());
    let (scene, discrete, report) = diff.mesh().unwrap();
    let z = diff.levels().unwrap();
    let (spans, _) = diff.signal_y_spans();
    let mid_x = 0.5 * (diff.port_x_m()[0] + diff.port_x_m()[1]);
    let z_sig = z.layer_spans[diff.signal_layer_index].0;

    assert!(is_conductor_at(
        &scene,
        &discrete,
        &report,
        mid_x,
        0.5 * (spans[0].0 + spans[0].1),
        0.0
    ));
    assert!(is_conductor_at(
        &scene,
        &discrete,
        &report,
        mid_x,
        0.5 * (spans[0].0 + spans[0].1),
        z_sig
    ));
    assert!(is_conductor_at(
        &scene,
        &discrete,
        &report,
        mid_x,
        0.5 * (spans[1].0 + spans[1].1),
        z_sig
    ));
    let gap_mid_y = 0.5 * (spans[0].1 + spans[1].0);
    assert!(
        !is_conductor_at(&scene, &discrete, &report, mid_x, gap_mid_y, z_sig),
        "differential gap between traces must not be shorted by PEC"
    );
    let sub_cell = report
        .grid
        .cell_at(Vector3::new(mid_x, gap_mid_y, 0.5 * z_sig))
        .unwrap();
    assert!((discrete.epsilon_r[[sub_cell.z, sub_cell.y, sub_cell.x]] - 4.4).abs() < 0.2);

    // 2. Microstrip with adjacent solder mask: mask dielectric above trace, copper trace stays conductive
    let mut masked = Line3d(LineConfig::microstrip_50ohm_fr4());
    masked.stackup = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.2e-3, Some((0.2e-3, 3.5)));
    masked.signal_layer_index = 1;
    let (m_scene, m_disc, m_rep) = masked.mesh().unwrap();
    let mz = masked.levels().unwrap();
    let (m_spans, _) = masked.signal_y_spans();
    let sig_y = 0.5 * (m_spans[0].0 + m_spans[0].1);
    let m_x = 0.5 * (masked.port_x_m()[0] + masked.port_x_m()[1]);
    let (sig_z0, sig_z1) = mz.layer_spans[masked.signal_layer_index];
    // Signal copper interior is conductive (finite-sigma copper, not overwritten by solder mask)
    assert!(is_conductor_at(
        &m_scene,
        &m_disc,
        &m_rep,
        m_x,
        sig_y,
        0.5 * (sig_z0 + sig_z1)
    ));
    // Solder mask cap directly above signal trace has er ≈ 3.5 (not air 1.0, not metal)
    let cap_cell = m_rep
        .grid
        .cell_at(Vector3::new(m_x, sig_y, sig_z1 + 0.1e-3))
        .unwrap();
    assert!(
        (m_disc.epsilon_r[[cap_cell.z, cap_cell.y, cap_cell.x]] - 3.5).abs() < 0.2,
        "solder mask cap above signal trace should have er ≈ 3.5"
    );
    // Air well above mask has er = 1.0
    let air_cell = m_rep
        .grid
        .cell_at(Vector3::new(m_x, sig_y, sig_z1 + 0.6e-3))
        .unwrap();
    assert!((m_disc.epsilon_r[[air_cell.z, air_cell.y, air_cell.x]] - 1.0).abs() < 1e-3);

    // 3. GCPW: guard traces conductive, gap between signal and guard NOT conductive
    let gcpw = Line3d(LineConfig::gcpw_50ohm_fr4());
    let (g_scene, g_disc, g_rep) = gcpw.mesh().unwrap();
    let gz = gcpw.levels().unwrap();
    let (g_sig, _) = gcpw.signal_y_spans();
    let g_guards = gcpw.guard_y_spans().unwrap();
    let gx = 0.5 * (gcpw.port_x_m()[0] + gcpw.port_x_m()[1]);
    let gz_sig = gz.layer_spans[gcpw.signal_layer_index].0;

    assert!(is_conductor_at(
        &g_scene,
        &g_disc,
        &g_rep,
        gx,
        0.5 * (g_sig[0].0 + g_sig[0].1),
        gz_sig
    ));
    assert!(is_conductor_at(
        &g_scene,
        &g_disc,
        &g_rep,
        gx,
        0.5 * (g_guards[0].0 + g_guards[0].1),
        gz_sig
    ));
    assert!(is_conductor_at(
        &g_scene,
        &g_disc,
        &g_rep,
        gx,
        0.5 * (g_guards[1].0 + g_guards[1].1),
        gz_sig
    ));
    let left_gap_y = 0.5 * (g_guards[0].1 + g_sig[0].0);
    assert!(
        !is_conductor_at(&g_scene, &g_disc, &g_rep, gx, left_gap_y, gz_sig),
        "GCPW gap between guard and signal trace must not be shorted"
    );

    // 4. Stripline: both lower and upper reference planes are conductive
    let sl = Line3d(LineConfig::stripline_50ohm_fr4());
    let (s_scene, s_disc, s_rep) = sl.mesh().unwrap();
    let sz = sl.levels().unwrap();
    let (s_sig, _) = sl.signal_y_spans();
    let sy = 0.5 * (s_sig[0].0 + s_sig[0].1);
    let sx = 0.5 * (sl.port_x_m()[0] + sl.port_x_m()[1]);
    let upper_plane_z = sz.layer_spans[sl.plane_above_index().unwrap()].0;
    assert!(is_conductor_at(&s_scene, &s_disc, &s_rep, sx, sy, 0.0));
    assert!(is_conductor_at(
        &s_scene,
        &s_disc,
        &s_rep,
        sx,
        sy,
        upper_plane_z
    ));
}

#[test]
fn every_dielectric_has_the_loss_of_its_layer() {
    let mut line = LineConfig::from_preset(LinePreset::MicrostripSingle);
    line.stackup.set_loss_tangent(Some(0.02));
    line.hatch_below = Some(PlaneHatch { bar_m: 0.2e-3, gap_m: 0.4e-3, ..PlaneHatch::default() });
    for (loss_tangent, expected) in [(Some(0.02), true), (None, false)] {
        line.stackup.set_loss_tangent(loss_tangent);
        let (_, discrete, _) = Line3d(line.clone()).mesh().unwrap();
        assert_eq!(discrete.has_loss(), expected);
        // Cells that are partly air have less of both
        let cells = discrete.epsilon_r.iter().zip(&discrete.loss_tangent);
        let without = cells.filter(|&(&er, &tan)| er > 3.0 && tan < 0.015).count();
        assert_eq!(without == 0, expected, "{without}");
    }
}

/// Between two planes all of the field is in the board, so the loss tangent of the line is that of the board. 2D finds
/// 2570 squares of copper in a metre of it.
#[pollster::test]
async fn gpu_a_stripline_loses_what_its_board_and_its_copper_take() {
    let ctx = get_test_context().await;
    let mut line = Line3d(LineConfig::from_preset(LinePreset::StriplineSingle));
    line.settings_3d.resolution_m *= 1.6;
    line.stackup.set_loss_tangent(None);
    line.copper_roughness_m = None;
    let ideal = simulate_transmission_line(&ctx, &line).await.unwrap();
    assert_eq!((ideal.median_loss_tangent, ideal.median_squares_per_m), (Some(0.0), Some(0.0)));
    assert_eq!(ideal.signal_loss().unwrap().copper, None);

    line.copper_roughness_m = Some(2e-6);
    let rough = simulate_transmission_line(&ctx, &line).await.unwrap();
    assert_eq!(rough.median_loss_tangent, Some(0.0));
    line.copper_roughness_m = Some(0.0);
    line.stackup.set_loss_tangent(Some(0.02));
    let lossy = simulate_transmission_line(&ctx, &line).await.unwrap();
    let found = lossy.median_loss_tangent.unwrap();
    assert!((found / 0.02 - 1.0).abs() < 0.04, "{found}");
    assert_eq!(lossy.modes(), ideal.modes(), "they are those without loss");
    let hz = 20e9;
    let expected = LineLoss { loss_tangent: 0.02, ..LineLoss::from(ideal.modes().single.unwrap()) }.db_per_m(hz);
    let measured = lossy.signal_loss_at(hz).unwrap().db_per_m(hz);
    assert!((measured.dielectric / expected.dielectric - 1.0).abs() < 0.12, "{measured:?}, {expected:?}");
    // The roughness changes the resistance of a square, and not how many there are
    let squares = [&rough, &lossy].map(|results| results.median_squares_per_m.unwrap());
    assert!(squares.iter().all(|squares| (0.88..1.05).contains(&(squares / 2570.0))), "{squares:?}");
    let of_copper = [&rough, &lossy].map(|results| results.signal_loss_at(hz).unwrap().db_per_m(hz).copper);
    assert!(of_copper[0] > 1.3 * of_copper[1] && of_copper[1] > 1.0, "{of_copper:?}");
    let least = |results: &TransmissionLineResults| match &results.kind {
        LineResultKind::SingleEnded(line) => line.min_s21_db.unwrap(),
        LineResultKind::Coupled(_) => unreachable!("it is one trace"),
    };
    assert!(least(&lossy) < least(&ideal));

    // The lines with less loss keep up, whoever takes the steps
    let stream = ctx.stream(Some("line_with_loss"));
    let (mut sim, run) = TransmissionLineSimulation::from_config(stream, line).unwrap().0.into_parts();
    let total = run.total_steps();
    for step in 0..5 {
        let updates: Vec<_> =
            run.sources().iter().enumerate().map(|(i, &source)| (source, run.source_sample(step, i))).collect();
        sim.update_sources(&updates).unwrap();
        sim.step();
        sim.sample_probes(&run.probes()).unwrap();
    }
    while sim.current_step() < total {
        let left = total - sim.current_step();
        run.step_nonblocking(&mut sim, left).unwrap();
        ctx.poll_once();
    }
    run_to_completion(&run, &mut sim).await.unwrap();
    let again = run.results(total);
    for (again, found) in [
        (again.median_loss_tangent.unwrap(), found),
        (again.median_squares_per_m.unwrap(), squares[1]),
    ] {
        assert!((again / found - 1.0).abs() < 1e-3, "{again}, {found}");
    }
    run.reset(&mut sim);
    assert_eq!((run.results(0).median_loss_tangent, run.results(0).median_squares_per_m), (None, None));
}

#[test]
fn cpu_mesh_supports_all_composable_stackup_variants() {
    let variants = [
        Line3d(LineConfig::microstrip_50ohm_fr4()),
        Line3d(LineConfig::diff_microstrip_100ohm_fr4()),
        Line3d(LineConfig::stripline_50ohm_fr4()),
        Line3d(LineConfig::diff_stripline_100ohm_fr4()),
        Line3d(LineConfig::gcpw_50ohm_fr4()),
        Line3d(LineConfig::four_layer_microstrip_50ohm()),
        // Embedded microstrip with coverlay
        {
            let mut c = Line3d(LineConfig::microstrip_50ohm_fr4());
            c.stackup = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.2e-3, Some((0.2e-3, 3.5)));
            c.signal_layer_index = 1;
            c
        },
        // Offset stripline with finite-width guard traces and stitching vias
        {
            let mut c = Line3d(LineConfig::stripline_50ohm_fr4());
            c.stackup = PcbStackup::stripline_3layer(0.45e-3, 4.0, 0.9e-3, 4.4, 0.0);
            c.signal_layer_index = 2;
            c.coplanar_guard = Some(CoplanarGuard {
                gap_m: 0.45e-3,
                guard_width_m: Some(1.0e-3),
                stitching: Some(GuardStitchingVias {
                    pitch_m: 1.5e-3,
                    via_radius_m: 0.15e-3,
                    inset_from_edge_m: 0.45e-3,
                }),
            });
            c
        },
    ];

    for cfg in variants {
        let (_scene, discrete, report) = cfg.mesh().unwrap_or_else(|e| panic!("{}: {e}", cfg.label));
        assert!(discrete.dt > 0.0 && discrete.dt.is_finite());
        let expected_ports = if cfg.is_coupled() { 4 } else { 2 };
        assert_eq!(discrete.line_ports.len(), expected_ports, "{}", cfg.label);
        let expected_sources = match (&cfg.topology, cfg.is_stripline()) {
            (LineTopology::SingleEnded { .. }, false) => 1,
            (LineTopology::SingleEnded { .. }, true) => 2,
            (LineTopology::DifferentialPair { .. }, false) => 2,
            (LineTopology::DifferentialPair { .. }, true) => 4,
        };
        assert_eq!(discrete.sources.len(), expected_sources, "{}", cfg.label);
        assert!(report.grid.size.x > 0 && report.grid.size.y > 0 && report.grid.size.z > 0);
    }
}
