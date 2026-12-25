//! Pure-CPU meshing tests and GPU end-to-end tests for `transmission_line_3d`:
//! microstrip, symmetric/offset stripline, differential pair, and GCPW with stitching vias.

use cgmath::Vector3;
use ec_fdtd_3d::{MaterialKind, MeshReport};
use gpu_common::{primitives::Axis3D, tests::get_test_context};
use pcb_stackup::StackupLayer;
use rf_math::LineAnalytics;
use transmission_line_3d::{
    CoplanarGuard, GuardStitchingVias, LineResultKind, PcbStackup, SignalTopology,
    TransmissionLineConfig, simulate_transmission_line,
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
    let mut bad = TransmissionLineConfig::microstrip_50ohm_fr4();
    bad.signal_layer_index = 99;
    assert!(bad.validate().is_err());

    // signal_layer_index pointing to a dielectric layer instead of a signal layer
    let mut bad_idx = TransmissionLineConfig::microstrip_50ohm_fr4();
    bad_idx.signal_layer_index = 1;
    assert!(bad_idx.validate().is_err());

    // Missing lower ground plane
    let mut no_gnd = TransmissionLineConfig::microstrip_50ohm_fr4();
    no_gnd.stackup.layers.pop();
    assert!(no_gnd.validate().is_err());

    // Missing dielectric between signal and ground plane (shorted directly together)
    let mut no_diel = TransmissionLineConfig::microstrip_50ohm_fr4();
    no_diel.stackup.layers = vec![
        StackupLayer::signal("Signal", 0.0),
        StackupLayer::plane("GND", 0.0),
    ];
    no_diel.signal_layer_index = 0;
    assert!(no_diel.validate().is_err());

    // Invalid dielectric epsilon_r < 1.0
    let mut bad_er = TransmissionLineConfig::microstrip_50ohm_fr4();
    bad_er.stackup = PcbStackup::microstrip_2layer(0.8e-3, 0.5, 0.0, None);
    assert!(bad_er.validate().is_err());

    // Non-positive trace width / differential gap / f_max_hz / resolution
    let mut bad_w = TransmissionLineConfig::microstrip_50ohm_fr4();
    bad_w.topology = SignalTopology::SingleEnded { width_m: 0.0 };
    assert!(bad_w.validate().is_err());

    let mut bad_gap = TransmissionLineConfig::diff_microstrip_100ohm_fr4();
    if let SignalTopology::DifferentialPair { gap_m, .. } = &mut bad_gap.topology {
        *gap_m = -0.1e-3;
    }
    assert!(bad_gap.validate().is_err());

    let mut bad_fmax = TransmissionLineConfig::microstrip_50ohm_fr4();
    bad_fmax.f_max_hz = 0.0;
    assert!(bad_fmax.validate().is_err());

    let mut bad_res = TransmissionLineConfig::microstrip_50ohm_fr4();
    bad_res.resolution_m = -1e-4;
    assert!(bad_res.validate().is_err());

    // Coplanar guard invalid gap & width
    let mut bad_guard_gap = TransmissionLineConfig::gcpw_50ohm_fr4();
    bad_guard_gap.coplanar_guard.as_mut().unwrap().gap_m = 0.0;
    assert!(bad_guard_gap.validate().is_err());

    let mut bad_guard_w = TransmissionLineConfig::gcpw_50ohm_fr4();
    bad_guard_w.coplanar_guard.as_mut().unwrap().guard_width_m = Some(-0.5e-3);
    assert!(bad_guard_w.validate().is_err());

    // Guard stitching via radius >= inset_from_edge (overflows into signal gap)
    let mut via_overflow_gap = TransmissionLineConfig::gcpw_50ohm_fr4();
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
    let mut via_overlap_x = TransmissionLineConfig::gcpw_50ohm_fr4();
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
    let mut via_overflow_outer = TransmissionLineConfig::gcpw_50ohm_fr4();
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
        let mut config = TransmissionLineConfig::microstrip_50ohm_fr4();
        config.resolution_m = resolution_m;
        config.sync_solver_from_resolution();
        let results = simulate_transmission_line(&ctx, &config).await.unwrap();
        let LineResultKind::SingleEnded(line) = &results.kind else {
            unreachable!("a single trace")
        };
        eps_eff.push(line.median_eps_eff.unwrap());
    }
    assert!((eps_eff[1] / eps_eff[0] - 1.0).abs() < 0.03, "{eps_eff:?}");
}

#[test]
fn the_board_and_not_the_cells_sets_the_band_and_the_launch() {
    let presets = [
        TransmissionLineConfig::microstrip_50ohm_fr4(),
        TransmissionLineConfig::diff_microstrip_100ohm_fr4(),
        TransmissionLineConfig::stripline_50ohm_fr4(),
        TransmissionLineConfig::gcpw_50ohm_fr4(),
        TransmissionLineConfig::four_layer_microstrip_50ohm(),
    ];
    for preset in presets {
        let mut finer = preset.clone();
        finer.resolution_m *= 0.25;
        finer.sync_solver_from_resolution();
        assert_eq!(finer.f_max_hz, preset.f_max_hz, "{}", preset.label);
        assert_eq!(finer.port1_from_launch_m, preset.port1_from_launch_m, "{}", preset.label);
        assert!(finer.side_margin_m < preset.side_margin_m, "{}", preset.label);
    }
    // Cells that are too big for the band lower it
    let mut coarse = TransmissionLineConfig::microstrip_50ohm_fr4();
    let f_max_hz = coarse.f_max_hz;
    coarse.resolution_m *= 5.0;
    coarse.sync_solver_from_resolution();
    assert!(coarse.f_max_hz < f_max_hz);
}

#[test]
fn discrete_scene_verifies_differential_gap_solder_mask_flow_and_gcpw_guards() {
    // 1. Differential microstrip: both traces PEC, gap between them NOT PEC, ground at z=0
    let diff = TransmissionLineConfig::diff_microstrip_100ohm_fr4();
    let (scene, discrete, report) = diff.mesh().unwrap();
    let z = diff.stack_z_levels().unwrap();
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
    let mut masked = TransmissionLineConfig::microstrip_50ohm_fr4();
    masked.stackup = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.2e-3, Some((0.2e-3, 3.5)));
    masked.signal_layer_index = 1;
    let (m_scene, m_disc, m_rep) = masked.mesh().unwrap();
    let mz = masked.stack_z_levels().unwrap();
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
    let gcpw = TransmissionLineConfig::gcpw_50ohm_fr4();
    let (g_scene, g_disc, g_rep) = gcpw.mesh().unwrap();
    let gz = gcpw.stack_z_levels().unwrap();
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
    let sl = TransmissionLineConfig::stripline_50ohm_fr4();
    let (s_scene, s_disc, s_rep) = sl.mesh().unwrap();
    let sz = sl.stack_z_levels().unwrap();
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
fn cpu_mesh_supports_all_composable_stackup_variants() {
    let variants = [
        TransmissionLineConfig::microstrip_50ohm_fr4(),
        TransmissionLineConfig::diff_microstrip_100ohm_fr4(),
        TransmissionLineConfig::stripline_50ohm_fr4(),
        TransmissionLineConfig::diff_stripline_100ohm_fr4(),
        TransmissionLineConfig::gcpw_50ohm_fr4(),
        TransmissionLineConfig::four_layer_microstrip_50ohm(),
        // Embedded microstrip with coverlay
        {
            let mut c = TransmissionLineConfig::microstrip_50ohm_fr4();
            c.stackup = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.2e-3, Some((0.2e-3, 3.5)));
            c.signal_layer_index = 1;
            c
        },
        // Offset stripline with finite-width guard traces and stitching vias
        {
            let mut c = TransmissionLineConfig::stripline_50ohm_fr4();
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
            (SignalTopology::SingleEnded { .. }, false) => 1,
            (SignalTopology::SingleEnded { .. }, true) => 2,
            (SignalTopology::DifferentialPair { .. }, false) => 2,
            (SignalTopology::DifferentialPair { .. }, true) => 4,
        };
        assert_eq!(discrete.sources.len(), expected_sources, "{}", cfg.label);
        assert!(report.grid.size.x > 0 && report.grid.size.y > 0 && report.grid.size.z > 0);
    }
}

#[pollster::test]
async fn gpu_simulate_symmetric_stripline_matches_cohn_z0_and_eps_eff() {
    let ctx = get_test_context().await;
    let cfg = TransmissionLineConfig::stripline_50ohm_fr4();
    let res = simulate_transmission_line(&ctx, &cfg).await.unwrap();

    let LineAnalytics::Stripline(theory) = res.analytics.expect("Cohn stripline theory") else {
        panic!("expected stripline analytics");
    };
    let LineResultKind::SingleEnded(se) = &res.kind else {
        panic!("expected single-ended result");
    };
    let z0 = se.median_z0_ohms.expect("measured stripline Z0");
    let eps = se.median_eps_eff.expect("measured stripline eps_eff");
    assert!(
        (z0 - theory.z0_ohms).abs() / theory.z0_ohms < 0.08,
        "stripline Z0 {z0:.2} vs Cohn {:.2}",
        theory.z0_ohms
    );
    assert!(
        (eps - theory.eps_eff).abs() / theory.eps_eff < 0.08,
        "stripline eps_eff {eps:.3} vs {:.3}",
        theory.eps_eff
    );
}

#[pollster::test]
async fn gpu_simulate_diff_stripline_matches_cohn_z_diff_and_z_comm() {
    let ctx = get_test_context().await;
    let cfg = TransmissionLineConfig::diff_stripline_100ohm_fr4();
    let res = simulate_transmission_line(&ctx, &cfg).await.unwrap();

    let LineAnalytics::CoupledStripline(theory) =
        res.analytics.expect("Cohn coupled stripline theory")
    else {
        panic!("expected coupled stripline analytics");
    };
    let LineResultKind::Coupled(c) = &res.kind else {
        panic!("expected coupled result");
    };
    let z_diff = c.median_z_diff_ohms.expect("measured Z_diff");
    let z_comm = c.median_z_comm_ohms.expect("measured Z_comm");
    assert!(
        (z_diff - theory.z_diff_ohms).abs() / theory.z_diff_ohms < 0.10,
        "diff stripline Z_diff {z_diff:.2} vs Cohn {:.2}",
        theory.z_diff_ohms
    );
    assert!(
        (z_comm - theory.z_common_ohms).abs() / theory.z_common_ohms < 0.10,
        "diff stripline Z_comm {z_comm:.2} vs Cohn {:.2}",
        theory.z_common_ohms
    );
}
