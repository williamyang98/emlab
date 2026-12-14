//! Pure-CPU meshing tests and GPU end-to-end tests for `transmission_line_3d`:
//! microstrip, symmetric/offset stripline, differential pair, and GCPW with stitching vias.

use gpu_common::tests::get_test_context;
use transmission_line_3d::{
    CoplanarGuard, DielectricLayer, GuardStitchingVias, LineAnalytics, LineResultKind,
    SignalTopology, StackupKind, TransmissionLineConfig, simulate_transmission_line,
};

#[test]
fn cpu_mesh_supports_all_composable_stackup_variants() {
    let variants = [
        TransmissionLineConfig::microstrip_50ohm_fr4(),
        TransmissionLineConfig::diff_microstrip_100ohm_fr4(),
        TransmissionLineConfig::stripline_50ohm_fr4(),
        TransmissionLineConfig::diff_stripline_100ohm_fr4(),
        TransmissionLineConfig::gcpw_50ohm_fr4(),
        // Embedded microstrip with coverlay
        {
            let mut c = TransmissionLineConfig::microstrip_50ohm_fr4();
            c.stackup = StackupKind::Microstrip {
                substrate_height_m: 0.8e-3,
                epsilon_r: 4.4,
                coverlay: Some(DielectricLayer {
                    thickness_m: 0.2e-3,
                    epsilon_r: 3.5,
                }),
            };
            c
        },
        // Offset stripline with finite-width guard traces and stitching vias
        {
            let mut c = TransmissionLineConfig::stripline_50ohm_fr4();
            c.stackup = StackupKind::Stripline {
                height_below_m: 0.45e-3,
                er_below: 4.0,
                height_above_m: 0.9e-3,
                er_above: 4.4,
            };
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
async fn simulate_symmetric_stripline_matches_cohn_z0_and_eps_eff() {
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
async fn simulate_diff_stripline_matches_cohn_z_diff_and_z_comm() {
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
