//! Pure-CPU meshing tests and GPU end-to-end tests for the `via_3d` pipeline:
//! `ViaConfig -> ContinuousScene -> Mesher -> (DiscreteScene, MeshReport) -> Simulation -> ViaResults`.

use cgmath::Vector3;
use ec_fdtd_3d::ShapeId;
use gpu_common::tests::get_test_context;
use via_3d::{StitchingCage, ViaConfig, simulate_via};

fn find_shape(scene: &ec_fdtd_3d::ContinuousScene, label: &str) -> ShapeId {
    scene
        .shape_ids()
        .find(|&id| scene.label_of(id) == Some(label))
        .unwrap_or_else(|| panic!("missing shape '{label}'"))
}

#[test]
fn config_validation_rejects_invalid_geometries() {
    let mut bad = ViaConfig::coax_4layer_default();
    bad.antipad_radius_m = bad.barrel_radius_m;
    assert!(bad.validate().is_err());

    let mut bad_cage = ViaConfig::coax_4layer_default();
    bad_cage.stitching = Some(StitchingCage {
        count: 8,
        cage_radius_m: 0.3e-3,
        rod_radius_m: 0.15e-3,
        angle_offset_rad: 0.0,
    });
    assert!(bad_cage.validate().is_err());

    let mut bad_er = ViaConfig::coax_4layer_default();
    bad_er.core_er = 0.5;
    assert!(bad_er.validate().is_err());
}

#[test]
fn cpu_mesh_places_ports_pads_and_coax_probes_across_resolutions() {
    for r in ViaConfig::SWEEP_M {
        let cfg = ViaConfig::coax_4layer(r);
        let (scene, discrete, report) = cfg.mesh().unwrap_or_else(|e| panic!("{r}: {e}"));

        // 2 lumped ports + 10 core probes (2 planes * (4 voltage + 1 current))
        assert_eq!(discrete.ports.len(), 2);
        assert_eq!(discrete.probes.len(), 10);
        assert!(discrete.dt > 0.0 && discrete.dt.is_finite());

        // Only expected warning is PML clearance since the board runs through the X/Y PML.
        let unexpected: Vec<_> = report
            .warnings
            .iter()
            .filter(|w| !w.contains("PML clearance"))
            .collect();
        assert!(unexpected.is_empty(), "{}: {unexpected:?}", cfg.label());

        // Top and bottom pads keep their own layer of metal cells.
        let (vx, yc) = cfg.via_centre();
        let [l4, _, _, l1] = cfg.layers_z();
        let t = cfg.effective_pad_thickness_m();
        for (label, z) in [("pad_top", l1 + 0.5 * t), ("pad_bottom", l4 - 0.5 * t)] {
            let pad = find_shape(&scene, label);
            let cell = report
                .grid
                .cell_at(Vector3::new(vx + 0.25e-3, yc, z))
                .unwrap();
            assert_eq!(report.owner(cell), Some(pad), "{}: {label}", cfg.label());
            let dz = report.grid.spacing.z[cell.z];
            assert!((dz - t).abs() < 0.05 * t, "{}: {dz} vs {t}", cfg.label());
        }
    }
}

#[test]
fn unstitched_via_meshes_cleanly_without_core_probes() {
    let cfg = ViaConfig::unstitched_4layer_default();
    let (_scene, discrete, report) = cfg.mesh().unwrap();
    assert_eq!(discrete.ports.len(), 2);
    assert_eq!(discrete.probes.len(), 0);
    let unexpected: Vec<_> = report
        .warnings
        .iter()
        .filter(|w| !w.contains("PML clearance"))
        .collect();
    assert!(unexpected.is_empty(), "{unexpected:?}");
}

#[pollster::test]
async fn simulate_via_e2e_returns_tdr_z0_and_sparams() {
    let ctx = get_test_context().await;
    // 0.1 mm resolution (4 cells across barrel) is fast while still hitting 8% accuracy.
    let cfg = ViaConfig::coax_4layer(0.1e-3);
    let res = simulate_via(&ctx, &cfg).await.unwrap();

    assert!(res.complete);
    assert_eq!(res.steps_completed, res.total_steps);
    assert!(!res.port_voltages.v1.is_empty());
    assert!(!res.port_voltages.v2.is_empty());

    let tdr = res.tdr.as_ref().expect("TDR computed");
    let ms_z0 = res.microstrip_z0_ohms.unwrap();
    let ms_tol = cfg.microstrip_tolerance() * ms_z0;
    let top_tdr = tdr.top_microstrip_ohms.expect("top microstrip TDR");
    let bot_tdr = tdr.bottom_microstrip_ohms.expect("bottom microstrip TDR");
    assert!(
        (top_tdr - ms_z0).abs() < ms_tol,
        "top TDR {top_tdr:.2} vs {ms_z0:.2} (±{ms_tol:.2})"
    );
    assert!(
        (bot_tdr - ms_z0).abs() < ms_tol,
        "bottom TDR {bot_tdr:.2} vs {ms_z0:.2} (±{ms_tol:.2})"
    );
    assert!(!tdr.by_distance_mm.is_empty());

    let via_z = res.via_impedance.as_ref().expect("two-plane via Z0");
    let z0 = via_z.median_z0_ohms.expect("median Z0");
    let theory = via_z.theory_2d_ohms.expect("2D theory Z0");
    assert!(
        (z0 / theory - 1.0).abs() < cfg.coax_z0_tolerance(),
        "via Z0 {z0:.2} vs 2D {theory:.2}"
    );

    let sp = res.sparams.as_ref().expect("S-parameters");
    assert!(!sp.freqs_ghz.is_empty());
    assert_eq!(sp.s11.len(), sp.freqs_ghz.len());
    assert_eq!(sp.s21.len(), sp.freqs_ghz.len());

    assert!(res.tail_pct_of_peak.unwrap() < 2.0);
}

#[test]
fn differential_via_meshes_cleanly_with_dogbone_and_two_arc_cage() {
    let mut cfg = ViaConfig::diff_coax_4layer(0.05e-3);
    // Widen pitch to 1.6 mm so the 45° dogbone fanout extends clearly outside the pads.
    cfg.topology = via_3d::ViaTopology::Differential {
        via_pitch_m: 1.6e-3,
        trace_gap_m: 0.25e-3,
    };
    assert!(cfg.dogbone_dx_m().unwrap() > 0.3e-3, "wide-pitch diff via has 45° dogbone fanout");
    assert_eq!(cfg.stitching_rod_positions().len(), 8, "4 vias per arc = 8 total");

    let (_scene, discrete, report) = cfg.mesh().unwrap();
    // 4 lumped ports (port1_p/n, port2_p/n) + 6 core probes (2 planes * (vdiff, ip, in))
    assert_eq!(discrete.ports.len(), 4);
    assert_eq!(discrete.probes.len(), 6);
    assert!(discrete.dt > 0.0 && discrete.dt.is_finite());

    let unexpected: Vec<_> = report
        .warnings
        .iter()
        .filter(|w| !w.contains("PML clearance"))
        .collect();
    assert!(unexpected.is_empty(), "{unexpected:?}");
}

#[pollster::test]
async fn simulate_diff_via_e2e_matches_2d_zdiff() {
    let ctx = get_test_context().await;
    let cfg = ViaConfig::diff_coax_4layer(0.1e-3);
    let res = simulate_via(&ctx, &cfg).await.unwrap();

    assert!(res.complete);
    assert_eq!(res.steps_completed, res.total_steps);

    let tdr = res.tdr.as_ref().expect("differential TDR computed");
    let feed_zdiff = res.microstrip_z0_ohms.unwrap();
    let ms_tol = cfg.microstrip_tolerance() * feed_zdiff;
    let top_tdr = tdr.top_microstrip_ohms.expect("top diff microstrip TDR");
    let bot_tdr = tdr.bottom_microstrip_ohms.expect("bottom diff microstrip TDR");
    assert!(
        (top_tdr - feed_zdiff).abs() < ms_tol,
        "top diff TDR {top_tdr:.2} vs {feed_zdiff:.2} (±{ms_tol:.2})"
    );
    assert!(
        (bot_tdr - feed_zdiff).abs() < ms_tol,
        "bottom diff TDR {bot_tdr:.2} vs {feed_zdiff:.2} (±{ms_tol:.2})"
    );

    let via_z = res.via_impedance.as_ref().expect("two-plane diff via Zdiff");
    let zdiff = via_z.median_z0_ohms.expect("median Zdiff");
    let theory = via_z.theory_2d_ohms.expect("2D theory Zdiff");
    assert!(
        (zdiff / theory - 1.0).abs() < cfg.coax_z0_tolerance(),
        "diff via Zdiff {zdiff:.2} vs 2D {theory:.2}"
    );

    let sp = res.sparams.as_ref().expect("Sdd parameters");
    assert!(!sp.freqs_ghz.is_empty());
    assert!(res.tail_pct_of_peak.unwrap() < 2.0);
}
