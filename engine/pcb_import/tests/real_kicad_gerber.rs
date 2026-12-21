//! Integration test loading a real KiCad 10.0.9 Gerber + Excellon + `.gbrjob` export.

use std::path::PathBuf;

use pcb_import::{CrossSectionConfig, analyze_trace_differential, load_gerber_dir};

#[test]
fn loads_and_profiles_real_kicad_2layer_differential_via_board() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("via_2_layer_differential")
        .join("output");

    let board = load_gerber_dir(&fixture_dir, None).expect("load real KiCad Gerber directory");
    assert_eq!(board.name, "via_2_layer_differential");
    assert_eq!(board.layers.len(), 2, "expected F.Cu and B.Cu");
    assert_eq!(board.drills.len(), 16, "expected 16 plated drills from PTH.drl");
    assert!(board.outline.len() >= 4, "expected closed Edge.Cuts outline");

    let nets = board.net_names();
    assert!(nets.iter().any(|n| n == "/D+"), "missing /D+ in {nets:?}");
    assert!(nets.iter().any(|n| n == "/D-"), "missing /D- in {nets:?}");
    assert!(nets.iter().any(|n| n == "GND"), "missing GND in {nets:?}");

    let cfg = CrossSectionConfig::default();
    let res = analyze_trace_differential(&board, "/D+", "/D-", &cfg)
        .expect("profile /D+ and /D- across 2-layer via jump");

    assert!(res.is_differential);
    assert_eq!(res.via_jumps.len(), 1, "expected 1 differential via jump");
    assert!(
        (res.via_jumps[0].via_pitch_m.unwrap() - 2.25e-3).abs() < 1e-5,
        "expected 2.25 mm via pitch, got {:?}",
        res.via_jumps[0].via_pitch_m
    );
    assert!(
        res.via_jumps[0].return_via_count >= 2,
        "expected nearby GND return vias"
    );

    let zs: Vec<f64> = res.samples.iter().map(|s| s.primary_z_ohms()).collect();
    let z_min = zs.iter().copied().fold(f64::INFINITY, f64::min);
    let z_max = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
        "Real KiCad 2-layer diff board: len={:.2} mm, slices={}, 2D Z_diff={:.1}..{:.1} ohm, \
         via core Z={:.1} ohm (pitch={:.2} mm, antipad={:.2} mm, ret_vias={})",
        res.total_length_m * 1e3,
        res.samples.len(),
        z_min,
        z_max,
        res.via_jumps[0].core_z_ohms,
        res.via_jumps[0].via_pitch_m.unwrap() * 1e3,
        res.via_jumps[0].antipad_radius_m * 1e3,
        res.via_jumps[0].return_via_count,
    );
    assert!(z_min > 50.0 && z_max < 200.0, "unexpected Z_diff range {z_min:.1}..{z_max:.1}");
    assert!(!res.tdr_by_distance_mm.is_empty());
}
