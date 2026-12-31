//! Profiles of a board with a pair of vias, from its real Gerber files.

use std::path::PathBuf;

use pcb_impedance::{
    ProfileConfig, TraceProfileResults, analyze_trace_differential, analyze_trace_single_ended,
};
use pcb_import::{BadFiles, DrillHole, PcbBoard, load_gerber_dir};

#[test]
fn loads_and_profiles_real_kicad_2layer_differential_via_board() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/boards/via_2_layer_differential/output");

    let board = load_gerber_dir(&fixture_dir, None, BadFiles::Reject).expect("load real KiCad Gerber directory");
    assert_eq!(board.name, "via_2_layer_differential");
    assert_eq!(board.layers.len(), 2, "expected F.Cu and B.Cu");
    assert_eq!(board.drills.len(), 16, "expected 16 plated drills from PTH.drl");
    assert!(board.outline.len() >= 4, "expected closed Edge.Cuts outline");

    let nets = board.net_names();
    assert!(nets.iter().any(|n| n == "/D+"), "missing /D+ in {nets:?}");
    assert!(nets.iter().any(|n| n == "/D-"), "missing /D- in {nets:?}");
    assert!(nets.iter().any(|n| n == "GND"), "missing GND in {nets:?}");

    let cfg = ProfileConfig::default();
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
         via Z={:.1} ohm, of its barrel {:.1} ohm (pitch={:.2} mm, antipad={:.2} mm, ret_vias={})",
        res.total_length_m * 1e3,
        res.samples.len(),
        z_min,
        z_max,
        res.via_jumps[0].z0_ohms,
        res.via_jumps[0].core_z_ohms,
        res.via_jumps[0].via_pitch_m.unwrap() * 1e3,
        res.via_jumps[0].antipad_diameter_m * 1e3,
        res.via_jumps[0].return_via_count,
    );
    assert!(z_min > 50.0 && z_max < 200.0, "unexpected Z_diff range {z_min:.1}..{z_max:.1}");
    assert!(!res.tdr_by_distance_mm.is_empty());
    // Its pads make up for much of what its barrel is too high
    let via = &res.via_jumps[0];
    assert!(via.z0_ohms < 0.9 * via.core_z_ohms && via.z0_ohms > 80.0, "{} ohm", via.z0_ohms);
}

/// The via of a single net has more ground vias near it than count, none of them where the trace is.
#[test]
fn profiles_each_net_of_the_pair_alone() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/boards/via_2_layer_differential/output");
    let board = load_gerber_dir(&fixture_dir, None, BadFiles::Reject).unwrap();
    let cfg = ProfileConfig::with_step(2.0e-3);
    let results = ["/D+", "/D-"].map(|net| analyze_trace_single_ended(&board, net, &cfg).unwrap());
    let [z_pos, z_neg] = results.each_ref().map(|res| res.via_jumps[0].core_z_ohms);
    assert_eq!(results.each_ref().map(|res| res.via_jumps[0].return_via_count), [8, 8]);
    assert!((z_pos / z_neg - 1.0).abs() < 0.02, "they mirror each other: {z_pos} and {z_neg}");
}

/// The ground vias of a board with two planes, as blind, buried, and not there. In 3D, a blind one makes no difference
/// either: the trace has 62.4 ohm at the via with it and without any, and 51.8 with the others.
#[test]
fn a_ground_via_that_joins_only_one_plane_makes_no_difference() {
    let through = PcbBoard::demo_4layer_single_ended();
    let with_span = |from: usize, to: usize| {
        let mut board = through.clone();
        for hole in board.drills.iter_mut().filter(|hole| hole.net.as_deref() == Some("GND")) {
            (hole.start_layer, hole.end_layer) = (from, to);
        }
        board
    };
    let mut bare = through.clone();
    bare.drills.retain(|hole| hole.net.as_deref() != Some("GND"));
    let cfg = ProfileConfig::with_step(2.0e-3);
    let solve = |board: &PcbBoard| analyze_trace_single_ended(board, "SIG1", &cfg).unwrap();
    let [through, buried, blind, bare] = [&through, &with_span(2, 4), &with_span(0, 2), &bare].map(solve);
    assert_eq!([&through, &buried, &blind, &bare].map(|res| res.via_jumps[0].return_via_count), [2, 2, 0, 0]);
    assert_eq!(buried.tdr_by_time_ps, through.tdr_by_time_ps);
    assert_eq!(blind.tdr_by_time_ps, bare.tdr_by_time_ps);
    let says = |res: &TraceProfileResults, what: &str| res.caveats.iter().any(|caveat| caveat.contains(what));
    assert!(says(&blind, "moves from In1.Cu (GND) to In2.Cu (GND), and no ground via"), "{:?}", blind.caveats);
    assert!(says(&bare, "A via has no ground via within 4.0 mm"), "{:?}", bare.caveats);
}

/// Such a via is like one with a return via that is just near enough, and the results say so.
#[test]
fn a_via_without_ground_vias_still_has_a_result() {
    let real = PcbBoard::demo_4layer_differential();
    let is_ground = |d: &DrillHole| !matches!(d.net.as_deref(), Some("USB_DP" | "USB_DN"));
    let mut bare = real.clone();
    bare.drills.retain(|d| !is_ground(d));
    let mut far = bare.clone();
    let mut ground = real.drills.iter().find(|d| is_ground(d)).unwrap().clone();
    let signal = bare.drills.iter().find(|d| d.net.as_deref() == Some("USB_DP")).unwrap();
    ground.center = [signal.center[0] + 3.99e-3, signal.center[1]];
    far.drills.push(ground);

    let cfg = ProfileConfig::with_step(2.0e-3);
    let single = |board| analyze_trace_single_ended(board, "USB_DP", &cfg).unwrap();
    let pair = |board| analyze_trace_differential(board, "USB_DP", "USB_DN", &cfg).unwrap();
    let is_assumed = |res: &TraceProfileResults| res.caveats.iter().any(|c| c.contains("no ground via"));
    for (real, bare) in [(single(&real), single(&bare)), (pair(&real), pair(&bare))] {
        assert!(!is_assumed(&real) && is_assumed(&bare));
        assert_eq!(bare.via_jumps[0].return_via_count, 0);
        assert!(bare.via_jumps[0].core_z_ohms > real.via_jumps[0].core_z_ohms);
    }
    let [far, bare] = [single(&far), single(&bare)];
    assert!(!is_assumed(&far));
    assert_eq!(far.via_jumps[0].return_via_count, 1);
    let highest = |res: &TraceProfileResults| res.tdr_by_time_ps.iter().map(|[_, ohms]| *ohms).fold(0.0, f64::max);
    let ratio = highest(&far) / highest(&bare);
    assert!((ratio - 1.0).abs() < 0.02, "{ratio}");
}
