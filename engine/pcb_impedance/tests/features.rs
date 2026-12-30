//! What was found on a board is data: it can be saved, changed and solved again.

use std::path::PathBuf;

use job_pool::Shared;
use pcb_features::{StubKind, TraceConfig, TraceFeatures, TraceSetup};
use pcb_impedance::{CrossSectionConfig, TraceAnalysis, TracePlan, TraceProfileResults};
use pcb_import::{BadFiles, PcbBoard, load_gerber_dir};

/// A stretch of `/TD+` with the pads of a protection diode on it.
fn trace_with_pads() -> (Shared<PcbBoard>, TraceFeatures) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    let board = load_gerber_dir(&dir, None, BadFiles::Reject).unwrap();
    let config = TraceConfig { range_m: Some([12.0e-3, 14.0e-3]), ..Default::default() };
    let setup = TraceSetup::single_ended(&board, "/TD+", &config).unwrap();
    let features = TraceFeatures::find(&board, &setup).unwrap();
    (board.into(), features)
}

/// With coarse cells, as only the differences count here.
fn solve(board: &Shared<PcbBoard>, features: TraceFeatures) -> TraceProfileResults {
    let cuts = CrossSectionConfig { resolution_m: 0.05e-3, sample_step_m: 2.0e-3, ..Default::default() };
    TraceAnalysis::new(TracePlan::of_features(board.clone(), features, &cuts).unwrap()).run().unwrap()
}

#[test]
fn saved_features_have_the_same_results() {
    let (board, features) = trace_with_pads();
    let saved = serde_json::to_string(&features).unwrap();
    let loaded: TraceFeatures = serde_json::from_str(&saved).unwrap();
    let [before, after] = [features, loaded].map(|features| solve(&board, features));
    assert_eq!((before.stubs.len(), before.caveats), (after.stubs.len(), after.caveats));
    // Reading a number from JSON can change its last digit
    let is_same = |(a, b): (&f64, &f64)| (a / b - 1.0).abs() < 1e-9;
    assert_eq!(before.tdr.z_ohms.len(), after.tdr.z_ohms.len());
    assert!(before.tdr.z_ohms.iter().zip(&after.tdr.z_ohms).all(is_same));
}

/// Such as by an agent or a script that knows better than what was found.
#[test]
fn a_pad_that_is_taken_out_no_longer_loads_the_trace() {
    let (board, features) = trace_with_pads();
    let with = solve(&board, features.clone());
    let largest = with.stubs.iter().max_by(|a, b| a.capacitance_f.total_cmp(&b.capacitance_f)).unwrap().clone();
    let mut without = features.clone();
    without.stubs.retain(|stub| !(matches!(stub.kind, StubKind::Pad(_)) && stub.at == largest.at));
    assert_eq!(without.stubs.len() + 1, features.stubs.len());
    let without = solve(&board, without);

    assert!(!without.stubs.iter().any(|stub| stub.at == largest.at));
    // The cuts are where they were, and a capacitance less makes the lowest impedance higher
    assert_eq!(without.samples, with.samples);
    let lowest = |r: &TraceProfileResults| r.tdr.z_ohms.iter().copied().fold(f64::INFINITY, f64::min);
    assert!(lowest(&without) > lowest(&with), "{} {}", lowest(&without), lowest(&with));
}

#[test]
fn a_pad_on_a_trace_that_isnt_there_is_an_error() {
    let (board, mut features) = trace_with_pads();
    features.stubs[0].line = 99;
    let why = TracePlan::of_features(board, features, &CrossSectionConfig::default()).unwrap_err().to_string();
    assert!(why.contains("isn't there"), "{why}");
}
