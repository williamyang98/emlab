//! What a trace goes over loads it, whatever the files call it and however often they draw it.

use pcb_impedance::{ProfileConfig, StubResult, TraceProfileResults, analyze_trace_single_ended};
use pcb_import::{CopperFeature, CopperShape, FeatureRole, PcbBoard};

fn mm(p: [f64; 2]) -> [f64; 2] {
    p.map(|v| v * 1e-3)
}

/// Of the trace of [`solve`].
fn pad(at: [f64; 2], pin: Option<&str>) -> CopperFeature {
    let [x, y] = at;
    let rect = CopperFeature::rect_pour(mm([x - 0.4, y - 0.3]), mm([x + 0.4, y + 0.3]), "SIG1");
    let (refdes, pin) = (pin.map(|_| "R1".to_owned()), pin.map(str::to_owned));
    CopperFeature { role: FeatureRole::Pad, refdes, pin, ..rect }
}

fn teardrop(points: [[f64; 2]; 3]) -> CopperFeature {
    let shape = CopperShape::Polygon { outer: points.map(mm).to_vec(), holes: Vec::new() };
    CopperFeature { shape, role: FeatureRole::Trace, ..pad([0.0; 2], None) }
}

/// A trace of 10 mm with a branch of 3 mm in its middle, and `more`.
fn solve(more: Vec<CopperFeature>) -> TraceProfileResults {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.drills.clear();
    for layer in &mut board.layers {
        layer.features.retain(|feat| feat.net.as_deref() == Some("GND"));
        layer.features.truncate(1);
    }
    let line = |a, b| CopperFeature::trace_segment(mm(a), mm(b), 0.3e-3, "SIG1");
    let ends = [pad([0.0, 0.0], Some("1")), pad([10.0, 0.0], Some("2"))];
    board.layers[0].features = [line([0.0, 0.0], [10.0, 0.0]), line([5.0, 0.0], [5.0, 3.0])].into_iter().chain(ends).chain(more).collect();
    analyze_trace_single_ended(&board, "SIG1", &ProfileConfig::default()).unwrap()
}

/// The capacitance of all that is between the ends (fF).
fn between_f(results: &TraceProfileResults) -> f64 {
    let is_between = |stub: &&StubResult| (1.0e-3..9.0e-3).contains(&stub.distance_m);
    results.stubs.iter().filter(is_between).map(|stub| stub.capacitance_f * 1e15).sum()
}

#[test]
fn a_pad_needs_no_name() {
    let bare = between_f(&solve(Vec::new()));
    for at in [[2.5, 0.0], [5.0, 1.5]] {
        let named = between_f(&solve(vec![pad(at, Some("3"))]));
        let unnamed = between_f(&solve(vec![pad(at, None)]));
        assert!(named > bare + 10.0, "{bare} {named}");
        assert!((unnamed / named - 1.0).abs() < 0.01, "{at:?}: {unnamed} {named}");
    }
}

#[test]
fn a_pad_that_is_drawn_twice_counts_once() {
    for at in [[2.5, 0.0], [5.0, 1.5]] {
        let once = between_f(&solve(vec![pad(at, None)]));
        let twice = between_f(&solve(vec![pad(at, None); 2]));
        assert!((twice - once).abs() < 1e-6, "{at:?}: {once} {twice}");
    }
}

/// Its pad is beside it and shields it, so together they have less than the two on their own.
#[test]
fn a_teardrop_adds_little_beside_its_pad() {
    // Towards a pad on the trace, and one at the end of the branch
    let on_trace = (pad([2.5, 0.0], None), teardrop([[3.5, 0.0], [2.8, 0.3], [2.8, -0.3]]));
    let on_branch = (pad([5.0, 3.0], None), teardrop([[5.0, 2.2], [5.3, 2.8], [4.7, 2.8]]));
    let bare = between_f(&solve(Vec::new()));
    let adds = |(pad, teardrop): (CopperFeature, CopperFeature)| {
        let [with_pad, alone] = [&pad, &teardrop].map(|one| between_f(&solve(vec![one.clone()])));
        [between_f(&solve(vec![teardrop, pad])) - with_pad, alone - bare]
    };
    let [beside, alone] = adds(on_trace);
    assert!(0.5 < beside && beside < 0.7 * alone, "{beside} {alone}");
    // The trace in it is no line then, so it can also be a bit less than without it
    let [beside, _] = adds(on_branch);
    assert!(beside.abs() < 0.05 * bare + 5.0, "{beside} {bare}");
}
