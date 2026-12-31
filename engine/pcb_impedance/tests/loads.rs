//! What a trace goes over loads it, whatever the files call it and however often they draw it.

use pcb_impedance::{ProfileConfig, StubResult, TraceProfileResults, analyze_trace_single_ended};
use pcb_import::{CopperFeature, CopperShape, DrillHole, FeatureRole, PcbBoard};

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
    solve_changed(more, |_| {})
}

fn solve_changed(more: Vec<CopperFeature>, change: impl Fn(&mut PcbBoard)) -> TraceProfileResults {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.drills.clear();
    for layer in &mut board.layers {
        layer.features.retain(|feat| feat.net.as_deref() == Some("GND"));
        layer.features.truncate(1);
    }
    let line = |a, b| CopperFeature::trace_segment(mm(a), mm(b), 0.3e-3, "SIG1");
    let ends = [pad([0.0, 0.0], Some("1")), pad([10.0, 0.0], Some("2"))];
    board.layers[0].features = [line([0.0, 0.0], [10.0, 0.0]), line([5.0, 0.0], [5.0, 3.0])].into_iter().chain(ends).chain(more).collect();
    change(&mut board);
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
    let [beside, alone] = adds(on_branch);
    assert!(0.5 < beside && beside < 0.9 * alone, "{beside} {alone}");
}

/// The board of [`solve`] with `change` made to it.
fn solve_on(more: Vec<CopperFeature>, change: impl Fn(&mut PcbBoard)) -> f64 {
    between_f(&solve_changed(more, change))
}

fn pour(min: [f64; 2], max: [f64; 2]) -> CopperFeature {
    CopperFeature::rect_pour(mm(min), mm(max), "GND")
}

/// The field goes to the rim of the opening and to the next plane instead. What matters is all of the pad, not only what
/// is below its middle. The branch is away from the slot of the board.
#[test]
fn an_opening_below_a_pad_takes_a_part_of_its_capacitance() {
    let end = || vec![pad([5.0, 3.0], Some("3"))];
    let open = |min: [f64; 2], max: [f64; 2]| {
        solve_on(end(), |board| board.layers[1].features.push(CopperFeature::clear_rect(mm(min), mm(max))))
    };
    let closed = solve_on(end(), |_| {});
    let beside_middle = open([5.05, 2.5], [5.6, 3.5]);
    let over_middle = open([4.9, 2.9], [5.1, 3.1]);
    let all = open([4.4, 2.5], [5.6, 3.5]);
    assert!(all < beside_middle && beside_middle < closed - 1.0, "{all} {beside_middle} {closed}");
    // A small hole is nothing like no plane at all
    assert!(closed - over_middle < 0.3 * (closed - all), "{over_middle} {closed}");
}

/// As in a cross-section, where the copper of other nets is at 0 V.
#[test]
fn copper_beside_a_pad_adds_to_it() {
    let end = || vec![pad([5.0, 3.0], Some("3"))];
    let with_pour = |at: f64| solve_on([end(), vec![pour([at, 2.5], [at + 1.0, 3.5])]].concat(), |_| {});
    let [alone, close, far] = [solve_on(end(), |_| {}), with_pour(5.5), with_pour(7.0)];
    assert!(close > alone + 1.0, "{close} {alone}");
    assert!((far - alone).abs() < 0.1, "{far} {alone}");
}

/// A via at the end of the branch, with openings of `radii` (mm) in the planes and in a pour on the bottom.
fn with_via(planes: f64, bottom: Option<f64>) -> f64 {
    const AT: [f64; 2] = [5.0, 3.0];
    solve_on(Vec::new(), |board| {
        let via = PcbBoard::demo_4layer_single_ended().drills.into_iter().find(|drill| drill.net.as_deref() == Some("SIG1"));
        board.drills = vec![DrillHole { center: mm(AT), ..via.unwrap() }];
        let n_layers = board.layers.len();
        for (i, layer) in board.layers.iter_mut().enumerate() {
            let radius = if i == n_layers - 1 { bottom } else { (i > 0).then_some(planes) };
            if let Some(radius) = radius {
                layer.features = vec![pour([-9.0; 2], [22.0; 2]), CopperFeature::clear_circle(mm(AT), radius * 1e-3)];
            }
            layer.features.push(CopperFeature::round_pad(mm(AT), 0.5e-3, Some("SIG1".to_owned())));
        }
    })
}

/// A pin through all layers at the end of a branch, which nothing goes on through. 3D has 732 fF for one like it, and 571 fF
/// without its pads inside.
#[test]
fn a_pin_at_the_end_of_a_branch_counts_with_its_pads() {
    const AT: [f64; 2] = [5.0, 3.0];
    let with_pin = |has_hole: bool, has_inner_pads: bool| {
        solve_on(Vec::new(), |board| {
            let pin = PcbBoard::demo_4layer_single_ended().drills.into_iter().find(|drill| drill.net.as_deref() == Some("SIG1"));
            board.drills.clear();
            if has_hole {
                board.drills.push(DrillHole { center: mm(AT), drill_diameter_m: 1.0e-3, ..pin.unwrap() });
            }
            let n_layers = board.layers.len();
            for (i, layer) in board.layers.iter_mut().enumerate() {
                let is_inside = i > 0 && i + 1 < n_layers;
                if is_inside {
                    layer.features = vec![pour([-9.0; 2], [22.0; 2]), CopperFeature::clear_circle(mm(AT), 1.02e-3)];
                }
                if !is_inside || has_inner_pads {
                    layer.features.push(CopperFeature::round_pad(mm(AT), 1.52e-3, Some("SIG1".to_owned())));
                }
            }
        })
    };
    let [pad, bare, full] = [with_pin(false, false), with_pin(true, false), with_pin(true, true)];
    assert!(bare > pad + 150.0, "{bare} {pad}");
    assert!((1.1..1.5).contains(&(full / bare)), "{full} {bare}");
}

/// 3D has the same curve with and without such a pour. The mean of the openings would say half.
#[test]
fn ground_far_from_a_via_takes_nothing_from_that_close_by() {
    let [alone, far, close] = [None, Some(2.4), Some(0.45)].map(|bottom| with_via(0.6, bottom));
    assert!((far / alone - 1.0).abs() < 0.01, "{far} {alone}");
    assert!(close > 1.01 * alone, "{close} {alone}");
    let wide = with_via(0.9, None);
    assert!(wide < 0.95 * alone, "{wide} {alone}");
}
