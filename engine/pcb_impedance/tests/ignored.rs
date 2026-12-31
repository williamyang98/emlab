//! What a trace can do without: the scores against solving without each thing, and the results of real traces with a
//! tolerance against those without one.

use std::path::Path;

use job_pool::Shared;
use pcb_features::{CopperPart, CutCopper, CutPlace, Ignored, IgnoredPart, TraceConfig, ignored::ignored_text};
use pcb_impedance::{CrossSectionPlan, ProfileConfig, SliceCache, TraceAnalysis, TracePlan, TraceProfileResults};
use pcb_import::{BadFiles, CopperFeature, FeatureRole, PcbBoard, load_gerber_dir};

/// Half the width of the trace, and its height over the plane (metres).
const HALF_M: f64 = 0.17e-3;
const HEIGHT_M: f64 = 0.2e-3;

fn config(tolerance: f64, step_m: f64) -> ProfileConfig {
    ProfileConfig { trace: TraceConfig { tolerance, ..Default::default() }, ..ProfileConfig::with_step(step_m) }
}

/// Copper on a row of the stackup from one y to another, all along the trace.
fn strip(row: usize, from_m: f64, to_m: f64, net: &str) -> (usize, CopperFeature) {
    (row, CopperFeature::rect_pour([-9.0e-3, from_m], [15.0e-3, to_m], net))
}

/// A straight trace along x with `copper` around it.
fn board(copper: &[(usize, CopperFeature)]) -> PcbBoard {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.stackup.set_layer_thickness_m(1, HEIGHT_M);
    board.drills.clear();
    let trace = (0, CopperFeature::trace_segment([0.0; 2], [6.0e-3, 0.0], 2.0 * HALF_M, "SIG1"));
    for layer in &mut board.layers {
        let on_layer = copper.iter().chain([&trace]).filter(|(row, _)| *row == layer.stackup_row);
        layer.features = on_layer.map(|(_, feature)| feature.clone()).collect();
    }
    board
}

fn plan(board: &PcbBoard, tolerance: f64) -> TracePlan {
    TracePlan::single_ended(board.clone(), "SIG1", &config(tolerance, 6.0e-3)).unwrap()
}

/// For each piece beside the trace in the cut of `board`: its score, and what solving without it gives.
fn scored(board: &PcbBoard) -> Vec<(CutCopper, f64, f64)> {
    let plan = plan(board, 0.0);
    let cut = plan.cross_sections().next().unwrap();
    let score = plan.score_cut(cut).unwrap();
    assert!(score.small.is_empty(), "nothing is small without a tolerance");
    let without = |copper: &CutCopper| {
        let place = CutPlace { away_m: 0.0, behind: None };
        let what = IgnoredPart::Copper { copper: copper.clone(), place };
        let simple = plan.ignoring(vec![Ignored { what, range_m: cut.range_m, share: 0.0 }]).unwrap();
        let simple_cut = simple.cross_sections().next().unwrap();
        assert_eq!(simple_cut.copper.len() + 1, cut.copper.len());
        simple.solve_cut(simple_cut, &mut SliceCache::new()).unwrap().z0_ohms.unwrap()
    };
    let beside = cut.copper.iter().zip(&score.shares).filter(|(copper, _)| copper.part != CopperPart::Signal);
    beside.map(|(copper, share)| (copper.clone(), *share, (without(copper) / score.ohms - 1.0).abs())).collect()
}

/// The cases of the table in `web_app/docs/todo/board_features.md`, from 0.07 % for pads beyond a guard to 144 % for the only plane.
#[test]
fn the_charge_says_how_much_copper_matters() {
    let plane = strip(2, -9.0e-3, 9.0e-3, "GND");
    let beside = |away_m: f64, width_m: f64| {
        let from = HALF_M + away_m;
        [strip(0, from, from + width_m, "GND"), strip(0, -from - width_m, -from, "GND")]
    };
    let far = |heights: f64| [&beside(heights * HEIGHT_M, 5.0e-3)[..], std::slice::from_ref(&plane)].concat();
    let guards = beside(HEIGHT_M, 0.2e-3);
    let pads = beside(HEIGHT_M + 0.35e-3, 0.4e-3);
    // The closest plane ends this far beyond the trace, and another one goes on below it
    let ends = |beyond_m: f64| {
        vec![strip(2, -9.0e-3, HALF_M + beyond_m, "GND"), strip(4, -9.0e-3, 9.0e-3, "GND")]
    };
    let cases = [
        ("1 height away", far(1.0)),
        ("2 heights away", far(2.0)),
        ("3 heights away", far(3.0)),
        ("5 heights away", far(5.0)),
        ("pads beyond guards over a plane", [&guards[..], &pads, std::slice::from_ref(&plane)].concat()),
        ("pads beyond guards without one", [&guards[..], &pads].concat()),
        ("a second plane below a closed one", ends(8.0e-3)),
        ("a second plane where the first one ends", ends(0.0)),
        ("a second plane where the first one ends beyond the trace", ends(0.4e-3)),
    ];
    let mut n_pieces = 0;
    for (name, copper) in cases {
        for (piece, score, solved) in scored(&board(&copper)) {
            let (row, at_mm) = (piece.layer, piece.across_m[0] * 1e3);
            let range = 0.65 * solved - 1.0e-6..3.5 * solved + 1.0e-6;
            assert!(range.contains(&score), "{name}, row {row} at {at_mm:.2} mm: {score} for {solved}");
            n_pieces += 1;
        }
    }
    assert_eq!(n_pieces, 27);
}

/// What is ignored in the first cut, with the row of each.
fn ignored(board: &PcbBoard, tolerance: f64) -> Vec<(usize, Ignored)> {
    let plan = plan(board, tolerance);
    let row = |one: &Ignored| match &one.what {
        IgnoredPart::Copper { copper, .. } => copper.layer,
        IgnoredPart::Load(_) => panic!("{one:?}"),
    };
    plan.small_ones(&plan.score()).into_iter().map(|one| (row(&one), one)).collect()
}

/// Copper 5 heights away goes, and closer it just stays. What is behind a closed plane can't matter.
#[test]
fn what_is_ignored_says_why() {
    let with = |away_m: f64| {
        let from = HALF_M + away_m;
        board(&[strip(0, from, 4.0e-3, "GND"), strip(2, -9.0e-3, 9.0e-3, "GND"), strip(4, -9.0e-3, 9.0e-3, "GND")])
    };
    let reasons = |board: &PcbBoard| -> Vec<String> {
        ignored(board, 0.01).iter().map(|(row, one)| format!("{row}: {}", one.reason(board))).collect()
    };
    let behind = "4: behind the plane on In1.Cu, below 0.01 %";
    let far = reasons(&with(1.0e-3));
    assert!(far.len() == 2 && far.contains(&behind.to_owned()), "{far:?}");
    let away = far.iter().find(|why| why.starts_with("0: ")).unwrap();
    assert!(away.starts_with("0: 1.00 mm away, 0.") && away.ends_with(" %"), "{away}");
    assert_eq!(reasons(&with(0.3e-3)), [behind], "too close");
    assert!(ignored(&with(1.0e-3), 0.0).is_empty(), "without a tolerance");

    // Each strip alone is small enough, but not all of them together
    let strips = |count: usize| -> Vec<(usize, CopperFeature)> {
        let sides = [1.0, -1.0].into_iter().flat_map(|side| (0..count).map(move |i| (side, i as f64)));
        let strips = sides.map(|(side, i)| {
            let ends = [0.45e-3 + 0.3e-3 * i, 0.65e-3 + 0.3e-3 * i].map(|at: f64| side * (HALF_M + at));
            strip(0, ends[0].min(ends[1]), ends[0].max(ends[1]), "GND")
        });
        strips.chain([strip(2, -9.0e-3, 9.0e-3, "GND")]).collect()
    };
    let all = ignored(&board(&strips(4)), 0.004);
    assert!((1..8).contains(&all.len()), "{all:?}");
    assert!(ignored(&board(&strips(1)[..1].iter().chain(&strips(1)[2..]).cloned().collect::<Vec<_>>()), 0.02).len() == 1);
}

/// A plane that ends is only closed where it is. Beyond its end, the next one stays.
#[test]
fn it_is_decided_for_each_place() {
    let mut board = board(&[strip(4, -9.0e-3, 9.0e-3, "GND")]);
    let plane = CopperFeature::rect_pour([-9.0e-3, -9.0e-3], [3.0e-3, 9.0e-3], "GND");
    board.layers.iter_mut().find(|layer| layer.stackup_row == 2).unwrap().features = vec![plane];
    let config = config(0.01, 0.5e-3);
    let plan = TracePlan::single_ended(board.clone(), "SIG1", &config).unwrap();
    let simple = plan.ignoring(plan.small_ones(&plan.score())).unwrap();
    let rows = |cut: &CrossSectionPlan| -> Vec<usize> {
        cut.copper.iter().filter(|copper| copper.part != CopperPart::Signal).map(|copper| copper.layer).collect()
    };
    for cut in simple.cross_sections() {
        let expected: &[usize] = if cut.distance_m < 3.0e-3 { &[2] } else { &[4] };
        assert_eq!(rows(cut), expected, "at {}", cut.distance_m);
    }
    assert_eq!(ignored_text(&simple.features, &board), "0.00 to 3.02: GND on In2.Cu, behind the plane on In1.Cu, below 0.01 %\n");

    // It comes back if it isn't in the list any more
    let mut features = simple.features.clone();
    features.ignored.as_mut().unwrap().clear();
    let back = TracePlan::of_features(board, features, &config.cuts).unwrap();
    let copper = |plan: &TracePlan| plan.cross_sections().map(rows).collect::<Vec<_>>();
    assert_eq!(copper(&back), copper(&plan));
    // And TraceAnalysis leaves the list as it is
    let analysis = TraceAnalysis::new(back);
    assert_eq!(analysis.run().unwrap().samples.len(), plan.cross_sections().count());
}

/// The largest change of the impedance along the TDR curve, relative to it.
fn largest_change(a: &TraceProfileResults, b: &TraceProfileResults) -> f64 {
    let points = a.tdr_by_time_ps.iter().zip(&b.tdr_by_time_ps);
    points.map(|(a, b)| (a[1] / b[1] - 1.0).abs()).fold(0.0, f64::max)
}

/// As [`largest_change`], where one curve may be ahead of the other by 0.5 % of the time: without some of the copper, the
/// signal is that much faster. On a slope, that alone changes the curve at one time by more than the impedance.
fn largest_change_beside_delay(a: &TraceProfileResults, b: &TraceProfileResults) -> f64 {
    let closest = |[time_ps, ohms]: [f64; 2]| {
        let near = b.tdr_by_time_ps.iter().filter(|p| (p[0] - time_ps).abs() <= 0.005 * time_ps.abs() + 0.01);
        near.map(|p| (ohms / p[1] - 1.0).abs()).fold(f64::INFINITY, f64::min)
    };
    a.tdr_by_time_ps.iter().map(|&point| closest(point)).fold(0.0, f64::max)
}

/// The pulse sees of a pad what its score says.
#[test]
fn a_pad_counts_for_what_a_pulse_sees() {
    let with_pad = |side_m: f64| {
        let mut board = board(&[strip(2, -9.0e-3, 9.0e-3, "GND")]);
        let [min, max] = [-0.5, 0.5].map(|half| [3.0e-3 + half * side_m, half * side_m]);
        let (refdes, pin) = (Some("R1".to_owned()), Some("1".to_owned()));
        let pad = CopperFeature { role: FeatureRole::Pad, refdes, pin, ..CopperFeature::rect_pour(min, max, "SIG1") };
        board.layers[0].features.push(pad);
        let plan = plan(&board, 0.0);
        let load = plan.score().loads[0].unwrap();
        let results = TraceAnalysis::new(plan.clone()).run().unwrap();
        let mut without = plan.clone();
        without.lumped.clear();
        (load, largest_change(&TraceAnalysis::new(without).run().unwrap(), &results))
    };
    for side_m in [0.5e-3, 0.7e-3] {
        let (score, seen) = with_pad(side_m);
        assert!((0.9 * seen..1.1 * seen).contains(&score), "{score} for {seen}");
    }
}

/// With 1 %, the curves of real traces stay that close to those with everything, on far less copper.
fn stays_within_1_percent(nets: &[&str], step_m: f64) {
    let files = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    let board = Shared::new(load_gerber_dir(&files, None, BadFiles::Reject).unwrap());
    let profile = |tolerance: f64| {
        let config = config(tolerance, step_m);
        let plan = match *nets {
            [net] => TracePlan::single_ended(board.clone(), net, &config),
            [p, n] => TracePlan::differential(board.clone(), p, n, &config),
            _ => panic!("one or two nets"),
        };
        let mut analysis = TraceAnalysis::new(plan.unwrap());
        let (sender, receiver) = std::sync::mpsc::channel();
        let on_progress = move || {
            let _ = sender.send(());
        };
        let mut progress = 0.0;
        while !analysis.poll(on_progress.clone()).unwrap() {
            assert!(analysis.progress() >= progress);
            progress = analysis.progress();
            receiver.recv().unwrap();
        }
        (analysis.plan().clone(), analysis.results().unwrap())
    };
    let ((plan, all), (simple, results)) = (profile(0.0), profile(0.01));
    assert!(plan.features.ignored.is_none());
    assert_eq!(results.samples.len(), all.samples.len());
    for (a, b) in results.samples.iter().zip(&all.samples) {
        assert!((a.primary_z_ohms() / b.primary_z_ohms() - 1.0).abs() < 0.005 + 1e-6, "at {}", a.distance_m);
    }
    let change = largest_change_beside_delay(&results, &all);
    let pieces = |plan: &TracePlan| plan.cross_sections().map(|cut| cut.copper.len()).sum::<usize>();
    let loads = |plan: &TracePlan| plan.lumped.len();
    println!(
        "{nets:?}: {:.2} %, {:.2} % at the same time, copper {} to {}, loads {} to {}",
        change * 100.0, 100.0 * largest_change(&results, &all), pieces(&plan), pieces(&simple), loads(&plan), loads(&simple)
    );
    assert!(change < 0.01, "{change}");
    assert!(2 * pieces(&simple) < pieces(&plan) && loads(&simple) < loads(&plan));
    let ignored = simple.features.ignored.as_ref().unwrap();
    assert!(ignored.iter().all(|one| one.share <= 0.005 && one.reason(&board).ends_with(" %")));
    assert_eq!(loads(&plan) - loads(&simple), ignored.iter().filter(|one| matches!(one.what, IgnoredPart::Load(_))).count());
    assert!(results.caveats.iter().any(|caveat| caveat.contains("by less than 1 %")), "{:?}", results.caveats);
}

#[test]
fn a_pair_stays_within_the_tolerance() {
    stays_within_1_percent(&["/TD+", "/TD-"], 2.0e-3);
}

#[test]
fn a_trace_without_a_plane_stays_within_the_tolerance() {
    stays_within_1_percent(&["/RD+"], 2.0e-3);
}

#[test]
fn a_trace_with_three_vias_stays_within_the_tolerance() {
    stays_within_1_percent(&["/GPIO5\\SPI_CS"], 4.0e-3);
}

#[test]
fn a_tolerance_has_to_make_sense() {
    let board = board(&[strip(2, -9.0e-3, 9.0e-3, "GND")]);
    for tolerance in [-0.01, 0.5, f64::NAN] {
        let why = TracePlan::single_ended(board.clone(), "SIG1", &config(tolerance, 1.0e-3)).unwrap_err().to_string();
        assert!(why.contains("0 to 20 %"), "{why}");
    }
}
