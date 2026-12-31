//! The patterns of small boards made for it, and those of whole boards compared with `tests/saved_patterns`.
//!
//! If a change is meant to be, save the new ones, and say in the commit what changed and why:
//!
//! ```bash
//! SAVE_RESULTS=1 cargo test --release -p pcb_features --test patterns
//! ```

mod common;

use std::f64::consts::{FRAC_PI_2, FRAC_PI_6};

use common::{OLIMEX, compare, is_same, mm, moved, two_layers_from_gerber, two_layers_from_kicad};
use pcb_features::{ChosenBy, Elements, Pair, Patterns};
use pcb_import::{CopperFeature, CopperShape, PcbBoard, geometry::point_to_segment_dist};

/// Stackup rows of the traces on the demo boards.
const TOP: usize = 0;
const BOTTOM: usize = 6;
/// Of the traces, unless a test says otherwise (mm).
const WIDTH: f64 = 0.15;

/// A trace along `points` (mm).
fn trace(net: &str, points: &[[f64; 2]]) -> Vec<CopperFeature> {
    wide_trace(net, WIDTH, points)
}

fn wide_trace(net: &str, width: f64, points: &[[f64; 2]]) -> Vec<CopperFeature> {
    points.windows(2).map(|p| CopperFeature::trace_segment(mm(p[0]), mm(p[1]), width * 1e-3, net)).collect()
}

/// Straight along x, from 0 to `length`, with its centre at `y` (mm).
fn straight(net: &str, y: f64, length: f64) -> Vec<CopperFeature> {
    trace(net, &[[0.0, y], [length, y]])
}

/// A demo board with only these traces, and what is found on it.
fn find(top: Vec<Vec<CopperFeature>>, bottom: Vec<Vec<CopperFeature>>) -> Patterns {
    let mut board = PcbBoard::demo_4layer_single_ended();
    let [mut top, mut bottom] = [top, bottom].map(|traces| traces.concat());
    for layer in &mut board.layers {
        layer.features = match layer.stackup_row {
            TOP => std::mem::take(&mut top),
            BOTTOM => std::mem::take(&mut bottom),
            _ => Vec::new(),
        };
    }
    board.drills.clear();
    Patterns::find(&board, &Elements::find(&board))
}

fn on_top(traces: Vec<Vec<CopperFeature>>) -> Patterns {
    find(traces, Vec::new())
}

fn nets(found: &Patterns) -> Vec<[&str; 2]> {
    found.pairs.iter().map(|pair| pair.nets.each_ref().map(String::as_str)).collect()
}

/// The reason of the only near miss, on a board without pairs.
fn reason(found: &Patterns) -> &str {
    assert_eq!(nets(found), [[""; 2]; 0]);
    assert_eq!(found.near_misses.len(), 1, "{found:?}");
    &found.near_misses[0].reason
}

/// Lengths of the stretches, and their smallest and largest gaps (mm).
fn stretches(pair: &Pair) -> Vec<[f64; 3]> {
    let round = |value_m: f64| (value_m * 1e6).round() / 1e3;
    let one = |stretch: &pcb_features::PairStretch| {
        let [min, max] = stretch.gap_m();
        [stretch.length_m(), min, max].map(round)
    };
    pair.stretches.iter().map(one).collect()
}

#[test]
fn two_traces_side_by_side_are_a_pair() {
    let found = on_top(vec![straight("D_N", 0.0, 10.0), trace("D_P", &[[12.0, 0.35], [2.0, 0.35]])]);
    assert_eq!(nets(&found), [["D_P", "D_N"]]);
    let pair = &found.pairs[0];
    assert_eq!(pair.chosen_by, ChosenBy::Names);
    assert_eq!(stretches(pair), [[8.0, 0.2, 0.2]]);
    let ends = pair.stretches[0].ends().unwrap().map(|p| p.map(|v| (v * 1e6).round() / 1e3));
    assert_eq!(ends, [[2.0, 0.175], [10.0, 0.175]]);
    assert_eq!(found.pair_of("D_N"), Some(pair));
    assert_eq!(found.pair_of("D"), None);

    let found = on_top(vec![straight("RX", 0.0, 10.0), straight("TX", 0.35, 10.0)]);
    assert_eq!(nets(&found), [["RX", "TX"]]);
    assert_eq!(found.pairs[0].chosen_by, ChosenBy::Alone);
}

/// The three on a bus look alike, so only the names can tell.
#[test]
fn names_choose_between_several() {
    let bus = |names: [&str; 3]| {
        on_top(names.into_iter().zip([0.0, 0.35, 0.7]).map(|(net, y)| straight(net, y, 10.0)).collect())
    };
    assert_eq!(nets(&bus(["A", "D_P", "D_N"])), [["D_P", "D_N"]]);
    assert_eq!(nets(&bus(["D_P", "D_N", "A"])), [["D_P", "D_N"]]);

    let found = bus(["A", "B", "C"]);
    assert!(found.pairs.is_empty());
    let reasons: Vec<&str> = found.near_misses.iter().map(|miss| miss.reason.as_str()).collect();
    assert_eq!(reasons, [
        "B is also beside C for 10.00 mm, and no name says which one it belongs to",
        "B is also beside A for 10.00 mm, and no name says which one it belongs to",
    ]);
    // Names count for nothing if the traces are apart, and the closest is no partner if they name another one
    let found = on_top(vec![straight("D_P", 0.0, 10.0), straight("A", 0.35, 10.0), straight("D_N", 9.0, 10.0)]);
    assert_eq!(reason(&found), "their traces are nowhere side by side");
    assert_eq!(found.misses_of("D_N").count(), 1);
    assert_eq!(found.misses_of("A").count(), 0);
}

#[test]
fn a_third_trace_further_away_or_of_ground_leaves_two_alone() {
    let with = |net: &str, y: f64| on_top(vec![straight("A", 0.0, 10.0), straight("B", 0.35, 10.0), straight(net, y, 10.0)]);
    // Its gap is twice that of the two, or a little less
    assert_eq!(nets(&with("C", 0.9)), [["A", "B"]]);
    assert!(with("C", 0.89).pairs.is_empty());
    assert_eq!(nets(&with("GND", 0.7)), [["A", "B"]]);
    assert_eq!(nets(&with("+3V3", 0.7)), [["A", "B"]]);
    // Beside it for a quarter of the way, or a little more
    let with = |length: f64| on_top(vec![straight("A", 0.0, 10.0), straight("B", 0.35, 10.0), straight("C", 0.7, length)]);
    assert_eq!(nets(&with(2.4)), [["A", "B"]]);
    assert!(with(2.6).pairs.is_empty());
}

#[test]
fn traces_that_only_just_fail_say_why() {
    let named = |p: Vec<CopperFeature>, n: Vec<CopperFeature>| on_top(vec![p, n]);
    // Up to 0.5 mm, or three widths of the wider one
    assert_eq!(named(straight("D+", 0.0, 10.0), straight("D-", 0.65, 10.0)).pairs.len(), 1);
    let found = named(straight("D+", 0.0, 10.0), straight("D-", 0.651, 10.0));
    assert_eq!(reason(&found), "their traces are nowhere side by side");
    let wide = |net: &str, y: f64| wide_trace(net, 0.3, &[[0.0, y], [10.0, y]]);
    assert_eq!(named(wide("D+", 0.0), wide("D-", 1.2)).pairs.len(), 1);
    assert_eq!(named(wide("D+", 0.0), wide("D-", 1.201)).pairs.len(), 0);
    assert_eq!(named(wide("D+", 0.0), straight("D-", 1.12, 10.0)).pairs.len(), 1);
    assert_eq!(named(wide("D+", 0.0), straight("D-", 1.13, 10.0)).pairs.len(), 0);

    // For a quarter of the shorter one
    let away = |x: f64| trace("D-", &[[0.0, 0.35], [x, 0.35], [x, 0.35 + 10.0 - x]]);
    assert_eq!(named(straight("D+", 0.0, 20.0), away(2.6)).pairs.len(), 1);
    let found = named(straight("D+", 0.0, 20.0), away(2.4));
    assert_eq!(reason(&found), "only 2.40 mm of the 10.00 mm of D- is beside the other, and a pair needs a quarter");
    assert!((found.near_misses[0].at[0] - 1.2e-3).abs() < 1e-9, "where they are side by side");

    let found = find(vec![straight("D+", 0.0, 10.0)], vec![straight("D-", 0.35, 10.0)]);
    assert_eq!(reason(&found), "they have no traces on the same layer");
    let found = on_top(vec![straight("D+", 0.0, 10.0), straight("GND", 0.3, 10.0), straight("D-", 0.6, 10.0)]);
    assert_eq!(reason(&found), "other copper is between them for 10.00 mm");
    let pour = CopperFeature::rect_pour(mm([-1.0, 0.25]), mm([11.0, 0.35]), "GND");
    let cut = CopperFeature::clear_rect(mm([-1.0, 0.2]), mm([11.0, 0.4]));
    let found = on_top(vec![vec![pour.clone()], straight("D+", 0.0, 10.0), straight("D-", 0.6, 10.0)]);
    assert_eq!(reason(&found), "other copper is between them for 10.00 mm");
    let found = on_top(vec![vec![pour, cut], straight("D+", 0.0, 10.0), straight("D-", 0.6, 10.0)]);
    assert_eq!(found.pairs.len(), 1, "that copper is cut away");
}

/// Without names there is more to ask for.
#[test]
fn two_unnamed_traces_have_to_be_long_and_alike() {
    let found = |a: Vec<CopperFeature>, b: Vec<CopperFeature>| on_top(vec![a, b]);
    assert_eq!(found(straight("A", 0.0, 5.1), straight("B", 0.35, 5.1)).pairs.len(), 1);
    assert_eq!(found(straight("A", 0.0, 4.9), straight("B", 0.35, 4.9)), Patterns::default());
    assert_eq!(found(straight("A", 0.0, 10.0), straight("B", 0.35, 19.0)).pairs.len(), 1);
    assert_eq!(found(straight("A", 0.0, 10.0), straight("B", 0.35, 21.0)), Patterns::default());
    let wider = |width: f64| found(straight("A", 0.0, 10.0), wide_trace("B", width, &[[0.0, 0.5], [10.0, 0.5]]));
    assert_eq!(wider(0.16).pairs.len(), 1);
    assert_eq!(
        reason(&wider(0.2)),
        "their traces are 0.150 and 0.200 mm wide, and no name says that they belong together"
    );
    assert_eq!(found(straight("+5V", 0.0, 10.0), straight("B", 0.35, 10.0)), Patterns::default());
    // At an angle
    let slanted = trace("B", &[[0.0, 0.3], [10.0, 0.5]]);
    assert_eq!(stretches(&found(straight("A", 0.0, 10.0), slanted).pairs[0]), [[10.001, 0.15, 0.35]]);
    assert_eq!(found(straight("A", 0.0, 1.0), trace("B", &[[0.0, 0.3], [6.0, 1.3]])), Patterns::default());
}

/// A stretch goes on round a bend, and ends where one of the two leaves.
#[test]
fn a_stretch_goes_as_far_as_both_run_side_by_side() {
    let shift = 0.35 * (std::f64::consts::PI / 8.0).tan();
    let d = 0.35 / 2f64.sqrt();
    let inner = trace("D+", &[[0.0, 0.35], [5.0 - shift, 0.35], [8.0 - d, 3.0 + d]]);
    let outer = trace("D-", &[[0.0, 0.0], [5.0, 0.0], [8.0, 3.0]]);
    let found = on_top(vec![inner, outer]);
    let pair = &found.pairs[0];
    assert_eq!(pair.stretches.len(), 1, "{pair:?}");
    assert_eq!(pair.stretches[0].parts.len(), 2);
    assert_eq!(pair.traces().len(), 4);
    // With the corner of the outer one, up to where the first one ends
    let whole_m = 5.0e-3 + 3.0e-3 * 2f64.sqrt();
    assert!((whole_m - 0.03e-3..whole_m).contains(&pair.beside_m[1]), "{pair:?}");
    assert!((pair.beside_m[0] - pair.traces_m[0]).abs() < 1e-9);

    // Two arcs around the same point, each between straight pieces
    let arc = |net: &str, radius: f64| {
        let mut all = trace(net, &[[0.0, -radius], [-4.0, -radius]]);
        let mut one = CopperFeature::trace_segment([0.0; 2], [0.0; 2], WIDTH * 1e-3, net);
        one.shape = CopperShape::Arc {
            center: [0.0; 2], radius_m: radius * 1e-3, start_rad: -FRAC_PI_2, sweep_rad: FRAC_PI_2, width_m: WIDTH * 1e-3,
        };
        all.push(one);
        all.extend(trace(net, &[[radius, 0.0], [radius, 4.0]]));
        all
    };
    let found = on_top(vec![arc("D+", 1.0), arc("D-", 1.35)]);
    let [[length, min, max]] = stretches(&found.pairs[0])[..] else { panic!("{:?}", found.pairs) };
    assert!((length - 8.0 - FRAC_PI_2 * 1.175).abs() < 0.02 && min > 0.199 && max < 0.202, "{length} {min} {max}");

    // A detour to match the lengths
    let detour = trace("D+", &[[0.0, 0.35], [4.0, 0.35], [4.0, 1.5], [5.0, 1.5], [5.0, 0.35], [10.0, 0.35]]);
    let found = on_top(vec![detour, straight("D-", 0.0, 10.0)]);
    assert_eq!(stretches(&found.pairs[0]), [[4.0, 0.2, 0.2], [5.0, 0.2, 0.2]]);
}

/// Each net is in one pair at most, its parts are on its traces, and the lengths add up.
#[test]
fn what_is_found_holds_together() {
    for board in [&*OLIMEX, &two_layers_from_gerber(), &PcbBoard::demo_4layer_differential()] {
        let elements = Elements::find(board);
        let found = Patterns::find(board, &elements);
        assert_eq!(found, Patterns::find(board, &Elements::copper_of(board)), "the planes don't matter");
        assert!(!found.pairs.is_empty());
        for pair in &found.pairs {
            for net in &pair.nets {
                assert_eq!(found.pairs.iter().filter(|other| other.has(net)).count(), 1);
            }
            assert!((0..2).all(|i| pair.beside_m[i] <= pair.traces_m[i]));
            let mean_m = 0.5 * (pair.beside_m[0] + pair.beside_m[1]);
            assert!((pair.length_m() - mean_m).abs() < 1e-9, "{pair:?}");
            for stretch in &pair.stretches {
                for part in &stretch.parts {
                    assert!(part.gap_m.iter().all(|gap_m| *gap_m > 0.0));
                    for (i, line) in part.lines.iter().enumerate() {
                        let segment = &elements.traces[part.traces[i]];
                        assert_eq!((segment.layer, segment.net.as_ref()), (stretch.layer, Some(&pair.nets[i])));
                        let [a, b] = segment.ends;
                        assert!(line.iter().all(|p| point_to_segment_dist(*p, a, b) < 1e-9), "{part:?}");
                    }
                }
                for parts in stretch.parts.windows(2) {
                    let [before, after] = [parts[0].middle()[1], parts[1].middle()[0]];
                    assert!((before[0] - after[0]).hypot(before[1] - after[1]) < 0.3e-3, "they follow each other");
                }
            }
        }
    }
}

#[test]
fn a_turned_mirrored_or_moved_board_has_the_same_pairs() {
    let of = |board: &PcbBoard| Patterns::find(board, &Elements::copper_of(board));
    let before = of(&OLIMEX);
    for (angle_rad, mirrored, by) in
        [(0.0, false, [0.1, -0.2]), (0.0, true, [0.0; 2]), (FRAC_PI_2, true, [0.03, 0.0]), (FRAC_PI_6, false, [0.0; 2])]
    {
        let after = of(&moved(&OLIMEX, angle_rad, mirrored, by));
        assert_eq!(nets(&before), nets(&after));
        for (a, b) in before.pairs.iter().zip(&after.pairs) {
            // In another order
            let sorted = |pair: &Pair| {
                let mut all: Vec<_> = pair.stretches.iter().map(|s| (s.layer, s.parts.len(), s.length_m())).collect();
                all.sort_by(|a, b| (a.0, a.2).partial_cmp(&(b.0, b.2)).unwrap());
                all
            };
            let (a, b) = (sorted(a), sorted(b));
            assert_eq!(a.len(), b.len(), "turned by {angle_rad}: {a:?}\n{b:?}");
            assert!(a.iter().zip(&b).all(|(a, b)| (a.0, a.1) == (b.0, b.1) && (a.2 - b.2).abs() < 1e-8), "{a:?} {b:?}");
        }
        let misses = |found: &Patterns| found.near_misses.iter().map(|miss| miss.nets.clone()).collect::<Vec<_>>();
        assert_eq!(misses(&before), misses(&after));
    }
}

/// Without the numbers of the traces, which depend on the order in the files.
#[test]
fn a_board_has_the_same_pairs_from_kicad_and_gerber_files() {
    let lines = |board: &PcbBoard| -> Vec<String> {
        let text = Patterns::find(board, &Elements::find(board)).to_text(board);
        text.lines().map(|line| line.split(" traces=").next().unwrap().to_owned()).collect()
    };
    let (gerber, kicad) = (lines(&two_layers_from_gerber()), lines(&two_layers_from_kicad()));
    assert_eq!(gerber.len(), kicad.len());
    for (a, b) in gerber.iter().zip(&kicad) {
        assert!(is_same(a, b), "{a}\n{b}");
    }
}

/// Between the two traces and on them, on the layers that can be seen.
#[test]
fn a_click_finds_the_pair_at_a_place() {
    let side_by_side = |net: &str, y: f64| {
        vec![straight(&format!("{net}+"), y, 10.0), straight(&format!("{net}-"), y + 0.35, 10.0)]
    };
    let found = find([side_by_side("A", 0.0), side_by_side("B", 2.0)].concat(), side_by_side("C", 0.0));
    let at = |rows: &[usize], y: f64| {
        let places: Vec<_> = rows.iter().map(|&row| (row, mm([5.0, y]))).collect();
        let names = found.pairs_at(&places, 0.1e-3).into_iter().map(|i| found.pairs[i].nets[0].as_str());
        names.collect::<Vec<&str>>()
    };
    assert_eq!(at(&[TOP], 0.175), ["A+"]);
    assert_eq!(at(&[TOP, BOTTOM], -0.17), ["A+", "C+"]);
    assert_eq!(at(&[BOTTOM, TOP], 0.52), ["C+", "A+"]);
    assert_eq!(at(&[TOP], -0.18), [""; 0]);
    assert_eq!(at(&[TOP, BOTTOM], 2.0), ["B+"]);
    assert_eq!(at(&[], 0.175), [""; 0]);
}

#[test]
fn can_be_saved_as_json() {
    let board = PcbBoard::demo_4layer_differential();
    let found = Patterns::find(&board, &Elements::find(&board));
    let loaded: Patterns = serde_json::from_str(&serde_json::to_string(&found).unwrap()).unwrap();
    assert_eq!(loaded.to_text(&board), found.to_text(&board));
}

#[test]
fn whole_boards_have_the_saved_patterns() {
    for (name, board) in [
        ("demo", &PcbBoard::demo_4layer_single_ended()),
        ("demo_pair", &PcbBoard::demo_4layer_differential()),
        ("two_layers", &two_layers_from_kicad()),
        ("olimex", &OLIMEX),
    ] {
        compare(&format!("saved_patterns/{name}"), &Patterns::find(board, &Elements::find(board)).to_text(board));
    }
}
