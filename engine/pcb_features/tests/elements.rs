//! The elements of small boards made for it, and those of whole boards compared with `tests/saved_elements`.
//!
//! If a change is meant to be, save the new ones, and say in the commit what changed and why:
//!
//! ```bash
//! SAVE_RESULTS=1 cargo test --release -p pcb_features --test elements
//! ```

use std::{
    collections::BTreeMap,
    f64::consts::{FRAC_PI_2, FRAC_PI_6},
    fmt::Write as _,
    fs,
    path::{Path, PathBuf},
    sync::LazyLock,
};

use pcb_features::{
    ElementId, ElementUse, Elements, NearMiss, Opening, PlaneAt, Source, TraceConfig, TraceFeatures, TraceSetup, UseKind,
};
use pcb_import::{
    BadFiles, CopperFeature, CopperShape, DrillHole, FeatureRole, PcbBoard, Polarity, load_gerber_dir, load_kicad_pcb,
};

/// The saved text has 4 digits after the point (mm and mm²), and the last one may be rounded either way.
const TOLERANCE: f64 = 1.5e-4;
/// Stackup row of the first plane of the demo boards.
const PLANE: usize = 2;

static OLIMEX: LazyLock<PcbBoard> =
    LazyLock::new(|| load_gerber_dir(&data("olimex_esp32_poe_m2/gerbers"), None, BadFiles::Reject).unwrap());

fn data(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards").join(path)
}

fn two_layers_from_gerber() -> PcbBoard {
    load_gerber_dir(&data("via_2_layer_differential/output"), None, BadFiles::LeaveOut).unwrap()
}

fn two_layers_from_kicad() -> PcbBoard {
    let name = "via_2_layer_differential.kicad_pcb";
    let text = fs::read_to_string(data("via_2_layer_differential").join(name)).unwrap();
    load_kicad_pcb(name, &text, None, BadFiles::LeaveOut).unwrap()
}

fn mm(at: [f64; 2]) -> [f64; 2] {
    at.map(|v| v * 1e-3)
}

/// From one corner to the other (mm).
fn pour(min: [f64; 2], max: [f64; 2], net: &str) -> CopperFeature {
    CopperFeature::rect_pour(mm(min), mm(max), net)
}

fn cut(min: [f64; 2], max: [f64; 2]) -> CopperFeature {
    CopperFeature::clear_rect(mm(min), mm(max))
}

/// A board with only `features` on row [`PLANE`], and `drills`.
fn board_with(features: Vec<CopperFeature>, drills: Vec<DrillHole>) -> PcbBoard {
    let mut board = PcbBoard::demo_4layer_single_ended();
    for layer in &mut board.layers {
        layer.features = if layer.stackup_row == PLANE { features.clone() } else { Vec::new() };
    }
    board.drills = drills;
    board
}

fn plane_with(features: Vec<CopperFeature>) -> Elements {
    Elements::find(&board_with(features, Vec::new()))
}

/// Middle, size and area of each opening, in millimetres.
fn openings(found: &Elements) -> Vec<([f64; 2], [f64; 2], f64)> {
    let round = |v: f64| (v * 1e6).round() / 1e6;
    let one = |opening: &Opening| {
        let name = opening.name();
        let [center, size] = [name.center, name.size_m].map(|v| v.map(|v| round(v * 1e3)));
        (center, size, round(opening.region.area_m2() * 1e6))
    };
    found.openings.iter().map(one).collect()
}

fn reasons(found: &Elements) -> Vec<&str> {
    found.near_misses.iter().map(|miss: &NearMiss| miss.reason.as_str()).collect()
}

fn hole(at: [f64; 2], layers: [usize; 2], net: Option<&str>) -> DrillHole {
    let mut hole = PcbBoard::demo_4layer_single_ended().drills[0].clone();
    (hole.center, hole.net) = (mm(at), net.map(str::to_owned));
    [hole.start_layer, hole.end_layer] = layers;
    hole
}

#[test]
fn a_slot_is_an_opening_until_it_reaches_the_edge_of_the_plane() {
    let plane = || pour([0.0, 0.0], [10.0, 10.0], "GND");
    let closed = plane_with(vec![plane(), cut([0.01, 4.0], [6.01, 5.0])]);
    assert_eq!(openings(&closed), [([3.01, 4.5], [6.0, 1.0], 6.0)]);
    assert!(closed.near_misses.is_empty());
    assert!(matches!(closed.plane_at(PLANE, mm([3.0, 4.5])), Some(PlaneAt::Opening(_))));
    assert_eq!(closed.plane_at(PLANE, mm([3.0, 6.0])), Some(PlaneAt::Copper));
    assert_eq!(closed.plane_at(PLANE, mm([50.0, 6.0])), Some(PlaneAt::Outside));
    assert_eq!(closed.plane_at(0, mm([3.0, 6.0])), None, "no planes on that layer");

    let open = plane_with(vec![plane(), cut([-0.01, 4.0], [6.0, 5.0])]);
    assert!(open.openings.is_empty());
    assert_eq!(open.plane_at(PLANE, mm([3.0, 4.5])), Some(PlaneAt::Outside));
    assert!((open.planes[0].area_m2 * 1e6 - 94.0).abs() < 1e-6);
}

#[test]
fn a_crack_and_a_small_pour_are_only_nearly_something() {
    let plane = || pour([0.0, 0.0], [10.0, 10.0], "GND");
    let found = plane_with(vec![plane(), cut([1.0, 1.0], [1.09, 1.1]), cut([3.0, 1.0], [3.11, 1.1])]);
    assert_eq!(openings(&found).len(), 1);
    assert_eq!(reasons(&found), ["a crack of 0.0090 mm², and an opening has 0.01 mm² or more"]);

    let found = plane_with(vec![pour([0.0, 0.0], [4.9, 5.0], "A"), pour([9.0, 0.0], [14.1, 5.0], "B")]);
    let nets: Vec<_> = found.planes.iter().map(|plane| plane.net.as_deref()).collect();
    assert_eq!(nets, [Some("B")]);
    assert_eq!(reasons(&found), ["24.50 mm² of pour, and a plane has 25 mm² or more"]);
}

/// The one between two planes is in both, and a plane in an opening is an island in it.
#[test]
fn an_opening_says_which_planes_are_around_it() {
    let found = plane_with(vec![
        pour([0.0, 0.0], [20.0, 20.0], "GND"),
        cut([4.0, 4.0], [16.0, 16.0]),
        pour([5.0, 5.0], [15.0, 15.0], "+3V3"),
        cut([9.0, 9.0], [11.0, 11.0]),
    ]);
    assert_eq!(openings(&found), [([10.0, 10.0], [12.0, 12.0], 44.0), ([10.0, 10.0], [2.0, 2.0], 4.0)]);
    let [ring, middle] = &found.openings[..] else { unreachable!() };
    assert_eq!((ring.nets.clone(), ring.region.islands.len()), (vec![Some("GND".to_owned())], 1));
    assert_eq!(middle.nets, [Some("+3V3".to_owned())]);
    assert!(!ring.name().is_same(&middle.name()));
    assert_eq!(found.opening(&middle.name()), Some(middle));

    // Two halves that touch at both ends of a slot
    let found = plane_with(vec![
        pour([0.0, 0.0], [10.0, 10.0], "GND"),
        pour([10.0, 0.0], [20.0, 10.0], "+3V3"),
        cut([9.0, 2.0], [11.0, 8.0]),
    ]);
    assert_eq!(found.openings[0].nets, [Some("+3V3".to_owned()), Some("GND".to_owned())]);
}

/// Later copper covers what was cut out before, and the order of what doesn't meet doesn't matter.
#[test]
fn copper_is_drawn_and_cut_in_order() {
    let found = plane_with(vec![
        cut([1.0, 1.0], [2.0, 2.0]),
        pour([0.0, 0.0], [10.0, 10.0], "GND"),
        cut([4.0, 4.0], [8.0, 8.0]),
        pour([3.0, 3.0], [6.0, 9.0], "GND"),
        cut([4.0, 4.0], [5.0, 5.0]),
    ]);
    assert_eq!(openings(&found), [([4.5, 4.5], [1.0, 1.0], 1.0), ([7.0, 6.0], [2.0, 4.0], 8.0)]);

    let pair = |x: f64| [pour([x, 0.0], [x + 6.0, 9.0], "GND"), cut([x + 1.0, 1.0], [x + 2.0, 3.0])];
    let one_by_one = plane_with([pair(0.0), pair(7.0), pair(14.0)].concat());
    let ([a, b], [c, d], [e, f]) = (pair(0.0), pair(7.0), pair(14.0));
    let together = plane_with(vec![a, c, e, b, d, f]);
    assert_eq!(openings(&one_by_one).len(), 3);
    assert_eq!(openings(&one_by_one), openings(&together));
}

/// KiCad links a hole to the edge by a cut of no width, and other programs write it as a hole.
#[test]
fn a_keyhole_is_the_same_as_a_hole() {
    let hole = [[4.0, 4.0], [4.0, 6.0], [7.0, 6.0], [7.0, 4.0]].map(mm);
    let outer = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]].map(mm);
    let keyhole = [&[outer[0]], &hole[..], &[hole[0]], &outer[..]].concat();
    for (outer, holes) in [(outer.to_vec(), vec![hole.to_vec()]), (keyhole, Vec::new())] {
        // Either way around
        for reverse in [false, true] {
            let mut outer = outer.clone();
            if reverse {
                outer.reverse();
            }
            let mut plane = pour([0.0, 0.0], [1.0, 1.0], "GND");
            plane.shape = CopperShape::Polygon { outer, holes: holes.clone() };
            assert_eq!(openings(&plane_with(vec![plane])), [([5.5, 5.0], [3.0, 2.0], 6.0)]);
        }
    }
}

/// What is cut out has the shape that it is drawn with.
#[test]
fn every_shape_can_be_an_opening() {
    let (center, half_turn) = (mm([5.0, 5.0]), std::f64::consts::PI);
    let rounded = |corner_mm: f64, rotation_rad: f64| CopperShape::RoundedRect {
        center,
        width_m: 3.0e-3,
        height_m: 1.0e-3,
        corner_radius_m: corner_mm * 1e-3,
        rotation_rad,
    };
    let arc = CopperShape::Arc { center, radius_m: 2.0e-3, start_rad: 0.0, sweep_rad: half_turn, width_m: 0.5e-3 };
    let quarter_mm2 = std::f64::consts::PI * 0.25;
    for (shape, size, area_mm2) in [
        (CopperShape::Circle { center, radius_m: 1.0e-3 }, [2.0, 2.0], half_turn),
        (CopperShape::Segment { a: mm([4.0, 5.0]), b: mm([6.0, 5.0]), width_m: 1.0e-3 }, [3.0, 1.0], 2.0 + quarter_mm2),
        (rounded(0.0, 0.0), [3.0, 1.0], 3.0),
        (rounded(0.5, FRAC_PI_2), [1.0, 3.0], 2.0 + quarter_mm2),
        (arc, [4.5, 2.5], half_turn * 2.0 * 0.5 + quarter_mm2 * 0.25),
    ] {
        let mut hole = CopperFeature::clear_circle(center, 0.0);
        hole.shape = shape.clone();
        let found = openings(&plane_with(vec![pour([0.0, 0.0], [10.0, 10.0], "GND"), hole]));
        let [(_, found_size, found_mm2)] = found[..] else { panic!("{shape:?}: {found:?}") };
        assert!((0..2).all(|i| (found_size[i] - size[i]).abs() < 0.005), "{shape:?}: {found_size:?}");
        assert!((found_mm2 / area_mm2 - 1.0).abs() < 0.005, "{shape:?}: {found_mm2} and not {area_mm2}");
    }
}

#[test]
fn a_via_joins_the_layers_with_copper_at_its_hole() {
    let plane = || pour([0.0, 0.0], [10.0, 10.0], "GND");
    let mut drills = vec![
        hole([2.0, 2.0], [0, 6], Some("GND")),
        // In an antipad, though it has the net of the plane
        hole([5.0, 5.0], [0, 6], Some("GND")),
        hole([2.0, 8.0], [0, 6], Some("SIG")),
        // Ends before the plane, and just reaches it
        hole([8.0, 2.0], [0, 0], Some("GND")),
        hole([8.0, 8.0], [0, PLANE], Some("GND")),
        hole([8.0, 5.0], [0, 6], None),
    ];
    drills[5].plated = false;
    let antipad = CopperFeature::clear_circle(mm([5.0, 5.0]), 0.5e-3);
    let found = Elements::find(&board_with(vec![plane(), antipad.clone()], drills.clone()));
    let joins: Vec<_> = found.vias.iter().map(|via| via.joins.clone()).collect();
    assert_eq!(joins, [vec![PLANE], vec![], vec![], vec![], vec![PLANE]]);
    assert_eq!(found.openings[0].drills, [1]);
    assert_eq!(reasons(&found), ["the hole of Ø0.30 mm isn't plated"]);

    // A pad in the antipad joins it again
    let pad = CopperFeature::round_pad(mm([5.0, 5.0]), 0.6e-3, Some("GND".into()));
    let found = Elements::find(&board_with(vec![plane(), antipad, pad], drills));
    assert_eq!((found.vias[1].joins.clone(), found.vias[1].pad_diameter_m(PLANE)), (vec![PLANE], Some(0.6e-3)));
}

#[test]
fn a_dot_is_no_trace() {
    let dot = |x: f64| CopperFeature::trace_segment(mm([1.0, 1.0]), mm([x, 1.0]), 0.2e-3, "SIG");
    let found = plane_with(vec![dot(1.0), dot(1.001)]);
    assert_eq!((found.traces.len(), found.traces[0].feature), (1, 1));
    assert_eq!(reasons(&found), ["its ends are in the same place"]);
}

/// The features of a trace name the openings that they are in. The antipads of the pair overlap, so both vias are in one.
#[test]
fn gaps_and_vias_name_their_openings() {
    for (board, nets) in [
        (PcbBoard::demo_4layer_single_ended(), &["SIG1"][..]),
        (PcbBoard::demo_4layer_differential(), &["USB_DP", "USB_DN"]),
    ] {
        let config = TraceConfig::default();
        let setup = match *nets {
            [net] => TraceSetup::single_ended(&board, net, &config),
            [p, n] => TraceSetup::differential(&board, p, n, &config),
            _ => unreachable!(),
        };
        let found = TraceFeatures::find(&board, &setup.unwrap()).unwrap();
        for gap in &found.plane_gaps {
            assert_eq!(gap.opening.unwrap().center.map(|v| (v * 1e6).round()), [4000.0, 0.0]);
        }
        let via = found.vias().next().unwrap();
        for layer in &via.layers {
            for (i, opening) in layer.openings.iter().enumerate() {
                let is_expected = matches!(layer.layer, 2 | 4) && i < nets.len();
                assert_eq!(opening.is_some(), is_expected, "{layer:?}");
                let Some(opening) = opening else { continue };
                assert!((0..2).all(|k| (opening.center[k] - via.center()[k]).abs() < 1e-8), "{layer:?}");
            }
        }
    }
}

/// The rows of the copper layers of a demo board, seen from the top at `at` (mm).
fn from_top(at: [f64; 2]) -> [(usize, [f64; 2]); 4] {
    [0, PLANE, 4, 6].map(|row| (row, mm(at)))
}

/// All that is at a place, with the pour that covers it all last.
#[test]
fn a_click_finds_the_small_things_first() {
    use ElementId::{Area, Opening, Plane, Trace, Via};
    let found = Elements::find(&PcbBoard::demo_4layer_single_ended());
    let at = |p: [f64; 2]| found.at(&from_top(p), 0.05e-3);
    // The pads, traces and vias are in the order of the board: see `demo.txt`
    assert_eq!(at([4.0, 0.0]), [Trace(0), Opening(0), Plane(1), Area(2)]);
    assert_eq!(at([4.0, 1.0]), [Opening(0), Plane(1), Area(2)]);
    assert_eq!(at([0.0, 5.0]), [Plane(0), Area(1), Plane(1), Area(2)]);
    assert_eq!(at([0.0, 0.2]), [Trace(0), Plane(0), Area(1), Plane(1), Area(2)], "near the trace");
    assert_eq!(at([12.0, 2.0])[..2], [Via(0), Area(0)]);
    assert_eq!(at([50.0, 0.0]), []);
    // What is hidden can't be found, and from below the last layer is the first
    assert_eq!(found.at(&from_top([4.0, 0.0])[..1], 0.0), [Trace(0)]);
    let mut from_below = from_top([0.0, 5.0]);
    from_below.reverse();
    assert_eq!(found.at(&from_below, 0.0)[0], Plane(1));
}

/// From an opening down to the copper, and up to the trace over it.
#[test]
fn an_element_says_what_it_was_made_from_and_what_uses_it() {
    use ElementId::{Area, Opening, Plane, Trace, Via};
    let copper = |layer, feature| Source::Copper { layer, feature };
    let board = PcbBoard::demo_4layer_single_ended();
    let found = Elements::find(&board);
    assert_eq!(found.sources(&board, Opening(0)), [Source::Element(Plane(0)), copper(PLANE, 1)]);
    assert_eq!(found.sources(&board, Opening(1)), [Source::Element(Plane(0)), copper(PLANE, 2)]);
    assert_eq!(found.sources(&board, Plane(0)), [Source::Element(Area(1))]);
    assert_eq!(found.sources(&board, Area(1)), [copper(PLANE, 0)]);
    assert_eq!(found.sources(&board, Trace(0)), [copper(0, 0)]);
    let pads = [Area(0), Area(3)].map(Source::Element);
    assert_eq!(found.sources(&board, Via(0)), [Source::Hole(0), pads[0], pads[1]]);

    assert_eq!(found.made_of(Plane(0)), [Opening(0), Opening(1)]);
    assert_eq!(found.made_of(Area(1)), [Plane(0)]);
    assert_eq!(found.made_of(Area(0)), [Via(0)]);
    assert_eq!(found.through(Via(0)), [Opening(1), Opening(2)]);
    assert_eq!(found.through(Opening(1)), [Via(0)]);
    assert_eq!(found.through(Opening(0)), []);

    let setup = TraceSetup::single_ended(&board, "SIG1", &TraceConfig::default()).unwrap();
    let trace = TraceFeatures::find(&board, &setup).unwrap();
    let uses = |id| -> Vec<(UseKind, Option<[f64; 2]>)> {
        let round = |range: [f64; 2]| range.map(|v| (v * 1e4).round() / 10.0);
        trace.uses_of(&found, id).iter().map(|ElementUse { kind, range_m }| (*kind, range_m.map(round))).collect()
    };
    // 6 mm, then 2.83 and 4 mm to the via
    assert_eq!(uses(Trace(2)), [(UseKind::Line, Some([0.0, 12.8]))]);
    assert_eq!(uses(Trace(3)).len(), 1);
    assert_eq!(uses(Opening(0)), [(UseKind::Gap, Some([3.0, 5.0]))]);
    assert_eq!(uses(Opening(1)), [(UseKind::Via, Some([12.8; 2]))]);
    assert_eq!(uses(Via(0)), [(UseKind::Via, Some([12.8; 2]))]);
    assert_eq!(uses(Via(1)), [(UseKind::ReturnVia, Some([12.8; 2]))]);
    assert_eq!(uses(Plane(0)), [(UseKind::Ground, None)]);
}

/// On a real board, a click on each element finds it, and each is made from something.
#[test]
fn every_element_can_be_clicked_and_has_a_source() {
    let board = &*OLIMEX;
    let found = Elements::find(board);
    let is_at = |id: ElementId, layer: usize, p: [f64; 2]| found.at(&[(layer, p)], 0.0).contains(&id);
    for (i, trace) in found.traces.iter().enumerate() {
        assert!(is_at(ElementId::Trace(i), trace.layer, trace.ends[0]), "{trace:?}");
    }
    for (i, via) in found.vias.iter().enumerate() {
        assert!(is_at(ElementId::Via(i), via.hole.start_layer, via.hole.center), "{via:?}");
        let openings = found.through(ElementId::Via(i));
        assert!(openings.iter().all(|&opening| found.through(opening).contains(&ElementId::Via(i))));
    }
    for (i, plane) in found.planes.iter().enumerate() {
        // The outline is the edge of the copper, so it isn't in the openings either
        let area_m2: f64 = plane.pieces.iter().map(|piece| piece.area_m2()).sum();
        assert!((area_m2 - plane.area_m2).abs() < 1e-12);
        assert_eq!(found.sources(board, ElementId::Plane(i)).len(), plane.features.len());
    }
    for (i, opening) in found.openings.iter().enumerate() {
        let id = ElementId::Opening(i);
        let sources = found.sources(board, id);
        assert_eq!(sources.len(), opening.nets.len(), "KiCad draws its pours around the openings: {sources:?}");
        for source in sources {
            let Source::Element(plane) = source else { panic!("{source:?}") };
            assert!(found.made_of(plane).contains(&id));
        }
    }
}

/// Turned by `angle_rad`, then mirrored at the x axis or not, and moved (metres).
fn moved(board: &PcbBoard, angle_rad: f64, mirrored: bool, by: [f64; 2]) -> PcbBoard {
    let sign = if mirrored { -1.0 } else { 1.0 };
    let (sin, cos) = angle_rad.sin_cos();
    let place = |[x, y]: [f64; 2]| [x * cos - y * sin + by[0], sign * (x * sin + y * cos) + by[1]];
    let mut board = board.clone();
    for feat in board.layers.iter_mut().flat_map(|layer| &mut layer.features) {
        match &mut feat.shape {
            CopperShape::Segment { a, b, .. } => [*a, *b] = [*a, *b].map(place),
            CopperShape::Circle { center, .. } => *center = place(*center),
            CopperShape::Arc { center, start_rad, sweep_rad, .. } => {
                *center = place(*center);
                *start_rad = sign * (*start_rad + angle_rad);
                *sweep_rad *= sign;
            }
            CopperShape::RoundedRect { center, rotation_rad, .. } => {
                *center = place(*center);
                *rotation_rad = sign * (*rotation_rad + angle_rad);
            }
            CopperShape::Polygon { outer, holes } => {
                outer.iter_mut().chain(holes.iter_mut().flatten()).for_each(|p| *p = place(*p));
            }
        }
    }
    for drill in &mut board.drills {
        drill.center = place(drill.center);
    }
    board
}

#[test]
fn a_turned_mirrored_or_moved_board_has_the_same_elements() {
    let board = &*OLIMEX;
    let before = Elements::find(board);
    for (angle_rad, mirrored, by) in
        [(0.0, false, [0.1, -0.2]), (0.0, true, [0.0; 2]), (FRAC_PI_2, true, [0.03, 0.0]), (FRAC_PI_6, false, [0.0; 2])]
    {
        let after = Elements::find(&moved(board, angle_rad, mirrored, by));
        assert_eq!(before.traces.len(), after.traces.len());
        assert_eq!(before.planes.len(), after.planes.len());
        for (a, b) in before.planes.iter().zip(&after.planes) {
            assert!((a.area_m2 / b.area_m2 - 1.0).abs() < 1e-5, "{a:?} {b:?}");
        }
        for (a, b) in before.vias.iter().zip(&after.vias) {
            assert_eq!((&a.joins, &a.pads), (&b.joins, &b.pads));
        }
        // They are in another order, but have the same holes and areas
        let sorted = |found: &Elements| {
            let mut all: Vec<_> = found
                .openings
                .iter()
                .map(|o| (o.layer, o.nets.clone(), o.drills.clone(), (o.region.area_m2() * 1e10).round() as i64))
                .collect();
            all.sort();
            all
        };
        let (a, b) = (sorted(&before), sorted(&after));
        assert_eq!(a.len(), b.len(), "turned by {angle_rad}");
        for (a, b) in a.iter().zip(&b) {
            assert!((&a.0, &a.1, &a.2) == (&b.0, &b.1, &b.2) && (a.3 - b.3).abs() <= 1, "{a:?} {b:?}");
        }
    }
}

/// Wherever a pour is drawn there is plane, and nowhere else.
#[test]
fn the_planes_are_where_the_pours_are_drawn() {
    let board = &*OLIMEX;
    let found = Elements::find(board);
    let (min, max) = board.bounds_m().unwrap();
    let mut counts = [0; 3];
    for layer in &board.layers {
        assert!(layer.features.iter().all(|feat| feat.polarity == Polarity::Dark));
        let is_plane = |net: Option<&str>| {
            found.planes.iter().any(|plane| plane.layer == layer.stackup_row && plane.net.as_deref() == net)
        };
        let pours: Vec<&CopperFeature> =
            layer.features.iter().filter(|f| f.role == FeatureRole::Pour && is_plane(f.net.as_deref())).collect();
        for i in 0..5000 {
            // Spread evenly, by the golden ratio and the like
            let p = [0.754_877_666, 0.569_840_291].map(|step| (f64::from(i) * step).fract());
            let p = [0, 1].map(|k| min[k] + p[k] * (max[k] - min[k]));
            let on_pour = pours.iter().any(|pour| pour.shape.contains_point(p));
            let at = found.plane_at(layer.stackup_row, p).unwrap();
            assert_eq!(on_pour, at == PlaneAt::Copper, "{} at {p:?}: {at:?}", layer.name);
            counts[match at {
                PlaneAt::Copper => 0,
                PlaneAt::Opening(_) => 1,
                PlaneAt::Outside => 2,
            }] += 1;
        }
    }
    assert!(counts.iter().all(|&n| n > 200), "all three were tried: {counts:?}");
}

/// Finding only what one net needs gives the same as leaving out the rest.
#[test]
fn one_net_has_the_same_elements_alone() {
    let board = &*OLIMEX;
    let all = Elements::find(board);
    for net in board.net_names() {
        let alone = Elements::of_net(board, &net);
        let is_it = |other: &Option<String>| other.as_deref() == Some(&*net);
        assert!(all.traces.iter().filter(|trace| is_it(&trace.net)).eq(&alone.traces), "{net}");
        assert!(all.areas.iter().filter(|area| is_it(&area.net)).eq(&alone.areas), "{net}");
        assert!(all.vias.iter().filter(|via| via.hole.net.is_none() || is_it(&via.hole.net)).eq(&alone.vias), "{net}");
    }
}

/// Without what depends on the order in the files, and on what they call the teardrops.
#[test]
fn a_board_has_the_same_elements_from_kicad_and_gerber_files() {
    let lines = |board: &PcbBoard| {
        let text = Elements::find(board).to_text(board);
        let kept = text.lines().filter(|line| ["trace", "pad", "via", "plane", "opening"].contains(&line.split(' ').next().unwrap()));
        let mut kept: Vec<String> = kept
            .map(|line| {
                let line = line.split(" feature").next().unwrap();
                line.split(" drill").next().unwrap().to_owned()
            })
            .collect();
        kept.sort();
        kept
    };
    let (gerber, kicad) = (lines(&two_layers_from_gerber()), lines(&two_layers_from_kicad()));
    assert_eq!(gerber.len(), kicad.len());
    for (a, b) in gerber.iter().zip(&kicad) {
        assert!(is_same(a, b), "{a}\n{b}");
    }
}

#[test]
fn can_be_saved_as_json() {
    let board = PcbBoard::demo_4layer_differential();
    let found = Elements::find(&board);
    let json = serde_json::to_string(&found).unwrap();
    let loaded: Elements = serde_json::from_str(&json).unwrap();
    assert_eq!(loaded.to_text(&board), found.to_text(&board));
}

/// Whether two lines have the same words, and numbers within [`TOLERANCE`].
fn is_same(a: &str, b: &str) -> bool {
    let words = |line: &str| -> Vec<String> { line.split([' ', '=', ',', ':', 'x']).map(str::to_owned).collect() };
    let (a, b) = (words(a), words(b));
    a.len() == b.len()
        && a.iter().zip(&b).all(|(a, b)| match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(x), Ok(y)) => (x - y).abs() <= TOLERANCE,
            _ => a == b,
        })
}

/// With one line for all traces, pads and so on of a net on a layer, as a real board has thousands.
fn summary(board: &PcbBoard, found: &Elements) -> String {
    let mut sums: BTreeMap<[&str; 3], (usize, f64)> = BTreeMap::new();
    let name = |row: usize| board.layer_by_row(row).unwrap().name.as_str();
    for trace in &found.traces {
        let sum = sums.entry([name(trace.layer), trace.net.as_deref().unwrap_or("none"), "traces"]).or_default();
        let [a, b] = trace.ends;
        *sum = (sum.0 + 1, sum.1 + (a[0] - b[0]).hypot(a[1] - b[1]) * 1e3);
    }
    let text = found.to_text(board);
    for (area, line) in found.areas.iter().zip(text.lines().skip(found.traces.len())) {
        let kind = line.split(' ').next().unwrap();
        let sum = sums.entry([name(area.layer), area.net.as_deref().unwrap_or("none"), kind]).or_default();
        // Any change of place or size changes this
        let (min, max) = area.shape.aabb();
        *sum = (sum.0 + 1, sum.1 + (max[0] - 0.5 * min[0] + 0.7 * max[1] - 0.3 * min[1]) * 1e3);
    }
    let mut out = String::new();
    for ([layer, net, kind], (count, sum)) in sums {
        writeln!(out, "{layer} net={net} {kind}={count} sum={sum:.3}").unwrap();
    }
    for line in text.lines().skip(found.traces.len() + found.areas.len()) {
        writeln!(out, "{line}").unwrap();
    }
    out
}

fn compare(name: &str, now: &str) {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/saved_elements").join(format!("{name}.txt"));
    if std::env::var_os("SAVE_RESULTS").is_some() {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, now).unwrap();
        return;
    }
    let saved = fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let (saved, now): (Vec<&str>, Vec<&str>) = (saved.lines().collect(), now.lines().collect());
    for i in 0..saved.len().max(now.len()) {
        let [saved, now] = [&saved, &now].map(|lines| lines.get(i).copied().unwrap_or("nothing"));
        assert!(
            is_same(saved, now),
            "{name}, line {}\n  saved: {saved}\n  now:   {now}\nIf that is meant to be, see the top of this file",
            i + 1
        );
    }
}

#[test]
fn whole_boards_have_the_saved_elements() {
    for (name, board) in [
        ("demo", PcbBoard::demo_4layer_single_ended()),
        ("demo_pair", PcbBoard::demo_4layer_differential()),
        ("two_layers", two_layers_from_kicad()),
    ] {
        compare(name, &Elements::find(&board).to_text(&board));
    }
    compare("olimex", &summary(&OLIMEX, &Elements::find(&OLIMEX)));
}
