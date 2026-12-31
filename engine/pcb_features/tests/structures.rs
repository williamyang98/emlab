//! What the structures of a trace were made from, on small boards and on whole ones, which are compared with
//! `tests/saved_structures`.
//!
//! If a change is meant to be, save the new ones, and say in the commit what changed and why:
//!
//! ```bash
//! SAVE_RESULTS=1 cargo test --release -p pcb_features --test structures
//! ```

mod common;

use std::collections::{BTreeMap, HashSet};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_6};

use common::{OLIMEX, compare, mm, moved, two_layers_from_gerber, two_layers_from_kicad};
use pcb_features::{
    AreaKind, Branch, ElementId, ElementUse, Elements, OpeningRole, Part, PartRole, Patterns, Rest, RestReason, Route, Structure,
    StructureId, StructureKind, Structures, TraceConfig, TraceFeatures, TraceSetup, WayFeature,
    reference::is_ground_name,
};
use pcb_import::{CopperFeature, CopperShape, DrillHole, FeatureRole, PcbBoard, Polarity};

const TOP: usize = 0;
const PLANE: usize = 2;

struct Found {
    elements: Elements,
    features: TraceFeatures,
    structures: Structures,
}

fn find(board: &PcbBoard, nets: &[&str], config: &TraceConfig) -> Found {
    let setup = match *nets {
        [net] => TraceSetup::single_ended(board, net, config),
        [p, n] => TraceSetup::differential(board, p, n, config),
        _ => unreachable!(),
    };
    let elements = Elements::find(board);
    let features = TraceFeatures::find(board, &setup.unwrap()).unwrap();
    let structures = Structures::of(&features, &elements);
    Found { elements, features, structures }
}

impl Found {
    fn to_text(&self, board: &PcbBoard) -> String {
        self.structures.to_text(board, &self.elements, &self.features)
    }

    fn reasons(&self) -> Vec<(ElementId, RestReason)> {
        self.structures.rest.iter().map(|Rest { element, reason, .. }| (*element, *reason)).collect()
    }

    fn roles(&self) -> Vec<OpeningRole> {
        self.features.openings.iter().map(|one| one.role).collect()
    }
}

/// A trace `T` of 0.2 mm along `points` (mm).
fn trace(points: &[[f64; 2]]) -> Vec<CopperFeature> {
    points.windows(2).map(|p| CopperFeature::trace_segment(mm(p[0]), mm(p[1]), 0.2e-3, "T")).collect()
}

fn pad(at: [f64; 2], radius: f64) -> CopperFeature {
    let shape = CopperShape::Circle { center: mm(at), radius_m: radius * 1e-3 };
    CopperFeature { shape, role: FeatureRole::Pad, ..trace(&[[0.0, 0.0], [1.0, 0.0]])[0].clone() }
}

/// The demo board with only this copper on the top, over its first plane with its slot from 3 to 5 mm.
fn board_with(top: Vec<CopperFeature>) -> PcbBoard {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.layers.retain(|layer| [TOP, PLANE].contains(&layer.stackup_row));
    board.layers[0].features = top;
    board.drills.clear();
    board
}

/// Cuts a circle out of the plane.
fn cut(board: &mut PcbBoard, at: [f64; 2], radius: f64) {
    let shape = CopperShape::Circle { center: mm(at), radius_m: radius * 1e-3 };
    let like = board.layers[1].features[0].clone();
    board.layers[1].features.push(CopperFeature { shape, polarity: Polarity::Clear, net: None, ..like });
}

/// The via of the demo board, with all that belongs to it.
#[test]
fn a_transition_is_a_tree_down_to_the_board() {
    let board = PcbBoard::demo_4layer_single_ended();
    let text = find(&board, &["SIG1"], &TraceConfig::default()).to_text(&board);
    let transition: Vec<&str> = text.lines().skip_while(|line| !line.contains("transition")).take(14).collect();
    assert_eq!(
        transition.join("\n"),
        "  12.8284,14.5334 at=12,2 F.Cu: transition to B.Cu
    via at=12,2 drill=0
    pad F.Cu at=12,2 feature=3
    pad B.Cu at=12,2 feature=0
    antipad radius=0.55: opening In1.Cu at=12,2
    antipad radius=0.55: opening In2.Cu at=12,2
    plane In1.Cu net=GND
    plane In2.Cu net=GND
    return via at=12,2.85 drill=1 away=0.85
    return via at=12,1.15 drill=2 away=0.85
    trace F.Cu from=11.4227,2 to=12,2 feature=2
    trace B.Cu from=12,2 to=12.56,2 feature=1
  14.5334,22.5334 at=16,2 B.Cu: line
    trace B.Cu from=12.56,2 to=20,2 feature=1"
    );
    assert!(text.ends_with("in no structure: 0\n"), "{text}");
}

/// Of a pair, the two vias, their four traces and the antipads that they share are one transition.
#[test]
fn a_pair_has_one_transition() {
    let board = PcbBoard::demo_4layer_differential();
    let found = find(&board, &["USB_DP", "USB_DN"], &TraceConfig::default());
    let kinds: Vec<StructureKind> = found.structures.all.iter().map(|one| one.kind).collect();
    assert_eq!(kinds, [StructureKind::Line, StructureKind::Transition, StructureKind::Line]);
    let transition = found.structures.get(StructureId::Way(1)).unwrap();
    let count = |role: PartRole| transition.parts.iter().filter(|part| part.role == role).count();
    let roles = [PartRole::Via, PartRole::Pad, PartRole::Trace, PartRole::Antipad, PartRole::ReturnVia, PartRole::Plane];
    assert_eq!(roles.map(count), [2, 4, 4, 2, 4, 2]);
}

/// What an opening is follows from what goes through it, and from how the trace goes over it.
#[test]
fn an_opening_gets_its_name_from_what_is_in_it() {
    let line = [[0.0, 0.0], [20.0, 0.0]];
    let roles = |board: &PcbBoard| find(board, &["T"], &TraceConfig::default()).roles();
    assert_eq!(roles(&board_with(trace(&line))), [OpeningRole::Gap(0)]);

    // The hole of a pin on the way, with its antipad. That of another net is a gap for this trace
    let mut board = board_with([trace(&line), vec![pad([10.0, 0.0], 0.4)]].concat());
    cut(&mut board, [10.0, 0.0], 0.7);
    let hole = PcbBoard::demo_4layer_single_ended().drills[0].clone();
    board.drills = vec![DrillHole { center: mm([10.0, 0.0]), net: Some("T".into()), ..hole.clone() }];
    let found = find(&board, &["T"], &TraceConfig::default());
    assert_eq!(found.roles(), [OpeningRole::Gap(0), OpeningRole::OtherHole]);
    let reasons = found.reasons();
    assert_eq!(reasons, [(ElementId::Via(0), RestReason::HoleOnTheWay), (ElementId::Area(0), RestReason::HoleOnTheWay)]);
    board.drills[0].net = Some("OTHER".into());
    board.drills[0].center = mm([10.0, 0.5]);
    board.layers[0].features.pop();
    assert_eq!(roles(&board), [OpeningRole::Gap(0), OpeningRole::Gap(1)]);

    // A crack, and where the trace starts over a hole in the plane
    let mut board = board_with(trace(&line));
    cut(&mut board, [10.0, 0.7], 0.7005);
    cut(&mut board, [20.0, 0.0], 0.7);
    assert_eq!(roles(&board), [OpeningRole::Gap(0), OpeningRole::TooShort, OpeningRole::OneSided]);
    // It goes on for more than 6 mm on both sides
    let mut board = board_with(trace(&[[0.0, 0.0], [10.0, 0.0]]));
    let shape = CopperShape::Segment { a: mm([7.0, -20.0]), b: mm([7.0, 20.0]), width_m: 1.0e-3 };
    let like = board.layers[1].features[0].clone();
    board.layers[1].features.push(CopperFeature { shape, polarity: Polarity::Clear, net: None, ..like });
    let found = find(&board, &["T"], &TraceConfig::default());
    assert_eq!(found.roles(), [OpeningRole::Gap(0), OpeningRole::NoEnd]);
    let [[from, to]] = found.features.endless_gaps_m()[..] else { panic!("one of them") };
    assert!((from - 6.5e-3).abs() < 0.03e-3 && (to - 7.5e-3).abs() < 0.03e-3, "{from} {to}");
}

/// Copper of the signal that isn't solved is in a list, and says why.
#[test]
fn what_is_left_over_says_why() {
    let line = trace(&[[0.0, 0.0], [20.0, 0.0]]);
    let branch = trace(&[[8.0, 0.0], [8.0, 3.0]]);
    let with_branch = board_with([line.clone(), branch].concat());
    let config = TraceConfig::default();
    let found = find(&with_branch, &["T"], &config);
    assert_eq!(found.reasons(), []);
    let branch = found.structures.all.iter().find(|one| one.kind == StructureKind::Branch).unwrap();
    assert_eq!(branch.parts.iter().map(|part| part.element).collect::<Vec<_>>(), [ElementId::Trace(1)]);
    let without = find(&with_branch, &["T"], &TraceConfig { branches: false, ..config.clone() });
    assert_eq!(without.reasons(), [(ElementId::Trace(1), RestReason::NoBranches)]);

    // The rest of the first segment is before port 1. The branch is still on the way
    let moved = find(&with_branch, &["T"], &TraceConfig { range_m: Some([6.0e-3, 15.0e-3]), ..config.clone() });
    let shares: Vec<[f64; 2]> = moved.structures.rest.iter().map(|rest| rest.share.unwrap()).collect();
    assert_eq!(moved.reasons(), [(ElementId::Trace(0), RestReason::NotBetweenPorts); 2]);
    let expected = [[0.0, 0.3], [0.75, 1.0]];
    assert!(shares.iter().flatten().zip(expected.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-6), "{shares:?}");

    // A way around, a trace that isn't connected, and a pour
    let around = trace(&[[8.0, 0.0], [10.0, 3.0], [12.0, 0.0]]);
    let loose = trace(&[[0.0, 6.0], [4.0, 6.0]]);
    let mut pour = pad([15.0, 6.0], 1.0);
    pour.role = FeatureRole::Pour;
    let found = find(&board_with([line, around, loose, vec![pour]].concat()), &["T"], &config);
    let reasons = found.reasons();
    assert!(reasons.contains(&(ElementId::Trace(3), RestReason::SecondWay)), "{reasons:?}");
    assert!(reasons.contains(&(ElementId::Area(0), RestReason::Pour)), "{reasons:?}");
}

/// Copper that is drawn twice is listed twice. Pads count with a pin name or without.
#[test]
fn what_is_drawn_twice_has_one_owner_each() {
    let with_pads = |pins: [Option<&str>; 3]| {
        let mut top = trace(&[[0.0, 0.0], [20.0, 0.0]]);
        for (x, pin) in [0.0, 10.0, 10.0, 20.0].into_iter().zip([pins[0], pins[1], pins[1], pins[2]]) {
            let pin = pin.map(str::to_owned);
            top.push(CopperFeature { refdes: pin.as_ref().map(|_| "J".into()), pin, ..pad([x, 0.0], 0.3) });
        }
        find(&board_with(top), &["T"], &TraceConfig::default())
    };
    let pads = |found: &Found| -> Vec<Vec<ElementId>> {
        let pads = found.structures.all.iter().filter(|one| one.kind == StructureKind::Pad);
        pads.map(|one| one.parts.iter().map(|part| part.element).collect()).collect()
    };
    let named = with_pads([Some("1"), Some("2"), Some("3")]);
    assert_eq!(pads(&named), [0, 1, 2, 3].map(|i| [ElementId::Area(i)]));
    assert_eq!(named.reasons(), []);
    let unnamed = with_pads([Some("1"), None, Some("3")]);
    assert_eq!(pads(&unnamed), pads(&named));
    assert_eq!(unnamed.reasons(), []);
}

/// What the trace goes over in the middle of a segment, on its way or on a branch.
#[test]
fn pads_and_teardrops_need_no_corner() {
    let line = trace(&[[0.0, 0.0], [20.0, 0.0]]);
    // It is on the trace for 0.085 mm, and then for 0.035 mm
    for (y, reason) in [(0.297, None), (0.2995, Some(RestReason::NotCounted)), (0.45, Some(RestReason::NotOnTheWay))] {
        let found = find(&board_with([line.clone(), vec![pad([7.3, y], 0.3)]].concat()), &["T"], &TraceConfig::default());
        let expected: Vec<_> = reason.map(|reason| (ElementId::Area(0), reason)).into_iter().collect();
        assert_eq!(found.reasons(), expected, "{y}");
        assert_eq!(found.features.stubs.len(), usize::from(reason.is_none()), "{y}");
    }

    // Two on a branch of 4 mm, and one at its end
    let branch = trace(&[[8.0, 0.0], [8.0, 4.0]]);
    let mut teardrop = pad([8.0, 0.0], 0.0);
    teardrop.role = FeatureRole::Trace;
    teardrop.shape = CopperShape::Polygon { outer: [[7.7, 3.8], [8.3, 3.8], [8.0, 3.0]].map(mm).to_vec(), holes: Vec::new() };
    let pads = vec![teardrop, pad([8.0, 1.0], 0.3), pad([8.0, 4.0], 0.3)];
    let found = find(&board_with([line, branch, pads].concat()), &["T"], &TraceConfig::default());
    assert_eq!(found.reasons(), []);
    let branches: Vec<&Branch> = found.features.setup.paths[0].branches.iter().collect();
    let [Branch { pieces, .. }] = branches[..] else { panic!("{branches:?}") };
    let [piece] = &pieces[..] else { panic!("{pieces:?}") };
    let mut loads: Vec<_> = piece.loads.iter().map(|load| ((load.along * 100.0).round(), load.is_teardrop)).collect();
    loads.sort_by(|a, b| a.0.total_cmp(&b.0));
    assert_eq!((loads, piece.pads.len()), (vec![(25.0, false), (85.0, true)], 1));
    let one = found.structures.all.iter().find(|one| one.kind == StructureKind::Branch).unwrap();
    assert_eq!(one.parts.len(), 4);
}

/// Every piece of copper of the signal is in one structure, or in the list of the rest.
fn assert_each_has_one_owner(name: &str, found: &Found) {
    let Found { elements, features, structures } = found;
    let nets = features.setup.nets();
    let is_own = |net: &Option<String>| net.as_ref().is_some_and(|net| nets.contains(net));
    let mut whole: Vec<ElementId> = Vec::new();
    let mut shares: BTreeMap<ElementId, Vec<[f64; 2]>> = BTreeMap::new();
    let parts = structures.all.iter().flat_map(|one| &one.parts);
    let own = parts.filter(|part| matches!(part.role, PartRole::Trace | PartRole::Via | PartRole::Pad));
    let rest = structures.rest.iter().map(|rest| (rest.element, rest.share));
    for (element, share) in own.map(|part| (part.element, part.share)).chain(rest) {
        match share {
            Some(share) => shares.entry(element).or_default().push(share),
            None => whole.push(element),
        }
    }
    for (i, trace) in elements.traces.iter().enumerate().filter(|(_, trace)| is_own(&trace.net)) {
        let [a, b] = trace.ends;
        let length_m = (a[0] - b[0]).hypot(a[1] - b[1]);
        let mut of_trace = shares.remove(&ElementId::Trace(i)).unwrap_or_default();
        of_trace.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let mut end = 0.0;
        // Pieces of less than 2 µm are rounding
        for [from, to] in of_trace.iter().copied().chain([[1.0, 1.0]]) {
            assert!((from - end).abs() * length_m < 2.1e-6, "{name}: trace {i}: {of_trace:?}");
            end = to;
        }
    }
    assert!(shares.is_empty(), "{name}: of other nets: {shares:?}");
    let areas = elements.areas.iter().enumerate().filter(|(_, area)| is_own(&area.net)).map(|(i, _)| ElementId::Area(i));
    let vias = elements.vias.iter().enumerate().filter(|(_, via)| is_own(&via.hole.net)).map(|(i, _)| ElementId::Via(i));
    let expected: HashSet<ElementId> = areas.chain(vias).collect();
    assert_eq!(whole.len(), expected.len(), "{name}");
    assert_eq!(whole.into_iter().collect::<HashSet<_>>(), expected, "{name}");
}

fn assert_rules(name: &str, found: &Found) {
    assert_each_has_one_owner(name, found);
    let Found { features, structures, .. } = found;
    let mut end = 0.0;
    for i in 0..features.way.len() {
        let range_m = structures.get(StructureId::Way(i)).unwrap().range_m;
        assert!((range_m[0] - end).abs() < 1e-12, "{name}: {i}");
        end = range_m[1];
    }
    assert!((end - features.total_length_m).abs() < 1e-12, "{name}");
    assert_eq!(structures.all.len(), features.way.len() + features.stubs.len() + features.plane_gaps.len(), "{name}");
    for one in &features.openings {
        match one.role {
            OpeningRole::Gap(i) => assert_eq!(features.plane_gaps[i].range_m, one.range_m, "{name}"),
            OpeningRole::Antipad(i) => assert!(matches!(features.way[i], WayFeature::Via(_)), "{name}"),
            _ => assert!(one.role.reason().is_some()),
        }
    }
    // A change of layers without its via would have nothing to be made from
    let transitions = structures.all.iter().filter(|one| one.kind == StructureKind::Transition);
    for transition in transitions {
        let vias = transition.parts.iter().filter(|part| part.role == PartRole::Via).count();
        assert_eq!(vias, features.setup.paths.len(), "{name}");
    }
}

/// For all traces of a real board, not only the ones that were looked at.
#[test]
fn what_always_holds() {
    let board = &*OLIMEX;
    let elements = Elements::find(board);
    let pairs = Patterns::find(board, &elements).pairs;
    let mut traces: Vec<Vec<String>> = pairs.iter().map(|pair| pair.nets.to_vec()).collect();
    let nets: std::collections::BTreeSet<&String> = elements.traces.iter().filter_map(|trace| trace.net.as_ref()).collect();
    traces.extend(nets.into_iter().filter(|net| !is_ground_name(net)).map(|net| vec![net.clone()]));
    // Each on a thread, as this is most of the time of all tests here
    let next = std::sync::atomic::AtomicUsize::new(0);
    let check = || {
        let mut n_found = 0;
        while let Some(nets) = traces.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
            let config = TraceConfig::default();
            let setup = match &nets[..] {
                [p, n] => TraceSetup::differential(board, p, n, &config),
                nets => TraceSetup::single_ended(board, &nets[0], &config),
            };
            let Ok(route) = setup.and_then(|setup| Route::of(board, &elements, &setup)) else { continue };
            let features = TraceFeatures::of_route(board, &elements, &route);
            let structures = Structures::of(&features, &elements);
            assert_rules(&nets.join(" "), &Found { elements: elements.clone(), features, structures });
            n_found += 1;
        }
        n_found
    };
    let n_found: usize = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8).map(|_| scope.spawn(check)).collect();
        threads.into_iter().map(|thread| thread.join().unwrap()).sum()
    });
    assert!(n_found > 90, "only {n_found} of {} traces", traces.len());
}

/// The uses of an element are the parts of the structures, read the other way round.
#[test]
fn a_use_leads_to_the_structure() {
    let board = &*OLIMEX;
    let found = find(board, &["/TD+", "/TD-"], &TraceConfig::default());
    for structure in &found.structures.all {
        for part in &structure.parts {
            let uses = found.structures.uses_of(part.element);
            let is_it = |one: &ElementUse| one.structure == structure.id && one.kind == structure.kind;
            assert!(uses.iter().any(is_it), "{structure:?}");
        }
    }
    let text = serde_json::to_string(&found.features).unwrap();
    let loaded: TraceFeatures = serde_json::from_str(&text).unwrap();
    // Numbers are rounded in their last digit
    let loaded = Structures::of(&loaded, &found.elements);
    type Parts = Vec<(PartRole, ElementId)>;
    let parts = |structures: &Structures| -> Vec<(StructureId, StructureKind, Parts)> {
        let parts = |one: &Structure| one.parts.iter().map(|part| (part.role, part.element)).collect();
        structures.all.iter().map(|one| (one.id, one.kind, parts(one))).collect()
    };
    assert_eq!(parts(&loaded), parts(&found.structures));
    assert_eq!(loaded.rest.len(), found.structures.rest.len());
}

#[test]
fn a_moved_board_has_the_same_structures() {
    for (board, nets) in [
        (PcbBoard::demo_4layer_single_ended(), &["SIG1"][..]),
        (PcbBoard::demo_4layer_differential(), &["USB_DP", "USB_DN"]),
    ] {
        let config = TraceConfig::default();
        let before = find(&board, nets, &config);
        let roles = |found: &Found| -> Vec<(StructureKind, Vec<PartRole>)> {
            let roles = |one: &Structure| one.parts.iter().map(|part| part.role).collect();
            found.structures.all.iter().map(|one| (one.kind, roles(one))).collect()
        };
        for (angle, mirrored) in [(0.0, false), (FRAC_PI_2, false), (FRAC_PI_6, true)] {
            let now = find(&moved(&board, angle, mirrored, mm([31.0, -7.0])), nets, &config);
            assert_eq!(roles(&before), roles(&now));
            assert_eq!(before.roles(), now.roles());
            assert_rules("moved", &now);
        }
    }
}

/// The same board from two kinds of files. Both have its teardrops on the trace.
#[test]
fn kicad_and_gerber_have_the_same_structures() {
    let kinds = |board: &PcbBoard| {
        let elements = Elements::find(board);
        let pair = Patterns::find(board, &elements).pairs[0].nets.clone();
        let found = find(board, &[&pair[0], &pair[1]], &TraceConfig::default());
        assert_rules("two layers", &found);
        assert_eq!(found.reasons(), []);
        let is_teardrop = |one: &&Structure| {
            matches!(one.parts[..], [Part { element: ElementId::Area(i), .. }] if elements.areas[i].kind == AreaKind::Other)
        };
        let all = &found.structures.all;
        assert_eq!(all.iter().filter(is_teardrop).count(), 4);
        let round = |v: f64| (v * 1e5).round();
        all.iter().map(|one| (one.kind, one.range_m.map(round), one.layer, one.parts.len())).collect::<Vec<_>>()
    };
    assert_eq!(kinds(&two_layers_from_kicad()), kinds(&two_layers_from_gerber()));
}

#[test]
fn whole_boards_have_the_saved_structures() {
    let demo = PcbBoard::demo_4layer_single_ended();
    let demo_pair = PcbBoard::demo_4layer_differential();
    let two_layers = two_layers_from_gerber();
    let of_two = Patterns::find(&two_layers, &Elements::find(&two_layers)).pairs[0].nets.clone();
    for (name, board, nets) in [
        ("demo", &demo, &["SIG1"][..]),
        ("demo_pair", &demo_pair, &["USB_DP", "USB_DN"]),
        ("two_layers", &two_layers, &[&of_two[0], &of_two[1]]),
        ("olimex_5v", &OLIMEX, &["/+5V_USB"]),
        ("olimex_d", &OLIMEX, &["/D+", "/D-"]),
        ("olimex_rd", &OLIMEX, &["/RD+", "/RD-"]),
        ("olimex_td", &OLIMEX, &["/TD+", "/TD-"]),
        ("olimex_txd0", &OLIMEX, &["/GPIO19\\EMAC_TXD0(RMII)"]),
    ] {
        compare(&format!("saved_structures/{name}"), &find(board, nets, &TraceConfig::default()).to_text(board));
    }
}
