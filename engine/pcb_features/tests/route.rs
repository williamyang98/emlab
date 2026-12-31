//! The routes on small boards made for it, and those of whole boards compared with `tests/saved_routes`.
//!
//! If a change is meant to be, save the new ones, and say in the commit what changed and why:
//!
//! ```bash
//! SAVE_RESULTS=1 cargo test --release -p pcb_features --test route
//! ```

mod common;

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, FRAC_PI_6};

use common::{OLIMEX, compare, is_same, mm, moved, two_layers_from_gerber, two_layers_from_kicad};
use pcb_features::{
    Bend, Elements, FeatureError, Met, Patterns, PortFit, Route, TraceConfig, TraceFeatures, TraceSetup, WidthChange,
};
use pcb_import::{CopperFeature, CopperShape, FeatureRole, PcbBoard};

/// Stackup rows on the demo boards.
const TOP: usize = 0;
const PLANE: usize = 2;

fn wide_trace(net: &str, width: f64, points: &[[f64; 2]]) -> Vec<CopperFeature> {
    points.windows(2).map(|p| CopperFeature::trace_segment(mm(p[0]), mm(p[1]), width * 1e-3, net)).collect()
}

/// A trace of 0.2 mm along `points` (mm).
fn trace(net: &str, points: &[[f64; 2]]) -> Vec<CopperFeature> {
    wide_trace(net, 0.2, points)
}

/// The demo board with only these traces on the top, over its first plane with its slot.
fn board_with(top: Vec<Vec<CopperFeature>>) -> PcbBoard {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.layers.retain(|layer| [TOP, PLANE].contains(&layer.stackup_row));
    board.layers[0].features = top.concat();
    board.drills.clear();
    board
}

fn single(board: &PcbBoard, net: &str) -> TraceSetup {
    TraceSetup::single_ended(board, net, &TraceConfig::default()).unwrap()
}

fn pair(board: &PcbBoard, nets: [&str; 2]) -> TraceSetup {
    TraceSetup::differential(board, nets[0], nets[1], &TraceConfig::default()).unwrap()
}

/// The route of the only trace `T`.
fn route_of(points: &[[f64; 2]]) -> Route {
    let board = board_with(vec![trace("T", points)]);
    Route::find(&board, &single(&board, "T")).unwrap()
}

fn round(value_m: f64) -> f64 {
    (value_m * 1e6).round() / 1e3 + 0.0
}

/// From where to where, and the angle in degrees.
fn bends(route: &Route) -> Vec<([f64; 2], f64)> {
    route.bends.iter().map(|bend| (bend.range_m.map(round), (bend.angle_rad.to_degrees() * 100.0).round() / 100.0)).collect()
}

/// `from` to 5 mm further in x, then up along a quarter of a circle of `radius` (mm) in `pieces`, and 5 mm on.
fn arc(from: [f64; 2], radius: f64, pieces: usize) -> Vec<[f64; 2]> {
    let [x, y] = [from[0] + 5.0, from[1]];
    let on_arc = (0..=pieces).map(|i| {
        let (sin, cos) = (FRAC_PI_2 * i as f64 / pieces as f64).sin_cos();
        [x + radius * sin, y + radius * (1.0 - cos)]
    });
    std::iter::once(from).chain(on_arc).chain([[x + radius, y + radius + 5.0]]).collect()
}

#[test]
fn a_corner_an_arc_and_a_jog() {
    // To the left, then to the right
    let corners = route_of(&[[0.0, 5.0], [6.0, 5.0], [6.0, 9.0], [9.0, 12.0]]);
    assert_eq!(bends(&corners), [([6.0; 2], 90.0), ([10.0; 2], -45.0)]);
    assert_eq!(corners.bends[0].at.map(round), [6.0, 5.0]);

    // However fine its pieces are, an arc is one bend
    for pieces in [8, 40] {
        let found = route_of(&arc([0.0, 5.0], 3.0, pieces));
        let [bend] = found.bends[..] else { panic!("{:?}", found.bends) };
        assert!((bend.angle_rad - FRAC_PI_2).abs() < 1e-9, "{bend:?}");
        assert!((bend.range_m[1] - bend.range_m[0] - 3.0e-3 * FRAC_PI_2).abs() < 0.02e-3, "{bend:?}");
    }

    // Two corners closer together than the trace is wide are one, and cancel out if it only steps aside
    let near = route_of(&[[0.0, 5.0], [6.0, 5.0], [6.1, 5.1], [6.1, 9.0]]);
    assert_eq!(bends(&near), [([6.0, 6.141], 90.0)]);
    let aside = route_of(&[[0.0, 5.0], [6.0, 5.0], [6.05, 5.05], [12.0, 5.05]]);
    assert_eq!(bends(&aside), []);
    let far = route_of(&[[0.0, 5.0], [6.0, 5.0], [6.5, 5.5], [12.0, 5.5]]);
    assert_eq!(bends(&far), [([6.0; 2], 45.0), ([6.707; 2], -45.0)]);
}

#[test]
fn a_step_and_a_taper_of_the_width() {
    let widths = |parts: &[(f64, [[f64; 2]; 2])]| {
        let board = board_with(parts.iter().map(|(width, ends)| wide_trace("T", *width, ends)).collect());
        let found = Route::find(&board, &single(&board, "T")).unwrap();
        found.width_changes.iter().map(|c| (c.range_m.map(round), [c.before_m, c.after_m].map(round))).collect::<Vec<_>>()
    };
    let line = |from: f64, to: f64| [[from, 5.0], [to, 5.0]];
    assert_eq!(widths(&[(0.2, line(0.0, 5.0)), (0.4, line(5.0, 9.0))]), [([5.0; 2], [0.2, 0.4])]);
    let taper = [(0.2, line(0.0, 5.0)), (0.3, line(5.0, 5.2)), (0.4, line(5.2, 5.4)), (0.5, line(5.4, 9.0))];
    assert_eq!(widths(&taper), [([5.0, 5.4], [0.2, 0.5])]);
    // A short wide piece is a step up and one down
    let short = [(0.2, line(0.0, 5.0)), (0.4, line(5.0, 5.2)), (0.2, line(5.2, 9.0))];
    assert_eq!(widths(&short), [([5.0; 2], [0.2, 0.4]), ([5.2; 2], [0.4, 0.2])]);
    assert_eq!(widths(&[(0.2, line(0.0, 5.0)), (0.2000005, line(5.0, 9.0))]), []);
}

/// The outer trace is longer, by twice the pitch at a square corner. A bend back makes up for it.
#[test]
fn the_outer_trace_of_a_pair_is_longer() {
    let pitch = 0.4;
    let p = trace("P", &[[0.0, 5.0], [6.0, 5.0], [6.0, 9.0], [9.0, 9.0]]);
    let n = trace("N", &[[0.0, 5.0 - pitch], [6.0 + pitch, 5.0 - pitch], [6.0 + pitch, 9.0 - pitch], [9.0, 9.0 - pitch]]);
    let board = board_with(vec![p, n]);
    let found = Route::find(&board, &pair(&board, ["P", "N"])).unwrap();
    let longer = |bend: &Bend| round(bend.partner_longer_m.unwrap());
    assert_eq!(found.bends.iter().map(longer).collect::<Vec<_>>(), [0.8, -0.8]);
    assert!(found.bends.iter().all(|bend| bend.trace.is_none()));
    assert!(found.partner_longer_m().unwrap().abs() < 1e-12);

    // Around one corner it stays, as much on an arc
    let p = trace("P", &arc([0.0, 5.0], 2.0, 30));
    let n = trace("N", &arc([0.0, 5.0 - pitch], 2.0 + pitch, 30));
    let board = board_with(vec![p, n]);
    let found = Route::find(&board, &pair(&board, ["P", "N"])).unwrap();
    assert_eq!(found.bends.len(), 1, "{:?}", found.bends);
    let around = pitch * 1e-3 * FRAC_PI_2;
    assert!((found.partner_longer_m().unwrap() - around).abs() < 1e-6);
    assert!((found.bends[0].partner_longer_m.unwrap() - around).abs() < 1e-6, "{:?}", found.bends);

    // One that steps aside alone to match the lengths
    let p = trace("P", &[[0.0, 5.0], [9.0, 5.0]]);
    let n = trace("N", &[[0.0, 4.6], [3.0, 4.6], [3.5, 4.1], [4.0, 4.1], [4.5, 4.6], [9.0, 4.6]]);
    let board = board_with(vec![p, n]);
    let found = Route::find(&board, &pair(&board, ["P", "N"])).unwrap();
    assert_eq!(found.bends.iter().map(|bend| bend.trace).collect::<Vec<_>>(), [Some(1); 4]);
    assert_eq!(round(found.partner_longer_m().unwrap()), 0.414);
}

/// What a signal meets on the demo board: its slot, two bends, and the via with its antipads on both sides.
#[test]
fn the_stops_are_in_their_order() {
    let board = PcbBoard::demo_4layer_single_ended();
    let found = Route::find(&board, &single(&board, "SIG1")).unwrap();
    let names: Vec<&str> = found
        .stops()
        .iter()
        .map(|stop| match stop.met {
            Met::Via(_) => "via",
            Met::Bend(_) => "bend",
            Met::Width(_) => "width",
            Met::Stub(_) => "stub",
            Met::Opening(crossing) => match crossing.has_plane {
                [true, true] => "gap",
                [true, false] => "into the antipad",
                [false, _] => "out of the antipad",
            },
        })
        .collect();
    assert_eq!(names, ["gap", "bend", "bend", "into the antipad", "via", "out of the antipad"]);
    // The structures only have the first one as a gap
    let features = TraceFeatures::find(&board, &single(&board, "SIG1")).unwrap();
    assert_eq!(features.plane_gaps.len(), 1);
    assert_eq!(features.plane_gaps[0].range_m, found.crossings[0].range_m);
}

/// The same trace from its other end meets the same things the other way round.
#[test]
fn a_route_is_the_same_from_both_ends() {
    let olimex = &*OLIMEX;
    let demo = PcbBoard::demo_4layer_single_ended();
    for (board, setup) in [
        (&demo, single(&demo, "SIG1")),
        (olimex, single(olimex, "/GPIO19\\EMAC_TXD0(RMII)")),
        (olimex, single(olimex, "/TD+")),
    ] {
        let there = Route::find(board, &setup).unwrap();
        let mut back = setup.clone();
        back.paths = back.paths.into_iter().map(|path| path.reversed()).collect();
        let back = Route::find(board, &back).unwrap();
        assert!((there.length_m - back.length_m).abs() < 1e-9);
        let turned = |[from, to]: [f64; 2]| [there.length_m - to, there.length_m - from];
        let is_near = |a: [f64; 2], b: [f64; 2], by: f64| (0..2).all(|i| (a[i] - b[i]).abs() < by);

        assert_eq!(there.bends.len(), back.bends.len());
        for (a, b) in there.bends.iter().zip(back.bends.iter().rev()) {
            assert!((a.angle_rad + b.angle_rad).abs() < 1e-9 && is_near(a.range_m, turned(b.range_m), 1e-8), "{a:?} {b:?}");
        }
        assert_eq!(there.width_changes.len(), back.width_changes.len());
        for (a, b) in there.width_changes.iter().zip(back.width_changes.iter().rev()) {
            let WidthChange { before_m, after_m, .. } = *b;
            assert_eq!([a.before_m, a.after_m], [after_m, before_m]);
        }
        assert_eq!(there.crossings.len(), back.crossings.len());
        for a in &there.crossings {
            // The places that are tried are the same up to rounding, and one at the very edge may go either way
            let is_it = |b: &&pcb_features::Crossing| {
                b.layer == a.layer
                    && [b.has_plane[1], b.has_plane[0]] == a.has_plane
                    && is_near(a.range_m, turned(b.range_m), 0.06e-3)
            };
            assert!(back.crossings.iter().any(|b| is_it(&b)), "{a:?}");
        }
    }
}

/// Everything on a route is in its order and on it, and the structures cover the same way.
#[test]
fn what_always_holds() {
    let board = &*OLIMEX;
    let elements = Elements::find(board);
    let mut setups = vec![pair(board, ["/TD+", "/TD-"]), pair(board, ["/D+", "/D-"]), pair(board, ["/RD+", "/RD-"])];
    setups.extend(["/GPIO19\\EMAC_TXD0(RMII)", "/+5V_USB", "/GPIO32", "/GPIO3\\U0RXD"].map(|net| single(board, net)));
    for setup in &setups {
        let route = Route::of(board, &elements, setup).unwrap();
        let mut end = 0.0;
        for leg in &route.legs {
            assert!((leg.start_m - end).abs() < 1e-12);
            end += leg.length_m;
        }
        assert!((end - route.length_m).abs() < 1e-12);
        let stops = route.stops();
        assert!(stops.is_sorted_by(|a, b| a.range_m[0] <= b.range_m[0] + 1e-9));
        for stop in &stops {
            let [from, to] = stop.range_m;
            assert!(-1e-9 <= from && from <= to && to <= end + 1e-9, "{stop:?}");
        }
        let mut lines = 0.0;
        for (item, leg) in setup.items().zip(&route.legs) {
            if let (_, pcb_features::TracePathItem::Span(span), _) = item {
                let along_m = lines + 0.5 * span.length_m;
                let on_route = route.from_port_m(along_m).unwrap();
                assert!((on_route - leg.start_m - 0.5 * leg.length_m).abs() < 1e-9);
                let (at, ..) = span.sample_at(0.5 * span.length_m);
                let (_, away_m) = route.along_at(span.layer, at).unwrap();
                assert!(away_m < 1e-9);
                let (place, row, _) = route.place_at(along_m).unwrap();
                assert!((0..2).all(|i| (place[i] - at[i]).abs() < 1e-9) && row == span.layer);
                lines += span.length_m;
            }
        }
        let features = TraceFeatures::of_route(board, &elements, &route);
        assert_eq!(features.way.len(), route.legs.len());
        assert_eq!(features.total_length_m, route.length_m);
        assert!(features.plane_gaps.iter().all(|gap| route.crossings.iter().any(|on| on.range_m == gap.range_m)));
    }
}

/// Where a port fits on the demo board, and why not elsewhere. The slot is from 3 to 5 mm, and the via at 12.8 mm.
#[test]
fn a_port_fits_on_bare_trace_over_ground() {
    let board = PcbBoard::demo_4layer_single_ended();
    let setup = single(&board, "SIG1");
    let places = setup.port_places(&board).unwrap();
    let fitting: Vec<([f64; 2], usize)> = places.fitting().map(|one| (one.range_m.map(round), one.layer)).collect();
    // Also over the second plane, in the middle of the slot
    assert_eq!(fitting, [([0.0, 2.65], 0), ([3.35, 4.65], 0), ([5.35, 11.9], 0), ([13.75, 20.828], 6)]);
    let ends = places.stretches.windows(2).all(|two| two[0].range_m[1] == two[1].range_m[0]);
    assert!(ends && places.stretches[0].range_m[0] == 0.0, "{places:?}");
    assert_eq!(places.at(3.0e-3).unwrap().fit, PortFit::PartlyGround);
    assert_eq!(places.at(12.6e-3).unwrap().fit, PortFit::OnPad);
    assert_eq!(places.closest(3.1e-3).map(round), Some(3.35));

    // Without the planes, nowhere
    let mut bare = board.clone();
    bare.layers.retain(|layer| layer.stackup_row == TOP);
    bare.drills.clear();
    let setup = single(&bare, "SIG1");
    assert!(setup.references(&bare).is_err() || setup.port_places(&bare).unwrap().fitting().next().is_none());
}

#[test]
fn a_port_can_be_moved_to_where_it_fits() {
    let board = PcbBoard::demo_4layer_single_ended();
    let setup = single(&board, "SIG1");
    let moved = setup.move_port(&board, 0, 6.0e-3).unwrap();
    assert_eq!(moved.config.range_m.unwrap().map(round), [6.0, 20.828]);
    // In any order, and back
    let both = moved.move_port(&board, 1, 15.0e-3).unwrap();
    assert_eq!(both.config.range_m.unwrap().map(round), [6.0, 15.0]);
    assert_eq!(both, setup.move_port(&board, 1, 15.0e-3).unwrap().move_port(&board, 0, 6.0e-3).unwrap());
    assert_eq!(both.port_places(&board).unwrap(), setup.port_places(&board).unwrap());
    let route = Route::find(&board, &both).unwrap();
    assert_eq!(route.ends.each_ref().map(|end| round(end.along_m)), [6.0, 15.0]);
    assert_eq!(route.ends.each_ref().map(|end| end.at.map(round)), [[6.0, 0.0], [14.172, 2.0]]);
    assert!(route.ends.iter().all(|end| end.fit.fits()));
    // 9 mm of trace, and the via
    assert!((route.length_m - 10.705e-3).abs() < 1e-6, "{}", route.length_m);
    assert_eq!(route.from_port_m(5.0e-3), None);
    assert_eq!(route.from_port_m(8.0e-3).map(round), Some(2.0));
    assert!(both.ports(&board).is_ok());

    let why = |setup: &TraceSetup, port: usize, to_mm: f64| match setup.move_port(&board, port, to_mm * 1e-3) {
        Err(FeatureError::NoPort(why)) => why,
        other => panic!("{other:?}"),
    };
    assert_eq!(
        why(&setup, 0, 3.1),
        "port 1 doesn't fit at 3.10 mm: the ground above or below ends too close to it. The closest place where one fits is \
         3.35 mm"
    );
    assert_eq!(
        why(&setup, 1, 12.6),
        "port 2 doesn't fit at 12.60 mm: on a pad or a teardrop. The closest place where one fits is 11.90 mm"
    );
    assert_eq!(why(&both, 1, 5.5), "port 2 doesn't fit at 5.50 mm: port 1 is at 6.00 mm");
    assert!(why(&setup, 1, 30.0).contains("the trace is 20.83 mm long"));
    assert!(why(&setup, 0, -1.0).ends_with("The closest place where one fits is 0.00 mm"));
}

/// Wherever the list says that a port fits on a real board, the 3D simulation gets one there.
#[test]
fn every_place_in_the_list_takes_a_port() {
    let board = &*OLIMEX;
    for setup in [pair(board, ["/D+", "/D-"]), single(board, "/+5V_USB"), single(board, "/GPIO3\\U0RXD")] {
        let places = setup.port_places(board).unwrap();
        let last = places.fitting().last().unwrap().range_m;
        for stretch in &places.stretches {
            let middle = 0.5 * (stretch.range_m[0] + stretch.range_m[1]);
            let moved = setup.move_port(board, 0, middle);
            assert_eq!(moved.is_ok(), stretch.fit.fits(), "{stretch:?}");
            if let Ok(moved) = moved
                && middle < last[0]
            {
                moved.move_port(board, 1, 0.5 * (last[0] + last[1])).unwrap().ports(board).unwrap();
            }
        }
        // Also where the trace is wide. The first of these is 1 mm
        setup.between_ports(board).unwrap().ports(board).unwrap();
    }
}

/// The pins that a route starts and ends at, until a port is moved away from its own.
#[test]
fn an_end_says_why_it_is_there() {
    let board = &*OLIMEX;
    let setup = pair(board, ["/D+", "/D-"]);
    let ends = Route::find(board, &setup).unwrap().ends;
    assert_eq!(ends.each_ref().map(|end| end.pin.as_deref()), [Some("U1.1"), Some("USB-UART1.3")]);
    assert_eq!(ends.each_ref().map(|end| end.fit), [PortFit::OnPad; 2]);
    let moved = setup.move_port(board, 0, 2.0e-3).unwrap();
    let ends = Route::find(board, &moved).unwrap().ends;
    assert_eq!(ends.each_ref().map(|end| end.pin.as_deref()), [None, Some("USB-UART1.3")]);
    assert!(ends[0].fit.fits());
}

/// From where to where along the route the pair is beside each other. The traces fan out to the vias.
#[test]
fn a_route_says_where_its_traces_are_beside_each_other() {
    let board = PcbBoard::demo_4layer_differential();
    let patterns = Patterns::find(&board, &Elements::find(&board));
    let found = Route::find(&board, &pair(&board, ["USB_DP", "USB_DN"])).unwrap();
    let beside: Vec<[f64; 2]> = found.beside_m(&patterns).into_iter().map(|range| range.map(round)).collect();
    assert_eq!(beside, [[0.0, 8.0], [13.723, 21.723]]);
    // A place on either trace is level with the same one on the first
    for y in [0.21, -0.21] {
        let (along_m, away_m) = found.along_at(TOP, mm([4.0, y])).unwrap();
        assert_eq!([along_m, away_m].map(round), [4.0, 0.0]);
    }
    let lines = found.lines_between([4.0e-3, 6.0e-3]);
    let lines: Vec<Vec<[f64; 2]>> = lines.into_iter().map(|(_, line)| line.into_iter().map(|p| p.map(round)).collect()).collect();
    assert_eq!(lines, [[[4.0, 0.21], [6.0, 0.21]], [[4.0, -0.21], [6.0, -0.21]]]);
    let alone = Route::find(&board, &single(&board, "USB_DP")).unwrap();
    assert_eq!(alone.beside_m(&patterns), [[0.0; 2]; 0]);
}

/// A corner on a pad is still in the list, but says so.
#[test]
fn a_corner_on_a_pad_says_so() {
    let mut top = trace("T", &[[0.0, 5.0], [6.0, 5.0], [6.0, 9.0]]);
    let shape = CopperShape::Circle { center: mm([6.0, 5.0]), radius_m: 0.4e-3 };
    top.push(CopperFeature { shape, role: FeatureRole::Pad, ..top[0].clone() });
    let board = board_with(vec![top]);
    let found = Route::find(&board, &single(&board, "T")).unwrap();
    assert_eq!(found.bends.iter().map(|bend| bend.is_on_pad).collect::<Vec<_>>(), [true]);
    assert_eq!(found.stubs.len(), 1);
}

#[test]
fn a_moved_board_has_the_same_route() {
    for (board, nets) in [
        (PcbBoard::demo_4layer_single_ended(), &["SIG1"][..]),
        (PcbBoard::demo_4layer_differential(), &["USB_DP", "USB_DN"]),
    ] {
        let stops = |board: &PcbBoard, sign: f64| -> Vec<([f64; 2], f64, String)> {
            let setup = match *nets {
                [net] => single(board, net),
                [p, n] => pair(board, [p, n]),
                _ => unreachable!(),
            };
            let route = Route::find(board, &setup).unwrap();
            let what = |stop: &pcb_features::Stop<'_>| {
                // An opening is found in steps along the trace, and one at the very edge may go either way
                let near_m = if matches!(stop.met, Met::Opening(_)) { 0.051e-3 } else { 1.0e-8 };
                let more = match stop.met {
                    Met::Bend(bend) => format!("{:?} {:.6}", bend.trace, sign * bend.angle_rad),
                    Met::Opening(crossing) => format!("{} {:?}", crossing.layer, crossing.has_plane),
                    _ => String::new(),
                };
                (stop.range_m, near_m, more)
            };
            route.stops().iter().map(what).collect()
        };
        let before = stops(&board, 1.0);
        for (angle, mirrored) in [(0.0, false), (FRAC_PI_2, false), (FRAC_PI_4, true), (FRAC_PI_6, true)] {
            let now = stops(&moved(&board, angle, mirrored, mm([31.0, -7.0])), if mirrored { -1.0 } else { 1.0 });
            assert_eq!(before.len(), now.len(), "{before:#?} {now:#?}");
            for (a, b) in before.iter().zip(&now) {
                assert!((0..2).all(|i| (a.0[i] - b.0[i]).abs() < a.1) && is_same(&a.2, &b.2), "{a:?}\n{b:?}");
            }
        }
    }
}

#[test]
fn whole_boards_have_the_routes_that_were_saved() {
    let text = |board: &PcbBoard, setup: &TraceSetup| Route::find(board, setup).unwrap().to_text(board);
    let demo = PcbBoard::demo_4layer_single_ended();
    compare("saved_routes/demo", &text(&demo, &single(&demo, "SIG1")));
    let demo = PcbBoard::demo_4layer_differential();
    compare("saved_routes/demo_pair", &text(&demo, &pair(&demo, ["USB_DP", "USB_DN"])));
    for (name, nets) in [("d", ["/D+", "/D-"]), ("rd", ["/RD+", "/RD-"]), ("td", ["/TD+", "/TD-"])] {
        compare(&format!("saved_routes/olimex_{name}"), &text(&OLIMEX, &pair(&OLIMEX, nets)));
    }
    compare("saved_routes/olimex_txd0", &text(&OLIMEX, &single(&OLIMEX, "/GPIO19\\EMAC_TXD0(RMII)")));
    let board = two_layers_from_gerber();
    let found = Patterns::find(&board, &Elements::find(&board));
    let nets = found.pairs[0].nets.each_ref().map(String::as_str);
    compare("saved_routes/two_layers", &text(&board, &pair(&board, nets)));
    let kicad = two_layers_from_kicad();
    let [a, b] = [&board, &kicad].map(|board| Route::find(board, &pair(board, nets)).unwrap().length_m);
    assert!((a - b).abs() < 1e-6, "{a} {b}");
}

/// It ties its pad to the port, and the pad may be past the end of what is tested.
#[test]
fn no_port_fits_on_a_teardrop() {
    let outer = [[1.4, 0.3], [2.4, 0.0], [1.4, -0.3]].map(|p| p.map(|v| v * 1e-3)).to_vec();
    let teardrop = CopperFeature {
        role: FeatureRole::Trace,
        shape: CopperShape::Polygon { outer, holes: Vec::new() },
        ..trace("T", &[[0.0, 0.0], [1.0, 0.0]])[0].clone()
    };
    let line = trace("T", &[[0.0, 0.0], [2.7, 0.0]]);
    let fit = |top: Vec<CopperFeature>| {
        let board = board_with(vec![top]);
        single(&board, "T").port_places(&board).unwrap().at(2.0e-3).unwrap().fit
    };
    assert!(fit(line.clone()).fits());
    assert_eq!(fit([line, vec![teardrop]].concat()), PortFit::OnPad);
}
