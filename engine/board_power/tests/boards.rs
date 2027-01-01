//! Boards made up for this, whose results can be worked out by hand.

use std::f64::consts::PI;

use board_power::{
    BoardScene, Drive, HeatConfig, HeatSource, JoinedBy, Limits, Method, Place, Port, PortResult, PowerConfig, PowerError, PowerMesh, PowerResults,
    Problem, SeriesPart, Side, analyze, mesh,
};
use electrothermal_25d::{Barrel, PortId, SceneSolver25d};
use pcb_import::{CopperFeature, CopperLayer, DrillHole, FeatureRole, PcbBoard};
use pcb_stackup::PcbStackup;

const MM: f64 = 1e-3;
/// Of 35 µm of copper at 20 °C (Ω for each square).
const PER_SQUARE: f64 = 1.0 / (5.8e7 * 35e-6);

fn is_near(value: f64, expected: f64, part: f64, what: &str) {
    println!("{what}: {value:.5}, expected {expected:.5}, {:+.2} %", 100.0 * (value / expected - 1.0));
    assert!((value / expected - 1.0).abs() < part, "{what}: {value} instead of {expected}");
}

fn spot(x_mm: f64, y_mm: f64, row: usize) -> Place {
    Place::Spot { position_m: [x_mm * MM, y_mm * MM], row, diameter_m: 0.3 * MM }
}

fn pad(name: (&str, &str), min_mm: [f64; 2], max_mm: [f64; 2], net: &str) -> CopperFeature {
    CopperFeature {
        refdes: Some(name.0.into()),
        pin: Some(name.1.into()),
        role: FeatureRole::Pad,
        ..CopperFeature::rect_pour(min_mm.map(|x| x * MM), max_mm.map(|x| x * MM), net)
    }
}

/// Four layers without copper, from (0, 0) to `size_mm`.
fn bare(size_mm: [f64; 2]) -> PcbBoard {
    let [w, h] = size_mm.map(|x| x * MM);
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.stackup = PcbStackup::standard_4layer(0.2 * MM, 4.4, 1.2 * MM, 4.4, 35e-6);
    board.outline = vec![[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
    board.layers = [0, 2, 4, 6].map(|row| CopperLayer { name: format!("L{row}"), stackup_row: row, features: vec![] }).into();
    board.drills.clear();
    board.ports.clear();
    board
}

fn plane(size_mm: [f64; 2], net: &str) -> CopperFeature {
    CopperFeature::rect_pour([0.0; 2], size_mm.map(|x| x * MM), net)
}

fn via(x_mm: f64, y_mm: f64, net: &str) -> DrillHole {
    DrillHole {
        center: [x_mm * MM, y_mm * MM],
        drill_diameter_m: 0.3 * MM,
        slot_half_m: None,
        pad_diameter_m: None,
        plated: true,
        start_layer: 0,
        end_layer: 6,
        backdrill_to_layer: None,
        net: Some(net.into()),
    }
}

/// What goes in comes out: at the ports, in the copper, and to the air. `own_heat_w` is that of parts.
fn is_balanced(results: &PowerResults, config: &PowerConfig, own_heat_w: f64) {
    let balance = results.balance(config);
    assert!(balance.given_w > 0.0 && balance.power_error().abs() < 1e-6, "{balance:?}");
    is_near(balance.heat_w, balance.given_w - balance.taken_w + own_heat_w, 1e-6, "heat");
    assert!(balance.heat_error().is_none_or(|error| error.abs() < 1e-3), "{balance:?}");
    let in_copper: f64 = results.copper_use().iter().map(|copper| copper.power_w).sum();
    is_near(in_copper, results.copper_w, 1e-4, "of all layers");
}

#[test]
fn a_trace_with_a_via_adds_up() {
    let board = PcbBoard::demo_4layer_single_ended();
    let config = PowerConfig { heat: None, ..PowerConfig::inject(1.0, spot(0.0, 0.0, 0), spot(20.0, 2.0, 6)) };
    let results = analyze(&board, &config).unwrap();
    is_balanced(&results, &config, 0.0);
    // The spots take half of their size off each end, and the pads of the via about as much as its bends add
    let squares = (6.0 + 8f64.sqrt() + 4.0 + 8.0 - 0.3 - 0.6) / 0.34;
    let barrel = (1.6 + 2.0 * 0.035 + 0.035) * MM / (5.8e7 * std::f64::consts::PI * 0.28 * MM * 0.02 * MM);
    is_near(results.resistance_ohm(0), squares * PER_SQUARE + barrel, 0.03, "resistance");
    assert_eq!(results.vias.len(), 1, "the ground vias carry nothing");
    is_near(results.vias[0].current_a, 1.0, 1e-6, "current in the via");
}

/// Heat goes in at one end of a long board, and gets to the air on its way along it, as in a cooling fin.
#[test]
fn heat_spreads_as_in_a_fin() {
    let mut board = bare([100.0, 10.0]);
    board.layers[0].features = vec![plane([100.0, 10.0], "GND"), pad(("U1", "1"), [0.0, 0.0], [0.5, 10.0], "GND")];
    let source = HeatSource { place: Place::pin("U1.1"), power_w: 0.5 };
    let heat = HeatConfig { sources: vec![source], ..HeatConfig::default() };
    // So little current that it doesn't matter
    let config = PowerConfig { heat: Some(heat), cell_m: 0.5 * MM, ..PowerConfig::inject(1e-6, spot(50.0, 5.0, 0), spot(60.0, 5.0, 0)) };
    let results = analyze(&board, &config).unwrap();
    is_balanced(&results, &config, 0.5);
    let along: f64 = 385.0 * 35e-6 + 0.8 * (1.6e-3 + 4.0 * 35e-6);
    let per_metre = (20.0 / along).sqrt();
    let rise = 0.5 / (10.0 * MM * (20.0 * along).sqrt() * (per_metre * 100.0 * MM).tanh());
    is_near(results.heat.unwrap().hottest.celsius - 25.0, rise, 0.03, "hottest");
}

/// A strip of 1 mm on the top, and ground planes.
fn strip_over_planes(vias: &[(f64, f64)]) -> PcbBoard {
    let mut board = bare([40.0, 20.0]);
    board.layers[0].features = vec![
        pad(("J1", "1"), [2.0, 9.5], [3.0, 10.5], "VCC"),
        pad(("J2", "1"), [37.0, 9.5], [38.0, 10.5], "VCC"),
        CopperFeature::trace_segment([2.5 * MM, 10.0 * MM], [37.5 * MM, 10.0 * MM], 1.0 * MM, "VCC"),
        CopperFeature::rect_pour([0.0, 0.0], [40.0 * MM, 9.0 * MM], "GND"),
    ];
    board.layers[3].features = vec![plane([40.0, 20.0], "GND")];
    board.drills = vias.iter().map(|&(x, y)| via(x, y, "GND")).collect();
    board
}

#[test]
fn warm_copper_loses_more_and_headroom_finds_the_limit() {
    let board = strip_over_planes(&[]);
    let config = |amps: f64| PowerConfig::inject(amps, Place::pin("J1.1"), Place::pin("J2.1"));
    let at = |amps: f64| analyze(&board, &config(amps)).unwrap();
    let results = at(3.0);
    is_balanced(&results, &config(3.0), 0.0);
    is_near(results.resistance_ohm(0) / (34.0 * PER_SQUARE), 1.0 + 0.00393 * (results.heat.as_ref().unwrap().hottest.celsius - 20.0), 0.02, "warmer copper");
    assert!(results.problems.is_empty(), "{:?}", results.problems);

    let headroom = results.headroom.unwrap();
    assert!(headroom > 1.0);
    let hottest = |scale: f64| at(3.0 * headroom * scale).heat.unwrap().hottest.celsius;
    println!("{headroom:.2} times the current gives {:.1} °C", hottest(1.0));
    assert!((97.0..107.0).contains(&hottest(1.0)), "{}", hottest(1.0));
    let too_much = at(3.0 * headroom * 1.1);
    assert!(matches!(too_much.problems[..], [Problem::TooHot { .. }]), "{:?}", too_much.problems);
}

/// The default cells for the temperature are small enough for a trace that is hardly wider than one. With other ones, it goes up
/// and down by a few percent, as they cover the trace differently.
#[test]
fn a_narrow_trace_is_as_hot_with_smaller_cells() {
    let mut board = strip_over_planes(&[]);
    board.layers[1].features = vec![plane([40.0, 20.0], "GND")];
    board.layers[0].features[2] = CopperFeature::trace_segment([2.5 * MM, 10.0 * MM], [37.5 * MM, 10.0 * MM], 0.25 * MM, "VCC");
    let rise = |cell_mm: f64| {
        let heat = HeatConfig { cell_m: cell_mm * MM, ..HeatConfig::default() };
        let config = PowerConfig { heat: Some(heat), ..PowerConfig::inject(2.0, Place::pin("J1.1"), Place::pin("J2.1")) };
        let start = std::time::Instant::now();
        let results = analyze(&board, &config).unwrap();
        let rise = results.heat.unwrap().hottest.celsius - 25.0;
        println!("cells of {cell_mm} mm: {rise:.2} K, {:.2} s", start.elapsed().as_secs_f64());
        rise
    };
    let default_mm = HeatConfig::default().cell_m / MM;
    is_near(rise(default_mm), rise(0.5 * default_mm), 0.04, "rise with the default cells");
}

#[test]
fn a_current_that_never_settles_is_a_runaway() {
    let config = PowerConfig::inject(40.0, Place::pin("J1.1"), Place::pin("J2.1"));
    let results = analyze(&strip_over_planes(&[]), &config).unwrap();
    assert_eq!(results.problems[0], Problem::Runaway);
    assert_eq!(results.headroom, None);
}

/// Copper under a hot part gets rid of more heat if vias take it to the plane on the other side.
#[test]
fn stitching_vias_cool_a_hot_part() {
    let hottest = |vias: &[(f64, f64)]| {
        let mut board = strip_over_planes(vias);
        board.layers[0].features.push(pad(("U1", "EP"), [18.0, 3.0], [22.0, 7.0], "GND"));
        // An island of copper around the part
        board.layers[0].features[3] = CopperFeature::rect_pour([16.0 * MM, 1.0 * MM], [24.0 * MM, 9.0 * MM], "GND");
        let heat = HeatConfig { sources: vec![HeatSource { place: Place::pin("U1.EP"), power_w: 1.0 }], ..HeatConfig::default() };
        let config = PowerConfig { heat: Some(heat), ..PowerConfig::inject(0.1, Place::pin("J1.1"), Place::pin("J2.1")) };
        let results = analyze(&board, &config).unwrap();
        is_balanced(&results, &config, 1.0);
        results.heat.unwrap().hottest.celsius
    };
    let grid: Vec<(f64, f64)> = (0..16).map(|k| (18.5 + f64::from(k % 4), 3.5 + f64::from(k / 4))).collect();
    let (without, with) = (hottest(&[]), hottest(&grid));
    println!("{without:.1} °C without vias, {with:.1} °C with 16");
    assert!(with < without - 3.0);
}

/// The current from one plane to another prefers the vias on its way, and too many amps for one are reported.
#[test]
fn vias_share_a_current_and_have_a_limit() {
    let mut board = bare([40.0, 20.0]);
    board.layers[0].features = vec![CopperFeature::rect_pour([0.0; 2], [20.0 * MM, 20.0 * MM], "GND")];
    board.layers[3].features = vec![CopperFeature::rect_pour([10.0 * MM, 0.0], [40.0 * MM, 20.0 * MM], "GND")];
    board.drills = [(12.0, 6.0), (12.0, 10.0), (12.0, 14.0), (18.0, 10.0)].map(|(x, y)| via(x, y, "GND")).into();
    let config = PowerConfig {
        limits: Limits { via_current_a: Some(1.02), ..Limits::default() },
        ..PowerConfig::inject(4.0, spot(2.0, 10.0, 0), spot(38.0, 10.0, 6))
    };
    let results = analyze(&board, &config).unwrap();
    is_near(results.vias.iter().map(|via| via.current_a).sum(), 4.0, 1e-6, "all vias");
    let of = |drill: usize| results.vias.iter().find(|via| via.drill == Some(drill)).unwrap().current_a;
    is_near(of(0), of(2), 1e-3, "the outer two are alike");
    println!("{:?}", [of(0), of(1), of(2), of(3)]);
    // The one alone on its side has more than each of the three
    assert!(matches!(&results.problems[..], [Problem::ViaCurrent { via }] if via.drill == Some(3)), "{:?}", results.problems);
}

/// A supply, a ferrite, a load, and the way back through another net.
#[test]
fn a_loop_through_two_nets_and_a_part() {
    let mut board = bare([40.0, 20.0]);
    let trace = |from: f64, to: f64, net: &str| CopperFeature::trace_segment([from * MM, 15.0 * MM], [to * MM, 15.0 * MM], 1.0 * MM, net);
    board.layers[0].features = vec![
        trace(2.0, 18.0, "VIN"),
        trace(22.0, 38.0, "VOUT"),
        pad(("J1", "1"), [1.5, 14.5], [2.5, 15.5], "VIN"),
        pad(("FB1", "1"), [17.5, 14.5], [18.5, 15.5], "VIN"),
        pad(("FB1", "2"), [21.5, 14.5], [22.5, 15.5], "VOUT"),
        pad(("U1", "1"), [37.5, 14.5], [38.5, 15.5], "VOUT"),
        CopperFeature::trace_segment([2.0 * MM, 5.0 * MM], [38.0 * MM, 5.0 * MM], 1.0 * MM, "GND"),
        pad(("J1", "2"), [1.5, 4.5], [2.5, 5.5], "GND"),
        pad(("U1", "2"), [37.5, 4.5], [38.5, 5.5], "GND"),
    ];
    let pin = |name: &str| Place::pin(name);
    let config = PowerConfig {
        ports: vec![Port::supply(5.0, [pin("J1.1")], [pin("J1.2")]), Port::load(2.0, [pin("U1.1")], [pin("U1.2")])],
        parts: vec![SeriesPart { ends: [pin("FB1.1"), pin("FB1.2")], resistance_ohm: 0.05 }],
        limits: Limits { drop_v: Some(0.02), ..Limits::default() },
        heat: None,
        ..PowerConfig::default()
    };
    let results = analyze(&board, &config).unwrap();
    is_balanced(&results, &config, 0.0);
    let [supply, load] = &results.ports[..] else { panic!("{:?}", results.ports) };
    is_near(supply.current_a, 2.0, 1e-6, "current of the supply");
    is_near(results.parts[0].drop_v, 0.1, 1e-6, "drop in the ferrite");
    is_near(5.0 - load.plus.voltage_v, 0.1 + 2.0 * 30.0 * PER_SQUARE, 0.01, "drop to the load");
    is_near(load.minus.as_ref().unwrap().voltage_v, 2.0 * 35.0 * PER_SQUARE, 0.01, "drop on the way back");
    assert!(matches!(&results.problems[..], [Problem::LoadDrop { load, .. }] if load.label == "U1.1"), "{:?}", results.problems);

    let mut open = config.clone();
    open.parts.clear();
    let error = analyze(&board, &open).unwrap_err().to_string();
    assert!(error.contains("U1.1 is on VOUT, which no supply feeds"), "{error}");
    // A current between two nets that nothing joins
    let error = analyze(&board, &PowerConfig::inject(1.0, pin("J1.1"), pin("J1.2"))).unwrap_err();
    assert!(matches!(&error, PowerError::NoWayBack { port, .. } if port == "J1.1"), "{error}");
}

#[test]
fn a_pin_that_does_not_exist_is_refused() {
    let board = strip_over_planes(&[]);
    let error = analyze(&board, &PowerConfig::inject(1.0, Place::pin("J1.1"), Place::pin("J9.1"))).unwrap_err();
    assert_eq!(error, PowerError::NotOnCopper("J9.1".into()));
    assert!(matches!(analyze(&board, &PowerConfig::default()), Err(PowerError::InvalidConfig(_))));
}

/// The network that comes with the result is the one that was solved: at each node, as much flows in as out, and the
/// resistors lose what the copper does.
#[test]
fn the_network_adds_up() {
    let board = strip_over_planes(&[]);
    let results = analyze(&board, &PowerConfig::inject(2.0, Place::pin("J1.1"), Place::pin("J2.1"))).unwrap();
    let [nodes, resistors] = results.network_size();
    assert!(nodes > 3000 && resistors > nodes, "{nodes} nodes, {resistors} resistors");

    let layer = &results.layers.iter().find(|layer| layer.row == 0).unwrap().sheet;
    let mut excess = vec![0.0; layer.nodes()];
    let mut power = 0.0;
    for (node, is_y) in (0..layer.nodes()).flat_map(|node| [(node, false), (node, true)]) {
        let Some(resistor) = layer.resistor(node, is_y) else { continue };
        let [a, b] = resistor.nodes;
        excess[a] -= resistor.current_a;
        excess[b] += resistor.current_a;
        power += resistor.power_w();
        let drop = f64::from(layer.voltage_v[a]) - f64::from(layer.voltage_v[b]);
        assert!((resistor.drop_v() - drop).abs() < 1e-7, "{} V and {drop} V", resistor.drop_v());
    }
    is_near(power, results.copper_w, 1e-4, "power in the resistors");
    let (mut into, mut out_of) = (0.0, 0.0);
    for (node, &excess) in excess.iter().enumerate() {
        match layer.joined_by(node) {
            Some(JoinedBy::Port(PortId(0), Side::Plus)) => into -= excess,
            Some(JoinedBy::Port(PortId(0), Side::Minus)) => out_of += excess,
            Some(other) => panic!("{other:?}"),
            None => assert!(excess.abs() < 1e-5, "{excess} A is left at {:?}", layer.grid.position(node)),
        }
    }
    is_near(into, 2.0, 1e-4, "out of the first pad");
    is_near(out_of, 2.0, 1e-4, "into the second pad");

    // In the middle of the strip, which is ten cells wide
    let node = (0..layer.nodes()).min_by_key(|&node| {
        let [x, y] = layer.grid.position(node);
        (1e9 * (x - 20.0 * MM).hypot(y - 10.0 * MM)) as u64
    });
    let resistor = layer.resistor(node.unwrap(), false).unwrap();
    is_near(resistor.width_m, 1.0 * MM, 0.01, "width");
    assert_eq!(resistor.covered, 1.0);
    assert!(results.narrow_share(8.0) < 1e-6 && results.narrow_share(12.0) > 0.9);
}

#[test]
fn a_via_is_one_resistor_for_each_dielectric() {
    let board = PcbBoard::demo_4layer_single_ended();
    let config = PowerConfig { heat: None, ..PowerConfig::inject(1.0, spot(0.0, 0.0, 0), spot(20.0, 2.0, 6)) };
    let via = &analyze(&board, &config).unwrap().vias[0];
    assert_eq!(via.stretches.iter().map(|stretch| stretch.rows).collect::<Vec<_>>(), [[0, 2], [2, 4], [4, 6]]);
    let power: f64 = via.stretches.iter().map(|s| s.current_a.powi(2) * s.resistance_ohm).sum();
    is_near(power, via.power_w, 1e-9, "power in the via");
    assert!(via.stretches.iter().all(|s| (s.current_a - 1.0).abs() < 1e-6), "all of it goes down: {via:?}");
}

/// Two strips of 2 mm, at the top and the bottom, and a connector with a pin through both at each end. Its pads are on
/// `layers`.
fn two_strips(layers: &[usize]) -> PcbBoard {
    let mut board = bare([30.0, 6.0]);
    for at in [0, 3] {
        board.layers[at].features.push(CopperFeature::rect_pour([0.0, 2.0 * MM], [30.0 * MM, 4.0 * MM], "SIG"));
    }
    for &at in layers {
        for (pin, x) in [("1", 0.0), ("2", 28.0)] {
            board.layers[at].features.push(pad(("J1", pin), [x, 2.0], [x + 2.0, 4.0], "SIG"));
        }
    }
    board.drills = [1.0, 29.0].map(|x| DrillHole { drill_diameter_m: 1.0 * MM, ..via(x, 3.0, "SIG") }).into();
    board
}

/// KiCad files have the pads of such a pin on every layer, and Gerber files often only the two outer ones.
#[test]
fn a_pin_is_a_barrel_with_solder_and_a_lead() {
    let config = PowerConfig::inject(2.0, Place::pin("J1.1"), Place::pin("J1.2"));
    let [kicad, gerber] = [&[0, 1, 2, 3][..], &[0, 3]].map(|layers| analyze(&two_strips(layers), &config).unwrap());
    is_near(kicad.resistance_ohm(0), gerber.resistance_ohm(0), 1e-4, "ohms with pads on all layers");
    is_balanced(&kicad, &config, 0.0);

    let (top, bottom) = (0, 6);
    let depth = {
        let scene = BoardScene::new(&two_strips(&[0, 3]), &config).unwrap().scene;
        scene.distance_m(electrothermal_25d::LayerId(top), electrothermal_25d::LayerId(bottom))
    };
    // The plating is around the hole, and the lead is 0.25 mm thinner than it
    let (hole, lead) = (0.25 * PI * MM * MM, 0.25 * PI * (0.75 * MM).powi(2));
    let wall_s = 5.8e7 * PI * 1.02 * MM * 20e-6;
    let filled_s = wall_s + 1.6e7 * lead + 7.6e6 * (hole - lead);
    let ohms = |results: &PowerResults| results.vias[0].stretches.iter().map(|s| s.resistance_ohm).sum::<f64>();
    let cold = PowerConfig { heat: None, ..config.clone() };
    let empty = PowerConfig { has_soldered_pins: false, ..cold.clone() };
    let [filled, empty] = [&cold, &empty].map(|config| analyze(&two_strips(&[0, 1, 2, 3]), config).unwrap());
    is_near(ohms(&filled), depth / filled_s, 1e-6, "a filled hole");
    is_near(ohms(&empty), depth / wall_s, 1e-6, "an empty hole");
    for results in [&filled, &empty] {
        assert_eq!(results.vias.len(), 2);
        for via in &results.vias {
            assert!(!via.is_joined() && (via.drill_diameter_m - MM).abs() < 1e-9);
            assert_eq!(via.stretches.iter().map(|s| s.rows).collect::<Vec<_>>(), [[0, 2], [2, 4], [4, 6]]);
        }
    }
    // The way through the lower strip is the same strip and two holes, whatever is in them
    let lower_ohm = |results: &PowerResults| results.ports[0].voltage_v / results.vias[0].current_a;
    is_near(lower_ohm(&empty) - lower_ohm(&filled), 2.0 * (ohms(&empty) - ohms(&filled)), 1e-3, "what the filling saves");
    assert!((0.9..1.0).contains(&filled.vias[0].current_a), "nearly half of it goes down: {:?}", filled.vias[0]);
    // The limit is that of the copper, which has only a part of the current
    let (a, b) = (&filled.vias[0], &empty.vias[0]);
    assert_eq!(b.wall_share, 1.0);
    is_near(a.wall_share, wall_s / filled_s, 1e-9, "share of the copper");
    is_near(a.limit_a * a.wall_share, b.limit_a, 1e-9, "limit of the copper");
}

#[test]
fn current_comes_in_on_the_side_of_the_part() {
    let config = PowerConfig { heat: None, ..PowerConfig::inject(2.0, Place::pin("J1.1"), Place::pin("J1.2")) };
    let down = |board: &PcbBoard| {
        let results = analyze(board, &config).unwrap();
        results.vias.iter().find(|via| via.drill == Some(0)).unwrap().stretches[0].current_a
    };
    let mut board = two_strips(&[0, 1, 2, 3]);
    let from_top = down(&board);
    assert!(from_top > 0.8, "{from_top} A");
    board.parts_below.insert("J1".into());
    is_near(down(&board), -from_top, 1e-4, "from the bottom");
    // A pad that is only at the bottom tells it too, if the file doesn't
    board.parts_below.clear();
    board.layers[3].features.push(pad(("J1", "3"), [10.0, 0.0], [11.0, 1.0], "GND"));
    is_near(down(&board), -from_top, 1e-4, "with a pad at the bottom");
}

/// Neither the vias in a large pad nor the hole of a screw has a lead in it.
#[test]
fn only_holes_of_leads_are_filled() {
    let is_filled = |diameter: f64| {
        let mut board = two_strips(&[0, 1, 2, 3]);
        board.drills.iter_mut().for_each(|hole| hole.drill_diameter_m = diameter * MM);
        let config = PowerConfig::inject(1.0, Place::pin("J1.1"), Place::pin("J1.2"));
        !BoardScene::new(&board, &config).unwrap().scene.barrels()[0].fill.is_empty()
    };
    assert_eq!([0.3, 0.5, 1.0, 2.0, 3.2].map(is_filled), [false, true, true, true, false]);
    // So are those that share a pad of a part, as below a chip that they cool
    let mut board = two_strips(&[0, 1, 2, 3]);
    board.drills.push(via(1.0, 2.2, "SIG"));
    let config = PowerConfig::inject(1.0, Place::pin("J1.1"), Place::pin("J1.2"));
    let scene = BoardScene::new(&board, &config).unwrap().scene;
    assert_eq!([0, 1].map(|k| scene.barrels()[k].fill.len()), [0, 2]);
    // And one in the pad for the surface below a chip
    let mut board = two_strips(&[0, 1, 2, 3]);
    board.layers[0].features.push(pad(("J1", "1"), [0.0, 1.0], [3.0, 5.0], "SIG"));
    let scene = BoardScene::new(&board, &config).unwrap().scene;
    assert_eq!([0, 1].map(|k| scene.barrels()[k].fill.len()), [0, 2]);
    // One beside the pads is a via
    let mut board = two_strips(&[0, 3]);
    board.drills[0].center = [15.0 * MM, 3.0 * MM];
    let scene = BoardScene::new(&board, &config).unwrap().scene;
    assert_eq!([0, 1].map(|k| scene.barrels()[k].fill.len()), [0, 2]);
}

/// Spots on every layer of a hole are one node, so nothing tells how much goes through it.
#[test]
fn a_hole_that_contacts_join_has_no_current_of_its_own() {
    let board = two_strips(&[0, 1, 2, 3]);
    let ends = [0, 2, 4, 6].map(|row| spot(1.0, 3.0, row));
    let port = Port { plus: ends.into(), ..PowerConfig::inject(1.0, Place::pin("J1.1"), Place::pin("J1.2")).ports.remove(0) };
    let results = analyze(&board, &PowerConfig { ports: vec![port], ..PowerConfig::default() }).unwrap();
    let hole = results.vias.iter().find(|via| via.drill == Some(0)).unwrap();
    assert!(hole.is_joined() && hole.current_a == 0.0);
    assert!(hole.temperature_c.is_some(), "it is still there for the heat");
}

/// 20 mm wide, with a strip of 1 mm for each of `nets`, 35 squares from `A1` to `B1` and so on. The first is ground.
fn strips(nets: &[&str]) -> PcbBoard {
    let mut board = bare([41.0, 20.0]);
    for (index, net) in nets.iter().enumerate() {
        let (y, pin) = (2.0 + 3.0 * index as f64, index.to_string());
        board.layers[0].features.extend([
            pad(("A", pin.as_str()), [2.0, y], [3.0, y + 1.0], net),
            pad(("B", pin.as_str()), [38.0, y], [39.0, y + 1.0], net),
            CopperFeature::rect_pour([2.0 * MM, y * MM], [39.0 * MM, (y + 1.0) * MM], *net),
        ]);
    }
    board
}

fn pins<const N: usize>(names: [&str; N]) -> [Place; N] {
    names.map(Place::pin)
}

fn load(pin: &str, amps: f64, back: &str) -> Port {
    Port::load(amps, pins([pin]), pins([back]))
}

fn supply(pin: &str, volts: f64, back: &str) -> Port {
    Port::supply(volts, pins([pin]), pins([back]))
}

fn without_heat(ports: Vec<Port>) -> PowerConfig {
    PowerConfig { ports, heat: None, ..PowerConfig::default() }
}

/// 1 on its own supply, and 2 behind a part from 3, both back through the same ground.
#[test]
fn supplies_feed_their_loads_and_get_the_current_back() {
    let board = strips(&["GND", "3V3", "5V", "5V_IN"]);
    let config = PowerConfig {
        parts: vec![SeriesPart { ends: [Place::pin("B.3"), Place::pin("B.2")], resistance_ohm: 0.1 }],
        limits: Limits { drop_v: Some(0.06), ..Limits::default() },
        ..without_heat(vec![supply("A.3", 5.0, "A.0"), supply("A.1", 3.3, "A.0"), load("B.1", 1.0, "B.0"), load("A.2", 0.5, "B.0")])
    };
    let results = analyze(&board, &config).unwrap();
    is_balanced(&results, &config, 0.0);
    let strip = 35.0 * PER_SQUARE;
    let loads: Vec<_> = results.loads().collect();
    let [(at_3v3, of_3v3), (_, of_5v)] = loads[..] else { panic!("{loads:?}") };
    assert_eq!((of_3v3.supply, of_5v.supply), (1, 0));
    is_near(of_3v3.lost_out_v, strip, 2e-3, "3.3 V, out");
    // Both currents share the ground
    is_near(of_3v3.lost_back_v, 1.5 * strip, 2e-3, "3.3 V, back");
    is_near(at_3v3.voltage_v, 3.3 - 2.5 * strip, 1e-4, "3.3 V, at the load");
    is_near(of_5v.lost_out_v, 0.5 * (2.0 * strip + 0.1), 2e-3, "5 V, out");
    is_near(results.ports[0].current_a, 0.5, 1e-6, "from 5 V");
    is_near(results.ports[1].current_a, 1.0, 1e-6, "from 3.3 V");
    // Two that return at the same pin each have their own current there
    let back = |port: &PortResult| port.minus.as_ref().unwrap().pins[0].current_a;
    is_near(back(at_3v3), 1.0, 1e-6, "back from 3.3 V");
    is_near(back(&results.ports[3]), 0.5, 1e-6, "back from 5 V");
    let over: Vec<&str> = results.problems.iter().filter_map(|problem| match problem {
        Problem::LoadDrop { load, .. } => Some(load.label.as_str()),
        _ => None,
    }).collect();
    assert_eq!(over, ["A.2"], "{:?}", results.problems);
}

/// Two supplies far apart on one ground. Each has its voltage against its own return, whatever is lost between these.
#[test]
fn a_supply_does_not_see_the_ground_of_another() {
    let board = strips(&["GND", "3V3", "5V"]);
    let ports = vec![supply("A.1", 3.3, "A.0"), supply("B.2", 5.0, "B.0"), load("B.1", 2.0, "B.0"), load("A.2", 1.0, "B.0")];
    let config = without_heat(ports);
    let results = analyze(&board, &config).unwrap();
    is_balanced(&results, &config, 0.0);
    is_near(results.ports[1].voltage_v, 5.0, 1e-9, "second supply");
    is_near(results.ports[1].minus.as_ref().unwrap().voltage_v, 2.0 * 35.0 * PER_SQUARE, 2e-3, "its ground");
    is_near(results.ports[3].voltage_v, 5.0 - 35.0 * PER_SQUARE, 1e-5, "its load");
}

/// With all of its pins, a chip gets more than with one, and the closer pin carries more.
#[test]
fn a_load_can_have_several_pins() {
    let mut board = strips(&["GND", "3V3"]);
    for (pin, y) in [("2", 5.0), ("3", 2.0)] {
        board.layers[0].features.push(pad(("B", pin), [20.0, y], [21.0, y + 1.0], ["GND", "3V3"][usize::from(pin == "2")]));
    }
    let lost = |plus: Vec<Place>, minus: Vec<Place>| {
        let config = without_heat(vec![supply("A.1", 3.3, "A.0"), Port::load(1.0, plus, minus)]);
        let results = analyze(&board, &config).unwrap();
        is_balanced(&results, &config, 0.0);
        results.ports[1].clone()
    };
    let one = lost(pins(["B.1"]).into(), pins(["B.0"]).into());
    let all = lost(pins(["B.1", "B.2"]).into(), pins(["B.0", "B.3"]).into());
    assert_eq!((one.label.as_str(), all.label.as_str()), ("B.1", "B.1 +1"));
    is_near(one.feed.unwrap().lost_v(), 2.0 * 35.0 * PER_SQUARE, 2e-3, "one pin");
    // The chip joins its two pins, so nothing gets to the one that is further away
    is_near(all.feed.unwrap().lost_v(), 2.0 * 17.0 * PER_SQUARE, 2e-3, "two pins");
    println!("{:?}", all.pins().collect::<Vec<_>>());
    assert!(all.plus.pins[0].current_a.abs() < 1e-6);
    assert_eq!(all.busiest_pin().map(|pin| (1e6 * pin.current_a.abs()).round()), Some(1e6));
}

#[test]
fn a_load_can_heat_the_board() {
    let board = strips(&["GND", "3V3"]);
    let chip = Port { heats_board: true, ..load("B.1", 0.2, "B.0") };
    let config = PowerConfig { ports: vec![supply("A.1", 3.3, "A.0"), chip], ..PowerConfig::default() };
    let results = analyze(&board, &config).unwrap();
    is_near(results.ports[1].heat_w, 0.66, 1e-9, "heat of the load");
    is_balanced(&results, &config, 0.66);
    // It goes into all pads of the part
    let [x, _] = results.heat.unwrap().hottest.position_m;
    assert!(x > 37.0 * MM, "{x}");
}

#[test]
fn a_circuit_that_makes_no_sense_is_refused() {
    let board = strips(&["GND", "3V3", "5V"]);
    let good = || supply("A.1", 3.3, "A.0");
    let ideal = || Port::supply(3.3, pins(["A.1"]), []);
    let alone = || Port::load(1.0, pins(["B.1"]), []);
    for (ports, why) in [
        (vec![good(), load("B.2", 1.0, "B.0")], "which no supply feeds"),
        (vec![good(), supply("B.1", 3.3, "B.0")], "both feed 3V3"),
        (vec![ideal(), load("B.1", 1.0, "B.0")], "doesn't lead back"),
        (vec![good(), alone()], "has no return, but its supply A.1 has one"),
        (vec![good(), load("B.1", 1.0, "B.2")], "doesn't lead back"),
        (vec![Port::supply(3.3, pins(["A.1", "A.2"]), [])], "one side of a port has one net"),
        (vec![supply("A.1", 3.3, "A.1")], "on both sides"),
        (vec![Port::supply(3.3, [Place::Part("A".into())], [])], "whole part"),
        (vec![load("B.1", 1.0, "B.0")], "no supply"),
        (vec![Port::supply(3.3, [], [])], "a pin at its plus side"),
    ] {
        let error = analyze(&board, &without_heat(ports)).unwrap_err().to_string();
        println!("{error}");
        assert!(error.contains(why), "{error}");
    }
    // Without a return, only what is lost on the way there
    let results = analyze(&board, &without_heat(vec![ideal(), alone()])).unwrap();
    is_near(results.ports[1].feed.unwrap().lost_v(), 35.0 * PER_SQUARE, 2e-3, "one way");
}

/// Between two places on one net it is the same question whether the voltage or the current is given.
#[test]
fn a_probe_can_give_a_voltage() {
    let board = strips(&["GND"]);
    let probe = |drive: Drive| Port { drive, ..Port::load(0.0, pins(["A.0"]), pins(["B.0"])) };
    let config = |drive| PowerConfig { limits: Limits { drop_v: Some(0.01), ..Limits::default() }, ..without_heat(vec![probe(drive)]) };
    let by_voltage = analyze(&board, &config(Drive::Voltage(0.0172))).unwrap();
    let by_current = analyze(&board, &config(Drive::Current(1.0))).unwrap();
    is_near(by_voltage.resistance_ohm(0), 35.0 * PER_SQUARE, 2e-3, "by voltage");
    is_near(by_voltage.resistance_ohm(0), by_current.resistance_ohm(0), 1e-9, "by both");
    assert!(matches!(&by_current.problems[..], [Problem::Drop { net, .. }] if net == "GND"), "{:?}", by_current.problems);
}

/// It has the same resistors as the result, and needs no currents.
#[test]
fn the_mesh_is_there_before_the_result() {
    let board = strips(&["GND", "3V3"]);
    let config = without_heat(vec![supply("A.1", 3.3, "A.0"), load("B.1", 1.0, "B.0")]);
    let mesh = mesh(&board, &config).unwrap();
    let results = analyze(&board, &config).unwrap();
    assert_eq!(mesh.layers.len(), results.layers.len());
    assert_eq!(mesh.network_size(), results.network_size());
    for (mesh, solved) in mesh.layers.iter().zip(&results.layers) {
        for axis in [0, 1] {
            let [a, b] = [&mesh.sheet, &solved.sheet].map(|sheet| &sheet.resistors[axis]);
            assert_eq!(a.covered, b.covered);
            assert!(a.current_a.iter().all(|&amps| amps == 0.0));
        }
    }
    assert_eq!(mesh.gaps, []);
    assert_eq!(mesh.heat, None);
}

/// The cells for the heat are those that the temperature is known in.
#[test]
fn the_mesh_has_the_network_for_the_heat() {
    let board = strips(&["GND", "3V3"]);
    let ports = vec![supply("A.1", 3.3, "A.0"), load("B.1", 1.0, "B.0")];
    let config = PowerConfig { heat: Some(HeatConfig::default()), ..without_heat(ports) };
    let network = mesh(&board, &config).unwrap().heat.unwrap();
    let heat = analyze(&board, &config).unwrap().heat.unwrap();
    assert_eq!(network.layers.len(), heat.layers.len());
    for (layer, map) in network.layers.iter().zip(&heat.layers) {
        assert_eq!((layer.row, layer.sheet.grid.origin, layer.sheet.grid.nx), (map.row, map.origin_m, map.nx));
        let is_warm: Vec<bool> = map.celsius.iter().map(|celsius| celsius.is_finite()).collect();
        assert_eq!(layer.sheet.is_there, is_warm);
    }
}

fn by_hand(config: &PowerConfig, scene: &BoardScene) -> PowerResults {
    let mesh = config.mesher().mesh(&scene.scene).unwrap();
    PowerResults::new(config, scene, SceneSolver25d::new(mesh).solve(&scene.point).unwrap())
}

/// The shortcuts do nothing that their steps don't. As text, since the maps have NaN, which isn't equal to itself.
#[test]
fn the_steps_by_hand_give_the_same() {
    let board = strips(&["GND", "3V3"]);
    let ports = vec![supply("A.1", 3.3, "A.0"), load("B.1", 1.0, "B.0")];
    let config = PowerConfig { heat: Some(HeatConfig::default()), ..without_heat(ports) };
    let scene = BoardScene::new(&board, &config).unwrap();
    let [steps, shortcut] = [by_hand(&config, &scene), analyze(&board, &config).unwrap()].map(|results| format!("{results:?}"));
    assert!(steps == shortcut, "the results differ");

    let discrete = config.mesher().mesh(&scene.scene).unwrap();
    let steps = PowerMesh::new(&scene, &config.mesher(), &discrete).unwrap();
    assert!(format!("{steps:?}") == format!("{:?}", mesh(&board, &config).unwrap()), "the meshes differ");
}

/// The config chooses the method, and nothing else changes.
#[test]
fn a_board_is_the_same_with_each_method() {
    let board = strips(&["GND", "3V3"]);
    let ports = vec![supply("A.1", 3.3, "A.0"), load("B.1", 1.0, "B.0")];
    let config = PowerConfig { heat: Some(HeatConfig::default()), ..without_heat(ports) };
    let [direct, multigrid] = Method::ALL.map(|method| {
        let results = analyze(&board, &PowerConfig { method: method.into(), ..config.clone() }).unwrap();
        assert_eq!([results.current_solved_by, results.heat_solved_by].map(|by| by.unwrap().method), [method; 2]);
        results
    });
    is_near(multigrid.copper_w, direct.copper_w, 1e-6, "copper");
    is_near(multigrid.ports[1].voltage_v, direct.ports[1].voltage_v, 1e-7, "load");
    is_near(multigrid.headroom.unwrap(), direct.headroom.unwrap(), 1e-5, "headroom");
    let [a, b] = [&direct, &multigrid].map(|results| results.heat.as_ref().unwrap().hottest.celsius);
    is_near(b, a, 1e-6, "hottest");
    // The mesh says beforehand what an automatic choice leads to
    let automatic = analyze(&board, &config).unwrap();
    let unknowns = mesh(&board, &config).unwrap().unknowns;
    assert_eq!(automatic.current_solved_by, unknowns.current.map(|count| config.method.of_network(count)));
    assert_eq!(automatic.heat_solved_by, unknowns.heat.map(|count| config.method.of_network(count)));
}

/// A via that is only in the scene does what one on the board does.
#[test]
fn a_via_can_be_added_to_the_scene() {
    let board = |vias: &[(f64, f64)]| {
        let mut board = bare([40.0, 20.0]);
        board.layers[0].features = vec![CopperFeature::rect_pour([0.0; 2], [20.0 * MM, 20.0 * MM], "GND")];
        board.layers[3].features = vec![CopperFeature::rect_pour([10.0 * MM, 0.0], [40.0 * MM, 20.0 * MM], "GND")];
        board.drills = vias.iter().map(|&(x, y)| via(x, y, "GND")).collect();
        board
    };
    let config = PowerConfig { heat: None, ..PowerConfig::inject(4.0, spot(2.0, 10.0, 0), spot(38.0, 10.0, 6)) };
    let on_board = analyze(&board(&[(12.0, 6.0), (16.0, 14.0)]), &config).unwrap();

    let mut scene = BoardScene::new(&board(&[(12.0, 6.0)]), &config).unwrap();
    let alone = by_hand(&config, &scene);
    let added = Barrel { ends: [[16.0 * MM, 14.0 * MM]; 2], ..scene.scene.barrels()[0].clone() };
    scene.scene.add_barrel(added);
    let in_scene = by_hand(&config, &scene);

    assert!(in_scene.resistance_ohm(0) < 0.9 * alone.resistance_ohm(0));
    assert_eq!(in_scene.vias.iter().filter(|via| via.drill.is_none()).count(), 1);
    assert_eq!(in_scene.vias.len(), on_board.vias.len());
    for (a, b) in in_scene.vias.iter().zip(&on_board.vias) {
        assert_eq!((a.barrel, &a.net, a.position_m, a.current_a, a.limit_a), (b.barrel, &b.net, b.position_m, b.current_a, b.limit_a));
    }
}
