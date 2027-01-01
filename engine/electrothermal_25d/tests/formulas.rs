//! Against exact solutions, with scenes that are declared here and have no board.

use std::f64::consts::PI;

use electrothermal_25d::{
    Barrel, BarrelId, Contact, ContinuousScene25d, Cooling, Drive, ElectrothermalError, LayerId, Material25d, MaterialId,
    Mesher25d, NetId, OperatingPoint, PlanarShape, SceneSolver25d, Solution25d, TerminalId,
};

const MM: f64 = 1e-3;
const THICKNESS: f64 = 35e-6;
/// Of a sheet at 20 °C (Ω for each square).
const PER_SQUARE: f64 = 1.0 / (5.8e7 * THICKNESS);

fn is_near(value: f64, expected: f64, part: f64, what: &str) {
    println!("{what}: {value:.6}, expected {expected:.6}, {:+.2} %", 100.0 * (value / expected - 1.0));
    assert!((value / expected - 1.0).abs() < part, "{what}: {value} instead of {expected}");
}

fn rect(min_mm: [f64; 2], max_mm: [f64; 2]) -> PlanarShape {
    PlanarShape::rect(min_mm.map(|x| x * MM), max_mm.map(|x| x * MM))
}

/// Bare sheets with air between them, and one net.
fn bare(sheets: usize) -> (ContinuousScene25d, MaterialId, Vec<LayerId>, NetId) {
    let mut scene = ContinuousScene25d::new();
    let copper = scene.add_material(Material25d::copper());
    let layers = (0..sheets).map(|k| {
        if k > 0 {
            scene.add_dielectric("gap", MaterialId::AIR, 1.0 * MM);
        }
        scene.add_sheet(format!("sheet {k}"), copper, MaterialId::AIR, THICKNESS)
    });
    let layers = layers.collect();
    let net = scene.add_net("net");
    (scene, copper, layers, net)
}

fn terminal(scene: &mut ContinuousScene25d, name: &str, net: NetId, layer: LayerId, shape: PlanarShape) -> TerminalId {
    scene.add_terminal(name, Contact { net, pads: vec![(layer, shape)] })
}

fn through(from: TerminalId, to: TerminalId, amps: f64) -> OperatingPoint {
    OperatingPoint { drives: vec![(from, Drive::Current(amps)), (to, Drive::Voltage(0.0))], ..OperatingPoint::default() }
}

fn solve(scene: &ContinuousScene25d, cell_mm: f64, point: &OperatingPoint) -> Result<Solution25d, ElectrothermalError> {
    let mesher = Mesher25d { current_cell_m: cell_mm * MM, heat_cell_m: point.cooling.map(|_| 2.0 * cell_mm * MM) };
    SceneSolver25d::new(mesher.mesh(scene)?).solve(point)
}

/// In squares, from the first terminal to the second.
fn squares(scene: &ContinuousScene25d, cell_mm: f64) -> f64 {
    let [from, to] = [TerminalId(0), TerminalId(1)];
    solve(scene, cell_mm, &through(from, to, 1.0)).unwrap().resistance_ohm(from, to) / PER_SQUARE
}

/// Its length in widths, also if it is slanted, narrower than a cell, or between two nodes.
#[test]
fn a_strip_is_exact_at_any_angle() {
    const LENGTH: f64 = 6.0;
    for (degrees, width, limit) in [(0.0, 0.73, 1e-3), (0.0, 0.04, 1e-3), (45.0, 0.5, 0.01), (30.0, 0.5, 0.01), (17.0, 0.07, 0.02)] {
        let rotation_rad = f64::to_radians(degrees);
        let (sin, cos) = rotation_rad.sin_cos();
        let piece = |from: f64, to: f64, width: f64| {
            let (along, across) = (0.5 * (from + to) * MM, 0.013 * MM);
            let center = [along * cos - across * sin, along * sin + across * cos];
            let (width_m, height_m) = ((to - from) * MM, width * MM);
            PlanarShape::RoundedRect { center, width_m, height_m, corner_radius_m: 0.0, rotation_rad }
        };
        let (mut scene, _, layers, net) = bare(1);
        scene.add_shape(layers[0], net, piece(-4.0, 4.0, width));
        terminal(&mut scene, "start", net, layers[0], piece(-4.0, -0.5 * LENGTH, 2.0));
        terminal(&mut scene, "end", net, layers[0], piece(0.5 * LENGTH, 4.0, 2.0));
        is_near(squares(&scene, 0.1), LENGTH / width, limit, &format!("{width} mm wide at {degrees} degrees"));
    }
}

/// The square at the corner of an L counts for 0.559 squares. The current crowds at its inner corner, which smaller cells
/// get closer to.
#[test]
fn a_corner_counts_for_half_a_square() {
    let (mut scene, _, layers, net) = bare(1);
    let corners = [[0.0, 0.0], [5.0, 0.0], [5.0, 1.0], [1.0, 1.0], [1.0, 5.0], [0.0, 5.0]];
    scene.add_shape(layers[0], net, PlanarShape::polygon(corners.map(|p| p.map(|x| x * MM)).into()));
    terminal(&mut scene, "start", net, layers[0], rect([4.0, 0.0], [5.0, 1.0]));
    terminal(&mut scene, "end", net, layers[0], rect([0.0, 4.0], [1.0, 5.0]));
    let missing = [0.1, 0.05].map(|cell| {
        let found = squares(&scene, cell);
        is_near(found, 6.5590, 0.006, &format!("corner with cells of {cell} mm"));
        6.5590 - found
    });
    assert!(missing[1].abs() < 0.5 * missing[0].abs(), "{missing:?}");
}

/// From a ring to a barrel in its middle, down it, and out to a ring on the other sheet: ln(R / r) / 2 pi squares on each.
/// The barrel is from far smaller to far larger than a cell, and anywhere between the nodes.
#[test]
fn current_spreads_around_a_barrel() {
    const OUTER: f64 = 3.0;
    for radius in [0.01, 0.04, 0.075, 0.15, 0.4] {
        for center in [[0.0, 0.0], [0.031, 0.017], [0.05, 0.05]] {
            let (mut scene, copper, layers, net) = bare(2);
            let hole = (0..180).map(|k| f64::from(k) * PI / 90.0).map(|a| [center[0] + OUTER * a.cos(), center[1] + OUTER * a.sin()]);
            let ring = PlanarShape::Polygon {
                outer: [[-3.2, -3.2], [3.2, -3.2], [3.2, 3.2], [-3.2, 3.2]].map(|p| p.map(|x: f64| x * MM)).into(),
                holes: vec![hole.map(|p| p.map(|x| x * MM)).collect()],
            };
            for (name, &layer) in ["in", "out"].into_iter().zip(&layers) {
                scene.add_shape(layer, net, rect([-3.2; 2], [3.2; 2]));
                terminal(&mut scene, name, net, layer, ring.clone());
            }
            let wall = 0.2 * radius * MM;
            let barrel = Barrel::round(center.map(|x| x * MM), 2.0 * radius * MM, wall, copper, [layers[0], layers[1]], net);
            let of_barrel = (1.0 * MM + THICKNESS) / (5.8e7 * barrel.section_m2());
            let id = scene.add_barrel(barrel);
            let [from, to] = [TerminalId(0), TerminalId(1)];
            let solution = solve(&scene, 0.1, &through(from, to, 1.0)).unwrap();
            let stretches = &solution.barrel(id).unwrap().stretches;
            is_near(stretches[0].resistance_ohm, of_barrel, 1e-9, "barrel");
            is_near(stretches[0].current_a, 1.0, 1e-6, "current in the barrel");
            let found = (solution.resistance_ohm(from, to) - of_barrel) / PER_SQUARE;
            is_near(found, 2.0 * (OUTER / radius).ln() / (2.0 * PI), 0.02, &format!("radius {radius} at {center:?}"));
        }
    }
}

/// Two strips on two nets with a resistor between them, which only current can cross.
#[test]
fn a_resistor_joins_two_nets() {
    let (mut scene, _, layers, net) = bare(1);
    let other = scene.add_net("other");
    // They touch, but they are of two nets
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [6.0, 1.0]));
    scene.add_shape(layers[0], other, rect([0.0, 1.0], [6.0, 2.0]));
    let from = terminal(&mut scene, "in", net, layers[0], rect([0.0, 0.0], [1.0, 1.0]));
    let to = terminal(&mut scene, "out", other, layers[0], rect([0.0, 1.0], [1.0, 2.0]));
    let apart = solve(&scene, 0.1, &through(from, to, 2.0)).unwrap_err();
    assert!(matches!(&apart, ElectrothermalError::Unbalanced { terminal, excess_a } if terminal == "in" && *excess_a == 2.0), "{apart}");

    let end = |net, y: f64| Contact { net, pads: vec![(layers[0], rect([5.0, y], [6.0, y + 1.0]))] };
    let shunt = scene.add_resistor("shunt", [end(net, 0.0), end(other, 1.0)], 0.01);
    let solution = solve(&scene, 0.1, &through(from, to, 2.0)).unwrap();
    is_near(solution.resistance_ohm(from, to), 8.0 * PER_SQUARE + 0.01, 1e-3, "there and back");
    is_near(solution.resistor_current_a[shunt.index()], 2.0, 1e-6, "current in the resistor");
}

#[test]
fn what_flows_in_has_to_flow_out() {
    let (mut scene, _, layers, net) = bare(1);
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [4.0, 1.0]));
    let from = terminal(&mut scene, "in", net, layers[0], rect([0.0, 0.0], [1.0, 1.0]));
    let to = terminal(&mut scene, "out", net, layers[0], rect([3.0, 0.0], [4.0, 1.0]));
    let point = |out: f64| OperatingPoint {
        drives: vec![(from, Drive::Current(2.0)), (to, Drive::Current(-out))],
        ..OperatingPoint::default()
    };
    let solution = solve(&scene, 0.1, &point(2.0)).unwrap();
    is_near(solution.resistance_ohm(from, to), 2.0 * PER_SQUARE, 1e-3, "floating");
    let error = solve(&scene, 0.1, &point(1.5)).unwrap_err();
    assert!(matches!(error, ElectrothermalError::Unbalanced { excess_a: 0.5, .. }), "{error}");
}

/// A bare busbar is as warm as its surface gets rid of what it loses, which grows with its temperature.
#[test]
fn a_busbar_in_air_heats_itself() {
    let (mut scene, _, layers, net) = bare(1);
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [50.0, 7.3]));
    let from = terminal(&mut scene, "in", net, layers[0], rect([0.0, 0.0], [0.1, 7.3]));
    let to = terminal(&mut scene, "out", net, layers[0], rect([49.9, 0.0], [50.0, 7.3]));
    let point = OperatingPoint { cooling: Some(Cooling::still_air(25.0)), ..through(from, to, 12.0) };
    let solution = solve(&scene, 0.2, &point).unwrap();
    let cold = 144.0 * PER_SQUARE * 49.8 / 7.3;
    let to_air = 2.0 * 10.0 * 50.0 * MM * 7.3 * MM;
    // P = cold (1 + k (rise + 5)) = to_air rise
    let rise = cold * (1.0 + 0.00393 * 5.0) / (to_air - cold * 0.00393);
    let temperatures = solution.temperatures.as_ref().unwrap();
    assert!(temperatures.is_settled);
    is_near(temperatures.hottest.celsius - 25.0, rise, 0.01, "rise");
    is_near(temperatures.to_air_w.iter().sum(), solution.terminal(from).voltage_v * 12.0, 1e-3, "power to the air");
    is_near(temperatures.to_air_w[0], temperatures.to_air_w[1], 1e-9, "both sides are alike");
}

/// Without any current: a warm part at one end of a board without copper, and the heat gets out on its way along it.
#[test]
fn heat_alone_spreads_as_in_a_fin() {
    let mut scene = ContinuousScene25d::new();
    let (copper, fr4) = (scene.add_material(Material25d::copper()), scene.add_material(Material25d::fr4()));
    let top = scene.add_sheet("top", copper, fr4, THICKNESS);
    scene.add_dielectric("core", fr4, 1.5 * MM);
    scene.outline = Some(rect([0.0, 0.0], [40.0, 10.0]));
    let chip = scene.add_heat_source("chip", vec![(top, rect([0.0, 0.0], [0.2, 10.0]))]);
    let point = OperatingPoint { heat_w: vec![(chip, 0.1)], cooling: Some(Cooling::still_air(25.0)), ..OperatingPoint::default() };
    let solution = solve(&scene, 0.1, &point).unwrap();
    let temperatures = solution.temperatures.unwrap();
    is_near(temperatures.to_air_w.iter().sum(), 0.1, 1e-6, "power to the air");
    let along: f64 = 0.8 * (1.5 * MM + THICKNESS);
    let per_metre = (20.0 / along).sqrt();
    let rise = 0.1 / (10.0 * MM * (20.0 * along).sqrt() * (per_metre * 40.0 * MM).tanh());
    is_near(temperatures.hottest.celsius - 25.0, rise, 0.03, "hottest");
}

/// One solver for many operating points gives what a new one for each would.
#[test]
fn a_solver_can_be_used_again() {
    let (mut scene, copper, layers, net) = bare(2);
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [12.0, 2.0]));
    scene.add_shape(layers[1], net, rect([10.0, 0.0], [20.0, 2.0]));
    scene.add_barrel(Barrel::round([11.0 * MM, 1.0 * MM], 0.3 * MM, 20e-6, copper, [layers[0], layers[1]], net));
    let from = terminal(&mut scene, "in", net, layers[0], rect([0.0, 0.0], [1.0, 2.0]));
    let to = terminal(&mut scene, "out", net, layers[1], rect([19.0, 0.0], [20.0, 2.0]));
    let chip = scene.add_heat_source("chip", vec![(layers[0], rect([4.0, 0.5], [5.0, 1.5]))]);
    let warm = |amps: f64, to_air: f64| OperatingPoint {
        heat_w: vec![(chip, 0.01)],
        cooling: Some(Cooling { ambient_c: 30.0, to_air_w_m2k: [to_air; 2] }),
        ..through(from, to, amps)
    };
    let held = OperatingPoint { drives: vec![(from, Drive::Voltage(1e-3)), (to, Drive::Voltage(0.0))], ..OperatingPoint::default() };
    let points = [warm(1.0, 10.0), through(from, to, 1.0), warm(2.0, 10.0), held, warm(1.0, 20.0), warm(1.0, 10.0)];
    let mesh = Mesher25d { current_cell_m: 0.1 * MM, heat_cell_m: Some(0.2 * MM) }.mesh(&scene).unwrap();
    let mut solver = SceneSolver25d::new(mesh.clone());
    for point in &points {
        let (again, new) = (solver.solve(point).unwrap(), SceneSolver25d::new(mesh.clone()).solve(point).unwrap());
        let key = |solution: &Solution25d| {
            let hottest = solution.temperatures.as_ref().map_or(0.0, |t| t.hottest.celsius);
            [solution.terminal(from).voltage_v, solution.terminal(to).current_a, solution.barrel(BarrelId(0)).unwrap().current_a(), hottest]
        };
        println!("{:?}", key(&again));
        for (a, b) in key(&again).into_iter().zip(key(&new)) {
            assert!((a - b).abs() <= 1e-9 * b.abs(), "{a} and {b} for {point:?}");
        }
    }
}

/// The current crosses a slot that is narrower than a cell, and the mesher can tell where.
#[test]
fn a_narrow_gap_is_found() {
    let gaps = |slot_mm: f64| {
        let (mut scene, _, layers, net) = bare(1);
        scene.add_shape(layers[0], net, rect([0.0, 0.0], [10.0, 4.0]));
        // A trace along a cell, which is no gap
        scene.add_shape(layers[0], net, rect([10.0, 1.01], [14.0, 1.05]));
        scene.remove_shape(layers[0], rect([5.02, 1.0], [5.02 + slot_mm, 4.0]));
        terminal(&mut scene, "in", net, layers[0], rect([0.0, 0.0], [1.0, 1.0]));
        Mesher25d { current_cell_m: 0.1 * MM, heat_cell_m: None }.bridged_gaps(&scene).unwrap()
    };
    let narrow = gaps(0.04);
    println!("{narrow:?}");
    assert_eq!(narrow.len(), 1);
    is_near(narrow[0].length_m, 3.0 * MM, 0.05, "length");
    assert!((narrow[0].position_m[0] - 5.05 * MM).abs() < 0.06 * MM && (narrow[0].position_m[1] - 2.5 * MM).abs() < 0.2 * MM);
    assert_eq!(gaps(0.3), []);
}

#[test]
fn a_scene_that_makes_no_sense_is_refused() {
    let (mut scene, copper, layers, net) = bare(2);
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [4.0, 1.0]));
    let invalid = |change: &dyn Fn(&mut ContinuousScene25d)| {
        let mut scene = scene.clone();
        change(&mut scene);
        let error = Mesher25d::default().mesh(&scene).map(|_| ()).unwrap_err();
        println!("{error}");
        error
    };
    let is_invalid = |error| matches!(error, ElectrothermalError::InvalidScene(_));
    assert!(is_invalid(invalid(&|scene| scene.add_shape(LayerId(1 + layers[0].0), net, rect([0.0; 2], [1.0; 2])))));
    assert!(is_invalid(invalid(&|scene| scene.add_shape(layers[0], NetId(7), rect([0.0; 2], [1.0; 2])))));
    assert!(is_invalid(invalid(&|scene| {
        scene.add_barrel(Barrel::round([0.0; 2], 0.3 * MM, 0.2 * MM, copper, [layers[0], layers[1]], net));
    })));
    let beside = invalid(&|scene| _ = terminal(scene, "beside", net, layers[0], rect([0.0, 5.0], [1.0, 6.0])));
    assert_eq!(beside, ElectrothermalError::NotOnCopper("beside".into()));

    let from = terminal(&mut scene, "in", net, layers[0], rect([0.0, 0.0], [1.0, 1.0]));
    let twice = OperatingPoint { drives: vec![(from, Drive::Current(1.0)), (from, Drive::Voltage(0.0))], ..OperatingPoint::default() };
    assert!(matches!(solve(&scene, 0.1, &twice), Err(ElectrothermalError::InvalidPoint(_))));
}
