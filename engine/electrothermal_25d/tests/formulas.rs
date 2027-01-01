//! Against exact solutions, with scenes that are declared here and have no board.

use std::f64::consts::PI;

use electrothermal_25d::{
    Barrel, BarrelId, Contact, ContinuousScene25d, Cooling, Drive, ElectrothermalError, Fill, LayerId, Material25d, MaterialId,
    Mesher25d, Method, MethodChoice, NetId, OperatingPoint, PlanarShape, PortId, SceneSolver25d, Solution25d, Way,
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

fn pin(net: NetId, layer: LayerId, shape: PlanarShape) -> Contact {
    Contact { net, pads: vec![(layer, shape)] }
}

fn through(port: PortId, amps: f64) -> OperatingPoint {
    driven(&[(port, Drive::Current(amps))])
}

fn driven(drives: &[(PortId, Drive)]) -> OperatingPoint {
    OperatingPoint { drives: drives.to_vec(), ..OperatingPoint::default() }
}

fn solve(scene: &ContinuousScene25d, cell_mm: f64, point: &OperatingPoint) -> Result<Solution25d, ElectrothermalError> {
    let mesher = Mesher25d { current_cell_m: cell_mm * MM, heat_cell_m: point.cooling.map(|_| 2.0 * cell_mm * MM) };
    SceneSolver25d::new(mesher.mesh(scene)?).solve(point)
}

/// In squares, from one side of the first port to the other.
fn squares(scene: &ContinuousScene25d, cell_mm: f64) -> f64 {
    solve(scene, cell_mm, &through(PortId(0), 1.0)).unwrap().resistance_ohm(PortId(0)) / PER_SQUARE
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
        let ends = [piece(-4.0, -0.5 * LENGTH, 2.0), piece(0.5 * LENGTH, 4.0, 2.0)].map(|end| vec![pin(net, layers[0], end)]);
        let [from, to] = ends;
        scene.add_port("strip", from, to);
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
    let [from, to] = [rect([4.0, 0.0], [5.0, 1.0]), rect([0.0, 4.0], [1.0, 5.0])].map(|end| vec![pin(net, layers[0], end)]);
    scene.add_port("corner", from, to);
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
            layers.iter().for_each(|&layer| scene.add_shape(layer, net, rect([-3.2; 2], [3.2; 2])));
            let rings = [0, 1].map(|k| vec![pin(net, layers[k], ring.clone())]);
            let [upper, lower] = rings;
            let port = scene.add_port("rings", upper, lower);
            let wall = 0.2 * radius * MM;
            let barrel = Barrel::round(center.map(|x| x * MM), 2.0 * radius * MM, wall, copper, [layers[0], layers[1]], net);
            let of_barrel = (1.0 * MM + THICKNESS) / (5.8e7 * barrel.section_m2());
            let id = scene.add_barrel(barrel);
            let solution = solve(&scene, 0.1, &through(port, 1.0)).unwrap();
            let stretches = &solution.barrel(id).unwrap().stretches;
            is_near(stretches[0].resistance_ohm, of_barrel, 1e-9, "barrel");
            is_near(stretches[0].current_a, 1.0, 1e-6, "current in the barrel");
            let found = (solution.resistance_ohm(port) - of_barrel) / PER_SQUARE;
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
    let (from, to) = (rect([0.0, 0.0], [1.0, 1.0]), rect([0.0, 1.0], [1.0, 2.0]));
    let port = scene.add_port("loop", vec![pin(net, layers[0], from)], vec![pin(other, layers[0], to)]);
    let apart = solve(&scene, 0.1, &through(port, 2.0)).unwrap_err();
    assert!(matches!(&apart, ElectrothermalError::Unbalanced { port, excess_a } if port == "loop" && *excess_a == 2.0), "{apart}");

    let end = |net, y: f64| Contact { net, pads: vec![(layers[0], rect([5.0, y], [6.0, y + 1.0]))] };
    let shunt = scene.add_resistor("shunt", [end(net, 0.0), end(other, 1.0)], 0.01);
    let solution = solve(&scene, 0.1, &through(port, 2.0)).unwrap();
    is_near(solution.resistance_ohm(port), 8.0 * PER_SQUARE + 0.01, 1e-3, "there and back");
    is_near(solution.resistor_current_a[shunt.index()], 2.0, 1e-6, "current in the resistor");
}

/// Strips of 1 mm beside each other, each on its own net and 10 squares long between its two pads.
fn strips(count: usize) -> (ContinuousScene25d, impl Fn(usize, usize) -> Contact) {
    let (mut scene, _, layers, _) = bare(1);
    let (layer, first) = (layers[0], scene.nets().len() as u32);
    for k in 0..count {
        let (net, y) = (scene.add_net(format!("strip {k}")), 2.0 * k as f64);
        scene.add_shape(layer, net, rect([0.0, y], [12.0, y + 1.0]));
    }
    let pad = move |strip: usize, end: usize| {
        let (x, y) = (11.0 * end as f64, 2.0 * strip as f64);
        pin(NetId(first + strip as u32), layer, rect([x, y], [x + 1.0, y + 1.0]))
    };
    (scene, pad)
}

/// A single port has the same resistance and the same flow, whichever of the two is given.
#[test]
fn a_voltage_and_a_current_ask_the_same_of_one_port() {
    let (mut scene, pad) = strips(1);
    let port = scene.add_port("along", vec![pad(0, 0)], vec![pad(0, 1)]);
    let by_current = solve(&scene, 0.1, &through(port, 2.0)).unwrap();
    is_near(by_current.resistance_ohm(port), 10.0 * PER_SQUARE, 1e-3, "resistance");
    let volts = by_current.port(port).voltage_v;
    let by_voltage = solve(&scene, 0.1, &driven(&[(port, Drive::Voltage(volts))])).unwrap();
    is_near(by_voltage.port(port).current_a, 2.0, 1e-9, "current at that voltage");
    assert!(by_voltage.port(port).minus.voltage_v.abs() < 1e-12);
    for (a, b) in by_current.sheets[0].voltage_v.iter().zip(&by_voltage.sheets[0].voltage_v) {
        assert!(a.is_nan() && b.is_nan() || (a - b).abs() < 1e-7, "{a} and {b} V");
    }
}

/// Two supplies hold their own voltage, although the ground between their minus sides isn't at 0 V everywhere.
#[test]
fn each_supply_has_its_voltage_between_its_own_sides() {
    let (mut scene, pad) = strips(3);
    let first = scene.add_port("3.3 V", vec![pad(1, 0)], vec![pad(0, 0)]);
    let second = scene.add_port("5 V", vec![pad(2, 1)], vec![pad(0, 1)]);
    let one = scene.add_port("load of 3.3 V", vec![pad(1, 1)], vec![pad(0, 1)]);
    let other = scene.add_port("load of 5 V", vec![pad(2, 0)], vec![pad(0, 1)]);
    let point = driven(&[
        (first, Drive::Voltage(3.3)),
        (second, Drive::Voltage(5.0)),
        (one, Drive::Current(-2.0)),
        (other, Drive::Current(-1.0)),
    ]);
    let solution = solve(&scene, 0.1, &point).unwrap();
    let strip = 10.0 * PER_SQUARE;
    for (port, volts, amps) in [(first, 3.3, 2.0), (second, 5.0, 1.0)] {
        is_near(solution.port(port).voltage_v, volts, 1e-9, "voltage of a supply");
        is_near(solution.port(port).current_a, amps, 1e-6, "current of a supply");
        is_near(solution.port(port).minus.contacts_a[0], -amps, 1e-6, "what comes back to it");
    }
    // The 2 A of the first lift the other end of the ground, and with it all of the second
    assert!(solution.port(first).minus.voltage_v.abs() < 1e-12);
    is_near(solution.port(second).minus.voltage_v, 2.0 * strip, 1e-3, "ground at the second");
    is_near(solution.port(one).voltage_v, 3.3 - 4.0 * strip, 1e-6, "at the load of the first");
    is_near(solution.port(other).voltage_v, 5.0 - strip, 1e-6, "at the load of the second");
    let into: f64 = solution.ports.iter().map(|port| port.power_w()).sum();
    is_near(into, solution.sheets_w, 1e-6, "power");
}

/// The pins of a chip share its current by how well each is connected.
#[test]
fn pins_share_a_current() {
    let (mut scene, _, layers, net) = bare(1);
    let other = scene.add_net("ground");
    // From a pad in the middle, 10 squares to one pin and 30 to the other
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [43.0, 1.0]));
    scene.add_shape(layers[0], other, rect([0.0, 2.0], [43.0, 3.0]));
    let at = |net, x: f64, y: f64| pin(net, layers[0], rect([x, y], [x + 1.0, y + 1.0]));
    let supply = scene.add_port("supply", vec![at(net, 11.0, 0.0)], vec![at(other, 11.0, 2.0)]);
    let pins = vec![at(net, 0.0, 0.0), at(net, 42.0, 0.0)];
    let chip = scene.add_port("chip", pins, vec![at(other, 0.0, 2.0)]);
    let solution = solve(&scene, 0.1, &driven(&[(supply, Drive::Voltage(1.0)), (chip, Drive::Current(-4.0))])).unwrap();
    let chip = solution.port(chip);
    is_near(chip.plus.contacts_a[0], -3.0, 1e-3, "the pin that is closer");
    is_near(chip.plus.contacts_a[1], -1.0, 1e-3, "the other one");
    is_near(chip.minus.contacts_a[0], 4.0, 1e-6, "its return");
    is_near(1.0 - chip.voltage_v, (3.0 + 4.0) * 10.0 * PER_SQUARE, 2e-3, "what it loses");
}

#[test]
fn what_flows_in_has_to_flow_out() {
    let (mut scene, pad) = strips(2);
    let supply = scene.add_port("supply", vec![pad(1, 0)], vec![pad(0, 0)]);
    let one_sided = scene.add_port("one-sided", vec![pad(1, 1)], vec![]);
    let ideal = scene.add_port("ideal", vec![pad(1, 0)], vec![]);
    let (volts, amps) = (Drive::Voltage(1.0), Drive::Current(-0.5));
    // It comes back outside of the ground that the supply is connected to
    let error = solve(&scene, 0.1, &driven(&[(supply, volts), (one_sided, amps)])).unwrap_err();
    assert!(matches!(&error, ElectrothermalError::Unbalanced { port, excess_a: -0.5 } if port == "one-sided"), "{error}");
    let solution = solve(&scene, 0.1, &driven(&[(ideal, volts), (one_sided, amps)])).unwrap();
    is_near(solution.port(one_sided).voltage_v, 1.0 - 0.5 * 10.0 * PER_SQUARE, 1e-6, "with an ideal ground");
    assert_eq!(solution.port(supply).current_a, 0.0);

    // Two that hold the same pads could share the current in any way
    let again = scene.add_port("again", vec![pad(1, 0)], vec![pad(0, 0)]);
    let error = solve(&scene, 0.1, &driven(&[(supply, volts), (again, volts)])).unwrap_err().to_string();
    assert!(error.contains("supply and again hold the same copper"), "{error}");
    let short = scene.add_port("short", vec![pad(0, 0)], vec![pad(0, 0)]);
    let error = solve(&scene, 0.1, &driven(&[(short, volts)])).unwrap_err().to_string();
    assert!(error.contains("touch each other"), "{error}");
}

/// A bare busbar is as warm as its surface gets rid of what it loses, which grows with its temperature.
#[test]
fn a_busbar_in_air_heats_itself() {
    let (mut scene, _, layers, net) = bare(1);
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [50.0, 7.3]));
    let [from, to] = [rect([0.0, 0.0], [0.1, 7.3]), rect([49.9, 0.0], [50.0, 7.3])].map(|end| vec![pin(net, layers[0], end)]);
    let port = scene.add_port("bar", from, to);
    let point = OperatingPoint { cooling: Some(Cooling::still_air(25.0)), ..through(port, 12.0) };
    let solution = solve(&scene, 0.2, &point).unwrap();
    let cold = 144.0 * PER_SQUARE * 49.8 / 7.3;
    let to_air = 2.0 * 10.0 * 50.0 * MM * 7.3 * MM;
    // P = cold (1 + k (rise + 5)) = to_air rise
    let rise = cold * (1.0 + 0.00393 * 5.0) / (to_air - cold * 0.00393);
    let temperatures = solution.temperatures.as_ref().unwrap();
    assert!(temperatures.is_settled);
    is_near(temperatures.hottest.celsius - 25.0, rise, 0.01, "rise");
    is_near(temperatures.to_air_w.iter().sum(), solution.port(port).power_w(), 1e-3, "power to the air");
    is_near(temperatures.to_air_w[0], temperatures.to_air_w[1], 1e-9, "both sides are alike");
}

/// Without any current: a warm part at one end of a board without copper, and the heat gets out on its way along it. Close
/// to the part, it is warmer than in a fin, as the heat has to spread through the thickness first.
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
    let along: f64 = Material25d::fr4().heat_w_mk[1] * (1.5 * MM + THICKNESS);
    let per_metre = (20.0 / along).sqrt();
    let at_part = 0.1 / (10.0 * MM * (20.0 * along).sqrt() * (per_metre * 40.0 * MM).tanh());
    for x in [5.1 * MM, 10.1 * MM] {
        let rise = at_part * (per_metre * (40.0 * MM - x)).cosh() / (per_metre * 40.0 * MM).cosh();
        let celsius = temperatures.celsius[0].1[temperatures.grid.nearest([x, 5.0 * MM])];
        is_near(f64::from(celsius) - 25.0, rise, 0.04, &format!("{:.1} mm from it", x / MM));
    }
}

/// The resistors of the heat network, with the temperatures at their ends, carry what goes to the air behind them.
#[test]
fn the_heat_network_carries_the_heat() {
    let mut scene = ContinuousScene25d::new();
    let (copper, fr4) = (scene.add_material(Material25d::copper()), scene.add_material(Material25d::fr4()));
    let top = scene.add_sheet("top", copper, fr4, THICKNESS);
    scene.add_dielectric("core", fr4, 1.5 * MM);
    scene.add_sheet("bottom", copper, fr4, THICKNESS);
    scene.outline = Some(rect([0.0, 0.0], [20.0, 10.0]));
    let chip = scene.add_heat_source("chip", vec![(top, rect([0.0, 0.0], [2.0, 10.0]))]);
    let mesh = Mesher25d { heat_cell_m: Some(0.2 * MM), ..Mesher25d::default() }.mesh(&scene).unwrap();
    let thermal = mesh.thermal.as_ref().unwrap();
    let sheets = thermal.sheets();
    let nodes = sheets[0].grid.nodes();
    assert_eq!(thermal.levels, 5, "the core has some of its own");
    assert_eq!(thermal.size()[0], thermal.levels * nodes, "nothing joins any nodes");

    let point = OperatingPoint { heat_w: vec![(chip, 0.1)], cooling: Some(Cooling::still_air(25.0)), ..OperatingPoint::default() };
    let temperatures = SceneSolver25d::new(mesh).solve(&point).unwrap().temperatures.unwrap();
    let grid = temperatures.grid;
    let celsius = |sheet: usize, node: usize| f64::from(temperatures.celsius[sheet].1[node]);
    let maps = [0, 1].map(|sheet| temperatures.celsius[sheet].1.as_slice());
    let below = [0, 1].map(|sheet| temperatures.below[sheet].as_deref());
    let flow = |sheet: usize, node: usize, way: Way| sheets[sheet].heat_w(node, way, maps[sheet], below[sheet]);
    let heated: f64 = (0..nodes).map(|node| 10.0 * grid.cell_m.powi(2) * (celsius(1, node) - 25.0)).sum();
    is_near(heated, temperatures.to_air_w[1], 1e-5, "to the air at the bottom");
    let down: f64 = (0..nodes).map(|node| flow(0, node, Way::Down).unwrap()).sum();
    let column = (0..nodes).filter(|node| node % grid.nx == grid.nx / 2);
    assert!(column.clone().all(|node| flow(0, node, Way::X).unwrap() > 0.0), "away from the part");
    assert_eq!(flow(0, grid.nx - 1, Way::X), None, "a row ends there");
    assert_eq!(flow(1, 0, Way::Down), None, "nothing is below");
    let all: f64 = sheets[0].all_heat_w(maps[0], below[0])[2].iter().map(|&w| f64::from(w)).sum();
    is_near(all, down, 1e-5, "of all nodes at once");
    // Some of it comes back up
    let down_at = |x: f64| flow(0, grid.nearest([x * MM, 5.0 * MM]), Way::Down).unwrap();
    assert!(down_at(1.0) > 0.0 && down_at(3.0) < 0.0 && down > 0.0 && down < 0.1, "{down}");
}

/// The complete elliptic integral of the first kind.
fn elliptic_k(modulus: f64) -> f64 {
    let (mut a, mut b) = (1.0, (1.0 - modulus * modulus).sqrt());
    while (a - b).abs() > 1e-14 * a {
        (a, b) = (0.5 * (a + b), (a * b).sqrt());
    }
    PI / (2.0 * a)
}

/// Halfway between two planes, a trace is as much warmer than them as the conformal map of a stripline says. In a laminate
/// that conducts better along than through, distances along it count for less. The edges of the trace need small cells.
#[test]
fn heat_gets_from_a_trace_to_the_planes_around_it() {
    for distance in [0.1, 0.2, 0.5, 1.0] {
        for width in [0.3, 0.5, 1.0, 3.0] {
            let mut scene = ContinuousScene25d::new();
            let ideal = scene.add_material(Material25d { heat_w_mk: [1e6; 2], ..Material25d::copper() });
            let [through, along] = Material25d::fr4().heat_w_mk;
            let fr4 = scene.add_material(Material25d::fr4());
            let layers = ["plane", "trace", "other plane"].map(|name| {
                let layer = scene.add_sheet(name, ideal, fr4, 1e-6);
                if name != "other plane" {
                    scene.add_dielectric("laminate", fr4, distance * MM);
                }
                layer
            });
            let board = rect([0.0, 0.0], [20.0, 1.0]);
            scene.outline = Some(board.clone());
            for plane in [layers[0], layers[2]] {
                scene.add_shape(plane, None, board.clone());
            }
            let trace = rect([10.0 - 0.5 * width, 0.0], [10.0 + 0.5 * width, 1.0]);
            scene.add_shape(layers[1], None, trace.clone());
            let heat = scene.add_heat_source("loss", vec![(layers[1], trace)]);
            let point = OperatingPoint { heat_w: vec![(heat, 0.01)], cooling: Some(Cooling::still_air(25.0)), ..OperatingPoint::default() };
            let mesher = Mesher25d { heat_cell_m: Some(0.05 * MM), ..Mesher25d::default() };
            let temperatures = SceneSolver25d::new(mesher.mesh(&scene).unwrap()).solve(&point).unwrap().temperatures.unwrap();
            let celsius = |sheet: usize| f64::from(temperatures.celsius[sheet].1[temperatures.grid.nearest([10.0 * MM, 0.5 * MM])]);

            let modulus = (0.5 * PI * width / (2.0 * distance * (along / through).sqrt())).tanh();
            let squares = 4.0 * elliptic_k(modulus) / elliptic_k((1.0 - modulus * modulus).sqrt());
            let expected = 0.01 / (1.0 * MM * (along * through).sqrt() * squares);
            let what = format!("{width} mm wide, {distance} mm from the planes");
            is_near(celsius(1) - celsius(0), expected, 0.07, &what);
        }
    }
}

/// The few levels within dielectrics do what many thin slices do, which empty sheets make here. Of the trace's own width,
/// the cells show too little, so both have the same ones.
#[test]
fn a_few_levels_are_as_good_as_many_slices() {
    // What each board is made of from the top: whether a sheet has the trace, a plane or nothing, and the dielectric below
    const TRACE: char = 't';
    const PLANE: char = 'p';
    const EMPTY: char = '-';
    let boards: [(&str, &[(char, f64)]); 6] = [
        ("nothing else", &[(TRACE, 1.6)]),
        ("2 layers", &[(TRACE, 1.5), (EMPTY, 0.0)]),
        ("2 layers, a plane", &[(TRACE, 1.5), (PLANE, 0.0)]),
        ("4 layers, on the top", &[(TRACE, 0.2), (PLANE, 1.1), (PLANE, 0.2), (EMPTY, 0.0)]),
        ("4 layers, sandwiched", &[(PLANE, 0.2), (TRACE, 1.1), (EMPTY, 0.2), (PLANE, 0.0)]),
        ("4 layers, evenly", &[(PLANE, 0.48), (TRACE, 0.48), (PLANE, 0.48), (EMPTY, 0.0)]),
    ];
    let rise = |board: &[(char, f64)], width: f64, slices: usize| {
        let mut scene = ContinuousScene25d::new();
        let (copper, fr4) = (scene.add_material(Material25d::copper()), scene.add_material(Material25d::fr4()));
        let all = rect([0.0, 0.0], [60.0, 0.4]);
        let trace = rect([30.0 - 0.5 * width, 0.0], [30.0 + 0.5 * width, 0.4]);
        scene.outline = Some(all.clone());
        let mut heat = None;
        for &(kind, dielectric) in board {
            let layer = scene.add_sheet("sheet", copper, fr4, THICKNESS);
            match kind {
                TRACE => {
                    scene.add_shape(layer, None, trace.clone());
                    heat = Some(scene.add_heat_source("loss", vec![(layer, trace.clone())]));
                }
                PLANE => scene.add_shape(layer, None, all.clone()),
                _ => {}
            }
            for _ in 0..slices {
                if dielectric > 0.0 {
                    scene.add_dielectric("slice", fr4, dielectric * MM / slices as f64);
                    scene.add_sheet("empty", copper, fr4, 1e-9);
                }
            }
            if slices == 0 && dielectric > 0.0 {
                scene.add_dielectric("dielectric", fr4, dielectric * MM);
            }
        }
        let point = OperatingPoint { heat_w: vec![(heat.unwrap(), 0.01)], cooling: Some(Cooling::still_air(25.0)), ..OperatingPoint::default() };
        let mesher = Mesher25d { heat_cell_m: Some(0.2 * MM), ..Mesher25d::default() };
        let solution = SceneSolver25d::new(mesher.mesh(&scene).unwrap()).solve(&point).unwrap();
        solution.temperatures.unwrap().hottest.celsius - 25.0
    };
    for (name, board) in boards {
        for (width, limit) in [(0.2, 0.10), (0.6, 0.05), (1.8, 0.05), (5.0, 0.03)] {
            is_near(rise(board, width, 0), rise(board, width, 40), limit, &format!("{name}, {width} mm wide"));
        }
    }
}

/// Its wall and what is in it are side by side, also once they are warm.
#[test]
fn a_filled_barrel_conducts_with_all_that_is_in_it() {
    let (mut scene, copper, layers, net) = bare(2);
    let brass = scene.add_material(Material25d::brass());
    layers.iter().for_each(|&layer| scene.add_shape(layer, net, rect([0.0, 0.0], [4.0, 4.0])));
    let empty = Barrel::round([2.0 * MM; 2], 1.0 * MM, 20e-6, copper, [layers[0], layers[1]], net);
    let barrel = Barrel { fill: vec![Fill { material: brass, section_m2: 0.5e-6 }], ..empty.clone() };
    scene.add_barrel(barrel.clone());
    let ends = layers.iter().map(|&layer| pin(net, layer, rect([0.0, 0.0], [1.0, 4.0])));
    let port = scene.add_port("through", vec![ends.clone().next().unwrap()], vec![ends.clone().nth(1).unwrap()]);
    let mesh = Mesher25d { current_cell_m: 0.1 * MM, heat_cell_m: Some(0.2 * MM) }.mesh(&scene).unwrap();
    let mut solver = SceneSolver25d::new(mesh);
    let [wall, fill] = [5.8e7 * empty.section_m2(), 1.6e7 * 0.5e-6];
    let length = scene.distance_m(layers[0], layers[1]);
    let mut ohms = |cooling: Option<Cooling>| {
        let solution = solver.solve(&OperatingPoint { cooling, ..through(port, 1e-3) }).unwrap();
        solution.barrel(BarrelId(0)).unwrap().stretches[0].resistance_ohm
    };
    is_near(ohms(None), length / (wall + fill), 1e-9, "at 20 °C");
    let per_k = (wall * 0.00393 + fill * 0.0015) / (wall + fill);
    is_near(ohms(Some(Cooling::still_air(100.0))), length / (wall + fill) * (1.0 + 80.0 * per_k), 1e-5, "at 100 °C");
    is_near(scene.wall_share(&barrel), wall / (wall + fill), 1e-9, "share of the wall");

    let too_much = Barrel { fill: vec![Fill { material: brass, section_m2: 0.8e-6 }], ..empty };
    scene.add_barrel(too_much);
    assert!(matches!(scene.validate(), Err(ElectrothermalError::InvalidScene(_))));
}

/// One solver for many operating points gives what a new one for each would.
#[test]
fn a_solver_can_be_used_again() {
    let (mut scene, copper, layers, net) = bare(2);
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [12.0, 2.0]));
    scene.add_shape(layers[1], net, rect([10.0, 0.0], [20.0, 2.0]));
    scene.add_barrel(Barrel::round([11.0 * MM, 1.0 * MM], 0.3 * MM, 20e-6, copper, [layers[0], layers[1]], net));
    let (from, to) = (pin(net, layers[0], rect([0.0, 0.0], [1.0, 2.0])), pin(net, layers[1], rect([19.0, 0.0], [20.0, 2.0])));
    let port = scene.add_port("along", vec![from], vec![to]);
    let chip = scene.add_heat_source("chip", vec![(layers[0], rect([4.0, 0.5], [5.0, 1.5]))]);
    let warm = |amps: f64, to_air: f64| OperatingPoint {
        heat_w: vec![(chip, 0.01)],
        cooling: Some(Cooling { ambient_c: 30.0, to_air_w_m2k: [to_air; 2] }),
        ..through(port, amps)
    };
    let held = driven(&[(port, Drive::Voltage(1e-3))]);
    let points = [warm(1.0, 10.0), through(port, 1.0), warm(2.0, 10.0), held, warm(1.0, 20.0), warm(1.0, 10.0)];
    let mesh = Mesher25d { current_cell_m: 0.1 * MM, heat_cell_m: Some(0.2 * MM) }.mesh(&scene).unwrap();
    let mut solver = SceneSolver25d::new(mesh.clone());
    for point in &points {
        let (again, new) = (solver.solve(point).unwrap(), SceneSolver25d::new(mesh.clone()).solve(point).unwrap());
        let key = |solution: &Solution25d| {
            let hottest = solution.temperatures.as_ref().map_or(0.0, |t| t.hottest.celsius);
            [solution.port(port).voltage_v, solution.port(port).current_a, solution.barrel(BarrelId(0)).unwrap().current_a(), hottest]
        };
        println!("{:?}", key(&again));
        for (a, b) in key(&again).into_iter().zip(key(&new)) {
            assert!((a - b).abs() <= 1e-9 * b.abs(), "{a} and {b} for {point:?}");
        }
    }
}

/// Any scene can be solved with any method, chosen after it was meshed, and a solver can change it.
#[test]
fn all_methods_solve_a_mesh_alike() {
    let (mut scene, copper, layers, net) = bare(2);
    scene.add_shape(layers[0], net, rect([0.0, 0.0], [12.0, 2.0]));
    scene.add_shape(layers[1], net, rect([10.0, 0.0], [20.0, 2.0]));
    scene.add_barrel(Barrel::round([11.0 * MM, 1.0 * MM], 0.3 * MM, 20e-6, copper, [layers[0], layers[1]], net));
    let (from, to) = (pin(net, layers[0], rect([0.0, 0.0], [1.0, 2.0])), pin(net, layers[1], rect([19.0, 0.0], [20.0, 2.0])));
    let port = scene.add_port("along", vec![from], vec![to]);
    let warm = |amps: f64| OperatingPoint { cooling: Some(Cooling::still_air(25.0)), ..through(port, amps) };
    let mesh = Mesher25d { current_cell_m: 0.1 * MM, heat_cell_m: Some(0.2 * MM) }.mesh(&scene).unwrap();

    let mut direct = SceneSolver25d::new(mesh.clone()).with_method(Method::Direct);
    let mut multigrid = SceneSolver25d::new(mesh.clone()).with_method(Method::Multigrid);
    for point in [warm(1.0), through(port, 1.0), warm(2.0)] {
        let (a, b) = (direct.solve(&point).unwrap(), multigrid.solve(&point).unwrap());
        for (solution, method) in [(&a, Method::Direct), (&b, Method::Multigrid)] {
            assert_eq!(solution.current_solved_by.unwrap().method, method);
            let solved = [solution.current_solved_by, solution.heat_solved_by].map(|by| by.map(|by| by.unknowns));
            let counted = mesh.unknowns(&point);
            assert_eq!([counted.current, counted.heat], solved);
            assert_eq!(solution.heat_solved_by.map(|by| by.method), point.cooling.map(|_| method));
        }
        let apart = a.differences(&b).unwrap();
        println!("{apart:?}");
        assert!(apart.voltage_v < 1e-6 * a.port(port).voltage_v, "{apart:?}");
        assert!(apart.current_a < 1e-5, "{apart:?}");
        assert_eq!(apart.celsius.is_some(), point.cooling.is_some());
        assert!(apart.celsius.is_none_or(|kelvin| kelvin < 1e-4), "{apart:?}");
    }

    let (one, two) = (direct.solve(&warm(1.0)).unwrap(), direct.solve(&warm(2.0)).unwrap());
    let apart = one.differences(&two).unwrap();
    assert!(apart.current_a >= 0.999 && apart.celsius.unwrap() > 1.0, "{apart:?}");
    assert_eq!(one.differences(&direct.solve(&through(port, 1.0)).unwrap()), None, "only one has temperatures");
    let finer = Mesher25d { current_cell_m: 0.05 * MM, heat_cell_m: Some(0.2 * MM) }.mesh(&scene).unwrap();
    assert_eq!(one.differences(&SceneSolver25d::new(finer).solve(&warm(1.0)).unwrap()), None, "other cells");

    // Networks as small as these are factorised, and each goes by its own size
    let Some((current, heat)) = mesh.unknowns(&warm(1.0)).current.zip(mesh.unknowns(&warm(1.0)).heat) else { unreachable!() };
    assert!(heat < current, "{heat} and {current}");
    let used = |choice: MethodChoice| {
        let solution = SceneSolver25d::new(mesh.clone()).with_method(choice).solve(&warm(1.0)).unwrap();
        [solution.current_solved_by, solution.heat_solved_by].map(|by| (by.unwrap().method, by.unwrap().multigrid_from))
    };
    assert_eq!(used(MethodChoice::default()), [(Method::Direct, Some(100_000)); 2]);
    let from = |multigrid_from: usize| MethodChoice { multigrid_from, ..MethodChoice::default() };
    assert_eq!(used(from(current)), [(Method::Multigrid, Some(current)), (Method::Direct, Some(current))]);
    assert_eq!(used(MethodChoice { always: Some(Method::Direct), ..from(0) }), [(Method::Direct, None); 2]);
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
        scene.add_port("in", vec![pin(net, layers[0], rect([0.0, 0.0], [1.0, 1.0]))], vec![]);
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
    let of = |shape: PlanarShape| vec![pin(net, layers[0], shape)];
    let beside = invalid(&|scene| _ = scene.add_port("beside", of(rect([0.0, 5.0], [1.0, 6.0])), vec![]));
    assert_eq!(beside, ElectrothermalError::NotOnCopper("beside".into()));

    assert!(is_invalid(invalid(&|scene| _ = scene.add_port("nowhere", vec![], of(rect([0.0; 2], [1.0; 2]))))));

    let port = scene.add_port("in", of(rect([0.0, 0.0], [1.0, 1.0])), vec![]);
    let twice = driven(&[(port, Drive::Current(1.0)), (port, Drive::Voltage(0.0))]);
    assert!(matches!(solve(&scene, 0.1, &twice), Err(ElectrothermalError::InvalidPoint(_))));
}
