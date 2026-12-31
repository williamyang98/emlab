//! The whole analysis: current and temperature in turn, until they agree.

use std::collections::HashMap;

use pcb_import::PcbBoard;
use sheet_25d::LinkPlace;

use crate::{
    Drive, HeatResults, Hottest, JoinedBy, LayerMap, Limits, PartResult, PowerConfig, PowerError, PowerResults, Problem,
    Resistors, TemperatureMap, TerminalResult, ViaResult, ViaStretch,
    copper::Pads,
    electrical::{Electrical, LinkKind, Solved, Spot, resistance_at},
    heat::Heat,
};

/// The temperature has settled when no place changes by more than this (K).
const SETTLED_K: f64 = 0.05;
const MAX_ROUNDS: usize = 40;
/// No board survives this, so there is no use in going on (°C).
const GIVE_UP_C: f64 = 500.0;

/// Of a section of copper, for a rise by `rise_k` (A): IPC-2221 for inner layers.
fn ipc_2221_a(section_m2: f64, rise_k: f64) -> f64 {
    const SQUARE_MIL_M2: f64 = 25.4e-6 * 25.4e-6;
    0.024 * rise_k.powf(0.44) * (section_m2 / SQUARE_MIL_M2).powf(0.725)
}

/// Solves the current in all copper that the terminals connect to, and the temperature of the whole board.
pub fn analyze(board: &PcbBoard, config: &PowerConfig) -> Result<PowerResults, PowerError> {
    scope::scope!("board_power::analyze");
    config.validate()?;
    let mut electrical = Electrical::new(board, config)?;
    let mut solved = electrical.solve(board, config, None)?;
    let Some(heat_config) = &config.heat else { return Ok(results(board, config, &electrical, &solved, None)) };

    let heat = Heat::new(board, heat_config, config.plating_m)?;
    let mut given = heat.no_sources();
    for source in &heat_config.sources {
        heat.add_to_pads(&mut given, &Pads::new(board, &source.place)?, source.power_w);
    }
    let mut rises = vec![0.0; given.len()];
    let (mut rounds, mut last_change) = (0, f64::INFINITY);
    let is_runaway = loop {
        let mut sources = given.clone();
        for link in 0..electrical.mesh.links.len() {
            let power = solved.power(&electrical.mesh, link);
            if power == 0.0 {
                continue;
            }
            if let Some(spots) = electrical.spots(board, link) {
                spots.into_iter().for_each(|spot| heat.add(&mut sources, spot, 0.5 * power));
            } else if let LinkPlace::Posts(index) = electrical.mesh.links[link].place
                && let LinkKind::Part(part) = electrical.link_kinds[index as usize]
            {
                electrical.part_pads[part].iter().for_each(|pads| heat.add_to_pads(&mut sources, pads, 0.5 * power));
            }
        }
        let next = heat.solve(&sources)?;
        let used = |rises: &[f64]| rises.iter().copied().filter(|rise| rise.is_finite()).fold(0.0, f64::max);
        let change = next.iter().zip(&rises).map(|(a, b)| (a - b).abs()).filter(|c| c.is_finite()).fold(0.0, f64::max);
        rises = next;
        if change < SETTLED_K {
            break false;
        }
        // Each round has to change less than the one before. The first starts with a cold board
        let is_growing = rounds > 1 && change >= last_change;
        if is_growing || rounds == MAX_ROUNDS || heat_config.ambient_c + used(&rises) > GIVE_UP_C {
            break true;
        }
        last_change = change;
        rounds += 1;
        let celsius = |spot: Spot| heat_config.ambient_c + heat.rise_at(&rises, spot);
        solved = electrical.solve(board, config, Some(&celsius))?;
    };
    Ok(results(board, config, &electrical, &solved, Some((&heat, &rises, rounds, is_runaway))))
}

type HeatSolution<'a> = (&'a Heat, &'a [f64], usize, bool);

fn results(
    board: &PcbBoard,
    config: &PowerConfig,
    electrical: &Electrical,
    solved: &Solved,
    heat: Option<HeatSolution<'_>>,
) -> PowerResults {
    let mesh = &electrical.mesh;
    let ambient_c = config.heat.as_ref().map_or(20.0, |heat| heat.ambient_c);
    let celsius = |spot: Spot| heat.map(|(heat, rises, ..)| ambient_c + heat.rise_at(rises, spot));

    // What flows from each unknown into the copper
    let mut outflow = vec![0.0; mesh.unknowns()];
    let (mut copper_w, mut vias_w) = (0.0, 0.0);
    let mut via_currents = vec![0.0f64; electrical.barrels.len()];
    let mut via_powers = vec![0.0; electrical.barrels.len()];
    let mut stretches = vec![Vec::new(); electrical.barrels.len()];
    let mut parts = vec![PartResult { current_a: 0.0, drop_v: 0.0, power_w: 0.0 }; config.parts.len()];
    for (index, link) in mesh.links.iter().enumerate() {
        let (current, power) = (solved.current(mesh, index), solved.power(mesh, index));
        outflow[link.unknowns[0] as usize] += current;
        outflow[link.unknowns[1] as usize] -= current;
        let LinkPlace::Posts(post_link) = link.place else {
            copper_w += power;
            continue;
        };
        match electrical.link_kinds[post_link as usize] {
            LinkKind::Barrel { barrel, from } => {
                let rows = [from, from + 1].map(|at| board.layers[electrical.order[at]].stackup_row);
                let resistance_ohm = 1.0 / solved.conductances[index];
                stretches[barrel].push(ViaStretch { rows, resistance_ohm, current_a: current });
                via_currents[barrel] = via_currents[barrel].max(current.abs());
                via_powers[barrel] += power;
                vias_w += power;
            }
            LinkKind::Part(part) => {
                let drop_v = current * config.parts[part].resistance_ohm;
                parts[part] = PartResult { current_a: current, drop_v, power_w: power };
            }
        }
    }

    // What the terminals with a given current leave of it is that of the first one with a voltage on the same pad
    for (&post, terminal) in electrical.terminals.iter().zip(&config.terminals) {
        if let Drive::Current(amps) = terminal.drive {
            outflow[mesh.at_post(post) as usize] -= amps;
        }
    }
    let mut terminals = Vec::new();
    for ((&post, terminal), net) in electrical.terminals.iter().zip(&config.terminals).zip(&electrical.nets) {
        let unknown = mesh.at_post(post) as usize;
        let current_a = match terminal.drive {
            Drive::Current(amps) => amps,
            Drive::Voltage(_) => std::mem::take(&mut outflow[unknown]),
        };
        let voltage_v = solved.voltages[unknown];
        terminals.push(TerminalResult { label: terminal.place.label(), net: net.clone(), voltage_v, current_a });
    }

    let mut vias: Vec<ViaResult> = Vec::new();
    for (index, barrel) in electrical.barrels.iter().enumerate() {
        let hole = &board.drills[barrel.drill];
        let on_layers = (barrel.layers[0]..=barrel.layers[1]).map(|layer| Spot { layer, position: hole.center });
        vias.push(ViaResult {
            drill: barrel.drill,
            net: hole.net.clone().unwrap_or_default(),
            position_m: hole.center,
            drill_diameter_m: hole.drill_diameter_m,
            current_a: via_currents[index],
            limit_a: config.limits.via_current_a.unwrap_or_else(|| ipc_2221_a(barrel.section_m2, config.limits.via_rise_k)),
            power_w: via_powers[index],
            stretches: std::mem::take(&mut stretches[index]),
            temperature_c: on_layers.filter_map(celsius).reduce(f64::max),
        });
    }
    let load = |via: &ViaResult| via.current_a / via.limit_a;
    vias.sort_by(|a, b| load(b).total_cmp(&load(a)));

    let mut networks = networks(electrical, solved);
    let grid = &mesh.grid;
    let layers = (electrical.sheets.iter().enumerate()).map(|(index, sheet)| {
        let row = board.layers[sheet.layer].stackup_row;
        let layer = electrical.order.iter().position(|&other| other == sheet.layer).unwrap_or(0);
        let (resistors, joined) = std::mem::replace(&mut networks[index], ([0, 1].map(|_| Resistors::none(0)), Vec::new()));
        let voltage = |node: usize| mesh.at_node(index, node).map_or(f64::NAN, |unknown| solved.voltages[unknown as usize]);
        let voltages: Vec<f64> = (0..grid.nodes()).map(voltage).collect();
        let conductivity = sheet.per_square_s / board.stackup.layers[row].thickness_m;
        let density = |(node, [x, y]): (usize, [f64; 2])| {
            if voltages[node].is_nan() {
                return f32::NAN;
            }
            let warmer = celsius(Spot { layer, position: grid.position(node) }).map_or(1.0, resistance_at);
            (x.hypot(y) * conductivity / warmer) as f32
        };
        let gradient = mesh.gradient(index, &solved.voltages);
        let mut current_density_a_m2: Vec<f32> = gradient.into_iter().enumerate().map(density).collect();
        joined.iter().for_each(|&(node, _)| current_density_a_m2[node as usize] = f32::NAN);
        LayerMap {
            row,
            net: sheet.net.clone(),
            origin_m: grid.origin,
            cell_m: grid.cell_m,
            nx: grid.nx,
            current_density_a_m2,
            voltage_v: voltages.iter().map(|&v| v as f32).collect(),
            resistors,
            joined,
        }
    });
    let layers: Vec<LayerMap> = layers.collect();

    let is_runaway = heat.is_some_and(|(.., is_runaway)| is_runaway);
    let heat = heat.map(|solution| heat_results(board, config, solution));
    let problems = find_problems(&config.limits, &terminals, &vias, heat.as_ref(), is_runaway);

    let has_own_heat = config.heat.iter().any(|heat| !heat.sources.is_empty());
    let of_temperature = heat.as_ref().filter(|_| !has_own_heat && !is_runaway).map(|heat| {
        // The power grows with the square of the current, and with the resistance
        let (now, limit) = (heat.hottest.celsius, config.limits.temperature_c);
        let cooler = resistance_at(now) / resistance_at(limit);
        ((limit - ambient_c).max(0.0) / (now - ambient_c) * cooler).sqrt()
    });
    let of_vias = vias.first().map(|via| via.limit_a / via.current_a);
    let headroom = of_vias.into_iter().chain(of_temperature).filter(|h| h.is_finite()).reduce(f64::min);
    let headroom = if is_runaway { None } else { headroom };
    PowerResults { terminals, vias, parts, copper_w, vias_w, layers, heat, problems, headroom }
}

/// The resistors of each sheet, and which of its nodes are joined.
type Network = ([Resistors; 2], Vec<(u32, JoinedBy)>);

fn networks(electrical: &Electrical, solved: &Solved) -> Vec<Network> {
    let mesh = &electrical.mesh;
    let nodes = mesh.grid.nodes();
    let mut networks: Vec<Network> =
        electrical.sheets.iter().map(|_| ([0, 1].map(|_| Resistors::none(nodes)), Vec::new())).collect();
    for (index, link) in mesh.links.iter().enumerate() {
        let LinkPlace::Sheet { sheet, node, is_y } = link.place else { continue };
        if !solved.voltages[link.unknowns[0] as usize].is_finite() {
            continue;
        }
        let (sheet, node) = (sheet as usize, node as usize);
        let of = &mut networks[sheet].0[usize::from(is_y)];
        of.resistance_ohm[node] = (1.0 / solved.conductances[index]) as f32;
        of.current_a[node] = solved.current(mesh, index) as f32;
        let covered = link.conductance / f64::from(link.reach) / electrical.sheets[sheet].per_square_s;
        of.covered[node] = (255.0 * covered).round().clamp(1.0, 255.0) as u8;
    }
    // A terminal is more than the vias in its pad
    let mut of_unknown: HashMap<u32, JoinedBy> = HashMap::new();
    for (post, &kind) in electrical.post_kinds.iter().enumerate() {
        of_unknown.entry(mesh.at_post(post)).or_insert(kind);
    }
    for (sheet, (_, joined)) in networks.iter_mut().enumerate() {
        let unknowns = (0..nodes).filter_map(|node| Some((node, mesh.at_node(sheet, node)?)));
        let is_connected = |unknown: u32| solved.voltages[unknown as usize].is_finite();
        joined.extend(unknowns.filter(|&(_, unknown)| is_connected(unknown)).filter_map(|(node, unknown)| {
            Some((node as u32, *of_unknown.get(&unknown)?))
        }));
    }
    networks
}

fn heat_results(board: &PcbBoard, config: &PowerConfig, (heat, rises, rounds, _): HeatSolution<'_>) -> HeatResults {
    let grid = &heat.mesh.grid;
    let (ambient_c, to_air) = config.heat.as_ref().map_or((20.0, [0.0; 2]), |heat| (heat.ambient_c, heat.to_air_w_m2k));
    let mut hottest = Hottest { celsius: f64::NEG_INFINITY, position_m: [0.0; 2], row: 0 };
    let mut to_air_w = [0.0; 2];
    let last = heat.order.len() - 1;
    let mut layers = Vec::new();
    for (sheet, &layer) in heat.order.iter().enumerate() {
        let row = board.layers[layer].stackup_row;
        let mut celsius = vec![f32::NAN; grid.nodes()];
        for node in (0..grid.nodes()).filter(|&node| heat.is_board[node]) {
            let Some(unknown) = heat.mesh.at_node(sheet, node) else { continue };
            let rise = rises[unknown as usize];
            celsius[node] = (ambient_c + rise) as f32;
            if ambient_c + rise > hottest.celsius {
                hottest = Hottest { celsius: ambient_c + rise, position_m: grid.position(node), row };
            }
            for (side, _) in [0, last].into_iter().enumerate().filter(|(_, of)| *of == sheet) {
                to_air_w[side] += to_air[side] * grid.cell_m * grid.cell_m * rise;
            }
        }
        layers.push(TemperatureMap { row, origin_m: grid.origin, cell_m: grid.cell_m, nx: grid.nx, celsius });
    }
    HeatResults { hottest, to_air_w, layers, rounds }
}

fn find_problems(
    limits: &Limits,
    terminals: &[TerminalResult],
    vias: &[ViaResult],
    heat: Option<&HeatResults>,
    is_runaway: bool,
) -> Vec<Problem> {
    let mut problems = Vec::new();
    if is_runaway {
        problems.push(Problem::Runaway);
    }
    if let Some(heat) = heat.filter(|heat| heat.hottest.celsius > limits.temperature_c) {
        problems.push(Problem::TooHot { hottest: heat.hottest, limit_c: limits.temperature_c });
    }
    let over = vias.iter().filter(|via| via.current_a > via.limit_a);
    problems.extend(over.map(|via| Problem::ViaCurrent { via: via.clone() }));
    let mut nets: Vec<&str> = terminals.iter().map(|terminal| terminal.net.as_str()).collect();
    nets.sort_unstable();
    nets.dedup();
    for net in nets {
        let voltages = terminals.iter().filter(|terminal| terminal.net == net).map(|terminal| terminal.voltage_v);
        let (low, high) = voltages.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), v| (low.min(v), high.max(v)));
        if let Some(limit_v) = limits.drop_v.filter(|&limit| high - low > limit) {
            problems.push(Problem::Drop { net: net.to_owned(), drop_v: high - low, limit_v });
        }
    }
    problems
}
