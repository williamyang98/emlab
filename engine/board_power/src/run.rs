//! The whole analysis, and what its solution means for the board.

use electrothermal_25d::{BarrelId, LayerId, Material25d, SceneSolver25d, Solution25d, Temperatures, TerminalId};
use pcb_import::PcbBoard;

use crate::{
    BoardScene, EndsOf, HeatResults, Hottest, Limits, LoadResult, PartResult, PowerConfig, PowerError, PowerResults, Problem,
    SupplyResult, TemperatureMap, TerminalResult, ViaResult, ViaStretch,
};

/// Of a section of copper, for a rise by `rise_k` (A): IPC-2221 for inner layers.
fn ipc_2221_a(section_m2: f64, rise_k: f64) -> f64 {
    const SQUARE_MIL_M2: f64 = 25.4e-6 * 25.4e-6;
    0.024 * rise_k.powf(0.44) * (section_m2 / SQUARE_MIL_M2).powf(0.725)
}

/// Solves the current in all copper that the terminals connect to, and the temperature of the whole board.
///
/// It is the same as making the [`BoardScene`], meshing it with [`PowerConfig::mesher`], solving that, and giving the
/// solution to [`PowerResults::new`].
pub fn analyze(board: &PcbBoard, config: &PowerConfig) -> Result<PowerResults, PowerError> {
    scope::scope!("board_power::analyze");
    let scene = BoardScene::new(board, config)?;
    let mesh = config.mesher().mesh(&scene.scene)?;
    let solution = SceneSolver25d::new(mesh).solve(&scene.point)?;
    Ok(PowerResults::new(board, config, &scene, solution))
}

impl PowerResults {
    /// What a solution of `scene` means for the board that it was made from.
    pub fn new(board: &PcbBoard, config: &PowerConfig, scene: &BoardScene, solution: Solution25d) -> Self {
        let terminals: Vec<TerminalResult> = (scene.scene.terminals().iter().enumerate())
            .map(|(index, terminal)| {
                let state = solution.terminal(TerminalId(index as u32));
                let (label, net) = (terminal.name.clone(), scene.net_name(terminal.contact.net));
                TerminalResult { label, net, voltage_v: state.voltage_v, current_a: state.current_a }
            })
            .collect();
        let supplies = supplies(config, scene, &terminals);
        let loads = loads(config, scene, &terminals);
        let part = |(part, &current_a): (&crate::SeriesPart, &f64)| {
            let drop_v = current_a * part.resistance_ohm;
            PartResult { current_a, drop_v, power_w: current_a * drop_v }
        };
        let parts = config.parts.iter().zip(&solution.resistor_current_a).map(part).collect();
        let vias = vias(board, config, scene, &solution);
        let vias_w = vias.iter().map(|via| via.power_w).sum();
        let layers = solution.sheets.into_iter().map(|sheet| scene.layer_map(sheet)).collect();

        let is_runaway = solution.temperatures.as_ref().is_some_and(|temperatures| !temperatures.is_settled);
        let heat = solution.temperatures.map(heat_results);
        let problems = find_problems(&config.limits, &terminals[..config.terminals.len()], &loads, &vias, heat.as_ref(), is_runaway);

        let own_heat = config.heat.as_ref().filter(|heat| heat.sources.is_empty() && loads.iter().all(|load| load.heat_w == 0.0));
        let of_temperature = heat.as_ref().zip(own_heat).map(|(heat, config_of_heat)| {
            // The power grows with the square of the current, and with the resistance
            let (ambient_c, now, limit) = (config_of_heat.ambient_c, heat.hottest.celsius, config.limits.temperature_c);
            let copper = Material25d::copper();
            let cooler = copper.resistance_at(now) / copper.resistance_at(limit);
            ((limit - ambient_c).max(0.0) / (now - ambient_c) * cooler).sqrt()
        });
        let of_vias = vias.first().map(|via| via.limit_a / via.current_a);
        let headroom = of_vias.into_iter().chain(of_temperature).filter(|h| h.is_finite()).reduce(f64::min);
        let headroom = if is_runaway { None } else { headroom };
        Self { terminals, supplies, loads, vias, parts, copper_w: solution.sheets_w, vias_w, layers, heat, problems, headroom }
    }
}

fn supplies(config: &PowerConfig, scene: &BoardScene, terminals: &[TerminalResult]) -> Vec<SupplyResult> {
    let supply = |(supply, ends): (&crate::Supply, &EndsOf)| {
        let TerminalResult { label, net, current_a, .. } = terminals[ends.place].clone();
        SupplyResult { label, net, voltage_v: supply.volts, current_a }
    };
    config.supplies.iter().zip(&scene.circuit.supplies).map(supply).collect()
}

fn loads(config: &PowerConfig, scene: &BoardScene, terminals: &[TerminalResult]) -> Vec<LoadResult> {
    let circuit = &scene.circuit;
    let load = |((load, ends), &supply): ((&crate::Load, &EndsOf), &usize)| {
        let of_supply = circuit.supplies[supply];
        let volts = config.supplies[supply].volts;
        let lost = |from: usize, to: usize| terminals[from].voltage_v - terminals[to].voltage_v;
        let lost_out_v = lost(of_supply.place, ends.place);
        let lost_back_v = ends.back.zip(of_supply.back).map_or(0.0, |(from, to)| lost(from, to));
        LoadResult {
            label: terminals[ends.place].label.clone(),
            net: terminals[ends.place].net.clone(),
            supply,
            current_a: load.amps,
            voltage_v: volts - lost_out_v - lost_back_v,
            lost_out_v,
            lost_back_v,
            heat_w: load.heat_w(volts),
        }
    };
    config.loads.iter().zip(&circuit.loads).zip(&circuit.fed_by).map(load).collect()
}

/// Those that carry the largest part of their limit first.
fn vias(board: &PcbBoard, config: &PowerConfig, scene: &BoardScene, solution: &Solution25d) -> Vec<ViaResult> {
    let limits = &config.limits;
    let via = |(index, barrel): (usize, &electrothermal_25d::Barrel)| {
        let id = BarrelId(index as u32);
        let state = solution.barrel(id)?;
        let hole = &board.drills[scene.drill_of(id)];
        let stretches = state.stretches.iter().map(|stretch| ViaStretch {
            rows: stretch.layers.map(LayerId::index),
            resistance_ohm: stretch.resistance_ohm,
            current_a: stretch.current_a,
        });
        Some(ViaResult {
            drill: scene.drill_of(id),
            barrel: id,
            net: hole.net.clone().unwrap_or_default(),
            position_m: hole.center,
            drill_diameter_m: hole.drill_diameter_m,
            current_a: state.current_a(),
            limit_a: limits.via_current_a.unwrap_or_else(|| ipc_2221_a(barrel.section_m2(), limits.via_rise_k)),
            power_w: state.power_w(),
            stretches: stretches.collect(),
            temperature_c: state.celsius,
        })
    };
    let mut vias: Vec<ViaResult> = scene.scene.barrels().iter().enumerate().filter_map(via).collect();
    let load = |via: &ViaResult| via.current_a / via.limit_a;
    vias.sort_by(|a, b| load(b).total_cmp(&load(a)));
    vias
}

fn heat_results(temperatures: Temperatures) -> HeatResults {
    let grid = temperatures.grid;
    let map = |(layer, celsius): (LayerId, Vec<f32>)| {
        TemperatureMap { row: layer.index(), origin_m: grid.origin, cell_m: grid.cell_m, nx: grid.nx, celsius }
    };
    let hottest = temperatures.hottest;
    HeatResults {
        hottest: Hottest { celsius: hottest.celsius, position_m: hottest.position_m, row: hottest.layer.index() },
        to_air_w: temperatures.to_air_w,
        layers: temperatures.celsius.into_iter().map(map).collect(),
        rounds: temperatures.rounds,
    }
}

fn find_problems(
    limits: &Limits,
    terminals: &[TerminalResult],
    loads: &[LoadResult],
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
    let too_low = loads.iter().filter_map(|load| Some((load, limits.drop_v.filter(|&limit| load.lost_v() > limit)?)));
    problems.extend(too_low.map(|(load, limit_v)| Problem::LoadDrop { load: load.clone(), limit_v }));
    problems
}
