//! The whole analysis, and what its solution means for the board.

use electrothermal_25d::{BarrelId, Contact, LayerId, Material25d, SideState, Solution25d, Temperatures};
use pcb_import::PcbBoard;

use crate::{
    BoardScene, Feed, HeatResults, Hottest, Limits, PartResult, PinResult, Place, Port, PortResult, PowerConfig, PowerError,
    PowerResults, Problem, SideResult, TemperatureMap, ViaResult, ViaStretch,
};

/// Of a section of copper, for a rise by `rise_k` (A): IPC-2221 for inner layers.
fn ipc_2221_a(section_m2: f64, rise_k: f64) -> f64 {
    const SQUARE_MIL_M2: f64 = 25.4e-6 * 25.4e-6;
    0.024 * rise_k.powf(0.44) * (section_m2 / SQUARE_MIL_M2).powf(0.725)
}

/// Solves the current in all copper that the ports connect to, and the temperature of the whole board.
///
/// It is the same as making the [`BoardScene`], meshing it with [`PowerConfig::mesher`], solving that with
/// [`PowerConfig::solver`], and giving the solution to [`PowerResults::new`].
///
/// @design(analysis/board_power#step-by-step-or-without-a-board)
pub fn analyze(board: &PcbBoard, config: &PowerConfig) -> Result<PowerResults, PowerError> {
    scope::scope!("board_power::analyze");
    let scene = BoardScene::new(board, config)?;
    let mesh = config.mesher().mesh(&scene.scene)?;
    let solution = config.solver(mesh).solve(&scene.point)?;
    Ok(PowerResults::new(config, &scene, solution))
}

impl PowerResults {
    /// What a solution of `scene` means for the board that it was made from. `config` has to be that of the scene, but its
    /// limits can be others.
    pub fn new(config: &PowerConfig, scene: &BoardScene, solution: Solution25d) -> Self {
        let ports = ports(config, scene, &solution);
        let part = |(part, &current_a): (&crate::SeriesPart, &f64)| {
            let drop_v = current_a * part.resistance_ohm;
            PartResult { current_a, drop_v, power_w: current_a * drop_v }
        };
        let parts = config.parts.iter().zip(&solution.resistor_current_a).map(part).collect();
        let vias = vias(config, scene, &solution);
        let vias_w = vias.iter().map(|via| via.power_w).sum();
        let (current_solved_by, heat_solved_by) = (solution.current_solved_by, solution.heat_solved_by);
        let layers = solution.sheets.into_iter().map(|sheet| scene.layer_map(sheet)).collect();

        let is_runaway = solution.temperatures.as_ref().is_some_and(|temperatures| !temperatures.is_settled);
        let heat = solution.temperatures.map(heat_results);
        let problems = find_problems(&config.limits, &ports, &vias, heat.as_ref(), is_runaway);

        let own_heat = config.heat.as_ref().filter(|heat| heat.sources.is_empty() && ports.iter().all(|port| port.heat_w == 0.0));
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
        Self {
            ports,
            vias,
            parts,
            copper_w: solution.sheets_w,
            vias_w,
            layers,
            heat,
            problems,
            headroom,
            current_solved_by,
            heat_solved_by,
        }
    }
}

fn ports(config: &PowerConfig, scene: &BoardScene, solution: &Solution25d) -> Vec<PortResult> {
    let side = |places: &[Place], contacts: &[Contact], state: &SideState| {
        let pins = places.iter().zip(&state.contacts_a).map(|(place, &current_a)| PinResult { label: place.label(), current_a });
        Some(SideResult { net: scene.net_name(contacts.first()?.net), voltage_v: state.voltage_v, pins: pins.collect() })
    };
    let port = |(index, port): (usize, &Port)| {
        let (state, contacts) = (&solution.ports[index], &scene.scene.ports()[index]);
        let feed = scene.fed_by[index].map(|supply| {
            let of_supply = &solution.ports[supply];
            Feed {
                supply,
                supply_v: of_supply.voltage_v,
                lost_out_v: of_supply.plus.voltage_v - state.plus.voltage_v,
                lost_back_v: state.minus.voltage_v - of_supply.minus.voltage_v,
            }
        });
        Some(PortResult {
            label: port.label(),
            voltage_v: state.voltage_v,
            current_a: state.current_a,
            plus: side(&port.plus, &contacts.plus, &state.plus)?,
            minus: side(&port.minus, &contacts.minus, &state.minus),
            heat_w: feed.map_or(0.0, |feed| port.heat_w(feed.supply_v)),
            feed,
        })
    };
    config.ports.iter().enumerate().filter_map(port).collect()
}

/// Those that carry the largest part of their limit first.
fn vias(config: &PowerConfig, scene: &BoardScene, solution: &Solution25d) -> Vec<ViaResult> {
    let limits = &config.limits;
    let via = |(index, barrel): (usize, &electrothermal_25d::Barrel)| {
        let id = BarrelId(index as u32);
        let state = solution.barrel(id)?;
        let stretches = state.stretches.iter().map(|stretch| ViaStretch {
            rows: stretch.layers.map(LayerId::index),
            resistance_ohm: stretch.resistance_ohm,
            current_a: stretch.current_a,
        });
        let wall_share = scene.scene.wall_share(barrel);
        let wall_limit_a = limits.via_current_a.unwrap_or_else(|| ipc_2221_a(barrel.section_m2(), limits.via_rise_k));
        Some(ViaResult {
            drill: scene.drill_of(id),
            barrel: id,
            net: barrel.net.map_or_else(String::new, |net| scene.net_name(net)),
            position_m: barrel.center(),
            drill_diameter_m: barrel.diameter_m - 2.0 * barrel.wall_m,
            wall_share,
            current_a: state.current_a(),
            limit_a: wall_limit_a / wall_share,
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
    let map = |((layer, celsius), below): ((LayerId, Vec<f32>), Option<Vec<f32>>)| {
        TemperatureMap { row: layer.index(), origin_m: grid.origin, cell_m: grid.cell_m, nx: grid.nx, celsius, below }
    };
    let hottest = temperatures.hottest;
    HeatResults {
        hottest: Hottest { celsius: hottest.celsius, position_m: hottest.position_m, row: hottest.layer.index() },
        to_air_w: temperatures.to_air_w,
        layers: temperatures.celsius.into_iter().zip(temperatures.below).map(map).collect(),
        rounds: temperatures.rounds,
    }
}

fn find_problems(
    limits: &Limits,
    ports: &[PortResult],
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
    let Some(limit_v) = limits.drop_v else { return problems };
    for port in ports {
        match (&port.feed, &port.minus) {
            (Some(feed), _) if feed.lost_v() > limit_v => {
                problems.push(Problem::LoadDrop { load: port.clone(), feed: *feed, limit_v });
            }
            (None, Some(minus)) if minus.net == port.plus.net && port.voltage_v.abs() > limit_v => {
                problems.push(Problem::Drop { net: minus.net.clone(), drop_v: port.voltage_v.abs(), limit_v });
            }
            _ => {}
        }
    }
    problems
}
