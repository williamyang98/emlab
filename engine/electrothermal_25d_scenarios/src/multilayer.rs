//! Traces on boards of four layers, two of them planes: on the top, and sandwiched between planes.
//!
//! No measurement with planes that says enough about its board to repeat it is free to read. So there are three other
//! kinds of reference:
//!
//! - How IPC-2152 corrects its charts for a plane, as J. Olson describes in [a guide to
//!   it](https://frontdoor.biz/HowToPCB/HowToPCB-extra/HowTo2152.pdf). It doesn't say whether that was measured.
//! - What J. Adam got for boards with two planes inside from a 3D solver, in ["Current Carrying Capacity of PCB
//!   Traces"](https://www.adam-research.de/pdfs/BodosPower_2011_10_Adam.pdf), Bodo's Power Systems, October 2011.
//! - For a trace halfway between two planes, a formula.

use std::f64::consts::PI;

use sim_report::{InfoRow, PlotData, PlotSeries, Report};

use crate::{
    Case,
    board::{Ends, Load, MIL, MM, Place, Plane, Rise, TraceBoard},
    checks,
    ipc_2152::{FR4_W_MK, POLYIMIDE_W_MK, THICKNESS},
};

pub(crate) const ONE_OZ: f64 = 0.035;
const TO_AIR_W_M2K: f64 = 10.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Reference {
    /// IPC-2152 with its correction for planes, for a trace on the top.
    Ipc2152,
    /// A 3D solver, for a trace on the top.
    Adam,
    /// A trace between two planes.
    Formula,
}

impl Reference {
    pub(crate) fn cases(self) -> Vec<Case> {
        match self {
            Self::Ipc2152 => ipc::cases(),
            Self::Adam => adam::cases(),
            Self::Formula => sandwich::cases(),
        }
    }

    pub(crate) fn report(self, rises: &[Vec<Rise>]) -> Report {
        match self {
            Self::Ipc2152 => ipc::report(rises),
            Self::Adam => adam::report(rises),
            Self::Formula => sandwich::report(rises),
        }
    }
}

/// Of FR-4, with a trace of 1 oz along the middle of its top.
pub(crate) fn board(size: [f64; 2], thickness: f64, length: f64, width: f64, planes: Vec<Plane>) -> TraceBoard {
    TraceBoard {
        size,
        thickness,
        laminate_w_mk: FR4_W_MK,
        resistivity_ohm_m: 1.0 / 5.8e7,
        resistance_per_k: 0.0039,
        copper: ONE_OZ,
        place: Place::Top,
        y: 0.5 * size[1],
        length,
        width,
        ends: Ends::Square(2.0),
        tabs: None,
        planes,
        neighbour: None,
        cells: [0.5, 0.5],
    }
}

pub(crate) fn still_air(amps: f64) -> Load {
    Load { amps, to_air_w_m2k: TO_AIR_W_M2K }
}

/// The charts give a cross-section for a current and a rise. With planes, a smaller one is enough: it is multiplied by
/// something that depends on how far away the closest plane is. So a trace that is narrower by that has to get as warm
/// above planes as the other one does without any.
mod ipc {
    use super::*;

    const AMPS: f64 = 10.0;
    /// Without planes, for 20 K on the boards of the charts.
    const WIDTH_MIL: f64 = 350.0;
    /// The chart of the multiplier has points at these.
    const DISTANCES_MIL: [f64; 3] = [5.0, 20.0, 40.0];
    const LIMITS: [f64; 2] = [0.85, 1.15];

    fn multiplier(distance_mil: f64) -> f64 {
        0.0031 * distance_mil + 0.4054
    }

    /// A board of two layers without planes, the one that the multiplier is for, and one of four layers.
    fn boards(distance_mil: Option<f64>) -> Vec<TraceBoard> {
        // The chart is for planes of at least 3 by 3 in
        let of = |width_mil: f64, planes: Vec<Plane>| TraceBoard {
            laminate_w_mk: POLYIMIDE_W_MK,
            ..board([127.0, 76.2], THICKNESS, 115.0, width_mil * MIL, planes)
        };
        let Some(distance_mil) = distance_mil else { return vec![of(WIDTH_MIL, Vec::new())] };
        let width_mil = WIDTH_MIL * multiplier(distance_mil);
        let distance = distance_mil * MIL;
        // Without any space between them, the lower one would be above the upper one
        let other = f64::max(THICKNESS - distance, distance + 0.3);
        let [upper, lower] = [distance, other].map(|depth| Plane { copper: ONE_OZ, depth });
        vec![of(width_mil, vec![upper]), of(width_mil, vec![upper, lower])]
    }

    pub(super) fn cases() -> Vec<Case> {
        let boards = std::iter::once(None).chain(DISTANCES_MIL.map(Some)).flat_map(boards);
        boards.map(|board| Case { board, loads: vec![still_air(AMPS)], compares_methods: false }).collect()
    }

    pub(super) fn report(rises: &[Vec<Rise>]) -> Report {
        let (without, with) = (rises[0][0].peak, &rises[1..]);
        let mut metrics = Vec::new();
        for (distance_mil, rises) in DISTANCES_MIL.into_iter().zip(with.chunks(2)) {
            for (rise, planes) in rises.iter().zip(["1 plane", "4 layers"]) {
                let name = format!("{planes}, {distance_mil} mil below");
                metrics.push(checks::ratio(&name, rise[0].peak, without, LIMITS));
            }
        }
        let widths = DISTANCES_MIL.map(|distance_mil| format!("{:.0}", WIDTH_MIL * multiplier(distance_mil)));
        let info = vec![
            InfoRow::new("Board", format!("127 × 76.2 × {THICKNESS} mm of polyimide, planes of 1 oz")),
            InfoRow::new("Trace", format!("1 oz, {AMPS} A, {WIDTH_MIL} mil wide without planes")),
            InfoRow::new("With planes", format!("{} mil wide, which IPC-2152 says is as warm", widths.join(", "))),
            InfoRow::new("4 layers", "a second plane, as far from the bottom"),
        ];
        Report { summary: "Narrower traces above planes, against one without".into(), info, metrics, ..Report::default() }
    }
}

/// The article has the rise of two simulations, and a formula for many others. It doesn't say how deep the planes are, and
/// that matters: 0.2 mm below the trace instead of evenly spaced, they would make a trace of 1 mm a quarter cooler.
mod adam {
    use super::*;

    const SIZE: [f64; 2] = [160.0, 100.0];
    const THICKNESS: f64 = 1.6;
    const LENGTH: f64 = 100.0;
    const WIDTHS: [f64; 2] = [1.0, 5.0];
    const LIMITS: [f64; 2] = [0.80, 1.15];

    struct Simulation {
        name: String,
        width: f64,
        planes: Vec<Plane>,
        amps: f64,
        rise_k: f64,
    }

    fn simulations() -> Vec<Simulation> {
        let back = Plane { copper: ONE_OZ, depth: THICKNESS };
        let of = |name: &str, planes, rise_k| Simulation { name: name.into(), width: 1.4, planes, amps: 5.0, rise_k };
        let mut all = vec![of("2 layers, no plane", vec![], 53.0), of("2 layers, plane on the bottom", vec![back], 26.0)];
        // The rise is the factor times I² · width^-1.45
        for (um, factor) in [(17.0, 1.2), (35.0, 1.0)] {
            let planes = [1.0, 2.0].map(|third| Plane { copper: 1e-3 * um, depth: THICKNESS * third / 3.0 });
            all.extend(WIDTHS.map(|width| Simulation {
                name: format!("4 layers, {um} µm, {width} mm wide"),
                width,
                planes: planes.to_vec(),
                amps: (20.0 / factor * width.powf(1.45)).sqrt(),
                rise_k: 20.0,
            }));
        }
        all
    }

    pub(super) fn cases() -> Vec<Case> {
        let case = |simulation: Simulation| Case {
            board: board(SIZE, THICKNESS, LENGTH, simulation.width, simulation.planes),
            loads: vec![still_air(simulation.amps)],
            compares_methods: false,
        };
        simulations().into_iter().map(case).collect()
    }

    pub(super) fn report(rises: &[Vec<Rise>]) -> Report {
        let simulations = simulations();
        let metrics = simulations.iter().zip(rises);
        let metrics = metrics.map(|(theirs, ours)| checks::ratio(&theirs.name, ours[0].peak, theirs.rise_k, LIMITS));
        let info = vec![
            InfoRow::new("Board", format!("{} × {} × {THICKNESS} mm of FR-4", SIZE[0], SIZE[1])),
            InfoRow::new("Trace", format!("{LENGTH} mm long, 35 µm thick, on the top")),
            InfoRow::new("4 layers", "both planes inside, all evenly spaced, as the article doesn't say how deep they are"),
            InfoRow::new("Cooling", format!("{TO_AIR_W_M2K} W/m²K on both sides")),
        ];
        let metrics = metrics.collect();
        Report { summary: "Traces over planes, against a 3D solver".into(), info, metrics, ..Report::default() }
    }
}

/// A trace on the second of four layers, halfway between planes on the first and the third. The fourth is a plane too.
///
/// The heat gets to the planes as the electric field of a stripline does, for which there is an exact formula. Then it
/// spreads along all copper, and leaves on both sides, as in a fin.
mod sandwich {
    use super::*;

    /// It is the same all along the trace, so a short piece of it is enough.
    const SIZE: [f64; 2] = [1.0, 30.0];
    const CELL: f64 = 0.05;
    const THICKNESS: f64 = 1.6;
    const WIDTHS: [f64; 4] = [0.5, 1.0, 2.0, 4.0];
    /// From the trace to the plane above it, and to the one below it.
    const DISTANCES: [f64; 2] = [0.2, 0.5];
    /// The rise that the formula has.
    const RISE_K: f64 = 20.0;
    const LIMITS: [f64; 2] = [0.95, 1.05];
    /// Of the smaller part between the trace and the planes. For the formula, a plane has one temperature around the trace,
    /// but these are warmest right at it. With ideal planes, the solver is closer, as the tests of `electrothermal_25d` show.
    const LIMITS_ABOVE: [f64; 2] = [0.90, 1.05];

    /// The complete elliptic integral of the first kind.
    fn elliptic_k(modulus: f64) -> f64 {
        let (mut a, mut b) = (1.0, (1.0 - modulus * modulus).sqrt());
        while (a - b).abs() > 1e-14 * a {
            (a, b) = (0.5 * (a + b), (a * b).sqrt());
        }
        PI / (2.0 * a)
    }

    /// How much warmer the planes get than the air, and the trace than the planes, for each watt on a metre of it.
    pub(super) fn rises_k_m_w(width: f64, distance: f64) -> [f64; 2] {
        let [through, along] = FR4_W_MK;
        let all_along = MM * (3.0 * ONE_OZ * 385.0 + THICKNESS * along);
        let per_metre = (2.0 * TO_AIR_W_M2K / all_along).sqrt();
        let planes = 1.0 / (2.0 * all_along * per_metre * (per_metre * 0.5 * SIZE[1] * MM).tanh());
        // Distances along the board count for less, as it conducts better that way
        let modulus = (0.5 * PI * width / (2.0 * distance * (along / through).sqrt())).tanh();
        let squares = 4.0 * elliptic_k(modulus) / elliptic_k((1.0 - modulus * modulus).sqrt());
        [planes, 1.0 / ((through * along).sqrt() * squares)]
    }

    /// That warm the trace by [`RISE_K`].
    fn amps(width: f64, distance: f64) -> f64 {
        let board = board(SIZE, THICKNESS, SIZE[0], width, Vec::new());
        // The pads at its ends have no resistance
        let heated = (SIZE[0] - 2.0 * CELL) / SIZE[0];
        let ohm_m = heated * board.resistivity_ohm_m / (width * ONE_OZ * MM * MM) * (1.0 + board.resistance_per_k * RISE_K);
        (RISE_K / (rises_k_m_w(width, distance).iter().sum::<f64>() * ohm_m)).sqrt()
    }

    pub(super) fn cases() -> Vec<Case> {
        let of = |distance: f64| {
            WIDTHS.map(|width| {
                let planes = [0.0, 2.0 * distance, THICKNESS].map(|depth| Plane { copper: ONE_OZ, depth });
                let board = TraceBoard {
                    place: Place::Inside(distance),
                    ends: Ends::Within(CELL),
                    cells: [CELL, CELL],
                    ..board(SIZE, THICKNESS, SIZE[0], width, planes.to_vec())
                };
                Case { board, loads: vec![still_air(amps(width, distance))], compares_methods: false }
            })
        };
        DISTANCES.into_iter().flat_map(of).collect()
    }

    pub(super) fn report(rises: &[Vec<Rise>]) -> Report {
        let (mut metrics, mut series) = (Vec::new(), Vec::new());
        for (distance, rises) in DISTANCES.into_iter().zip(rises.chunks(WIDTHS.len())) {
            let (mut ours, mut formula) = (Vec::new(), Vec::new());
            for (width, rises) in WIDTHS.into_iter().zip(rises) {
                let [planes, trace] = rises_k_m_w(width, distance);
                let of_planes = RISE_K * planes / (planes + trace);
                let name = format!("{width} mm wide, {distance} mm away");
                metrics.push(checks::ratio(&name, rises[0].peak, RISE_K, LIMITS));
                let above_plane = rises[0].peak - rises[0].plane.unwrap_or(f64::NAN);
                metrics.push(checks::ratio("Above the planes", above_plane, RISE_K - of_planes, LIMITS_ABOVE));
                ours.push([width, above_plane]);
                formula.push([width, RISE_K - of_planes]);
            }
            series.push(PlotSeries::solid(format!("{distance} mm away"), ours));
            series.push(PlotSeries::dashed(format!("{distance} mm, formula"), formula));
        }
        let info = vec![
            InfoRow::new("Board", format!("{} × {} × {THICKNESS} mm of FR-4, the trace along the short side", SIZE[0], SIZE[1])),
            InfoRow::new("Layers", "plane, trace, plane, plane, all of 1 oz"),
            InfoRow::new("Current", format!("what the formula has {RISE_K} K for")),
            InfoRow::new("Formula", "a stripline to the planes, then a fin to the air"),
        ];
        let plots = vec![PlotData {
            title: "Trace above the Planes around It".into(),
            x_label: "Width (mm)".into(),
            y_label: "Rise (K)".into(),
            series,
        }];
        Report { summary: "A trace sandwiched between planes, against a formula".into(), info, metrics, plots, ..Report::default() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Far wider than its distance to the planes, a trace has two plates of a capacitor with the known fringe at its edges.
    #[test]
    fn the_formula_of_a_wide_trace() {
        let [through, along] = FR4_W_MK;
        let (width, distance) = (2.0, 0.2);
        let fringe = 4.0 * 2.0_f64.ln() / PI;
        let conductance = (through * along).sqrt() * (2.0 * width / (distance * (along / through).sqrt()) + 2.0 * fringe);
        let [_, trace] = sandwich::rises_k_m_w(width, distance);
        assert!((trace * conductance - 1.0).abs() < 1e-3, "{}", trace * conductance);
    }
}
