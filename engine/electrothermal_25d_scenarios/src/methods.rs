//! The same meshes, solved by a factorisation and by multigrid. Both have to find the same, as they only differ in how they
//! solve the equations. Neither says whether those are right, which is what the other scenarios are for.

use sim_report::{InfoRow, MetricCheck, Report};

use crate::{
    Case,
    board::{Place, Plane, Rise},
    multilayer::{ONE_OZ, board, still_air},
};

const SIZE: [f64; 2] = [60.0, 40.0];
const THICKNESS: f64 = 1.6;
const LENGTH: f64 = 40.0;
const WIDTH: f64 = 2.0;
const AMPS: f64 = 5.0;
/// Of the largest value, as multigrid stops when it is about 1e-8 off.
const LIMIT: f64 = 1e-5;
const BOARDS: [&str; 3] = ["1 layer", "4 layers, trace on top", "4 layers, trace inside"];

pub(crate) fn cases() -> Vec<Case> {
    let planes = |depths: &[f64]| depths.iter().map(|&depth| Plane { copper: ONE_OZ, depth }).collect::<Vec<_>>();
    let places = [
        (Place::Top, planes(&[])),
        (Place::Top, planes(&[0.2, 1.4, THICKNESS])),
        (Place::Inside(0.4), planes(&[0.0, 0.8, THICKNESS])),
    ];
    let case = |(place, planes)| {
        let of_trace = board(SIZE, THICKNESS, LENGTH, WIDTH, planes);
        let board = crate::board::TraceBoard { place, cells: [0.1, 0.25], ..of_trace };
        Case { board, loads: vec![still_air(AMPS)], compares_methods: true }
    };
    places.into_iter().map(case).collect()
}

/// Whether two values are the same, up to [`LIMIT`] of them.
fn same(name: String, [direct, multigrid]: [f64; 2], digits: usize, unit: &str) -> MetricCheck {
    let part = (multigrid / direct - 1.0).abs();
    let text = |value: f64| format!("{value:.digits$} {unit}");
    MetricCheck::evaluated(name, text(multigrid), text(direct), format!("{part:.1e} of it"), part < LIMIT)
}

/// Whether the largest difference in any place is less than [`LIMIT`] of `whole`.
fn anywhere(name: &str, difference: f64, whole: f64, unit: &str) -> MetricCheck {
    let limit = LIMIT * whole;
    let text = format!("{difference:.1e} {unit}");
    MetricCheck::evaluated(name, text.clone(), format!("below {limit:.1e} {unit}"), text, difference < limit)
}

pub(crate) fn report(rises: &[Vec<Rise>]) -> Report {
    let (mut metrics, mut info) = (Vec::new(), Vec::new());
    for (name, rises) in BOARDS.into_iter().zip(rises) {
        let Some(between) = rises.first().and_then(|rise| rise.between_methods) else {
            metrics.push(MetricCheck::evaluated(name, "nothing", "both methods", "", false));
            continue;
        };
        let differences = between.differences;
        metrics.push(same(format!("{name}: hottest"), between.peaks, 6, "K"));
        metrics.push(same(format!("{name}: voltage"), between.voltages.map(|volts| 1e3 * volts), 6, "mV"));
        metrics.push(anywhere("Temperature, anywhere", differences.celsius.unwrap_or(f64::NAN), between.peaks[0], "K"));
        metrics.push(anywhere("Voltage, anywhere", differences.voltage_v, between.voltages[0], "V"));
        metrics.push(anywhere("Current, anywhere", differences.current_a, AMPS, "A"));
        let [current, heat] = between.unknowns;
        info.push(InfoRow::new(name, format!("{current} unknowns for the current, {heat} for the heat")));
    }
    info.push(InfoRow::new("Board", format!("{} × {} × {THICKNESS} mm of FR-4, a trace of {WIDTH} mm with {AMPS} A", SIZE[0], SIZE[1])));
    info.push(InfoRow::new("Expected", "what the factorisation finds"));
    Report { summary: "Multigrid against a factorisation, on the same meshes".into(), info, metrics, ..Report::default() }
}
