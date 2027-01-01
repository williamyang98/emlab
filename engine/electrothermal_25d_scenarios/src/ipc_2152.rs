//! How warm the traces on the test boards of IPC-2152 get, "Standard for Determining Current Carrying Capacity in
//! Printed Board Design".
//!
//! Its charts are of measurements on boards of IPC-TM-650, method 2.5.4.1A. The standard isn't free, so the charts aren't
//! here. What they say is from the formulas that D. Brooks and J. Adam fitted to them in "Trace Currents and Temperatures
//! Revisited" (2015), which also has the drawing of the board.

use sim_report::{InfoRow, PlotData, PlotSeries, Report};

use crate::{
    Case,
    board::{Ends, Load, MIL, Place, Rise, Tabs, TraceBoard},
    checks,
};

/// Through the board and along it (W/mK). Table A-3 of the standard has both for FR-4, but for polyimide only the second,
/// so that has the same ratio.
pub(crate) const FR4_W_MK: [f64; 2] = [0.299, 0.488];
pub(crate) const POLYIMIDE_W_MK: [f64; 2] = [0.543 * FR4_W_MK[0] / FR4_W_MK[1], 0.543];
/// The boards of the charts (mm).
pub(crate) const THICKNESS: f64 = 1.79;
/// What the two authors needed for small rises in still air, and what [`electrothermal_25d::Cooling::still_air`] has. It
/// is the same for all of these, though a warmer board is cooled better.
const TO_AIR_W_M2K: f64 = 10.0;

const CHART_RISES_K: [f64; 4] = [10.0, 20.0, 30.0, 60.0];
/// How many times that of the charts a rise may be. The formulas are within about 5 % of them, and the current for a rise
/// is off by about half as much.
///
/// At the largest rise, more has to be allowed: a board that is so warm is cooled better than with [`TO_AIR_W_M2K`]. With
/// 11 to 13 W/m²K, traces on the top and inside have the 60 K of the charts.
fn chart_limits(rise_k: f64) -> [f64; 2] {
    if rise_k > 50.0 { [0.80, 1.25] } else { [0.80, 1.15] }
}

/// One of the charts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Chart {
    Outer2Oz,
    Outer3Oz,
    Inner2Oz,
}

impl Chart {
    fn copper_mil(self) -> f64 {
        match self {
            Self::Outer2Oz | Self::Inner2Oz => 2.7,
            Self::Outer3Oz => 3.9,
        }
    }

    fn place(self) -> Place {
        if self == Self::Inner2Oz { Place::Middle } else { Place::Top }
    }

    fn widths_mil(self) -> &'static [f64] {
        match self {
            Self::Outer2Oz | Self::Inner2Oz => &[25.0, 50.0, 100.0, 200.0],
            Self::Outer3Oz => &[25.0, 50.0, 100.0],
        }
    }

    /// The rise is `factor · I² · width^-1.15 · copper^exponent`, in K, A and mil.
    fn fit(self) -> (f64, f64) {
        match self {
            Self::Outer2Oz | Self::Outer3Oz => (215.3, -1.0),
            Self::Inner2Oz => (300.3, -1.52),
        }
    }

    fn rise_k(self, amps: f64, width_mil: f64) -> f64 {
        let (factor, exponent) = self.fit();
        factor * amps.powi(2) * width_mil.powf(-1.15) * self.copper_mil().powf(exponent)
    }

    /// That warms a trace by `rise_k`.
    fn amps(self, rise_k: f64, width_mil: f64) -> f64 {
        (rise_k / self.rise_k(1.0, width_mil)).sqrt()
    }

    pub(crate) fn cases(self) -> Vec<Case> {
        let case = |&width_mil: &f64| Case {
            board: TraceBoard { place: self.place(), ..test_board(width_mil, self.copper_mil()) },
            loads: CHART_RISES_K.map(|rise_k| still_air(self.amps(rise_k, width_mil))).to_vec(),
            compares_methods: false,
        };
        self.widths_mil().iter().map(case).collect()
    }

    pub(crate) fn report(self, rises: &[Vec<Rise>]) -> Report {
        let widths_mil = self.widths_mil();
        let mut metrics = Vec::new();
        let (mut curves, mut differences) = (Vec::new(), Vec::new());
        for (&width_mil, rises) in widths_mil.iter().zip(rises) {
            let name = format!("{width_mil} mil");
            let amps = CHART_RISES_K.map(|rise_k| self.amps(rise_k, width_mil));
            let ours: Vec<_> = rises.iter().map(between_tabs).collect();
            metrics.push(checks::ratios(&name, &ours, &CHART_RISES_K, chart_limits));
            let percent = |(&ours, rise_k): (&f64, f64)| [rise_k, 100.0 * (ours / rise_k - 1.0)];
            differences.push(PlotSeries::solid(&name, ours.iter().zip(CHART_RISES_K).map(percent).collect()));

            // All of them would hide behind their legend
            if width_mil != widths_mil[0] && width_mil != widths_mil[widths_mil.len() - 1] {
                continue;
            }
            let points = amps.into_iter().zip(ours.iter().copied()).map(|(amps, rise_k)| [amps, rise_k]).collect();
            curves.push(PlotSeries::solid(&name, points));
            let curve = (0..=40).map(|i| {
                let amps = amps[3] * f64::from(i) / 40.0;
                [amps, self.rise_k(amps, width_mil)]
            });
            curves.push(PlotSeries::dashed(format!("{name}, IPC-2152"), curve.collect()));
        }
        let plots = vec![
            PlotData {
                title: "Rise above the Air".into(),
                x_label: "Current (A)".into(),
                y_label: "Rise (K)".into(),
                series: curves,
            },
            PlotData {
                title: "Difference from IPC-2152".into(),
                x_label: "Rise in the charts (K)".into(),
                y_label: "Difference (%)".into(),
                series: differences,
            },
        ];
        let place = if self == Self::Inner2Oz { "halfway down" } else { "on the top" };
        let mut info = setup();
        info.push(InfoRow::new("Trace", format!("{} mil thick, {place}", self.copper_mil())));
        info.push(InfoRow::new("Allowed", "-20 to +15 %, and +25 % at 60 K, where constant cooling is too little"));
        let summary = "How warm traces get, against the charts of IPC-2152".into();
        Report { summary, info, metrics, plots, ..Report::default() }
    }
}

/// The middle of each is between tabs that are 6 in apart. The real board has four traces that are 30.5 mm apart, and is
/// 142 mm wide, but the heat doesn't get that far.
fn test_board(width_mil: f64, copper_mil: f64) -> TraceBoard {
    TraceBoard {
        size: [365.7, 50.8],
        thickness: THICKNESS,
        laminate_w_mk: POLYIMIDE_W_MK,
        resistivity_ohm_m: 1.0 / 5.8e7,
        resistance_per_k: 0.0039,
        copper: copper_mil * MIL,
        y: 25.4,
        length: 304.8,
        width: width_mil * MIL,
        place: Place::Top,
        ends: Ends::Round(5.0),
        tabs: Some(Tabs { distance: 152.4, width: 0.5, length: 10.0 }),
        planes: Vec::new(),
        neighbour: None,
        cells: [0.25, 0.5],
    }
}

fn still_air(amps: f64) -> Load {
    Load { amps, to_air_w_m2k: TO_AIR_W_M2K }
}

fn between_tabs(rise: &Rise) -> f64 {
    rise.between_tabs.unwrap_or(f64::NAN)
}

fn setup() -> Vec<InfoRow> {
    let [through, along] = POLYIMIDE_W_MK;
    vec![
        InfoRow::new("Board", format!("{THICKNESS} mm of polyimide, as in IPC-TM-650 2.5.4.1A")),
        InfoRow::new("Conducts heat", format!("{through:.2} W/mK through, {along:.2} along")),
        InfoRow::new("Cooling", format!("{TO_AIR_W_M2K} W/m²K on both sides, at every temperature")),
        InfoRow::new("Measured", "by the resistance of the middle 6 in"),
    ]
}

/// Boards that the standard compares with those of its charts: what they are, and how many times as warm their traces get.
/// For those, it has a range, for conductors from 0.2 to 2.5 mm.
struct OtherBoard {
    name: &'static str,
    thickness: f64,
    ratio: [f64; 2],
}

const OTHER_BOARDS: [OtherBoard; 3] = [
    OtherBoard { name: "FR-4, as thick", thickness: THICKNESS, ratio: [1.02, 1.02] },
    OtherBoard { name: "FR-4, 1.50 mm", thickness: 1.50, ratio: [1.10, 1.20] },
    OtherBoard { name: "FR-4, 0.965 mm", thickness: 0.965, ratio: [1.30, 1.40] },
];
/// How far outside of the range a ratio may be.
const RATIO_MARGIN: f64 = 0.06;
const OTHER_WIDTHS_MIL: [f64; 2] = [25.0, 100.0];
/// On the boards of the charts.
const OTHER_RISE_K: f64 = 20.0;

/// For each width, the board of the charts and then the [`OTHER_BOARDS`].
pub(crate) fn board_cases() -> Vec<Case> {
    let of_width = |width_mil: f64| {
        let chart = Chart::Outer2Oz;
        let loads = vec![still_air(chart.amps(OTHER_RISE_K, width_mil))];
        let board = test_board(width_mil, chart.copper_mil());
        let others = OTHER_BOARDS.iter().map({
            let board = board.clone();
            move |other| TraceBoard { thickness: other.thickness, laminate_w_mk: FR4_W_MK, ..board.clone() }
        });
        std::iter::once(board).chain(others).map(move |board| Case { board, loads: loads.clone(), compares_methods: false })
    };
    OTHER_WIDTHS_MIL.into_iter().flat_map(of_width).collect()
}

pub(crate) fn board_report(rises: &[Vec<Rise>]) -> Report {
    let mut metrics = Vec::new();
    for (width_mil, rises) in OTHER_WIDTHS_MIL.into_iter().zip(rises.chunks(1 + OTHER_BOARDS.len())) {
        let rise_k = |index: usize| between_tabs(&rises[index][0]);
        for (index, other) in OTHER_BOARDS.iter().enumerate() {
            let ratio = rise_k(1 + index) / rise_k(0);
            metrics.push(checks::within(&format!("{}, {width_mil} mil", other.name), ratio, other.ratio, RATIO_MARGIN));
        }
    }
    let mut info = setup();
    info.push(InfoRow::new("The others", format!("FR-4 with {} W/mK through, {} along", FR4_W_MK[0], FR4_W_MK[1])));
    let amps = OTHER_WIDTHS_MIL.map(|width_mil| format!("{:.1} A", Chart::Outer2Oz.amps(OTHER_RISE_K, width_mil)));
    info.push(InfoRow::new("Current", amps.join(" and ")));
    Report { summary: "Traces on other boards than those of the charts".into(), info, metrics, ..Report::default() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_formulas_say_what_is_in_their_paper() {
        // A trace inside a board is about 17 % cooler than one on it, at the same current
        let ratio = Chart::Inner2Oz.rise_k(5.0, 100.0) / Chart::Outer2Oz.rise_k(5.0, 100.0);
        assert!((ratio - 0.83).abs() < 0.01, "{ratio}");
        let amps = Chart::Outer3Oz.amps(30.0, 50.0);
        assert!((Chart::Outer3Oz.rise_k(amps, 50.0) - 30.0).abs() < 1e-9);
    }
}
