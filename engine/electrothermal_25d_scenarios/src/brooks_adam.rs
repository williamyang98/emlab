//! Traces that D. Brooks and J. Adam simulated with TRM, a 3D solver for heat, in "Trace Currents and Temperatures
//! Revisited" (2015).
//!
//! They don't say how well their board conducts heat. `LAMINATE_W_MK` is what their simplest trace needs, so that one is
//! no test, and all others are.

use sim_report::{InfoRow, Report};

use crate::{
    Case,
    board::{Ends, Load, MIL, Place, Plane, Rise, Tabs, TraceBoard},
    checks,
};

/// Through the board and along it, with the ratio of FR-4 (see `ipc_2152.rs`).
const LAMINATE_W_MK: [f64; 2] = [0.260, 0.424];
/// 1 oz of copper (mm).
const ONE_OZ: f64 = 0.035;

/// How many times as warm as theirs our copper may be.
const LIMITS: [f64; 2] = [0.85, 1.10];

/// What else there is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Group {
    /// Nothing.
    SingleTrace,
    /// A plane or another trace, which spread the heat.
    CopperNearby,
    /// The tabs and the length of the test boards of IPC-2152.
    TestBoard,
}

/// One simulation: what differs from [`trace`], and the highest rise that they got (K).
struct Simulation {
    name: &'static str,
    board: TraceBoard,
    load: Load,
    peak_k: f64,
    /// Of the plane, or of the other trace if there is no plane.
    nearby_k: Option<f64>,
}

const FIFTEEN_A: Load = Load { amps: 15.0, to_air_w_m2k: 11.0 };

/// 200 mil wide and 6 in long.
fn trace() -> TraceBoard {
    TraceBoard {
        size: [350.0, 45.0],
        thickness: 1.6,
        laminate_w_mk: LAMINATE_W_MK,
        resistivity_ohm_m: 1.7e-8,
        resistance_per_k: 0.0039,
        copper: ONE_OZ,
        y: 17.5,
        length: 152.4,
        width: 200.0 * MIL,
        place: Place::Top,
        ends: Ends::Square(5.0),
        tabs: None,
        planes: Vec::new(),
        neighbour: None,
        cells: [0.5, 0.5],
    }
}

impl Group {
    fn simulations(self) -> Vec<Simulation> {
        let simulation = |name, board, peak_k| Simulation { name, board, load: FIFTEEN_A, peak_k, nearby_k: None };
        let bottom = vec![Plane { copper: ONE_OZ, depth: trace().thickness }];
        let below = vec![Plane { copper: ONE_OZ, depth: 10.0 * MIL }];
        let neighbour = Some(8.0 * MIL);
        match self {
            Self::SingleTrace => {
                let air = |to_air_w_m2k| Load { to_air_w_m2k, ..FIFTEEN_A };
                vec![
                    simulation("6 in long", trace(), 94.7),
                    simulation("2 in long", TraceBoard { length: 50.8, ..trace() }, 81.5),
                    simulation("1 in long", TraceBoard { length: 25.4, ..trace() }, 64.6),
                    Simulation { load: air(14.0), ..simulation("14 W/m²K", trace(), 78.9) },
                    Simulation { load: air(17.0), ..simulation("17 W/m²K", trace(), 68.3) },
                    simulation("2.1e-8 Ωm", TraceBoard { resistivity_ohm_m: 2.1e-8, ..trace() }, 122.0),
                ]
            }
            Self::CopperNearby => vec![
                simulation("Plane on the bottom", TraceBoard { planes: bottom, ..trace() }, 47.9),
                Simulation {
                    nearby_k: Some(28.1),
                    ..simulation("10 mil above a plane", TraceBoard { planes: below.clone(), ..trace() }, 33.7)
                },
                Simulation {
                    nearby_k: Some(51.5),
                    ..simulation("8 mil beside a trace", TraceBoard { neighbour, cells: [0.5, 0.2], ..trace() }, 84.9)
                },
                simulation("Both", TraceBoard { neighbour, planes: below, ..trace() }, 33.4),
            ],
            Self::TestBoard => {
                let tabs = Some(Tabs { distance: 150.0, width: 0.6, length: 9.0 });
                let board = TraceBoard { length: 300.0, tabs, ..trace() };
                let two_oz = TraceBoard { copper: 0.069, ..board.clone() };
                vec![
                    simulation("1 oz, 15 A", board, 96.0),
                    Simulation {
                        load: Load { amps: 12.0, to_air_w_m2k: 10.0 },
                        ..simulation("2 oz, 12 A", two_oz, 24.9)
                    },
                ]
            }
        }
    }

    pub(crate) fn cases(self) -> Vec<Case> {
        let case = |simulation: Simulation| Case { board: simulation.board, loads: vec![simulation.load], compares_methods: false };
        self.simulations().into_iter().map(case).collect()
    }

    pub(crate) fn report(self, rises: &[Vec<Rise>]) -> Report {
        let mut metrics = Vec::new();
        for (simulation, rises) in self.simulations().iter().zip(rises) {
            let (name, rise) = (simulation.name, rises[0]);
            metrics.push(checks::ratio(name, rise.peak, simulation.peak_k, LIMITS));
            if let (Some(ours), Some(theirs)) = (rise.plane.or(rise.neighbour), simulation.nearby_k) {
                let what = if rise.plane.is_some() { "The plane" } else { "The other trace" };
                metrics.push(checks::ratio(what, ours, theirs, LIMITS));
            }
        }
        let [through, along] = LAMINATE_W_MK;
        let info = vec![
            InfoRow::new("Board", "350 × 45 × 1.6 mm"),
            InfoRow::new("Conducts heat", format!("{through} W/mK through, {along} along, to fit the trace of 6 in")),
            InfoRow::new("Trace", "200 mil wide, 1 oz"),
            InfoRow::new("Unless said", "15 A, 11 W/m²K, 1.7e-8 Ωm"),
            InfoRow::new("Compared", "the highest rise above the air"),
        ];
        Report { summary: format!("{} simulations of TRM", rises.len()), info, metrics, ..Report::default() }
    }
}
