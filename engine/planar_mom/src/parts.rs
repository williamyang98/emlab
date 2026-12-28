//! Solving a [`PlanarLine`] on the [`job_pool`]. A large one is cut into parts that run at the same time.
//!
//! ```text
//! solid planes ───────────────────────────────────────────────┐
//! charge ─────────────────────────────────────────────────────┤
//! current of the traces ──┬──► loss of the faces ─────────────┼──► HatchEffect
//! current of the grounds ─┴──► loss of the edges, 2 per sheet ┘
//! ```
//!
//! The parts are the same functions that [`PlanarLine::hatch_effect`] calls one after the other, so the result is the
//! same.
//!
//! @design(planar_mom)

use job_pool::{Job, JobContext, JobError, JobHandle, Priority, submit_with};
use serde::{Deserialize, Serialize};

use crate::{
    HatchEffect, PlanarLine, PlanarMatrices,
    current::{Carriers, Circuit, Currents, PartOfCurrents},
    grid::Grid,
    loss::{LossPart, loss_parts},
    solve::{CHARGE_GROWS, Convolver, Solved, capacitance, copper_of, signal_amps},
};

/// From this many cells on, over all sheets with unknowns, a line is cut into parts. With workers to spare, that takes
/// about half as long for any line. But the loss only starts once a page asks how far it is, which is in its next frame,
/// up to 17 ms later. Here, about 20 ms are saved on native and 30 to 50 ms in the browser.
const LARGE: usize = 20_000;

impl Job for PlanarLine {
    const NAME: &'static str = "Hatched planes";
    type Output = HatchEffect;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<HatchEffect, JobError<String>> {
        self.hatch_effect().map_err(JobError::Failed)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Part {
    Solid,
    Charge,
    Current(Carriers),
    /// With [`LossPart::needs`] of the currents.
    Loss(LossPart, Currents),
}

/// One of the parts that [`PlanarLine::start`] cuts a large line into.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HatchPart {
    line: PlanarLine,
    part: Part,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Output {
    Solid(Solved),
    Charge(Vec<Vec<f64>>),
    Current(PartOfCurrents),
    Loss(f64),
}

/// What a [`HatchPart`] gives.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HatchPartOutput {
    output: Output,
    solve_s: f64,
}

impl Job for HatchPart {
    const NAME: &'static str = "Part of hatched planes";
    type Output = HatchPartOutput;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<HatchPartOutput, JobError<String>> {
        let started_ns = scope::timing::now_ns();
        let output = self.execute().map_err(JobError::Failed)?;
        Ok(HatchPartOutput { output, solve_s: 1e-9 * (scope::timing::now_ns() - started_ns) as f64 })
    }
}

impl HatchPart {
    fn execute(self) -> Result<Output, String> {
        let line = &self.line;
        let sheets = &line.sheets()?;
        let grid = Grid::new(line, sheets);
        let mut convolver = Convolver::new(grid, sheets.hatches.len());
        Ok(match self.part {
            Part::Solid => Output::Solid(line.solve_solid(grid)?),
            Part::Charge => {
                let copper = copper_of(line, sheets, &grid, |_| CHARGE_GROWS);
                Output::Charge(capacitance(line, sheets, &mut convolver, &copper)?)
            }
            Part::Current(carriers) => {
                let circuit = Circuit::new(line, sheets, &convolver)?;
                Output::Current(circuit.solve_part(&mut convolver, carriers, &signal_amps(line))?)
            }
            Part::Loss(part, currents) => {
                let circuit = Circuit::new(line, sheets, &convolver)?;
                Output::Loss(part.squares_per_m(line, sheets, &circuit, &mut convolver, &currents)?)
            }
        })
    }
}

async fn output_of(part: JobHandle<HatchPart>, solve_s: &mut f64) -> Result<Output, String> {
    let done = part.await.map_err(|e| e.to_string())?;
    *solve_s += done.solve_s;
    Ok(done.output)
}

impl PlanarLine {
    fn is_large(&self) -> Result<bool, String> {
        let sheets = self.sheets()?;
        Ok(Grid::new(self, &sheets).cells() * sheets.hatches.len() >= LARGE)
    }

    /// [`Self::hatch_effect`] on the [`job_pool`]: as one job, or as several for a large line. A job can't start others,
    /// so whoever awaits this does. Dropping it stops them.
    pub async fn start(self) -> Result<HatchEffect, String> {
        if self.is_large()? {
            return self.start_parts().await;
        }
        submit_with(Priority::First, self).await.map_err(|e| e.to_string())
    }

    async fn start_parts(self) -> Result<HatchEffect, String> {
        let wrong = || "a part of the hatched planes gave what another should".to_owned();
        let start = |part: Part| submit_with(Priority::First, HatchPart { line: self.clone(), part });
        let mut solve_s = 0.0;
        // Those that others wait for go first
        let currents = [Carriers::Traces, Carriers::Grounds].map(|carriers| start(Part::Current(carriers)));
        let others = [Part::Charge, Part::Solid].map(start);

        let [traces, grounds] = currents;
        let Output::Current(traces) = output_of(traces, &mut solve_s).await? else { return Err(wrong()) };
        let Output::Current(grounds) = output_of(grounds, &mut solve_s).await? else { return Err(wrong()) };
        let currents = traces.with_grounds(grounds);
        let parts = loss_parts(&self, &self.sheets()?);
        let loss = parts.map(|parts| -> Vec<_> {
            parts.into_iter().map(|part| start(Part::Loss(part, part.needs(&currents)))).collect()
        });

        let [charge, solid] = others;
        let Output::Charge(capacitance) = output_of(charge, &mut solve_s).await? else { return Err(wrong()) };
        let Output::Solid(solid) = output_of(solid, &mut solve_s).await? else { return Err(wrong()) };
        let mut squares_per_m = None;
        for part in loss.into_iter().flatten() {
            let Output::Loss(squares) = output_of(part, &mut solve_s).await? else { return Err(wrong()) };
            *squares_per_m.get_or_insert(0.0) += squares;
        }
        let matrices = PlanarMatrices { capacitance, inductance: currents.inductance };
        HatchEffect::new(&Solved { matrices, squares_per_m }, &solid, solve_s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PlanarHatch, PlanarLayer, Strip};

    fn line(is_shielded: bool, strips: &[(f64, f64, bool)]) -> PlanarLine {
        let hatch = PlanarHatch { bar_m: 0.2e-3, gap_m: 0.4e-3, is_diagonal: true, shift_m: 0.0, thickness_m: 35e-6 };
        let core = PlanarLayer::Dielectric { thickness_m: 0.2e-3, epsilon_r: 4.4 };
        let mut layers = vec![PlanarLayer::HatchedPlane(hatch), core, PlanarLayer::Strips];
        if is_shielded {
            layers.extend([core, PlanarLayer::HatchedPlane(PlanarHatch { bar_m: 0.3e-3, gap_m: 0.3e-3, ..hatch })]);
        }
        PlanarLine {
            layers,
            strips: strips.iter().map(|&(from, to, is_signal)| Strip { y_m: [1e-3 * from, 1e-3 * to], is_signal }).collect(),
            plane_strips_m: vec![],
            strip_thickness_m: 35e-6,
            cell_m: None,
            width_m: None,
        }
    }

    /// Bit by bit, as both only call the same functions in another order.
    #[test]
    fn a_line_in_parts_gives_the_same_as_in_one() {
        let guards = [(-0.8, -0.5, false), (-0.3, -0.1, true), (0.1, 0.3, true), (0.5, 0.8, false)];
        let one_guard = [(-0.15, 0.15, true), (0.35, f64::INFINITY, false)];
        let mut thin = line(false, &one_guard);
        thin.strip_thickness_m = 0.0;
        for line in [line(false, &guards), line(true, &one_guard), line(false, &[(-0.15, 0.15, true)]), thin.clone()] {
            let whole = line.hatch_effect().unwrap();
            let parts = pollster::block_on(line.clone().start_parts()).unwrap();
            assert_eq!(HatchEffect { solve_s: 0.0, ..parts }, HatchEffect { solve_s: 0.0, ..whole });
            assert_eq!(parts.copper_loss.is_none(), line == thin);
        }
    }

    /// What is wrong with the line comes back, not what that does to the parts.
    #[test]
    fn a_line_that_cannot_be_solved_says_why() {
        let mut line = line(false, &[(-0.15, 0.15, true)]);
        line.strips.clear();
        let expected = line.hatch_effect().unwrap_err();
        assert_eq!(pollster::block_on(line.clone().start()), Err(expected.clone()));
        assert_eq!(pollster::block_on(line.start_parts()), Err(expected));
    }
}
