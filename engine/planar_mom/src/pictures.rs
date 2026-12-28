//! [`HatchPictures`]: what the solver finds on each sheet, kept to be looked at. [`PlanarLine::hatch_effect`] only
//! keeps the numbers.

use std::collections::{HashMap, VecDeque};

use job_pool::{Job, JobContext, JobError};
use rf_math::{EPSILON_0_SI, MU_0_SI};
use serde::{Deserialize, Serialize};

use crate::{
    current::Circuit,
    grid::{Copper, Grid},
    line::{ModeFactors, PlanarLine, Sheets},
    solve::{Charges, Convolver, charged_copper, copper_of, signals},
};

/// How the traces are driven.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PlanarMode {
    /// A single trace, or the two of a pair against each other: the odd mode.
    #[default]
    Signal,
    /// Both traces of a pair together.
    Even,
}

/// Which copper a [`SheetPicture`] is of. Planes further away aren't kept.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SheetPlace {
    PlaneBelow,
    Traces,
    PlaneAbove,
}

/// The copper right below, beside or above the traces, from above. Each picture has a value per cell, see
/// [`PlanarSolve::cell`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SheetPicture {
    pub place: SheetPlace,
    /// The part of each cell that is copper.
    pub copper: Vec<f32>,
    /// The charge after each round, on both faces together (C/m²).
    pub charge: Vec<Vec<f32>>,
    /// The voltage that all charge makes, after each round (V). Without a solid plane, nothing holds the copper at 0 V, and
    /// all of it can be off by the same voltage before the last round. That changes no capacitance, so it is left out.
    pub voltage: Vec<Vec<f32>>,
    /// The stream function after each round (A). The current flows along its contours, and as much flows between two
    /// places as it differs between them. It is flat in an opening.
    pub stream: Vec<Vec<f32>>,
    /// The magnetic field through the sheet after each round (T). In the end, none goes through copper.
    pub flux: Vec<Vec<f32>>,
}

/// One solve of [`HatchPictures`]: 1 V on each trace for the charge, and 1 A along each for the current. For the odd
/// mode of a pair, the second trace has −1 V and −1 A. Both are searched for in rounds, but not in as many.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlanarSolve {
    /// Cells along the line and across it. A line with solid planes only has one along it, as nothing changes there.
    pub nx: usize,
    pub ny: usize,
    /// What the cells cover, along the line and across it (metres). It repeats in both directions.
    pub period_m: f64,
    pub width_m: f64,
    /// From the bottom up.
    pub sheets: Vec<SheetPicture>,
    /// The voltage that each cell of the traces' sheet should have if it is copper. It is 0 on all planes.
    pub target_v: Vec<f32>,
    /// Of the mode, after each round of the charge (F/m).
    pub capacitance: Vec<f64>,
    /// Of the mode, after each round of the current (H/m).
    pub inductance: Vec<f64>,
}

/// A line with its hatched planes, and the same line with solid ones, both with flat copper. Their ratios are the
/// [`HatchEffect`], up to what the thickness of the copper changes.
///
/// [`HatchEffect`]: crate::HatchEffect
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HatchPictures {
    pub hatched: PlanarSolve,
    pub solid: PlanarSolve,
    /// Of the mode in the [`HatchEffect`], so with the thickness of the copper.
    ///
    /// [`HatchEffect`]: crate::HatchEffect
    pub factors: ModeFactors,
}

impl HatchPictures {
    /// The ratios of the pictures, which have flat copper.
    pub fn flat_factors(&self) -> ModeFactors {
        ModeFactors {
            capacitance: self.hatched.last_capacitance() / self.solid.last_capacitance(),
            inductance: self.hatched.last_inductance() / self.solid.last_inductance(),
        }
    }
}

impl PlanarSolve {
    /// How many it took to find the charge.
    pub fn charge_rounds(&self) -> usize {
        self.capacitance.len()
    }

    /// How many it took to find the current.
    pub fn current_rounds(&self) -> usize {
        self.inductance.len()
    }

    /// After the last round (F/m).
    pub fn last_capacitance(&self) -> f64 {
        self.capacitance.last().copied().unwrap_or(f64::NAN)
    }

    /// After the last round (H/m).
    pub fn last_inductance(&self) -> f64 {
        self.inductance.last().copied().unwrap_or(f64::NAN)
    }

    pub fn sheet(&self, place: SheetPlace) -> Option<&SheetPicture> {
        self.sheets.iter().find(|sheet| sheet.place == place)
    }

    /// Size of a cell along the line and across it (metres).
    pub fn cell_m(&self) -> [f64; 2] {
        [self.period_m / self.nx as f64, self.width_m / self.ny as f64]
    }

    /// The place of a cell in the pictures: its number along the line, and across it from `-width_m / 2`.
    pub fn cell(&self, along: usize, across: usize) -> usize {
        along * self.ny + across
    }

    /// The cell at a place, which can be any number of periods along the line. The middle of the line is at `y = 0`.
    pub fn cell_at(&self, x_m: f64, y_m: f64) -> Option<usize> {
        let [cell_x, cell_y] = self.cell_m();
        let across = ((y_m + 0.5 * self.width_m) / cell_y).floor();
        if !(across >= 0.0 && across < self.ny as f64 && x_m.is_finite()) {
            return None;
        }
        let along = (x_m.rem_euclid(self.period_m) / cell_x) as usize;
        Some(self.cell(along.min(self.nx - 1), across as usize))
    }

    /// How much current flows in each cell of a sheet after a round, per metre across it (A/m).
    pub fn current(&self, sheet: &SheetPicture, round: usize) -> Vec<f32> {
        let values = &sheet.stream[round];
        let [cell_x, cell_y] = self.cell_m();
        let stream = |along: usize, across: usize| f64::from(values[self.cell(along, across)]);
        let mut current = Vec::with_capacity(values.len());
        for i in 0..self.nx {
            let [before, after] = [(i + self.nx - 1) % self.nx, (i + 1) % self.nx];
            for j in 0..self.ny {
                let [left, right] = [j.saturating_sub(1), (j + 1).min(self.ny - 1)];
                let along = (stream(i, right) - stream(i, left)) / ((right - left) as f64 * cell_y);
                let across = (stream(after, j) - stream(before, j)) / (2.0 * cell_x);
                current.push(along.hypot(across) as f32);
            }
        }
        current
    }

    /// Lines along which the current of a sheet flows after a round, with `amps` between each and the next. Each is a row
    /// of points (metres, along the line and across it), for one period.
    pub fn stream_lines(&self, sheet: &SheetPicture, round: usize, amps: f64) -> Vec<Vec<[f64; 2]>> {
        let [cell_x, cell_y] = self.cell_m();
        let mut pieces = Pieces::default();
        for i in 0..self.nx {
            for j in 0..self.ny - 1 {
                // The middles of four cells, anticlockwise
                let corners = [[0, 0], [1, 0], [1, 1], [0, 1]];
                let cells = corners.map(|[a, b]| self.cell((i + a) % self.nx, j + b));
                // An opening is flat, up to rounding
                if cells.iter().all(|&cell| sheet.copper[cell] < 0.5) {
                    continue;
                }
                let values = cells.map(|cell| f64::from(sheet.stream[round][cell]) / amps);
                let low = values.iter().copied().fold(f64::INFINITY, f64::min);
                let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                // Halfway between whole numbers, as 0 and 1 A are flat beside the traces
                let mut level = (low - 0.5).ceil() + 0.5;
                while level < high {
                    let mut crossed = Vec::with_capacity(4);
                    for side in 0..4 {
                        let [from, to] = [side, (side + 1) % 4];
                        if (values[from] < level) != (values[to] < level) {
                            let part = (level - values[from]) / (values[to] - values[from]);
                            let at = |axis: usize| {
                                let [a, b] = [corners[from][axis] as f64, corners[to][axis] as f64];
                                a + part * (b - a)
                            };
                            let at_m = [
                                (i as f64 + 0.5 + at(0)) * cell_x,
                                (j as f64 + 0.5 + at(1)) * cell_y - 0.5 * self.width_m,
                            ];
                            // The side is also one of the next four cells
                            let first = corners[if side < 2 { from } else { to }];
                            let crossing =
                                Crossing { level: level.floor() as i64, along: i + first[0], across: j + first[1], is_across: side % 2 == 1 };
                            crossed.push((crossing, at_m));
                        }
                    }
                    pieces.ends.extend_from_slice(crossed.as_chunks::<2>().0);
                    level += 1.0;
                }
            }
        }
        pieces.joined()
    }
}

/// Where a line goes from four cells to the next four.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Crossing {
    level: i64,
    along: usize,
    across: usize,
    is_across: bool,
}

/// Pieces of lines, with the place of both ends.
#[derive(Default)]
struct Pieces {
    ends: Vec<[(Crossing, [f64; 2]); 2]>,
}

impl Pieces {
    fn joined(&self) -> Vec<Vec<[f64; 2]>> {
        let mut at: HashMap<Crossing, Vec<usize>> = HashMap::new();
        for (piece, ends) in self.ends.iter().enumerate() {
            for (crossing, _) in ends {
                at.entry(*crossing).or_default().push(piece);
            }
        }
        let mut is_used = vec![false; self.ends.len()];
        let mut lines = Vec::new();
        for first in 0..self.ends.len() {
            if std::mem::replace(&mut is_used[first], true) {
                continue;
            }
            let mut line = VecDeque::from(self.ends[first].map(|(_, at_m)| at_m));
            for end in 0..2 {
                let mut last = self.ends[first][end].0;
                while let Some(&next) = at[&last].iter().find(|&&piece| !is_used[piece]) {
                    is_used[next] = true;
                    let [a, b] = self.ends[next];
                    let far = if a.0 == last { b } else { a };
                    if end == 0 { line.push_front(far.1) } else { line.push_back(far.1) }
                    last = far.0;
                }
            }
            lines.push(line.into());
        }
        lines
    }
}

/// Solves a line for its [`HatchPictures`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HatchPicturesJob {
    pub line: PlanarLine,
    pub mode: PlanarMode,
}

impl HatchPicturesJob {
    pub fn execute(&self) -> Result<HatchPictures, String> {
        scope::scope!("planar::pictures");
        let sheets = self.line.sheets()?;
        let grid = Grid::new(&self.line, &sheets);
        let hatched = pictures(&self.line, &sheets, grid, self.mode)?;
        let (solid_line, solid_sheets) = self.line.over_solid_planes(&sheets)?;
        let mut solid = pictures(&solid_line, &solid_sheets, grid.uniform_along(), self.mode)?;
        // The same at every length
        solid.period_m = 2.0 * grid.half_period_m;
        let effect = self.line.hatch_effect()?;
        let factors = match self.mode {
            PlanarMode::Signal => Some(effect.signal),
            PlanarMode::Even => effect.even,
        };
        Ok(HatchPictures { hatched, solid, factors: factors.ok_or("a single trace has no even mode")? })
    }
}

impl Job for HatchPicturesJob {
    const NAME: &'static str = "Pictures of hatched planes";
    type Output = HatchPictures;
    type Error = String;

    fn run(self, _: &JobContext) -> Result<HatchPictures, JobError<String>> {
        self.execute().map_err(JobError::Failed)
    }
}

fn scaled(values: &[f64], by: f64) -> Vec<f32> {
    values.iter().map(|value| (by * value) as f32).collect()
}

fn pictures(line: &PlanarLine, sheets: &Sheets, grid: Grid, mode: PlanarMode) -> Result<PlanarSolve, String> {
    let signals = signals(line);
    // Of each trace, in volts and in amperes
    let drive: Vec<f64> = match (signals.len(), mode) {
        (1, PlanarMode::Signal) => vec![1.0],
        (1, PlanarMode::Even) => return Err("a single trace has no even mode".to_owned()),
        (2, PlanarMode::Signal) => vec![1.0, -1.0],
        (2, PlanarMode::Even) => vec![1.0, 1.0],
        (traces, _) => return Err(format!("a line has one or two traces, not {traces}")),
    };
    let per_trace = 1.0 / signals.len() as f64;
    let (cells, count, strips) = (grid.cells(), sheets.hatches.len(), sheets.strips);
    let on_strips = strips * cells..(strips + 1) * cells;
    let mut convolver = Convolver::new(grid, count);

    // As drawn. The solver moves the edges by a part of a cell
    let copper = copper_of(line, sheets, &grid, |_| 0.0);
    let volts = |strip: Option<usize>| {
        strip.and_then(|strip| signals.iter().position(|&signal| signal == strip)).map_or(0.0, |trace| drive[trace])
    };
    let target_v: Vec<f32> = copper[strips].strip.iter().map(|&strip| volts(strip) as f32).collect();
    // How far all copper is off together
    let shift = |voltage: &[f64]| {
        let (mut sum, mut count) = (0.0, 0_u32);
        for (sheet, (copper, voltage)) in copper.iter().zip(voltage.chunks(cells)).enumerate() {
            for cell in (0..cells).filter(|&cell| copper.share[cell] > 0.99) {
                sum += voltage[cell] - if sheet == strips { f64::from(target_v[cell]) } else { 0.0 };
                count += 1;
            }
        }
        if count > 0 { sum / f64::from(count) } else { 0.0 }
    };

    // A solid plane isn't a sheet of the solver: what is on it follows from the sheet of the traces
    let place = |sheet: usize| match sheet.cmp(&strips) {
        std::cmp::Ordering::Less => SheetPlace::PlaneBelow,
        std::cmp::Ordering::Equal => SheetPlace::Traces,
        std::cmp::Ordering::Greater => SheetPlace::PlaneAbove,
    };
    let new = |place, copper: Vec<f32>| SheetPicture {
        place,
        copper,
        charge: Vec::new(),
        voltage: Vec::new(),
        stream: Vec::new(),
        flux: Vec::new(),
    };
    let mut kept: Vec<SheetPicture> =
        copper.iter().enumerate().map(|(sheet, copper)| new(place(sheet), scaled(&copper.share, 1.0))).collect();
    let is_solid = [strips == 0, strips + 1 == count];
    let is_solid = [0, 1].map(|side| is_solid[side] && sheets.between.outside[side].1);
    let mut solid = [SheetPlace::PlaneBelow, SheetPlace::PlaneAbove].map(|place| new(place, vec![1.0; cells]));

    // The charge
    let charge_copper: Vec<Copper> = charged_copper(line, sheets, &grid);
    let charges = Charges::new(sheets, &convolver, &charge_copper);
    let mut rounds: Vec<Vec<f64>> = Vec::new();
    charges.solve(&mut convolver, |strip| volts(Some(strip)), |charge| rounds.push(charge))?;
    let mut capacitance = Vec::with_capacity(rounds.len());
    let mut on_plane = vec![0.0; cells];
    for charge in &mut rounds {
        let of_traces: f64 =
            charge[on_strips.clone()].iter().zip(&charge_copper[strips].strip).map(|(charge, &strip)| charge * volts(strip)).sum();
        capacitance.push(per_trace * EPSILON_0_SI * of_traces * grid.sum_to_per_metre());
        for (sheet, charge) in kept.iter_mut().zip(charge.chunks(cells)) {
            sheet.charge.push(scaled(charge, EPSILON_0_SI));
        }
        charges.voltage(&mut convolver, charge);
        let shift = if sheets.between.has_solid_plane() { 0.0 } else { shift(charge) };
        for (sheet, voltage) in kept.iter_mut().zip(charge.chunks(cells)) {
            sheet.voltage.push(voltage.iter().map(|voltage| (voltage - shift) as f32).collect());
        }
        let voltage = convolver.spectra_of(charge);
        for side in (0..2).filter(|&side| is_solid[side]) {
            convolver.inverse_of(&mut on_plane, |i, k| -sheets.between.on_side(k, strips, side == 1).1 * voltage[strips][i]);
            solid[side].charge.push(scaled(&on_plane, EPSILON_0_SI));
            solid[side].voltage.push(vec![0.0; cells]);
        }
    }

    // The current
    let circuit = Circuit::new(line, sheets, &convolver)?;
    // How guards and planes share the return current is known first, so that this is one search for all of it
    let amps = circuit.solve(&mut convolver, &[drive])?.modes.remove(0).amps;
    let mut inductance = Vec::new();
    for (flow, of_loop) in circuit.rounds(&mut convolver, &amps)? {
        inductance.push(per_trace * of_loop);
        // The current that a sheet carries along the line, on top of what only goes around
        let with_net = |stream: &[f64], sheet: usize| -> Vec<f32> {
            let across = |cell: usize| grid.middle_m(cell)[1] / grid.width_m;
            stream.iter().enumerate().map(|(cell, stream)| (stream + flow.net[sheet] * across(cell)) as f32).collect()
        };
        let through = convolver.spectra_of(&flow.through);
        for side in (0..2).filter(|&side| is_solid[side]) {
            convolver.inverse_of(&mut on_plane, |i, k| {
                if k == 0.0 { Default::default() } else { -circuit.vacuum.on_side(k, strips, side == 1).1 / (k * k) * through[strips][i] }
            });
            solid[side].stream.push(with_net(&on_plane, if side == 0 { circuit.first - 1 } else { circuit.first + count }));
            solid[side].flux.push(vec![0.0; cells]);
        }
        let mut stream = flow.through.clone();
        convolver.apply(&circuit.stream_of, &mut stream);
        for (at, sheet) in kept.iter_mut().enumerate() {
            let of_sheet = at * cells..(at + 1) * cells;
            sheet.stream.push(with_net(&stream[of_sheet.clone()], circuit.first + at));
            sheet.flux.push(scaled(&flow.through[of_sheet], MU_0_SI));
        }
    }

    // A second hatched plane on one side isn't possible, so what is left is beside the traces
    let [below, above] = solid;
    let below = is_solid[0].then_some(below);
    let above = is_solid[1].then_some(above);
    let mut sheets: Vec<SheetPicture> = below.into_iter().chain(kept).chain(above).collect();
    let mut target_v = target_v;
    let is_hatched = line.is_hatched();
    if is_hatched {
        // The other half of the period is the mirror image
        let unfold = |values: &mut Vec<f32>| {
            let rows: Vec<f32> = values.chunks(grid.ny).rev().flatten().copied().collect();
            values.extend(rows);
        };
        unfold(&mut target_v);
        for sheet in &mut sheets {
            unfold(&mut sheet.copper);
            [&mut sheet.charge, &mut sheet.voltage, &mut sheet.stream, &mut sheet.flux].into_iter().flatten().for_each(unfold);
        }
    }
    let halves = if is_hatched { 2 } else { 1 };
    Ok(PlanarSolve {
        nx: halves * grid.nx,
        ny: grid.ny,
        period_m: halves as f64 * grid.half_period_m,
        width_m: grid.width_m,
        sheets,
        target_v,
        capacitance,
        inductance,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{PlanarHatch, PlanarLayer, Strip};

    const CORE: PlanarLayer = PlanarLayer::Dielectric { thickness_m: 0.2e-3, epsilon_r: 4.4 };

    fn hatch() -> PlanarLayer {
        PlanarLayer::HatchedPlane(PlanarHatch {
            bar_m: 0.2e-3,
            gap_m: 0.6e-3,
            is_diagonal: true,
            shift_m: 0.0,
            thickness_m: 0.0,
        })
    }

    fn line(layers: Vec<PlanarLayer>, traces: &[[f64; 2]]) -> PlanarLine {
        let strips = traces.iter().map(|y_m| Strip { y_m: *y_m, is_signal: true }).collect();
        PlanarLine { layers, strips, plane_strips_m: vec![], strip_thickness_m: 0.0, cell_m: None, width_m: None }
    }

    fn solve(line: &PlanarLine, mode: PlanarMode) -> HatchPictures {
        HatchPicturesJob { line: line.clone(), mode }.execute().unwrap()
    }

    const SINGLE: [[f64; 2]; 1] = [[-0.17e-3, 0.17e-3]];
    const PAIR: [[f64; 2]; 2] = [[-0.35e-3, -0.1e-3], [0.1e-3, 0.35e-3]];

    #[test]
    fn the_pictures_have_the_effect_of_the_hatch() {
        // The pictures have one search for all currents, and the effect one for each conductor
        let is_close = |a: ModeFactors, b: ModeFactors| {
            (a.capacitance / b.capacitance - 1.0).abs() < 1e-5 && (a.inductance / b.inductance - 1.0).abs() < 5e-5
        };
        let single = line(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE);
        let effect = single.hatch_effect().unwrap();
        let pictures = solve(&single, PlanarMode::Signal);
        assert!(is_close(pictures.flat_factors(), effect.signal) && pictures.factors == effect.signal);
        assert!(HatchPicturesJob { line: single, mode: PlanarMode::Even }.execute().is_err());

        // A stripline between a solid and a hatched plane
        let pair = line(vec![PlanarLayer::SolidPlane, CORE, PlanarLayer::Strips, CORE, hatch()], &PAIR);
        let effect = pair.hatch_effect().unwrap();
        assert!(is_close(solve(&pair, PlanarMode::Signal).flat_factors(), effect.signal));
        assert!(is_close(solve(&pair, PlanarMode::Even).flat_factors(), effect.even.unwrap()));

        // With thick copper, less changes than the pictures show
        let mut thick = pair;
        thick.strip_thickness_m = 35e-6;
        let PlanarLayer::HatchedPlane(hatch) = &mut thick.layers[4] else { panic!("the last layer is hatched") };
        hatch.thickness_m = 35e-6;
        let pictures = solve(&thick, PlanarMode::Even);
        assert_eq!(Some(pictures.factors), thick.hatch_effect().unwrap().even);
        let thickness = pictures.factors.impedance() / pictures.flat_factors().impedance();
        assert!(0.97 < thickness && thickness < 0.999, "{thickness}");
    }

    #[test]
    fn each_round_gets_closer_to_the_voltages() {
        let pictures = solve(&line(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE), PlanarMode::Signal);
        // Over solid copper the first guess is nearly right
        for (solve, rounds, first_error) in [(&pictures.hatched, 8..40, 0.1), (&pictures.solid, 2..8, 0.0)] {
            assert_eq!(solve.sheets.iter().map(|sheet| sheet.place).collect::<Vec<_>>(), [SheetPlace::PlaneBelow, SheetPlace::Traces]);
            let error = |round: usize| {
                let mut worst = 0.0_f32;
                for sheet in &solve.sheets {
                    for cell in (0..solve.nx * solve.ny).filter(|&cell| sheet.copper[cell] > 0.99) {
                        let target = if sheet.place == SheetPlace::Traces { solve.target_v[cell] } else { 0.0 };
                        worst = worst.max((sheet.voltage[round][cell] - target).abs());
                    }
                }
                worst
            };
            let last = solve.charge_rounds() - 1;
            assert!(rounds.contains(&last) && error(1) > first_error && error(last) < 5e-3, "{last}: {} {}", error(1), error(last));
            assert!((solve.capacitance[last - 1] / solve.capacitance[last] - 1.0).abs() < 1e-4);
            // In no round is all copper off together, which would look like a step back
            for round in 1..=last {
                assert!(error(round) < 1.1 * error(round - 1) + 1e-5, "round {round}: {} to {}", error(round - 1), error(round));
            }
        }
        // No charge in the openings
        let plane = pictures.hatched.sheet(SheetPlace::PlaneBelow).unwrap();
        let open = (0..plane.copper.len()).filter(|&cell| plane.copper[cell] == 0.0);
        let most = plane.charge.last().unwrap().iter().fold(0.0_f32, |most, charge| most.max(charge.abs()));
        assert!(open.clone().count() > 100);
        for cell in open {
            assert!(plane.charge.last().unwrap()[cell].abs() < 0.3 * most);
        }
    }

    #[test]
    fn the_planes_carry_what_the_trace_does() {
        for layers in [vec![hatch(), CORE, PlanarLayer::Strips], vec![hatch(), CORE, PlanarLayer::Strips, CORE, PlanarLayer::SolidPlane]] {
            let pictures = solve(&line(layers, &SINGLE), PlanarMode::Signal);
            for solve in [&pictures.hatched, &pictures.solid] {
                let [cell_x, cell_y] = solve.cell_m();
                let charge = |sheet: &SheetPicture| {
                    sheet.charge.last().unwrap().iter().map(|&charge| f64::from(charge)).sum::<f64>() * cell_x * cell_y / solve.period_m
                };
                let trace = solve.sheet(SheetPlace::Traces).unwrap();
                assert!((charge(trace) / solve.last_capacitance() - 1.0).abs() < 1e-5);
                let all: f64 = solve.sheets.iter().map(charge).sum();
                assert!(all.abs() < 0.01 * charge(trace), "{all}");

                // 1 A from one side of each sheet to the other, and as much back
                let amps = |sheet: &SheetPicture| {
                    let stream = sheet.stream.last().unwrap();
                    f64::from(stream[solve.ny - 1] - stream[0])
                };
                assert!((amps(trace) - 1.0).abs() < 1e-3, "{}", amps(trace));
                let all: f64 = solve.sheets.iter().map(amps).sum();
                assert!(all.abs() < 0.02, "{all}");
                // Hardly any field goes through copper: a cell at an edge is partly outside
                for sheet in &solve.sheets {
                    let flux = sheet.flux.last().unwrap();
                    let most = |is_copper: bool| {
                        let on = (0..flux.len()).filter(|&cell| (sheet.copper[cell] > 0.99) == is_copper);
                        on.fold(0.0_f32, |most, cell| most.max(flux[cell].abs()))
                    };
                    assert!(most(true) <= 0.15 * most(false), "{} and {} T", most(true), most(false));
                }
            }
        }
    }

    #[test]
    fn the_current_flows_around_the_openings() {
        let pictures = solve(&line(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE), PlanarMode::Signal);
        for (solve, winds) in [(&pictures.hatched, true), (&pictures.solid, false)] {
            let plane = solve.sheet(SheetPlace::PlaneBelow).unwrap();
            // Each of the ten goes all the way along, in one piece
            let last = solve.current_rounds() - 1;
            let lines = solve.stream_lines(plane, last, 0.1);
            assert_eq!(lines.len(), 10);
            for line in &lines {
                let [first, last] = [line[0], line[line.len() - 1]];
                assert!(((first[0] - last[0]).abs() / solve.period_m - 1.0).abs() < 1e-6, "{first:?} to {last:?}");
                assert!((first[1] - last[1]).abs() < 1e-9);
            }
            let across = |line: &Vec<[f64; 2]>| line.windows(2).map(|ends| (ends[0][1] - ends[1][1]).abs()).sum::<f64>();
            let most = lines.iter().map(across).fold(0.0, f64::max);
            assert_eq!(most > 0.2 * solve.period_m, winds, "{most}");
            let trace = solve.sheet(SheetPlace::Traces).unwrap();
            let current = solve.current(trace, last);
            let across: f64 = current[..solve.ny].iter().map(|&current| f64::from(current)).sum::<f64>() * solve.cell_m()[1];
            assert!((across - 1.0).abs() < 0.05, "{across}");
        }
    }

    #[test]
    fn each_round_takes_field_out_of_the_copper() {
        let with_and_without = [vec![hatch(), CORE, PlanarLayer::Strips], vec![hatch(), CORE, PlanarLayer::Strips, CORE, PlanarLayer::SolidPlane]];
        for layers in with_and_without {
            let pictures = solve(&line(layers, &SINGLE), PlanarMode::Signal);
            for (solve, rounds) in [(&pictures.hatched, 6..40), (&pictures.solid, 1..12)] {
                let last = solve.current_rounds() - 1;
                assert!(rounds.contains(&last), "{last}");
                for sheet in &solve.sheets {
                    assert!(sheet.stream.len() == last + 1 && sheet.flux.len() == last + 1);
                }
                // The energy gets smaller, up to rounding, and so does the inductance
                for (before, after) in solve.inductance.iter().zip(&solve.inductance[1..]) {
                    assert!(*after < before * (1.0 + 5e-4), "{before} to {after}");
                }
                assert!((solve.inductance[last - 1] / solve.inductance[last] - 1.0).abs() < 1e-3);
                let through = |round: usize| {
                    let on = |sheet: &SheetPicture| -> f64 {
                        let on = sheet.flux[round].iter().zip(&sheet.copper).filter(|(_, copper)| **copper > 0.99);
                        on.map(|(flux, _)| f64::from(*flux).powi(2)).sum()
                    };
                    solve.sheets.iter().map(on).sum::<f64>().sqrt()
                };
                assert!(through(last) < 0.5 * through(0), "{} to {}", through(0), through(last));
            }
        }
    }

    #[test]
    fn a_place_finds_its_cell() {
        let pictures = solve(&line(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE), PlanarMode::Signal);
        let solve = &pictures.hatched;
        let [cell_x, cell_y] = solve.cell_m();
        assert_eq!(solve.cell_at(2.5 * cell_x, 0.5 * cell_y), Some(solve.cell(2, solve.ny / 2)));
        assert_eq!(solve.cell_at(2.5 * cell_x - 3.0 * solve.period_m, 0.5 * cell_y), Some(solve.cell(2, solve.ny / 2)));
        assert_eq!(solve.cell_at(0.0, 0.51 * solve.width_m), None);
        // A bar crosses another at the middle, and an opening is half a period further
        let plane = solve.sheet(SheetPlace::PlaneBelow).unwrap();
        let copper = |x_m: f64| plane.copper[solve.cell_at(x_m, 0.5 * cell_y).unwrap()];
        assert!(copper(0.0) == 1.0 && copper(0.5 * solve.period_m) == 0.0);
    }
}
