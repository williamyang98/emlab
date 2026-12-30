//! [`HatchPictures`]: the charge and the current that the solver finds on each sheet, as a [`HatchEffect`] keeps them.
//!
//! [`HatchEffect`]: crate::HatchEffect

use std::collections::{HashMap, VecDeque};

use rf_math::{EPSILON_0_SI, MU_0_SI};
use serde::{Deserialize, Serialize};

use crate::{
    current::{Circuit, Currents, Flow},
    line::{ModeFactors, PlanarLine, PlanarMatrices, Sheets},
    solve::{Charged, Charges, Convolver, copper_of, dot, signals, volts_of},
    surface::modes,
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SheetPicture {
    pub place: SheetPlace,
    /// The part of each cell that is copper.
    pub copper: Vec<f32>,
    /// On both faces together (C/m²).
    pub charge: Vec<f32>,
    /// The voltage that all charge makes (V). Without a solid plane, nothing holds the copper at 0 V, and all of it can be
    /// off by the same voltage. That changes no capacitance, so it is left out.
    pub voltage: Vec<f32>,
    /// The stream function (A). The current flows along its contours, and as much flows between two
    /// places as it differs between them. It is flat in an opening.
    pub stream: Vec<f32>,
    /// The magnetic field through the sheet (T). Hardly any goes through copper.
    pub flux: Vec<f32>,
}

/// A line in one [`PlanarMode`]: 1 V on each trace for the charge, and 1 A along each for the current. For the odd mode of
/// a pair, the second trace has −1 V and −1 A. All copper is flat.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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
    /// Of the mode (F/m).
    pub capacitance: f64,
    /// Of the mode (H/m).
    pub inductance: f64,
    /// The solver improves the charge and the current in rounds until they are right. This is how many it took. Each piece
    /// of copper has its own search, and the longest one counts.
    pub charge_rounds: usize,
    pub current_rounds: usize,
}

/// A line with its hatched planes, and the same line with solid ones.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModePictures {
    pub hatched: PlanarSolve,
    pub solid: PlanarSolve,
}

impl ModePictures {
    /// The [`HatchEffect`] before it is corrected for the thickness of the copper.
    ///
    /// [`HatchEffect`]: crate::HatchEffect
    pub fn flat_factors(&self) -> ModeFactors {
        ModeFactors {
            capacitance: self.hatched.capacitance / self.solid.capacitance,
            inductance: self.hatched.inductance / self.solid.inductance,
        }
    }
}

/// The charge and the current of each mode, from above.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HatchPictures {
    /// What was solved.
    pub line: PlanarLine,
    /// Of a single trace, or of the odd mode of a pair.
    pub signal: ModePictures,
    /// Of the even mode of a pair.
    pub even: Option<ModePictures>,
}

impl HatchPictures {
    /// `None` for the even mode of a single trace.
    pub fn of(&self, mode: PlanarMode) -> Option<&ModePictures> {
        match mode {
            PlanarMode::Signal => Some(&self.signal),
            PlanarMode::Even => self.even.as_ref(),
        }
    }
}

impl PlanarSolve {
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

    /// How much current flows in each cell of a sheet, per metre across it (A/m).
    pub fn current(&self, sheet: &SheetPicture) -> Vec<f32> {
        let values = &sheet.stream;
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

    /// Lines along which the current of a sheet flows, with `amps` between each and the next. Each is a row of points
    /// (metres, along the line and across it), for one period.
    pub fn stream_lines(&self, sheet: &SheetPicture, amps: f64) -> Vec<Vec<[f64; 2]>> {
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
                let values = cells.map(|cell| f64::from(sheet.stream[cell]) / amps);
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

/// What the solver has found, as [`pictures`] needs it.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Found {
    pub matrices: PlanarMatrices,
    /// For each mode, as in [`Charged`].
    charge: Vec<Vec<f64>>,
    current: Vec<Flow>,
    /// Of the charge and of the current.
    rounds: [usize; 2],
}

impl Found {
    pub fn new(charged: Charged, currents: Currents) -> Self {
        Self {
            matrices: PlanarMatrices { capacitance: charged.capacitance, inductance: currents.inductance },
            charge: charged.modes,
            current: currents.modes.into_iter().map(|mode| mode.flow).collect(),
            rounds: [charged.rounds, currents.rounds],
        }
    }
}

/// For each of the [`modes`].
pub(crate) fn pictures(
    line: &PlanarLine,
    sheets: &Sheets,
    charges: &Charges<'_>,
    circuit: &Circuit<'_>,
    convolver: &mut Convolver,
    found: &Found,
) -> Vec<PlanarSolve> {
    scope::scope!("planar::pictures");
    let grid = convolver.grid;
    let (cells, count, strips) = (grid.cells(), sheets.hatches.len(), sheets.strips);
    // As drawn. The solver moves the edges by a part of a cell
    let copper = copper_of(line, sheets, &grid, |_| 0.0);
    // The solver has half a period of a hatch, and the other half is its mirror image
    let halves = if line.is_hatched() { 2 } else { 1 };
    let whole = |mut values: Vec<f32>| {
        if halves == 2 {
            let mirrored: Vec<f32> = values.chunks(grid.ny).rev().flatten().copied().collect();
            values.extend(mirrored);
        }
        values
    };
    let picture = |values: &[f64], by: f64| whole(values.iter().map(|value| (by * value) as f32).collect());
    // A solid plane isn't a sheet of the solver: what is on it follows from the sheet of the traces
    let is_solid = [strips == 0, strips + 1 == count];
    let is_solid = [0, 1].map(|side| is_solid[side] && sheets.between.outside[side].1);

    let of_mode = |(at, drive): (usize, Vec<f64>)| {
        let volts = volts_of(line, &drive);
        let target_v: Vec<f64> = copper[strips].strip.iter().map(|strip| strip.map_or(0.0, &volts)).collect();
        let charge = &found.charge[at];
        let mut voltage = charge.clone();
        charges.voltage(convolver, &mut voltage);
        let voltage_waves = convolver.spectra_of(&voltage);
        if !sheets.between.has_solid_plane() {
            // How far all copper is off together
            let on_copper = (0..count * cells).filter(|i| copper[i / cells].share[i % cells] > 0.99);
            let off = on_copper.map(|i| voltage[i] - if i / cells == strips { target_v[i % cells] } else { 0.0 });
            let (sum, count) = off.fold((0.0, 0_u32), |(sum, count), off| (sum + off, count + 1));
            voltage.iter_mut().for_each(|voltage| *voltage -= sum / f64::from(count.max(1)));
        }
        let flow = &found.current[at];
        let through_waves = convolver.spectra_of(&flow.through);
        let mut stream = flow.through.clone();
        convolver.apply(&circuit.stream_of, &mut stream);
        // The current that a sheet carries along the line, on top of what only goes around
        let with_net = |stream: &[f64], sheet: usize| {
            let across = |cell: usize| grid.middle_m(cell)[1] / grid.width_m;
            let of_cell = |(cell, stream): (usize, &f64)| (stream + flow.net[sheet] * across(cell)) as f32;
            whole(stream.iter().enumerate().map(of_cell).collect())
        };

        let mut of_solid_plane = |side: usize| {
            let is_above = side == 1;
            let mut charge = vec![0.0; cells];
            convolver.inverse_of(&mut charge, |i, k| {
                -sheets.between.on_side(k, strips, is_above).1 * voltage_waves[strips][i]
            });
            let mut stream = vec![0.0; cells];
            convolver.inverse_of(&mut stream, |i, k| {
                if k == 0.0 {
                    return Default::default();
                }
                -circuit.vacuum.on_side(k, strips, is_above).1 / (k * k) * through_waves[strips][i]
            });
            SheetPicture {
                place: if is_above { SheetPlace::PlaneAbove } else { SheetPlace::PlaneBelow },
                copper: whole(vec![1.0; cells]),
                charge: picture(&charge, EPSILON_0_SI),
                voltage: whole(vec![0.0; cells]),
                stream: with_net(&stream, if is_above { circuit.first + count } else { circuit.first - 1 }),
                flux: whole(vec![0.0; cells]),
            }
        };
        let [below, above] = [0, 1].map(|side| is_solid[side].then(|| of_solid_plane(side)));
        let of_sheet = |sheet: usize| {
            let on = sheet * cells..(sheet + 1) * cells;
            SheetPicture {
                place: match sheet.cmp(&strips) {
                    std::cmp::Ordering::Less => SheetPlace::PlaneBelow,
                    std::cmp::Ordering::Equal => SheetPlace::Traces,
                    std::cmp::Ordering::Greater => SheetPlace::PlaneAbove,
                },
                copper: picture(&copper[sheet].share, 1.0),
                charge: picture(&charge[on.clone()], EPSILON_0_SI),
                voltage: picture(&voltage[on.clone()], 1.0),
                stream: with_net(&stream[on.clone()], circuit.first + sheet),
                flux: picture(&flow.through[on], MU_0_SI),
            }
        };
        let per_trace = 1.0 / signals(line).len() as f64;
        let of_line = |matrix: &[Vec<f64>]| {
            per_trace * matrix.iter().zip(&drive).map(|(row, by)| by * dot(row, &drive)).sum::<f64>()
        };
        PlanarSolve {
            nx: halves * grid.nx,
            ny: grid.ny,
            period_m: halves as f64 * grid.half_period_m,
            width_m: grid.width_m,
            sheets: below.into_iter().chain((0..count).map(of_sheet)).chain(above).collect(),
            target_v: picture(&target_v, 1.0),
            capacitance: of_line(&found.matrices.capacitance),
            inductance: of_line(&found.matrices.inductance),
            charge_rounds: found.rounds[0],
            current_rounds: found.rounds[1],
        }
    };
    modes(line).into_iter().enumerate().map(of_mode).collect()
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

    fn solve(line: &PlanarLine) -> ModePictures {
        line.hatch_effect().unwrap().pictures.signal
    }

    const SINGLE: [[f64; 2]; 1] = [[-0.17e-3, 0.17e-3]];
    const PAIR: [[f64; 2]; 2] = [[-0.35e-3, -0.1e-3], [0.1e-3, 0.35e-3]];

    #[test]
    fn the_pictures_have_the_effect_of_the_hatch() {
        let is_close = |a: ModeFactors, b: ModeFactors| {
            (a.capacitance / b.capacitance - 1.0).abs() < 1e-9 && (a.inductance / b.inductance - 1.0).abs() < 1e-9
        };
        let single = line(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE).hatch_effect().unwrap();
        assert!(is_close(single.pictures.signal.flat_factors(), single.signal));
        assert!(single.pictures.of(PlanarMode::Even).is_none() && single.factors(PlanarMode::Even).is_none());

        // A stripline between a solid and a hatched plane
        let mut pair = line(vec![PlanarLayer::SolidPlane, CORE, PlanarLayer::Strips, CORE, hatch()], &PAIR);
        let effect = pair.hatch_effect().unwrap();
        for mode in [PlanarMode::Signal, PlanarMode::Even] {
            let pictures = effect.pictures.of(mode).unwrap();
            assert!(is_close(pictures.flat_factors(), effect.factors(mode).unwrap()));
            // The second trace has the other sign in the odd mode only
            let traces = pictures.hatched.sheet(SheetPlace::Traces).unwrap();
            let [left, right] = [-0.2e-3, 0.2e-3].map(|y| traces.voltage[pictures.hatched.cell_at(0.0, y).unwrap()]);
            let expected = if mode == PlanarMode::Even { 1.0 } else { -1.0 };
            assert!((left - 1.0).abs() < 0.01 && (right - expected).abs() < 0.01, "{mode:?}: {left} and {right} V");
        }

        // With thick copper, less changes than the pictures show
        pair.strip_thickness_m = 35e-6;
        let PlanarLayer::HatchedPlane(hatch) = &mut pair.layers[4] else { panic!("the last layer is hatched") };
        hatch.thickness_m = 35e-6;
        let effect = pair.hatch_effect().unwrap();
        let flat = effect.pictures.of(PlanarMode::Even).unwrap().flat_factors();
        let thickness = effect.even.unwrap().impedance() / flat.impedance();
        assert!(0.97 < thickness && thickness < 0.999, "{thickness}");
    }

    #[test]
    fn the_copper_has_the_voltage_that_it_should() {
        let hatched_only = vec![hatch(), CORE, PlanarLayer::Strips, CORE, hatch()];
        for (layers, traces) in [(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE[..]), (hatched_only, &PAIR[..])] {
            let effect = line(layers, traces).hatch_effect().unwrap();
            for pictures in [Some(&effect.pictures.signal), effect.pictures.even.as_ref()].into_iter().flatten() {
                // Over solid copper the first guess is nearly right
                for (solve, rounds) in [(&pictures.hatched, 6..41), (&pictures.solid, 1..13)] {
                    for sheet in &solve.sheets {
                        for cell in (0..solve.nx * solve.ny).filter(|&cell| sheet.copper[cell] > 0.99) {
                            let target = if sheet.place == SheetPlace::Traces { solve.target_v[cell] } else { 0.0 };
                            assert!((sheet.voltage[cell] - target).abs() < 5e-3, "{} V, not {target}", sheet.voltage[cell]);
                        }
                    }
                    for took in [solve.charge_rounds, solve.current_rounds] {
                        assert!(rounds.contains(&took), "{took} rounds, not {rounds:?}");
                    }
                }
                // No charge in the openings
                let plane = pictures.hatched.sheet(SheetPlace::PlaneBelow).unwrap();
                let open = (0..plane.copper.len()).filter(|&cell| plane.copper[cell] == 0.0);
                let most = plane.charge.iter().fold(0.0_f32, |most, charge| most.max(charge.abs()));
                assert!(open.clone().count() > 100);
                for cell in open {
                    assert!(plane.charge[cell].abs() < 0.3 * most);
                }
            }
        }
    }

    #[test]
    fn the_planes_carry_what_the_trace_does() {
        for layers in [vec![hatch(), CORE, PlanarLayer::Strips], vec![hatch(), CORE, PlanarLayer::Strips, CORE, PlanarLayer::SolidPlane]] {
            let pictures = solve(&line(layers, &SINGLE));
            for solve in [&pictures.hatched, &pictures.solid] {
                let [cell_x, cell_y] = solve.cell_m();
                let charge = |sheet: &SheetPicture| {
                    sheet.charge.iter().map(|&charge| f64::from(charge)).sum::<f64>() * cell_x * cell_y / solve.period_m
                };
                let trace = solve.sheet(SheetPlace::Traces).unwrap();
                assert!((charge(trace) / solve.capacitance - 1.0).abs() < 1e-5);
                let all: f64 = solve.sheets.iter().map(charge).sum();
                assert!(all.abs() < 0.01 * charge(trace), "{all}");

                // 1 A from one side of each sheet to the other, and as much back
                let amps = |sheet: &SheetPicture| {
                    let stream = &sheet.stream;
                    f64::from(stream[solve.ny - 1] - stream[0])
                };
                assert!((amps(trace) - 1.0).abs() < 1e-3, "{}", amps(trace));
                let all: f64 = solve.sheets.iter().map(amps).sum();
                assert!(all.abs() < 0.02, "{all}");
                // Hardly any field goes through copper: a cell at an edge is partly outside
                for sheet in &solve.sheets {
                    let flux = &sheet.flux;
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
        let pictures = solve(&line(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE));
        for (solve, winds) in [(&pictures.hatched, true), (&pictures.solid, false)] {
            let plane = solve.sheet(SheetPlace::PlaneBelow).unwrap();
            // Each of the ten goes all the way along, in one piece
            let lines = solve.stream_lines(plane, 0.1);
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
            let current = solve.current(trace);
            let across: f64 = current[..solve.ny].iter().map(|&current| f64::from(current)).sum::<f64>() * solve.cell_m()[1];
            assert!((across - 1.0).abs() < 0.05, "{across}");
        }
    }

    #[test]
    fn a_place_finds_its_cell() {
        let pictures = solve(&line(vec![hatch(), CORE, PlanarLayer::Strips], &SINGLE));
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
