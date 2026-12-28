//! The current on the sheets of a period: [`Circuit`], and [`Currents`] for what is solved.

use rf_math::MU_0_SI;

use crate::{
    grid::{Copper, NO_OPENING},
    layers::{Between, Matrix, inverse},
    line::{PlanarLine, Sheets},
    solve::{Apply, Convolver, Kernel, TOLERANCE, dot, signals, solve_linear},
};

/// See `CHARGE_AT_EDGES`.
const CURRENT_AT_EDGES: f64 = 0.55;
/// The residual for [`Circuit::loop_inductance`]. That is one number, whose error is about the square of this.
const LOOP_TOLERANCE: f64 = 5e-3;

/// Copper that carries a current of its own along the line.
#[derive(Clone, Copy, PartialEq)]
enum Conductor {
    /// A strip, by where its middle is across the line (metres). Floods on both sides are one, at the edge.
    Strip(f64),
    /// A plane, by its place among all sheets from the bottom up, with the solid ones.
    Plane(usize),
}

/// The currents for some amperes on each conductor, and back on a plane.
struct Pattern {
    /// The stream function where it can't choose: in openings and gaps, without what is the same all over a sheet.
    fixed: Vec<f64>,
    /// The current of each sheet, with the solid ones (A).
    net: Vec<f64>,
}

/// The field of a [`Pattern`] where the current flows as it likes on all copper.
pub(crate) struct Flow {
    /// The magnetic field through each sheet with unknowns, one after the other (A/m).
    pub through: Vec<f64>,
    /// The current of each sheet, with the solid ones (A).
    pub net: Vec<f64>,
}

/// Which copper carries current, and how that makes flux.
pub(crate) struct Circuit<'a> {
    sheets: &'a Sheets,
    pub vacuum: Between,
    /// The field through the sheets for a stream function on them, and back.
    through_of: Kernel,
    pub stream_of: Kernel,
    /// How many solid planes are below the first sheet with unknowns.
    pub first: usize,
    /// How many sheets there are with the solid planes, and how far each is from the next (metres).
    all: usize,
    distances: Vec<f64>,
    /// The plane on which all current goes back that no other conductor carries.
    back: usize,
    /// The traces come first.
    conductors: Vec<Conductor>,
    traces: usize,
}

/// The currents of a [`Circuit`] while all other copper shares the return current of the traces as it likes.
pub(crate) struct Currents {
    /// For 1 A on each conductor.
    flows: Vec<Flow>,
    /// Of each conductor with each other (H/m). Each ground is eliminated from the rows before its own.
    energies: Vec<Vec<f64>>,
    traces: usize,
}

impl<'a> Circuit<'a> {
    pub fn new(line: &PlanarLine, sheets: &'a Sheets, convolver: &Convolver) -> Result<Self, String> {
        let count = sheets.hatches.len();
        let vacuum = sheets.between.in_vacuum();
        // Flux through each sheet follows the same law as potential, and the stream function is as charge to it
        let [stream_of, through_of] = convolver.kernels(|k| {
            if k == 0.0 {
                return [Matrix::default(); 2];
            }
            let matrix = vacuum.admittance(k);
            let scaled = |matrix: Matrix, by: f64| matrix.map(|row| row.map(|entry| by * entry));
            [scaled(matrix, 1.0 / (k * k)), scaled(inverse(matrix, count), k * k)]
        });

        // All sheets from the bottom up, with the solid planes at the outside
        let first = usize::from(vacuum.outside[0].1);
        let all = first + count + usize::from(vacuum.outside[1].1);
        let below = vacuum.outside[0].1.then_some(&vacuum.outside[0].0);
        let above = vacuum.outside[1].1.then_some(&vacuum.outside[1].0);
        let distances = below
            .into_iter()
            .chain(&vacuum.inside)
            .chain(above)
            .map(|slabs| slabs.iter().map(|slab| slab.0).sum())
            .collect();
        // The current goes back on a solid plane if there is one, as that has no unknowns
        let planes = (0..all).filter(|&sheet| sheet != first + sheets.strips);
        let is_solid = |sheet: &usize| *sheet < first || *sheet >= first + count;
        let back = planes.clone().find(is_solid).or_else(|| planes.clone().next()).ok_or("the line has no plane")?;
        let mut conductors: Vec<Conductor> = Vec::new();
        let of_strip = |i: usize| {
            let strip = line.strips[i];
            let edge = -0.5 * convolver.grid.width_m;
            Conductor::Strip(if strip.is_flood() { edge } else { 0.5 * (strip.y_m[0] + strip.y_m[1]) })
        };
        let signals = signals(line);
        let guards = (0..line.strips.len()).filter(|&i| !line.strips[i].is_signal);
        for conductor in signals.iter().copied().chain(guards).map(of_strip) {
            if !conductors.contains(&conductor) {
                conductors.push(conductor);
            }
        }
        conductors.extend(planes.filter(|&sheet| sheet != back).map(Conductor::Plane));
        let traces = signals.len();
        Ok(Self { sheets, vacuum, through_of, stream_of, first, all, distances, back, conductors, traces })
    }

    fn is_solid(&self, sheet: usize) -> bool {
        sheet < self.first || sheet >= self.first + self.sheets.hatches.len()
    }

    /// `amps` are those of each conductor.
    fn pattern(&self, convolver: &Convolver, copper: &[Copper], amps: &[f64]) -> Pattern {
        let grid = convolver.grid;
        let cells = grid.cells();
        let mut pattern = Pattern { fixed: vec![0.0; copper.len() * cells], net: vec![0.0; self.all] };
        let add_plane = |pattern: &mut Pattern, sheet: usize, amps: f64| {
            pattern.net[sheet] += amps;
            if self.is_solid(sheet) {
                return;
            }
            // As much of the current as would flow where the opening is has to go around it
            let sheet = sheet - self.first;
            for (i, from_middle) in copper[sheet].from_middle_m.iter().enumerate() {
                if copper[sheet].opening[i] != NO_OPENING {
                    pattern.fixed[sheet * cells + i] -= amps * from_middle / grid.width_m;
                }
            }
        };
        for (conductor, &amps) in self.conductors.iter().zip(amps) {
            add_plane(&mut pattern, self.back, -amps);
            match *conductor {
                Conductor::Plane(sheet) => add_plane(&mut pattern, sheet, amps),
                Conductor::Strip(middle) => {
                    let strips = self.sheets.strips;
                    pattern.net[self.first + strips] += amps;
                    for i in (0..cells).filter(|&i| copper[strips].share[i] < 1.0) {
                        let [_, y] = grid.middle_m(i);
                        let past = f64::from(u8::from(y > middle));
                        pattern.fixed[strips * cells + i] += amps * (past - (y / grid.width_m + 0.5));
                    }
                }
            }
        }
        pattern
    }

    /// The current of a sheet flows along the contours of a stream function, which can be anything on copper and is
    /// constant in each opening. The one with the least energy is right: then no flux goes through copper, nor through
    /// an opening that has copper all round.
    fn flow(
        &self,
        convolver: &mut Convolver,
        copper: &[Copper],
        pattern: &Pattern,
        tolerance: f64,
    ) -> Result<Flow, String> {
        let mut rounds = self.flow_by_round(convolver, copper, pattern, tolerance, false)?;
        rounds.pop().ok_or_else(|| "the solver for hatched planes found no current".to_owned())
    }

    /// After each round of the search, or only after the last one.
    fn flow_by_round(
        &self,
        convolver: &mut Convolver,
        copper: &[Copper],
        pattern: &Pattern,
        tolerance: f64,
        is_each_kept: bool,
    ) -> Result<Vec<Flow>, String> {
        let share: Vec<f64> = copper.iter().flat_map(|sheet| &sheet.share).copied().collect();
        let root: Vec<f64> = share.iter().map(|share| share.sqrt()).collect();
        let resist = CURRENT_AT_EDGES / convolver.grid.side_m();

        // The openings of all sheets, one after the other
        let mut openings = 0;
        let mut opening = Vec::with_capacity(share.len());
        for sheet in copper {
            opening.extend(sheet.opening.iter().map(|&at| (at != NO_OPENING).then(|| openings + at as usize)));
            openings += sheet.openings;
        }
        let mut weight = vec![0.0; openings];
        opening.iter().flatten().for_each(|&at| weight[at] += 1.0);
        weight.iter_mut().for_each(|weight: &mut f64| *weight = 1.0 / weight.max(1.0).sqrt());

        // The unknowns are the cells, by the root of their share, and then the openings
        let stream = |unknowns: &[f64], picture: &mut [f64]| {
            for i in 0..picture.len() {
                let of_opening = opening[i].map_or(0.0, |at| weight[at] * unknowns[picture.len() + at]);
                picture[i] = root[i] * unknowns[i] + of_opening;
            }
        };
        let gather = |picture: &[f64], unknowns: &mut [f64]| {
            unknowns[picture.len()..].fill(0.0);
            for (i, value) in picture.iter().enumerate() {
                unknowns[i] = root[i] * value;
                if let Some(at) = opening[i] {
                    unknowns[picture.len() + at] += weight[at] * value;
                }
            }
        };

        let mut picture = pattern.fixed.clone();
        convolver.apply(&self.through_of, &mut picture);
        let mut rhs = vec![0.0; share.len() + openings];
        gather(&picture, &mut rhs);
        rhs.iter_mut().for_each(|value| *value = -*value);
        let apply = |what, vector: &[f64], product: &mut [f64]| {
            stream(vector, &mut picture);
            let is_matrix = matches!(what, Apply::Matrix);
            convolver.apply(if is_matrix { &self.through_of } else { &self.stream_of }, &mut picture);
            gather(&picture, product);
            let own = if is_matrix { resist } else { 1.0 / resist };
            for i in 0..share.len() {
                product[i] += own * (1.0 - share[i]) * vector[i];
            }
        };
        let mut rounds = Vec::new();
        let last = solve_linear(&rhs, tolerance, apply, |unknowns| {
            if is_each_kept {
                rounds.push(unknowns.to_vec());
            }
        })?;
        if rounds.is_empty() {
            rounds.push(last);
        }
        let flows = rounds.into_iter().map(|unknowns| {
            let mut through = vec![0.0; share.len()];
            stream(&unknowns, &mut through);
            through.iter_mut().zip(&pattern.fixed).for_each(|(at, fixed)| *at += fixed);
            convolver.apply(&self.through_of, &mut through);
            Flow { through, net: pattern.net.clone() }
        });
        Ok(flows.collect())
    }

    /// Twice the energy that two patterns have together (H/m for 1 A each). It is enough to know what the other can't
    /// choose, as the rest has no energy with a solution.
    fn energy(&self, convolver: &Convolver, flow: &Flow, other: &Pattern) -> f64 {
        let grid = convolver.grid;
        let [cell_x, cell_y] = grid.cell_m();
        let upto = |net: &[f64], sheet: usize| net[..=sheet].iter().sum::<f64>();
        let uniform: f64 =
            self.distances.iter().enumerate().map(|(i, m)| m * upto(&flow.net, i) * upto(&other.net, i)).sum();
        MU_0_SI * (dot(&other.fixed, &flow.through) * cell_x * cell_y / grid.period_m + uniform / grid.width_m)
    }

    pub fn solve(&self, convolver: &mut Convolver, copper: &[Copper]) -> Result<Currents, String> {
        scope::scope!("planar::current");
        let count = self.conductors.len();
        let one = |on: usize| (0..count).map(|i| f64::from(u8::from(i == on))).collect::<Vec<f64>>();
        let patterns: Vec<Pattern> = (0..count).map(|i| self.pattern(convolver, copper, &one(i))).collect();
        let mut flows = Vec::with_capacity(count);
        for pattern in &patterns {
            flows.push(self.flow(convolver, copper, pattern, TOLERANCE)?);
        }
        let row = |flow| patterns.iter().map(|other| self.energy(convolver, flow, other)).collect();
        let mut energies: Vec<Vec<f64>> = flows.iter().map(row).collect();
        // The grounds after the traces take the currents with the least energy: one after the other is eliminated
        for ground in (self.traces..count).rev() {
            let own = energies[ground].clone();
            for row in &mut energies[..ground] {
                let factor = row[ground] / own[ground];
                row.iter_mut().zip(&own).for_each(|(entry, own)| *entry -= factor * own);
            }
        }
        Ok(Currents { flows, energies, traces: self.traces })
    }

    /// The field for these amperes on each conductor after each round of the search, and the inductance of the loop that
    /// they make (H/m, times A²). That falls from round to round as the energy does, up to rounding.
    pub fn rounds(
        &self,
        convolver: &mut Convolver,
        copper: &[Copper],
        amps: &[f64],
    ) -> Result<Vec<(Flow, f64)>, String> {
        let pattern = self.pattern(convolver, copper, amps);
        let flows = self.flow_by_round(convolver, copper, &pattern, TOLERANCE, true)?;
        let with_energy = flows.into_iter().map(|flow| {
            let energy = self.energy(convolver, &flow, &pattern);
            (flow, energy)
        });
        Ok(with_energy.collect())
    }

    /// The inductance of the loop that these amperes on each conductor make, on other copper (H/m, times A²).
    pub fn loop_inductance(&self, convolver: &mut Convolver, copper: &[Copper], amps: &[f64]) -> Result<f64, String> {
        let pattern = self.pattern(convolver, copper, amps);
        let flow = self.flow(convolver, copper, &pattern, LOOP_TOLERANCE)?;
        Ok(self.energy(convolver, &flow, &pattern))
    }
}

impl Currents {
    /// Of the traces (H/m).
    pub fn inductance(&self) -> Vec<Vec<f64>> {
        self.energies[..self.traces].iter().map(|row| row[..self.traces].to_vec()).collect()
    }

    /// What each conductor carries for these amperes on the traces.
    pub fn share(&self, traces: &[f64]) -> Vec<f64> {
        let mut amps = traces.to_vec();
        for ground in self.traces..self.energies.len() {
            let own = &self.energies[ground];
            amps.push(-dot(&own[..ground], &amps) / own[ground]);
        }
        amps
    }

    /// The field for these amperes on each conductor.
    pub fn flow(&self, amps: &[f64]) -> Flow {
        let sum = |of: fn(&Flow) -> &[f64]| {
            let mut sum = vec![0.0; of(&self.flows[0]).len()];
            for (flow, amps) in self.flows.iter().zip(amps) {
                sum.iter_mut().zip(of(flow)).for_each(|(sum, value)| *sum += amps * value);
            }
            sum
        };
        Flow { through: sum(|flow| &flow.through), net: sum(|flow| &flow.net) }
    }
}
