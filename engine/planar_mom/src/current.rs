//! The current on the sheets of a period: [`Circuit`], and [`Currents`] for what is solved.

use rf_math::MU_0_SI;
use serde::{Deserialize, Serialize};

use crate::{
    grid::{Copper, Grid, NO_OPENING},
    layers::{Between, Matrix, inverse},
    line::{PlanarLine, Sheets},
    solve::{
        Apply, CURRENT_GROWS, Convolver, Kernel, NUMBER_TOLERANCE, Solution, TOLERANCE, copper_of, dot, is_mirrored,
        mirrored, signals, solve_linear,
    },
};

/// See `CHARGE_AT_EDGES`.
const CURRENT_AT_EDGES: f64 = 0.55;
/// What a cell weighs in the preconditioner if it is only partly copper, and by how much to multiply one over the
/// resistance of its rest. The solution is the same with any. These were found by counting rounds: up to 40 % fewer
/// than with 1 and 1, and close to the best for `line_hatched/thin_pair_guards` and all of `line_hatched/presets`.
const EDGES_WEIGH: f64 = 0.5;
const REST_WEIGHS: f64 = 3.0;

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

/// What can be chosen of the stream function on some copper: a number for each cell, times the root of how much of it is
/// copper, and one for each opening.
struct Unknowns {
    /// By [`Apply::index`], as all arrays of two here. The second has less at the edges of the copper.
    root: [Vec<f64>; 2],
    /// What the rest of each cell resists, and about one over that.
    rest: [Vec<f64>; 2],
    /// The cells that are in an opening, with its place among those of all sheets.
    open: Vec<(u32, u32)>,
    /// Of each opening: one over the root of its cells.
    weight: Vec<f64>,
}

impl Unknowns {
    fn new(grid: &Grid, copper: &[Copper]) -> Self {
        let share = || copper.iter().flat_map(|sheet| &sheet.share);
        let resist = CURRENT_AT_EDGES / grid.side_m();
        let mut open = Vec::new();
        let mut weight = Vec::new();
        for (sheet, copper) in copper.iter().enumerate() {
            let [first_cell, first_opening] = [sheet * grid.cells(), weight.len()];
            weight.resize(first_opening + copper.openings, 0.0);
            for (cell, &at) in copper.opening.iter().enumerate().filter(|(_, at)| **at != NO_OPENING) {
                let at = first_opening + at as usize;
                weight[at] += 1.0;
                open.push(((first_cell + cell) as u32, at as u32));
            }
        }
        weight.iter_mut().for_each(|weight: &mut f64| *weight = 1.0 / weight.max(1.0).sqrt());
        Self {
            root: [1.0, EDGES_WEIGH].map(|edge| {
                share().map(|&share| if share < 1.0 { edge * share.sqrt() } else { 1.0 }).collect()
            }),
            rest: [resist, REST_WEIGHS / resist].map(|resist| share().map(|share| (1.0 - share) * resist).collect()),
            open,
            weight,
        }
    }

    /// How many of them are cells. The openings follow.
    fn cells(&self) -> usize {
        self.root[0].len()
    }

    fn len(&self) -> usize {
        self.cells() + self.weight.len()
    }

    /// The stream function on all sheets.
    fn stream(&self, what: Apply, unknowns: &[f64], picture: &mut [f64]) {
        let (on_cells, on_openings) = unknowns.split_at(self.cells());
        picture.iter_mut().zip(on_cells.iter().zip(&self.root[what.index()])).for_each(|(at, (value, root))| *at = root * value);
        for &(cell, at) in &self.open {
            picture[cell as usize] += self.weight[at as usize] * on_openings[at as usize];
        }
    }

    /// The other way: how much a picture on all sheets pulls at each unknown.
    fn gather(&self, what: Apply, picture: &[f64], unknowns: &mut [f64]) {
        let (on_cells, on_openings) = unknowns.split_at_mut(self.cells());
        on_cells.iter_mut().zip(picture.iter().zip(&self.root[what.index()])).for_each(|(value, (at, root))| *value = root * at);
        on_openings.fill(0.0);
        for &(cell, at) in &self.open {
            on_openings[at as usize] += picture[cell as usize];
        }
        on_openings.iter_mut().zip(&self.weight).for_each(|(value, weight)| *value *= weight);
    }

    fn opening_of_cells(&self) -> Vec<Option<usize>> {
        let mut opening_of = vec![None; self.cells()];
        self.open.iter().for_each(|&(cell, at)| opening_of[cell as usize] = Some(at as usize));
        opening_of
    }

    /// `values` for the conductor on the other side of the line, if all copper is the same there.
    fn mirrored(&self, grid: &Grid, values: &[f64]) -> Vec<f64> {
        let cells = self.cells();
        let mut unknowns = mirrored(grid, &values[..cells], -1.0);
        unknowns.resize(self.len(), 0.0);
        let opening_of = self.opening_of_cells();
        for &(cell, at) in &self.open {
            let cell = cell as usize;
            let on_sheet = cell % grid.cells();
            if let Some(other) = opening_of[cell - on_sheet + grid.across_the_line(on_sheet)] {
                unknowns[cells + at as usize] = -values[cells + other];
            }
        }
        unknowns
    }

    /// Unknowns that were found for `other` copper, which has its edges somewhere else, as a guess for this one.
    fn guess(&self, other: &Self, unknowns: &[f64]) -> Vec<f64> {
        let cells = self.cells();
        let opening_of = other.opening_of_cells();
        let mut guess = unknowns[..cells].to_vec();
        guess.resize(self.len(), 0.0);
        for &(cell, at) in &self.open {
            if let Some(before) = opening_of[cell as usize] {
                guess[cells + at as usize] = unknowns[cells + before] * other.weight[before] / self.weight[at as usize];
            }
        }
        guess
    }
}

/// The field of a [`Pattern`] where the current flows as it likes on all copper.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct Flow {
    /// The magnetic field through each sheet with unknowns, one after the other (A/m).
    pub through: Vec<f64>,
    /// The current of each sheet, with the solid ones (A).
    pub net: Vec<f64>,
}

/// Which copper carries current, and how that makes flux.
pub(crate) struct Circuit<'a> {
    sheets: &'a Sheets,
    pub copper: Vec<Copper>,
    unknowns: Unknowns,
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

/// What was found for a [`Pattern`].
#[derive(Clone)]
struct Found {
    flow: Flow,
    unknowns: Vec<f64>,
}

/// Some of the conductors of a [`Circuit`]. What each one does is solved on its own, so these are two parts of the work.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) enum Carriers {
    Traces,
    /// The other copper, which shares the return current of the traces as it likes.
    Grounds,
}

/// What is solved for some [`Carriers`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct PartOfCurrents {
    /// Of each of them with each conductor (H/m). Each ground is eliminated from the rows before its own.
    energies: Vec<Vec<f64>>,
    /// As in [`Currents`], for these conductors only.
    modes: Vec<CurrentsOfMode>,
}

/// The currents of a [`Circuit`] for some amperes on the traces.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct CurrentsOfMode {
    /// What each conductor carries.
    pub amps: Vec<f64>,
    pub flow: Flow,
    pub unknowns: Vec<f64>,
}

#[derive(Clone, Debug)]
pub(crate) struct Currents {
    /// Of the traces with each other, whatever they carry (H/m).
    pub inductance: Vec<Vec<f64>>,
    /// For each of the modes that were asked for.
    pub modes: Vec<CurrentsOfMode>,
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
        let copper = copper_of(line, sheets, &convolver.grid, |_| CURRENT_GROWS);
        let unknowns = Unknowns::new(&convolver.grid, &copper);
        Ok(Self { sheets, copper, unknowns, vacuum, through_of, stream_of, first, all, distances, back, conductors, traces })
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
    ///
    /// The search starts from `guess`, and `watch` gets the unknowns after each round.
    fn find(
        &self,
        convolver: &mut Convolver,
        unknowns: &Unknowns,
        pattern: &Pattern,
        guess: Option<Vec<f64>>,
        tolerance: f64,
        watch: impl FnMut(&[f64]),
    ) -> Result<Solution, String> {
        let mut picture = pattern.fixed.clone();
        convolver.apply(&self.through_of, &mut picture);
        let mut rhs = vec![0.0; unknowns.len()];
        unknowns.gather(Apply::Matrix, &picture, &mut rhs);
        rhs.iter_mut().for_each(|value| *value = -*value);
        let kernels = [&self.through_of, &self.stream_of];
        let apply = |what: Apply, vector: &[f64], product: &mut [f64]| {
            unknowns.stream(what, vector, &mut picture);
            convolver.apply(kernels[what.index()], &mut picture);
            unknowns.gather(what, &picture, product);
            let own = unknowns.rest[what.index()].iter().zip(vector);
            product.iter_mut().zip(own).for_each(|(product, (rest, value))| *product += rest * value);
        };
        solve_linear(&rhs, guess, tolerance, apply, watch)
    }

    fn flow(&self, convolver: &mut Convolver, unknowns: &Unknowns, pattern: &Pattern, values: &[f64]) -> Flow {
        let mut through = vec![0.0; pattern.fixed.len()];
        unknowns.stream(Apply::Matrix, values, &mut through);
        through.iter_mut().zip(&pattern.fixed).for_each(|(at, fixed)| *at += fixed);
        convolver.apply(&self.through_of, &mut through);
        Flow { through, net: pattern.net.clone() }
    }

    /// Twice the energy that two patterns have together (H/m for 1 A each). It is enough to know what the other can't
    /// choose, as the rest has no energy with a solution. `missing` is the energy that it still has.
    fn energy(&self, convolver: &Convolver, flow: &Flow, other: &Pattern, missing: f64) -> f64 {
        let grid = convolver.grid;
        let upto = |net: &[f64], sheet: usize| net[..=sheet].iter().sum::<f64>();
        let uniform: f64 =
            self.distances.iter().enumerate().map(|(i, m)| m * upto(&flow.net, i) * upto(&other.net, i)).sum();
        MU_0_SI * ((dot(&other.fixed, &flow.through) - missing) * grid.sum_to_per_metre() + uniform / grid.width_m)
    }

    /// The currents for the amperes on each trace, which each of the `modes` has.
    pub fn solve(&self, convolver: &mut Convolver, modes: &[Vec<f64>]) -> Result<Currents, String> {
        let of_traces = self.solve_part(convolver, Carriers::Traces, modes)?;
        Ok(of_traces.with_grounds(self.solve_part(convolver, Carriers::Grounds, modes)?))
    }

    /// One of the two parts of [`Self::solve`], in any order.
    pub fn solve_part(
        &self,
        convolver: &mut Convolver,
        carriers: Carriers,
        modes: &[Vec<f64>],
    ) -> Result<PartOfCurrents, String> {
        scope::scope!("planar::current");
        let Self { copper, unknowns, .. } = self;
        let count = self.conductors.len();
        let (first, last) = match carriers {
            Carriers::Traces => (0, self.traces),
            Carriers::Grounds => (self.traces, count),
        };
        let one = |on: usize| (0..count).map(|i| f64::from(u8::from(i == on))).collect::<Vec<f64>>();
        let patterns: Vec<Pattern> = (0..count).map(|i| self.pattern(convolver, copper, &one(i))).collect();
        let grid = convolver.grid;
        let own = &patterns[first..last];
        let mut found: Vec<Found> = Vec::with_capacity(own.len());
        let is_symmetric = is_mirrored(&grid, &unknowns.root[0], &unknowns.root[0], 1.0);
        for pattern in own {
            // The other trace of a pair, and the other guard, often have the same current, seen from the other side
            let is_mirror = |other: &&Pattern| pattern.net == other.net && is_mirrored(&grid, &pattern.fixed, &other.fixed, -1.0);
            let same = own.iter().zip(&found).find(|(other, _)| is_symmetric && is_mirror(other));
            found.push(match same {
                Some((_, Found { flow, unknowns: values })) => {
                    let flow = Flow { through: mirrored(&grid, &flow.through, -1.0), net: flow.net.clone() };
                    Found { flow, unknowns: unknowns.mirrored(&grid, values) }
                }
                None => {
                    let values = self.find(convolver, unknowns, pattern, None, TOLERANCE, |_| ())?.x;
                    Found { flow: self.flow(convolver, unknowns, pattern, &values), unknowns: values }
                }
            });
        }
        let row = |found: &Found| patterns.iter().map(|other| self.energy(convolver, &found.flow, other, 0.0)).collect();
        let mut energies: Vec<Vec<f64>> = found.iter().map(row).collect();
        if let Carriers::Grounds = carriers {
            for ground in (1..energies.len()).rev() {
                let (before, own) = energies.split_at_mut(ground);
                before.iter_mut().for_each(|row| eliminate(row, &own[0], first + ground));
            }
        }
        let of_mode = |traces: &Vec<f64>| {
            let mut amps = traces.clone();
            if let Carriers::Grounds = carriers {
                for own in &energies {
                    let ground = amps.len();
                    amps.push(-dot(&own[..ground], &amps) / own[ground]);
                }
                amps = amps.split_off(first);
            }
            let sum = |of: fn(&Found) -> &[f64]| {
                let mut sum = Vec::new();
                for (found, amps) in found.iter().zip(&amps) {
                    sum.resize(of(found).len(), 0.0);
                    add(&mut sum, *amps, of(found));
                }
                sum
            };
            let flow = Flow { through: sum(|found| &found.flow.through), net: sum(|found| &found.flow.net) };
            CurrentsOfMode { flow, unknowns: sum(|found| &found.unknowns), amps }
        };
        let modes = modes.iter().map(of_mode).collect();
        Ok(PartOfCurrents { energies, modes })
    }

    /// The field for these amperes on each conductor after each round of the search, and the inductance of the loop that
    /// they make (H/m, times A²). That falls from round to round as the energy does, up to rounding.
    pub fn rounds(
        &self,
        convolver: &mut Convolver,
        amps: &[f64],
    ) -> Result<Vec<(Flow, f64)>, String> {
        let pattern = self.pattern(convolver, &self.copper, amps);
        let unknowns = &self.unknowns;
        let mut rounds = Vec::new();
        self.find(convolver, unknowns, &pattern, None, TOLERANCE, |values| rounds.push(values.to_vec()))?;
        let with_energy = rounds.into_iter().map(|values| {
            let flow = self.flow(convolver, unknowns, &pattern, &values);
            let energy = self.energy(convolver, &flow, &pattern, 0.0);
            (flow, energy)
        });
        Ok(with_energy.collect())
    }

    /// The inductance of the loop that the amperes of `currents` make on `copper`, whose edges are not far from where
    /// they are for `currents` (H/m, times A²). And that with the loop of the `mirrored_amps`, if there are any: then all
    /// copper is its own mirror image.
    pub fn energies_with(
        &self,
        convolver: &mut Convolver,
        copper: &[Copper],
        currents: &CurrentsOfMode,
        mirrored_amps: &[f64],
    ) -> Result<[f64; 2], String> {
        let pattern = self.pattern(convolver, copper, &currents.amps);
        let unknowns = Unknowns::new(&convolver.grid, copper);
        let guess = unknowns.guess(&self.unknowns, &currents.unknowns);
        let found = self.find(convolver, &unknowns, &pattern, Some(guess), NUMBER_TOLERANCE, |_| ())?;
        let flow = self.flow(convolver, &unknowns, &pattern, &found.x);
        let own = self.energy(convolver, &flow, &pattern, found.missing());
        if mirrored_amps.is_empty() {
            return Ok([own, 0.0]);
        }
        let grid = convolver.grid;
        let missing = found.missing_across(|values| unknowns.mirrored(&grid, values));
        Ok([own, self.energy(convolver, &flow, &self.pattern(convolver, copper, mirrored_amps), missing)])
    }
}

/// Takes `ground` out of a row of energies, as it takes the current with the least energy.
fn eliminate(row: &mut [f64], own: &[f64], ground: usize) {
    let factor = row[ground] / own[ground];
    add(row, -factor, own);
}

fn add(sum: &mut [f64], times: f64, values: &[f64]) {
    sum.iter_mut().zip(values).for_each(|(sum, value)| *sum += times * value);
}

impl PartOfCurrents {
    /// The whole, from what is solved for the traces and for the grounds, with the same modes.
    pub fn with_grounds(self, grounds: Self) -> Currents {
        let Self { mut energies, mut modes } = self;
        let traces = energies.len();
        for (i, own) in grounds.energies.iter().enumerate().rev() {
            energies.iter_mut().for_each(|row| eliminate(row, own, traces + i));
        }
        energies.iter_mut().for_each(|row| row.truncate(traces));
        // They already have their amperes
        for (mode, grounds) in modes.iter_mut().zip(grounds.modes) {
            add(&mut mode.flow.through, 1.0, &grounds.flow.through);
            add(&mut mode.flow.net, 1.0, &grounds.flow.net);
            add(&mut mode.unknowns, 1.0, &grounds.unknowns);
            mode.amps.extend(grounds.amps);
        }
        Currents { inductance: energies, modes }
    }
}
