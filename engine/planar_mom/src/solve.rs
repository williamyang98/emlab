//! What the charge and the current on the sheets of a period share, and the charge. The current is in [`crate::current`].
//!
//! Both are solved the same way. The unknowns are on the cells with copper, and what they make on all others is a
//! product with [`Kernel`] in the spectrum. So no matrix is stored, and conjugate gradients needs 10 to 30 steps, as the
//! inverse of the kernel is known too.
//!
//! @design(solver/planar_mom#the-charge)

use rf_math::EPSILON_0_SI;
use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::{
    current::Circuit,
    fft::HalfFft,
    grid::{Copper, Grid},
    layers::{MAX_SHEETS, Matrix, inverse},
    line::{PlanarLine, PlanarMatrices, Sheets, Strip},
    pictures::{Found, PlanarSolve, pictures},
    surface::{OnSurface, has_loss, modes, of_charge, of_current, surface_parts},
};

/// Cells that are only partly copper resist charge and current, so that the result changes smoothly with the sizes.
/// With this and `CURRENT_AT_EDGES`, the edge of a strip is always the same part of a cell off, wherever it is in the
/// cell...
const CHARGE_AT_EDGES: f64 = 0.85;
/// ... namely this one, which is taken off the copper beforehand.
pub(crate) const CHARGE_GROWS: f64 = 0.19;
pub(crate) const CURRENT_GROWS: f64 = -0.195;

/// Relative residual to stop at. The results are energies, whose error is about the square of it.
pub(crate) const TOLERANCE: f64 = 1e-4;
/// If only energies are asked for, with [`Solution::missing`].
pub(crate) const NUMBER_TOLERANCE: f64 = 2e-3;
const MAX_STEPS: usize = 400;

/// What a pattern on each sheet makes on each other, by its spectrum: for each pair of sheets `a <= b`.
pub(crate) struct Kernel(Vec<Vec<f64>>);

impl Kernel {
    /// Written out for each number of sheets, as this runs twice in each round.
    pub fn apply(&self, spectra: &mut [Vec<Complex64>]) {
        match (spectra, self.0.as_slice()) {
            ([a], [aa]) => a.iter_mut().zip(aa).for_each(|(a, aa)| *a *= aa),
            ([a, b], [aa, ab, bb]) => {
                for (((a, b), aa), (ab, bb)) in a.iter_mut().zip(b).zip(aa).zip(ab.iter().zip(bb)) {
                    (*a, *b) = (*a * aa + *b * ab, *a * ab + *b * bb);
                }
            }
            ([a, b, c], [aa, ab, ac, bb, bc, cc]) => {
                let factors = aa.iter().zip(ab).zip(ac).zip(bb.iter().zip(bc).zip(cc));
                for (((a, b), c), (((aa, ab), ac), ((bb, bc), cc))) in a.iter_mut().zip(b).zip(c).zip(factors) {
                    (*a, *b, *c) = (*a * aa + *b * ab + *c * ac, *a * ab + *b * bb + *c * bc, *a * ac + *b * bc + *c * cc);
                }
            }
            (spectra, _) => unreachable!("there are 1 to {MAX_SHEETS} sheets, not {}", spectra.len()),
        }
    }
}

/// Applies kernels to all sheets.
pub(crate) struct Convolver {
    pub grid: Grid,
    sheets: usize,
    fft: HalfFft,
    spectra: Vec<Vec<Complex64>>,
}

impl Convolver {
    pub fn new(grid: Grid, sheets: usize) -> Self {
        let fft = HalfFft::new(grid.nx, grid.ny);
        let spectra = vec![vec![Complex64::ZERO; fft.spectrum_len()]; sheets];
        Self { grid, sheets, fft, spectra }
    }

    /// Two kernels at once, as one is the inverse of the other.
    pub fn kernels(&self, at: impl Fn(f64) -> [Matrix; 2]) -> [Kernel; 2] {
        let pairs = self.sheets * (self.sheets + 1) / 2;
        let mut kernels = [0, 1].map(|_| Kernel(vec![Vec::with_capacity(self.fft.spectrum_len()); pairs]));
        for i in 0..self.fft.spectrum_len() {
            for (kernel, matrix) in kernels.iter_mut().zip(at(self.wave(i))) {
                let entries = (0..self.sheets).flat_map(|a| (a..self.sheets).map(move |b| matrix[a][b]));
                kernel.0.iter_mut().zip(entries).for_each(|(kernel, entry)| kernel.push(entry));
            }
        }
        kernels
    }

    /// The wave number of a place in a spectrum (rad/m).
    fn wave(&self, i: usize) -> f64 {
        let Grid { nx, half_period_m, width_m, .. } = self.grid;
        let (kx, ky) = (i % nx, i / nx);
        std::f64::consts::PI * (kx as f64 / half_period_m).hypot(2.0 * ky as f64 / width_m)
    }

    /// Of each sheet. `pictures` has those of all sheets, one after the other.
    pub fn spectra_of(&mut self, pictures: &[f64]) -> Vec<Vec<Complex64>> {
        for (picture, spectrum) in pictures.chunks(self.grid.cells()).zip(&mut self.spectra) {
            self.fft.forward(picture, spectrum);
        }
        self.spectra.clone()
    }

    /// The picture whose spectrum is `at` each place and wave number.
    pub fn inverse_of(&mut self, picture: &mut [f64], at: impl Fn(usize, f64) -> Complex64) {
        let mut spectrum: Vec<Complex64> = (0..self.fft.spectrum_len()).map(|i| at(i, self.wave(i))).collect();
        self.fft.inverse(&mut spectrum, picture);
    }

    /// `pictures` has those of all sheets, one after the other.
    pub fn apply(&mut self, kernel: &Kernel, pictures: &mut [f64]) {
        let cells = self.grid.cells();
        for (picture, spectrum) in pictures.chunks(cells).zip(&mut self.spectra) {
            self.fft.forward(picture, spectrum);
        }
        kernel.apply(&mut self.spectra);
        for (picture, spectrum) in pictures.chunks_mut(cells).zip(&mut self.spectra) {
            self.fft.inverse(spectrum, picture);
        }
    }
}

/// Has eight sums, as the compiler can't add in another order by itself.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a, rest_a), (b, rest_b)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sums = [0.0; 8];
    for (a, b) in a.iter().zip(b) {
        for i in 0..8 {
            sums[i] += a[i] * b[i];
        }
    }
    sums.iter().sum::<f64>() + rest_a.iter().zip(rest_b).map(|(a, b)| a * b).sum::<f64>()
}

/// Whether `values` on one side of the line are `sign` times those `of` the other side, on all sheets.
pub(crate) fn is_mirrored(grid: &Grid, values: &[f64], of: &[f64], sign: f64) -> bool {
    let cells = grid.cells();
    (0..values.len()).all(|i| (values[i] - sign * of[i - i % cells + grid.across_the_line(i % cells)]).abs() < 1e-9)
}

/// The same on the other side of the line, on all sheets.
pub(crate) fn mirrored(grid: &Grid, values: &[f64], sign: f64) -> Vec<f64> {
    values.chunks(grid.ny).flat_map(|row| row.iter().rev().map(move |value| sign * value)).collect()
}

#[derive(Clone, Copy)]
pub(crate) enum Apply {
    Matrix,
    /// About its inverse.
    Preconditioner,
}

impl Apply {
    /// Which of the two arrays that each kind of unknowns has for this.
    pub fn index(self) -> usize {
        match self {
            Self::Matrix => 0,
            Self::Preconditioner => 1,
        }
    }
}

pub(crate) struct Solution {
    pub x: Vec<f64>,
    /// How many it took.
    pub rounds: usize,
    residual: Vec<f64>,
    /// About what the residual still changes.
    better: Vec<f64>,
}

impl Solution {
    /// About how much is still missing from `x · rhs`.
    pub fn missing(&self) -> f64 {
        self.missing_from(&self.x, &self.residual)
    }

    /// The same for the right side of a mirror image, with this solution seen in the mirror.
    pub fn missing_across(&self, mirrored: impl Fn(&[f64]) -> Vec<f64>) -> f64 {
        self.missing_from(&mirrored(&self.x), &mirrored(&self.residual))
    }

    /// The first part leaves out the product of both residuals, which the second is about.
    fn missing_from(&self, x: &[f64], residual: &[f64]) -> f64 {
        dot(x, &self.residual) + dot(residual, &self.better)
    }
}

/// Conjugate gradients, up to a relative residual. They start from `guess`, or from 0. `apply` takes a vector and
/// writes the product.
///
/// @design(solver/planar_mom#the-search-for-the-solution)
pub(crate) fn solve_linear(
    rhs: &[f64],
    guess: Option<Vec<f64>>,
    tolerance: f64,
    mut apply: impl FnMut(Apply, &[f64], &mut [f64]),
) -> Result<Solution, String> {
    let mut residual = rhs.to_vec();
    let (mut better, mut product) = (vec![0.0; rhs.len()], vec![0.0; rhs.len()]);
    let mut x = guess.unwrap_or_default();
    if x.is_empty() {
        x.resize(rhs.len(), 0.0);
    } else {
        apply(Apply::Matrix, &x, &mut product);
        residual.iter_mut().zip(&product).for_each(|(residual, product)| *residual -= product);
    }
    apply(Apply::Preconditioner, &residual, &mut better);
    let mut direction = better.clone();
    let mut size = dot(&residual, &better);
    let goal = tolerance * tolerance * dot(rhs, rhs);
    for rounds in 0..MAX_STEPS {
        if dot(&residual, &residual) <= goal {
            return Ok(Solution { x, residual, better, rounds });
        }
        apply(Apply::Matrix, &direction, &mut product);
        let step = size / dot(&direction, &product);
        x.iter_mut().zip(&direction).for_each(|(x, direction)| *x += step * direction);
        residual.iter_mut().zip(&product).for_each(|(residual, product)| *residual -= step * product);
        apply(Apply::Preconditioner, &residual, &mut better);
        let next = dot(&residual, &better);
        let keep = next / size;
        size = next;
        direction.iter_mut().zip(&better).for_each(|(direction, better)| *direction = better + keep * *direction);
    }
    Err("the solver for hatched planes didn't converge".to_owned())
}

/// The copper of each sheet, where it is wider by `grow` cells on every side.
pub(crate) fn copper_of(line: &PlanarLine, sheets: &Sheets, grid: &Grid, grow: impl Fn(usize) -> f64) -> Vec<Copper> {
    let of = |(sheet, hatch): (usize, &Option<_>)| match hatch {
        Some(hatch) => Copper::of_hatch(hatch, &line.plane_strips_m, grid, grow(sheet)),
        None => Copper::of_strips(line, grid, grow(sheet)),
    };
    sheets.hatches.iter().enumerate().map(of).collect()
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Solved {
    /// Of the flat sheets.
    pub matrices: PlanarMatrices,
    /// What the surface of the copper says for the charge and for the currents, in each of the [`modes`].
    pub on_surface: [[OnSurface; 2]; 2],
    /// Whether it says what is lost too.
    pub has_loss: bool,
    /// For each of the [`modes`].
    pub pictures: Vec<PlanarSolve>,
}

impl Solved {
    /// The capacitance (F/m) and the inductance (H/m) of one of the [`modes`] with thick copper: twice the energy of the
    /// field for its volts and its amperes.
    pub fn of_mode(&self, mode: &[f64], at: usize) -> [f64; 2] {
        let flat = |matrix: &[Vec<f64>]| matrix.iter().zip(mode).map(|(row, drive)| drive * dot(row, mode)).sum::<f64>();
        let [capacitance, inductance] = [&self.matrices.capacitance, &self.matrices.inductance].map(|matrix| flat(matrix));
        let [charge, current] = self.on_surface.map(|modes| modes[at]);
        // Copper takes the field out of a place beside other places, so one over the inductance is what is linear
        [capacitance + charge.change, inductance / (1.0 + current.change / inductance)]
    }

    /// For the currents of a single trace or the odd mode of a pair.
    pub fn squares_per_m(&self) -> Option<f64> {
        self.has_loss.then(|| self.on_surface[1][0].squares_per_m)
    }
}

/// Of the flat sheets only.
pub(crate) fn solve_flat(line: &PlanarLine, sheets: &Sheets, grid: Grid) -> Result<PlanarMatrices, String> {
    let mut convolver = Convolver::new(grid, sheets.hatches.len());
    let charges = Charges::new(sheets, &convolver, &charged_copper(line, sheets, &grid));
    let capacitance = charges.of_modes(line, &mut convolver, &[])?.capacitance;
    let inductance = Circuit::new(line, sheets, &convolver)?.solve(&mut convolver, &[])?.inductance;
    Ok(PlanarMatrices { capacitance, inductance })
}

pub(crate) fn solve(line: &PlanarLine, sheets: &Sheets, grid: Grid) -> Result<Solved, String> {
    let mut convolver = Convolver::new(grid, sheets.hatches.len());
    let modes = modes(line);
    let charges = Charges::new(sheets, &convolver, &charged_copper(line, sheets, &grid));
    let charged = charges.of_modes(line, &mut convolver, &modes)?;
    let circuit = Circuit::new(line, sheets, &convolver)?;
    let currents = circuit.solve(&mut convolver, &modes)?;
    let mut on_surface = [[OnSurface::default(); 2]; 2];
    for part in surface_parts(line, sheets) {
        let of_charge = of_charge(part, line, sheets, &charges, &mut convolver, &part.of_charges(&charged.modes))?;
        let of_current = of_current(part, line, sheets, &circuit, &mut convolver, &part.of_currents(&currents.modes))?;
        for mode in 0..2 {
            on_surface[0][mode] += of_charge[mode];
            on_surface[1][mode] += of_current[mode];
        }
    }
    let found = Found::new(charged, currents);
    let pictures = pictures(line, sheets, &charges, &circuit, &mut convolver, &found);
    Ok(Solved { matrices: found.matrices, on_surface, has_loss: has_loss(line, sheets), pictures })
}

/// The copper as the charge needs it.
pub(crate) fn charged_copper(line: &PlanarLine, sheets: &Sheets, grid: &Grid) -> Vec<Copper> {
    copper_of(line, sheets, grid, |_| CHARGE_GROWS)
}

/// The volts on each strip, from those on each trace.
pub(crate) fn volts_of(line: &PlanarLine, traces: &[f64]) -> impl Fn(usize) -> f64 {
    let mut traces = traces.iter();
    let of_strip = |strip: &Strip| if strip.is_signal { traces.next().copied().unwrap_or(0.0) } else { 0.0 };
    let volts: Vec<f64> = line.strips.iter().map(of_strip).collect();
    move |strip| volts[strip]
}

/// The strips that are traces.
pub(crate) fn signals(line: &PlanarLine) -> Vec<usize> {
    (0..line.strips.len()).filter(|&i| line.strips[i].is_signal).collect()
}

/// Where charge can be.
struct Chargeable {
    /// The part of each cell that is copper, of all sheets, and its root.
    share: Vec<f64>,
    root: Vec<f64>,
    /// What the rest of each cell resists, and one over how much that is for a cell without copper.
    rest: [Vec<f64>; 2],
    /// Which strip each cell on the sheet of the strips is on.
    strip: Vec<Option<usize>>,
}

impl Chargeable {
    /// `resist` is of a cell without copper on each sheet.
    fn new(sheets: &Sheets, copper: &[Copper], resist: &[f64]) -> Self {
        let share: Vec<f64> = copper.iter().flat_map(|sheet| &sheet.share).copied().collect();
        let of_cells = |of: fn(f64) -> f64| -> Vec<f64> {
            let sheets = copper.iter().zip(resist);
            sheets.flat_map(|(copper, &resist)| copper.share.iter().map(move |share| (1.0 - share) * of(resist))).collect()
        };
        let rest = [of_cells(|resist| resist), of_cells(|resist| 1.0 / resist)];
        Self { root: share.iter().map(|share| share.sqrt()).collect(), share, rest, strip: copper[sheets.strips].strip.clone() }
    }
}

/// The equations for the charge on all copper.
pub(crate) struct Charges<'a> {
    sheets: &'a Sheets,
    on: Chargeable,
    resist: Vec<f64>,
    /// What potential makes of charge, and back, per `ε0`.
    charge_of: Kernel,
    potential_of: Kernel,
}

/// The charge of a line.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Charged {
    /// Of each trace with each other, with one of them at 1 V and all other copper at 0 (F/m).
    pub capacitance: Vec<Vec<f64>>,
    /// On all sheets for each of the modes that were asked for, per `ε0`.
    pub modes: Vec<Vec<f64>>,
    /// How many it took for a trace, at most.
    pub rounds: usize,
}

impl<'a> Charges<'a> {
    pub fn new(sheets: &'a Sheets, convolver: &Convolver, copper: &[Copper]) -> Self {
        let grid = convolver.grid;
        // Without a solid plane, nothing sets the potential of all copper together. Then a trace of charge on it all does
        let leak = if sheets.between.has_solid_plane() { 0.0 } else { 1e-3 / grid.width_m };
        let count = sheets.hatches.len();
        let [charge_of, potential_of] = convolver.kernels(|k| {
            let mut matrix = sheets.between.admittance(k);
            if k == 0.0 {
                (0..count).for_each(|i| matrix[i][i] += leak);
            }
            [matrix, inverse(matrix, count)]
        });
        let resist: Vec<f64> = (0..count)
            .map(|sheet| 0.5 * CHARGE_AT_EDGES * grid.side_m() / sheets.between.permittivity_at(sheet))
            .collect();
        Self { sheets, on: Chargeable::new(sheets, copper, &resist), resist, charge_of, potential_of }
    }

    /// The charge per `ε0` that puts each strip at its `volts`, and all other copper at 0.
    /// And how many rounds that took.
    pub fn solve(
        &self,
        convolver: &mut Convolver,
        volts: impl Fn(usize) -> f64,
    ) -> Result<(Vec<f64>, usize), String> {
        let rhs = self.pull(&self.on, volts);
        let found = self.find(convolver, &self.on, &rhs, None, TOLERANCE)?;
        let charge = found.x.iter().zip(&self.on.root).map(|(charge, root)| charge * root);
        Ok((charge.collect(), found.rounds))
    }

    /// How much the volts of the strips pull at each unknown.
    fn pull(&self, on: &Chargeable, volts: impl Fn(usize) -> f64) -> Vec<f64> {
        let first = self.sheets.strips * on.strip.len();
        let mut pull = vec![0.0; on.share.len()];
        for (at, strip) in on.strip.iter().enumerate() {
            pull[first + at] = strip.map_or(0.0, |strip| volts(strip) * on.root[first + at]);
        }
        pull
    }

    /// The charge of each cell, over the root of how much of it is copper.
    fn find(
        &self,
        convolver: &mut Convolver,
        on: &Chargeable,
        rhs: &[f64],
        guess: Option<Vec<f64>>,
        tolerance: f64,
    ) -> Result<Solution, String> {
        let root = &on.root;
        let mut picture = vec![0.0; rhs.len()];
        let kernels = [&self.potential_of, &self.charge_of];
        let apply = |what: Apply, vector: &[f64], product: &mut [f64]| {
            picture.iter_mut().zip(vector.iter().zip(root)).for_each(|(at, (v, root))| *at = v * root);
            convolver.apply(kernels[what.index()], &mut picture);
            let own = on.rest[what.index()].iter().zip(vector);
            for ((product, (picture, root)), (rest, v)) in product.iter_mut().zip(picture.iter().zip(root)).zip(own) {
                *product = root * picture + rest * v;
            }
        };
        solve_linear(rhs, guess, tolerance, apply)
    }

    /// The capacitance for some `volts` on the strips (F/m, times V²), on `copper` whose edges are not far from where they
    /// are for `charge`. And that with the `mirrored` volts, if all copper is its own mirror image.
    pub fn energies_with(
        &self,
        convolver: &mut Convolver,
        copper: &[Copper],
        volts: impl Fn(usize) -> f64,
        mirrored_volts: Option<impl Fn(usize) -> f64>,
        charge: &[f64],
    ) -> Result<[f64; 2], String> {
        let on = Chargeable::new(self.sheets, copper, &self.resist);
        let guess = charge.iter().zip(&self.on.root).map(|(charge, root)| if *root > 0.0 { charge / root } else { 0.0 });
        let rhs = self.pull(&on, volts);
        let found = self.find(convolver, &on, &rhs, Some(guess.collect()), NUMBER_TOLERANCE)?;
        let grid = convolver.grid;
        let own = dot(&found.x, &rhs) + found.missing();
        let across = mirrored_volts.map_or(0.0, |volts| {
            dot(&found.x, &self.pull(&on, volts)) + found.missing_across(|values| mirrored(&grid, values, 1.0))
        });
        Ok([own, across].map(|energy| EPSILON_0_SI * grid.sum_to_per_metre() * energy))
    }

    /// The part of each cell that is copper, of all sheets.
    pub fn share(&self) -> &[f64] {
        &self.on.share
    }

    /// Turns the charge per `ε0` of all sheets into the potential that it makes (V).
    pub fn voltage(&self, convolver: &mut Convolver, charge: &mut [f64]) {
        convolver.apply(&self.potential_of, charge);
    }

    /// The spectrum of that on each sheet.
    pub fn voltage_spectra(&self, convolver: &mut Convolver, charge: &[f64]) -> Vec<Vec<Complex64>> {
        let mut spectra = convolver.spectra_of(charge);
        self.potential_of.apply(&mut spectra);
        spectra
    }

    /// The charge of each trace on each other, and of all copper for the volts on each trace, which each of the `modes`
    /// has.
    pub fn of_modes(&self, line: &PlanarLine, convolver: &mut Convolver, modes: &[Vec<f64>]) -> Result<Charged, String> {
        scope::scope!("planar::charge");
        let signals = signals(line);
        let (grid, on) = (convolver.grid, &self.on);
        let per_metre = EPSILON_0_SI * grid.sum_to_per_metre();
        let is_symmetric = is_mirrored(&grid, &on.share, &on.share, 1.0);
        let mut capacitance = Vec::new();
        let mut found: Vec<Vec<f64>> = Vec::new();
        let mut most_rounds = 0;
        for &signal in &signals {
            let is_mirror_of = |other: usize| {
                let on = |cell: usize, strip_of: usize| on.strip[cell] == Some(strip_of);
                is_symmetric && (0..grid.cells()).all(|cell| on(cell, signal) == on(grid.across_the_line(cell), other))
            };
            // The other trace of a pair often has the same charge, seen from the other side
            let charge = match found.iter().zip(&signals).find(|(_, other)| is_mirror_of(**other)) {
                Some((charge, _)) => mirrored(&grid, charge, 1.0),
                None => {
                    let (charge, rounds) = self.solve(convolver, |strip| f64::from(u8::from(strip == signal)))?;
                    most_rounds = most_rounds.max(rounds);
                    charge
                }
            };
            let on_strips = &charge[self.sheets.strips * grid.cells()..];
            let on = |other: usize| {
                let of_strip = on_strips.iter().zip(&on.strip).filter(|(_, at)| **at == Some(other));
                of_strip.map(|(charge, _)| charge).sum::<f64>()
            };
            capacitance.push(signals.iter().map(|&other| per_metre * on(other)).collect());
            found.push(charge);
        }
        let of_mode = |volts: &Vec<f64>| {
            let mut sum = vec![0.0; on.share.len()];
            for (charge, volts) in found.iter().zip(volts) {
                sum.iter_mut().zip(charge).for_each(|(sum, charge)| *sum += volts * charge);
            }
            sum
        };
        Ok(Charged { capacitance, modes: modes.iter().map(of_mode).collect(), rounds: most_rounds })
    }
}
