//! What the charge and the current on the sheets of a period share, and the charge. The current is in [`crate::current`].
//!
//! Both are solved the same way. The unknowns are on the cells with copper, and what they make on all others is a
//! product with [`Kernel`] in the spectrum. So no matrix is stored, and conjugate gradients needs 10 to 30 steps, as the
//! inverse of the kernel is known too.

use rf_math::EPSILON_0_SI;
use rustfft::num_complex::Complex64;
use serde::{Deserialize, Serialize};

use crate::{
    current::Circuit,
    fft::HalfFft,
    grid::{Copper, Grid},
    layers::{MAX_SHEETS, Matrix, inverse},
    line::{PlanarLine, PlanarMatrices, Sheets},
    loss::{LossPart, loss_parts},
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
const MAX_STEPS: usize = 400;

/// What a pattern on each sheet makes on each other, by its spectrum: for each pair of sheets `a <= b`.
pub(crate) struct Kernel(Vec<Vec<f64>>);

impl Kernel {
    /// Written out for each number of sheets, as this runs twice in each round.
    fn apply(&self, spectra: &mut [Vec<Complex64>]) {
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
    /// The part of `x · A x` that is still missing from `x · rhs`. Without a guess to start from, it is 0.
    pub missing: f64,
}

/// Conjugate gradients, up to a relative residual. They start from `guess`, or from 0. `apply` takes a vector and
/// writes the product. `watch` sees the solution after each step.
pub(crate) fn solve_linear(
    rhs: &[f64],
    guess: Option<Vec<f64>>,
    tolerance: f64,
    mut apply: impl FnMut(Apply, &[f64], &mut [f64]),
    mut watch: impl FnMut(&[f64]),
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
    for _ in 0..MAX_STEPS {
        if dot(&residual, &residual) <= goal {
            let missing = dot(&x, &residual);
            return Ok(Solution { x, missing });
        }
        apply(Apply::Matrix, &direction, &mut product);
        let step = size / dot(&direction, &product);
        x.iter_mut().zip(&direction).for_each(|(x, direction)| *x += step * direction);
        residual.iter_mut().zip(&product).for_each(|(residual, product)| *residual -= step * product);
        watch(&x);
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
    pub matrices: PlanarMatrices,
    /// See [`loss_parts`].
    pub squares_per_m: Option<f64>,
}

pub(crate) fn solve(line: &PlanarLine, sheets: &Sheets, grid: Grid) -> Result<Solved, String> {
    let mut convolver = Convolver::new(grid, sheets.hatches.len());
    let capacitance = capacitance(line, sheets, &mut convolver, &copper_of(line, sheets, &grid, |_| CHARGE_GROWS))?;
    let circuit = Circuit::new(line, sheets, &convolver)?;
    let currents = circuit.solve(&mut convolver, &signal_amps(line))?;
    let of_part = |part: LossPart| part.squares_per_m(line, sheets, &circuit, &mut convolver, &currents);
    let squares_per_m = loss_parts(line, sheets).map(|parts| parts.into_iter().map(of_part).sum()).transpose()?;
    Ok(Solved { matrices: PlanarMatrices { capacitance, inductance: currents.inductance }, squares_per_m })
}

/// What each trace carries for the loss: a single one, or the odd mode of a pair.
pub(crate) fn signal_amps(line: &PlanarLine) -> Vec<f64> {
    [1.0, -1.0].into_iter().chain(std::iter::repeat(0.0)).take(signals(line).len()).collect()
}

/// The strips that are traces.
pub(crate) fn signals(line: &PlanarLine) -> Vec<usize> {
    (0..line.strips.len()).filter(|&i| line.strips[i].is_signal).collect()
}

/// The equations for the charge on all copper.
pub(crate) struct Charges<'a> {
    sheets: &'a Sheets,
    copper: &'a [Copper],
    /// What potential makes of charge, and back, per `ε0`.
    charge_of: Kernel,
    potential_of: Kernel,
    /// The part of each cell that is copper, of all sheets, and its root.
    share: Vec<f64>,
    root: Vec<f64>,
    /// What the rest of each cell resists, and one over how much that is for a cell without copper.
    rest: [Vec<f64>; 2],
}

impl<'a> Charges<'a> {
    pub fn new(sheets: &'a Sheets, convolver: &Convolver, copper: &'a [Copper]) -> Self {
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
        let share: Vec<f64> = copper.iter().flat_map(|sheet| &sheet.share).copied().collect();
        let root = share.iter().map(|share| share.sqrt()).collect();
        let resist: Vec<f64> = (0..count)
            .map(|sheet| 0.5 * CHARGE_AT_EDGES * grid.side_m() / sheets.between.permittivity_at(sheet))
            .collect();
        let of_cells = |of: fn(f64) -> f64| -> Vec<f64> {
            let sheets = copper.iter().zip(&resist);
            sheets.flat_map(|(copper, &resist)| copper.share.iter().map(move |share| (1.0 - share) * of(resist))).collect()
        };
        let rest = [of_cells(|resist| resist), of_cells(|resist| 1.0 / resist)];
        Self { sheets, copper, charge_of, potential_of, share, root, rest }
    }

    /// The charge per `ε0` that puts each strip at its `volts`, and all other copper at 0. `watch` gets the charge after
    /// each round.
    pub fn solve(
        &self,
        convolver: &mut Convolver,
        volts: impl Fn(usize) -> f64,
        mut watch: impl FnMut(Vec<f64>),
    ) -> Result<Vec<f64>, String> {
        let Self { share, root, rest, .. } = self;
        let cells = convolver.grid.cells();
        let first = self.sheets.strips * cells;
        let mut rhs = vec![0.0; share.len()];
        for (at, strip) in self.copper[self.sheets.strips].strip.iter().enumerate() {
            rhs[first + at] = strip.map_or(0.0, |strip| volts(strip) * root[first + at]);
        }
        let charge = |scaled: &[f64]| -> Vec<f64> { scaled.iter().zip(root).map(|(charge, root)| charge * root).collect() };
        let mut picture = vec![0.0; share.len()];
        let kernels = [&self.potential_of, &self.charge_of];
        let apply = |what: Apply, vector: &[f64], product: &mut [f64]| {
            picture.iter_mut().zip(vector.iter().zip(root)).for_each(|(at, (v, root))| *at = v * root);
            convolver.apply(kernels[what.index()], &mut picture);
            let own = rest[what.index()].iter().zip(vector);
            for ((product, (picture, root)), (rest, v)) in product.iter_mut().zip(picture.iter().zip(root)).zip(own) {
                *product = root * picture + rest * v;
            }
        };
        Ok(charge(&solve_linear(&rhs, None, TOLERANCE, apply, |scaled| watch(charge(scaled)))?.x))
    }

    /// Turns the charge per `ε0` of all sheets into the potential that it makes (V).
    pub fn voltage(&self, convolver: &mut Convolver, charge: &mut [f64]) {
        convolver.apply(&self.potential_of, charge);
    }
}

/// The charge of each trace on each other, with one of them at 1 V and all other copper at 0.
pub(crate) fn capacitance(
    line: &PlanarLine,
    sheets: &Sheets,
    convolver: &mut Convolver,
    copper: &[Copper],
) -> Result<Vec<Vec<f64>>, String> {
    scope::scope!("planar::charge");
    let charges = Charges::new(sheets, convolver, copper);
    let signals = signals(line);
    let (grid, strip) = (convolver.grid, &copper[sheets.strips].strip);
    let per_metre = EPSILON_0_SI * grid.sum_to_per_metre();
    let is_symmetric = is_mirrored(&grid, &charges.share, &charges.share, 1.0);
    let mut rows = Vec::new();
    let mut found: Vec<(usize, Vec<f64>)> = Vec::new();
    for &signal in &signals {
        let is_mirror_of = |other: usize| {
            let on = |cell: usize, strip_of: usize| strip[cell] == Some(strip_of);
            is_symmetric && (0..grid.cells()).all(|cell| on(cell, signal) == on(grid.across_the_line(cell), other))
        };
        // The other trace of a pair often has the same charge, seen from the other side
        let charge = match found.iter().find(|(other, _)| is_mirror_of(*other)) {
            Some((_, charge)) => mirrored(&grid, charge, 1.0),
            None => charges.solve(convolver, |strip| f64::from(u8::from(strip == signal)), |_| ())?,
        };
        let on_strips = &charge[sheets.strips * grid.cells()..];
        let on = |other: usize| on_strips.iter().zip(strip).filter(|(_, at)| **at == Some(other)).map(|(q, _)| q).sum::<f64>();
        rows.push(signals.iter().map(|&other| per_metre * on(other)).collect());
        found.push((signal, charge));
    }
    Ok(rows)
}
