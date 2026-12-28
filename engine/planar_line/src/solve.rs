//! The charge and the current on the sheets of a period.
//!
//! Both are solved the same way. The unknowns are on the pixels with copper, and what they make on all others is a
//! product with [`Kernel`] in the spectrum. So no matrix is stored, and conjugate gradients needs 10 to 30 steps, as the
//! inverse of the kernel is known too.

use rf_math::{EPSILON_0_SI, MU_0_SI};
use rustfft::num_complex::Complex64;

use crate::{
    fft::RealFft2,
    layers::{MAX_SHEETS, Matrix, inverse},
    line::{PlanarLine, PlanarMatrices, Sheets},
    pixels::{Copper, Grid, NO_OPENING},
};

/// Pixels that are only partly copper resist charge and current, so that the result changes smoothly with the sizes.
/// With these, the edge of a strip is always the same part of a pixel off, wherever it is in the pixel...
const CHARGE_AT_EDGES: f64 = 0.85;
const CURRENT_AT_EDGES: f64 = 0.55;
/// ... namely this one, which is taken off the copper beforehand.
const CHARGE_GROWS: f64 = 0.19;
const CURRENT_GROWS: f64 = -0.195;

/// Relative residual to stop at. The results are energies, whose error is about the square of it.
const TOLERANCE: f64 = 1e-4;
const MAX_STEPS: usize = 400;

/// What a pattern on each sheet makes on each other, by its spectrum: for each pair of sheets `a <= b`.
struct Kernel(Vec<Vec<f64>>);

/// Applies kernels to all sheets.
struct Convolver {
    grid: Grid,
    sheets: usize,
    fft: RealFft2,
    spectra: Vec<Vec<Complex64>>,
}

impl Convolver {
    fn new(grid: Grid, sheets: usize) -> Self {
        let fft = RealFft2::new(grid.nx, grid.ny);
        let spectra = vec![vec![Complex64::ZERO; fft.spectrum_len()]; sheets];
        Self { grid, sheets, fft, spectra }
    }

    /// Two kernels at once, as one is the inverse of the other.
    fn kernels(&self, at: impl Fn(f64) -> [Matrix; 2]) -> [Kernel; 2] {
        let pairs = self.sheets * (self.sheets + 1) / 2;
        let mut kernels = [0, 1].map(|_| Kernel(vec![Vec::with_capacity(self.fft.spectrum_len()); pairs]));
        let Grid { nx, ny, period_m, width_m } = self.grid;
        for ky in 0..=ny / 2 {
            for kx in 0..nx {
                let waves = [kx.min(nx - kx) as f64 / period_m, ky as f64 / width_m];
                let values = at(std::f64::consts::TAU * waves[0].hypot(waves[1]));
                for (kernel, matrix) in kernels.iter_mut().zip(values) {
                    let entries = (0..self.sheets).flat_map(|a| (a..self.sheets).map(move |b| matrix[a][b]));
                    kernel.0.iter_mut().zip(entries).for_each(|(kernel, entry)| kernel.push(entry));
                }
            }
        }
        kernels
    }

    /// `pictures` has those of all sheets, one after the other.
    fn apply(&mut self, kernel: &Kernel, pictures: &mut [f64]) {
        let pixels = self.grid.pixels();
        for (picture, spectrum) in pictures.chunks(pixels).zip(&mut self.spectra) {
            self.fft.forward(picture, spectrum);
        }
        match self.sheets {
            1 => self.spectra[0].iter_mut().zip(&kernel.0[0]).for_each(|(z, factor)| *z *= factor),
            sheets => {
                for i in 0..self.fft.spectrum_len() {
                    let mut sums = [Complex64::ZERO; MAX_SHEETS];
                    let mut pair = 0;
                    for a in 0..sheets {
                        for b in a..sheets {
                            let factor = kernel.0[pair][i];
                            pair += 1;
                            sums[a] += factor * self.spectra[b][i];
                            if a != b {
                                sums[b] += factor * self.spectra[a][i];
                            }
                        }
                    }
                    for (spectrum, sum) in self.spectra.iter_mut().zip(sums) {
                        spectrum[i] = sum;
                    }
                }
            }
        }
        for (picture, spectrum) in pictures.chunks_mut(pixels).zip(&mut self.spectra) {
            self.fft.inverse(spectrum, picture);
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

#[derive(Clone, Copy)]
enum Apply {
    Matrix,
    /// About its inverse.
    Preconditioner,
}

/// Conjugate gradients. `apply` takes a vector and writes the product.
fn solve_linear(rhs: &[f64], mut apply: impl FnMut(Apply, &[f64], &mut [f64])) -> Result<Vec<f64>, String> {
    let mut x = vec![0.0; rhs.len()];
    let mut residual = rhs.to_vec();
    let (mut better, mut product) = (vec![0.0; rhs.len()], vec![0.0; rhs.len()]);
    apply(Apply::Preconditioner, &residual, &mut better);
    let mut direction = better.clone();
    let mut size = dot(&residual, &better);
    let goal = TOLERANCE * TOLERANCE * dot(rhs, rhs);
    for _ in 0..MAX_STEPS {
        if dot(&residual, &residual) <= goal {
            return Ok(x);
        }
        apply(Apply::Matrix, &direction, &mut product);
        let step = size / dot(&direction, &product);
        for i in 0..x.len() {
            x[i] += step * direction[i];
            residual[i] -= step * product[i];
        }
        apply(Apply::Preconditioner, &residual, &mut better);
        let next = dot(&residual, &better);
        let keep = next / size;
        size = next;
        direction.iter_mut().zip(&better).for_each(|(direction, better)| *direction = better + keep * *direction);
    }
    Err("the solver for hatched planes didn't converge".to_owned())
}

pub(crate) fn solve(line: &PlanarLine, sheets: &Sheets, grid: Grid) -> Result<PlanarMatrices, String> {
    let mut convolver = Convolver::new(grid, sheets.hatches.len());
    let copper = |grow: f64| -> Vec<Copper> {
        let of = |hatch: &Option<_>| match hatch {
            Some(hatch) => Copper::of_hatch(hatch, &grid, grow),
            None => Copper::of_strips(line, &grid, grow),
        };
        sheets.hatches.iter().map(of).collect()
    };
    Ok(PlanarMatrices {
        capacitance: capacitance(line, sheets, &mut convolver, &copper(CHARGE_GROWS))?,
        inductance: inductance(line, sheets, &mut convolver, &copper(CURRENT_GROWS))?,
    })
}

/// The strips that are traces.
fn signals(line: &PlanarLine) -> Vec<usize> {
    (0..line.strips.len()).filter(|&i| line.strips[i].is_signal).collect()
}

/// The charge that puts one trace at 1 V and all other copper at 0, for each trace.
fn capacitance(
    line: &PlanarLine,
    sheets: &Sheets,
    convolver: &mut Convolver,
    copper: &[Copper],
) -> Result<Vec<Vec<f64>>, String> {
    scope::scope!("planar::charge");
    let grid = convolver.grid;
    let pixels = grid.pixels();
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
    let root: Vec<f64> = share.iter().map(|share| share.sqrt()).collect();
    let resist: Vec<f64> = (0..count)
        .map(|sheet| 0.5 * CHARGE_AT_EDGES * grid.side_m() / sheets.between.permittivity_at(sheet))
        .collect();

    let signals = signals(line);
    let on_strips = sheets.strips * pixels..(sheets.strips + 1) * pixels;
    let strip = &copper[sheets.strips].strip;
    let mut rows = Vec::new();
    for &signal in &signals {
        let mut rhs = vec![0.0; share.len()];
        for (rhs, (root, strip)) in rhs[on_strips.clone()].iter_mut().zip(root[on_strips.clone()].iter().zip(strip)) {
            *rhs = if *strip == Some(signal) { *root } else { 0.0 };
        }
        let mut picture = vec![0.0; share.len()];
        let scaled = solve_linear(&rhs, |what, vector, product| {
            picture.iter_mut().zip(vector.iter().zip(&root)).for_each(|(at, (v, root))| *at = v * root);
            convolver.apply(if matches!(what, Apply::Matrix) { &potential_of } else { &charge_of }, &mut picture);
            for i in 0..product.len() {
                let resist = resist[i / pixels];
                let own = if matches!(what, Apply::Matrix) { resist } else { 1.0 / resist };
                product[i] = root[i] * picture[i] + own * (1.0 - share[i]) * vector[i];
            }
        })?;
        let charges: Vec<f64> = scaled[on_strips.clone()].iter().zip(&root[on_strips.clone()]).map(|(q, r)| q * r).collect();
        let [pixel_x, pixel_y] = grid.pixel_m();
        let per_metre = EPSILON_0_SI * pixel_x * pixel_y / grid.period_m;
        let on = |other: usize| charges.iter().zip(strip).filter(|(_, at)| **at == Some(other)).map(|(q, _)| q).sum::<f64>();
        rows.push(signals.iter().map(|&other| per_metre * on(other)).collect());
    }
    Ok(rows)
}

/// Copper that carries a current of its own along the line.
#[derive(Clone, Copy, PartialEq)]
enum Conductor {
    /// A strip, by where its middle is across the line (metres). Floods on both sides are one, at the edge.
    Strip(f64),
    /// A plane, by its place among all sheets from the bottom up, with the solid ones.
    Plane(usize),
}

/// The currents for 1 A on one conductor and back on a plane.
struct Pattern {
    /// The stream function where it can't choose: in openings and gaps, without what is the same all over a sheet.
    fixed: Vec<f64>,
    /// The current of each sheet, with the solid ones (A).
    net: Vec<f64>,
}

/// The inductance of the traces while all other copper shares the return current as it likes.
///
/// The current of a sheet flows along the contours of a stream function, which can be anything on copper and is constant
/// in each opening. The one with the least energy is right: then no flux goes through copper, nor through an opening
/// that has copper all round.
fn inductance(
    line: &PlanarLine,
    sheets: &Sheets,
    convolver: &mut Convolver,
    copper: &[Copper],
) -> Result<Vec<Vec<f64>>, String> {
    scope::scope!("planar::current");
    let grid = convolver.grid;
    let (pixels, count) = (grid.pixels(), sheets.hatches.len());
    let vacuum = sheets.between.in_vacuum();
    // Flux through each sheet follows the same law as potential, and the stream function is as charge to it
    let [stream_of, flux_of] = convolver.kernels(|k| {
        if k == 0.0 {
            return [Matrix::default(); 2];
        }
        let matrix = vacuum.admittance(k);
        let scaled = |matrix: Matrix, by: f64| matrix.map(|row| row.map(|entry| by * entry));
        [scaled(matrix, 1.0 / (k * k)), scaled(inverse(matrix, count), k * k)]
    });
    let share: Vec<f64> = copper.iter().flat_map(|sheet| &sheet.share).copied().collect();
    let root: Vec<f64> = share.iter().map(|share| share.sqrt()).collect();
    let resist = CURRENT_AT_EDGES / grid.side_m();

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

    // The unknowns are the pixels, by the root of their share, and then the openings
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

    // All sheets from the bottom up, with the solid planes at the outside
    let first = usize::from(sheets.between.outside[0].1);
    let all = first + count + usize::from(sheets.between.outside[1].1);
    let slabs = &sheets.between;
    let below = slabs.outside[0].1.then_some(&slabs.outside[0].0);
    let above = slabs.outside[1].1.then_some(&slabs.outside[1].0);
    let distances: Vec<f64> = below
        .into_iter()
        .chain(&slabs.inside)
        .chain(above)
        .map(|slabs| slabs.iter().map(|slab| slab.0).sum())
        .collect();
    let strips_at = first + sheets.strips;
    // The current goes back on a solid plane if there is one, as that has no unknowns
    let planes = (0..all).filter(|&sheet| sheet != strips_at);
    let is_solid = |sheet: &usize| *sheet < first || *sheet >= first + count;
    let back = planes.clone().find(is_solid).or_else(|| planes.clone().next()).ok_or("the line has no plane")?;
    let mut conductors: Vec<Conductor> = Vec::new();
    let of_strip = |i: usize| {
        let strip = line.strips[i];
        Conductor::Strip(if strip.is_flood() { -0.5 * grid.width_m } else { 0.5 * (strip.y_m[0] + strip.y_m[1]) })
    };
    let signals = signals(line);
    let guards = (0..line.strips.len()).filter(|&i| !line.strips[i].is_signal);
    for conductor in signals.iter().copied().chain(guards).map(of_strip) {
        if !conductors.contains(&conductor) {
            conductors.push(conductor);
        }
    }
    conductors.extend(planes.filter(|&sheet| sheet != back).map(Conductor::Plane));

    let pattern = |conductor: Conductor| {
        let mut pattern = Pattern { fixed: vec![0.0; share.len()], net: vec![0.0; all] };
        let mut add_plane = |sheet: usize, amps: f64| {
            pattern.net[sheet] += amps;
            if is_solid(&sheet) {
                return;
            }
            // As much of the current as would flow where the opening is has to go around it
            let sheet = sheet - first;
            for (i, from_middle) in copper[sheet].from_middle_m.iter().enumerate() {
                if copper[sheet].opening[i] != NO_OPENING {
                    pattern.fixed[sheet * pixels + i] -= amps * from_middle / grid.width_m;
                }
            }
        };
        add_plane(back, -1.0);
        match conductor {
            Conductor::Plane(sheet) => add_plane(sheet, 1.0),
            Conductor::Strip(middle) => {
                pattern.net[strips_at] += 1.0;
                for i in (0..pixels).filter(|&i| copper[sheets.strips].share[i] < 1.0) {
                    let [_, y] = grid.middle_m(i);
                    let past = f64::from(u8::from(y > middle));
                    pattern.fixed[sheets.strips * pixels + i] = past - (y / grid.width_m + 0.5);
                }
            }
        }
        pattern
    };

    let patterns: Vec<Pattern> = conductors.iter().map(|&conductor| pattern(conductor)).collect();
    let [pixel_x, pixel_y] = grid.pixel_m();
    let mut picture = vec![0.0; share.len()];
    let mut energies = Vec::new();
    for Pattern { fixed, net } in &patterns {
        let mut flux = fixed.clone();
        convolver.apply(&flux_of, &mut flux);
        let mut rhs = vec![0.0; share.len() + openings];
        gather(&flux, &mut rhs);
        rhs.iter_mut().for_each(|value| *value = -*value);
        let unknowns = solve_linear(&rhs, |what, vector, product| {
            stream(vector, &mut picture);
            convolver.apply(if matches!(what, Apply::Matrix) { &flux_of } else { &stream_of }, &mut picture);
            gather(&picture, product);
            let own = if matches!(what, Apply::Matrix) { resist } else { 1.0 / resist };
            for i in 0..share.len() {
                product[i] += own * (1.0 - share[i]) * vector[i];
            }
        })?;
        stream(&unknowns, &mut picture);
        picture.iter_mut().zip(fixed).for_each(|(at, fixed)| *at += fixed);
        convolver.apply(&flux_of, &mut picture);
        // With each other pattern. It is enough to know what that can't choose, as the rest has no energy with a solution
        let row = patterns.iter().map(|other| {
            let uniform: f64 = distances
                .iter()
                .enumerate()
                .map(|(i, distance)| distance * net[..=i].iter().sum::<f64>() * other.net[..=i].iter().sum::<f64>())
                .sum();
            MU_0_SI * (dot(&other.fixed, &picture) * pixel_x * pixel_y / grid.period_m + uniform / grid.width_m)
        });
        energies.push(row.collect::<Vec<f64>>());
    }

    // The grounds after the traces take the currents with the least energy: one after the other is eliminated
    for ground in (signals.len()..conductors.len()).rev() {
        let own = energies[ground].clone();
        for row in &mut energies[..ground] {
            let factor = row[ground] / own[ground];
            row.iter_mut().zip(&own).for_each(|(entry, own)| *entry -= factor * own);
        }
    }
    energies.truncate(signals.len());
    energies.iter_mut().for_each(|row| row.truncate(signals.len()));
    Ok(energies)
}
