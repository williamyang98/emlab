//! [`HalfFft`]: the FFT of a real picture that is mirrored along one axis, and back.

use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex64};

/// Pictures have `nx` rows of `ny` cells, and `ny` is even. They go on mirrored past the first and the last row, so they
/// repeat after `2 nx`. Their spectrum has a row of `nx` for each of the `ny / 2 + 1` frequencies across. The others are
/// the same, as the picture is real. Along it, frequency `kx` is the part with `cos(π kx (x + 1/2) / nx)`.
pub(crate) struct HalfFft {
    nx: usize,
    ny: usize,
    /// Along x and across y, forwards and back.
    along: [Arc<dyn Fft<f64>>; 2],
    across: [Arc<dyn Fft<f64>>; 2],
    scratch: Vec<Complex64>,
    /// Two rows of the picture each, as the real and the imaginary part.
    pairs: Vec<Complex64>,
    /// Where each row goes, so that an FFT of `nx` gives the cosines: the even ones first, then the odd ones backwards.
    place: Vec<usize>,
    /// `e^(-iπ kx / 2nx)`
    turns: Vec<Complex64>,
}

fn times_i(z: Complex64) -> Complex64 {
    Complex64::new(-z.im, z.re)
}

impl HalfFft {
    pub fn new(nx: usize, ny: usize) -> Self {
        assert!(ny.is_multiple_of(2) && nx > 0, "{nx} by {ny}");
        let mut planner = FftPlanner::new();
        let along = [planner.plan_fft_forward(nx), planner.plan_fft_inverse(nx)];
        let across = [planner.plan_fft_forward(ny), planner.plan_fft_inverse(ny)];
        let scratch = along.iter().chain(&across).map(|fft| fft.get_inplace_scratch_len()).max().unwrap_or(0);
        let turn = |kx: usize| Complex64::from_polar(1.0, -std::f64::consts::FRAC_PI_2 * kx as f64 / nx as f64);
        Self {
            nx,
            ny,
            along,
            across,
            scratch: vec![Complex64::ZERO; scratch],
            pairs: vec![Complex64::ZERO; nx.div_ceil(2) * ny],
            place: (0..nx).map(|x| if x % 2 == 0 { x / 2 } else { nx - 1 - x / 2 }).collect(),
            turns: (0..nx).map(turn).collect(),
        }
    }

    pub fn spectrum_len(&self) -> usize {
        self.nx * (self.ny / 2 + 1)
    }

    pub fn forward(&mut self, picture: &[f64], spectrum: &mut [Complex64]) {
        let (nx, ny) = (self.nx, self.ny);
        for (pair, rows) in self.pairs.chunks_exact_mut(ny).zip(picture.chunks(2 * ny)) {
            let (first, second) = rows.split_at(ny);
            if second.is_empty() {
                pair.iter_mut().zip(first).for_each(|(z, &re)| *z = Complex64::new(re, 0.0));
            } else {
                pair.iter_mut().zip(first.iter().zip(second)).for_each(|(z, (&re, &im))| *z = Complex64::new(re, im));
            }
        }
        self.across[0].process_with_scratch(&mut self.pairs, &mut self.scratch);
        for (ky, row) in spectrum.chunks_exact_mut(nx).enumerate() {
            for (pair, places) in self.pairs.chunks_exact(ny).zip(self.place.chunks(2)) {
                let (z, mirrored) = (pair[ky], pair[if ky == 0 { 0 } else { ny - ky }].conj());
                row[places[0]] = 0.5 * (z + mirrored);
                if let Some(&second) = places.get(1) {
                    row[second] = -0.5 * times_i(z - mirrored);
                }
            }
        }
        self.along[0].process_with_scratch(spectrum, &mut self.scratch);
        for row in spectrum.chunks_exact_mut(nx) {
            for kx in 1..nx.div_ceil(2) {
                let (a, b) = (self.turns[kx] * row[kx], self.turns[kx].conj() * row[nx - kx]);
                row[kx] = 0.5 * (a + b);
                row[nx - kx] = 0.5 * times_i(a - b);
            }
            if nx.is_multiple_of(2) {
                row[nx / 2] *= std::f64::consts::FRAC_1_SQRT_2;
            }
        }
    }

    /// Undoes [`Self::forward`]. Leaves something else in `spectrum`.
    pub fn inverse(&mut self, spectrum: &mut [Complex64], picture: &mut [f64]) {
        let (nx, ny) = (self.nx, self.ny);
        for row in spectrum.chunks_exact_mut(nx) {
            for kx in 1..nx.div_ceil(2) {
                let (a, b) = (row[kx], times_i(row[nx - kx]));
                row[kx] = self.turns[kx].conj() * (a - b);
                row[nx - kx] = self.turns[kx] * (a + b);
            }
            if nx.is_multiple_of(2) {
                row[nx / 2] *= std::f64::consts::SQRT_2;
            }
        }
        self.along[1].process_with_scratch(spectrum, &mut self.scratch);
        for (ky, row) in spectrum.chunks_exact(nx).enumerate() {
            for (pair, places) in self.pairs.chunks_exact_mut(ny).zip(self.place.chunks(2)) {
                let first = row[places[0]];
                let second = places.get(1).map_or(Complex64::ZERO, |&second| times_i(row[second]));
                pair[ky] = first + second;
                // The other half is that of a real picture
                if ky > 0 && ky < ny / 2 {
                    pair[ny - ky] = first.conj() - second.conj();
                }
            }
        }
        self.across[1].process_with_scratch(&mut self.pairs, &mut self.scratch);
        let share = 1.0 / (nx * ny) as f64;
        for (pair, rows) in self.pairs.chunks_exact(ny).zip(picture.chunks_mut(2 * ny)) {
            let (first, second) = rows.split_at_mut(ny);
            first.iter_mut().zip(pair).for_each(|(value, z)| *value = share * z.re);
            second.iter_mut().zip(pair).for_each(|(value, z)| *value = share * z.im);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::{PI, TAU};

    use super::*;

    #[test]
    fn it_finds_a_wave_and_gets_the_picture_back() {
        for (nx, ny) in [(1, 8), (2, 6), (3, 10), (6, 4), (8, 12)] {
            let mut fft = HalfFft::new(nx, ny);
            let mut spectrum = vec![Complex64::ZERO; fft.spectrum_len()];
            let picture: Vec<f64> = (0..nx * ny).map(|i| ((i * i) % 7) as f64 - 1.3 * (i % 5) as f64).collect();
            fft.forward(&picture, &mut spectrum);
            for kx in 0..nx {
                for ky in 0..=ny / 2 {
                    let sum: Complex64 = (0..nx * ny)
                        .map(|i| {
                            let along = (PI * kx as f64 * ((i / ny) as f64 + 0.5) / nx as f64).cos();
                            Complex64::from_polar(picture[i], -TAU * (ky * (i % ny)) as f64 / ny as f64) * along
                        })
                        .sum();
                    assert!((spectrum[ky * nx + kx] - sum).norm() < 1e-9, "{nx} by {ny}, {kx}, {ky}");
                }
            }
            let mut back = vec![0.0; nx * ny];
            fft.inverse(&mut spectrum, &mut back);
            assert!(back.iter().zip(&picture).all(|(a, b)| (a - b).abs() < 1e-12), "{nx} by {ny}");
        }
    }
}
