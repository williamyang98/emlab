//! [`RealFft2`]: the FFT of a real picture and back.

use std::sync::Arc;

use rustfft::{Fft, FftPlanner, num_complex::Complex64};

/// Pictures have `nx` rows of `ny` pixels, and `ny` is even. Their spectrum has a row of `nx` for each of the
/// `ny / 2 + 1` frequencies across. The others are the same, as the picture is real.
pub(crate) struct RealFft2 {
    nx: usize,
    ny: usize,
    /// Along x and across y, forwards and back.
    along: [Arc<dyn Fft<f64>>; 2],
    across: [Arc<dyn Fft<f64>>; 2],
    scratch: Vec<Complex64>,
    /// Two rows of the picture, as the real and the imaginary part.
    pair: Vec<Complex64>,
}

impl RealFft2 {
    pub fn new(nx: usize, ny: usize) -> Self {
        assert!(ny.is_multiple_of(2) && nx > 0, "{nx} by {ny}");
        let mut planner = FftPlanner::new();
        let along = [planner.plan_fft_forward(nx), planner.plan_fft_inverse(nx)];
        let across = [planner.plan_fft_forward(ny), planner.plan_fft_inverse(ny)];
        let scratch = along.iter().chain(&across).map(|fft| fft.get_inplace_scratch_len()).max().unwrap_or(0);
        Self { nx, ny, along, across, scratch: vec![Complex64::ZERO; scratch], pair: vec![Complex64::ZERO; ny] }
    }

    pub fn spectrum_len(&self) -> usize {
        self.nx * (self.ny / 2 + 1)
    }

    pub fn forward(&mut self, picture: &[f64], spectrum: &mut [Complex64]) {
        let (nx, ny) = (self.nx, self.ny);
        for x in (0..nx).step_by(2) {
            let first = &picture[x * ny..(x + 1) * ny];
            let second = picture.get((x + 1) * ny..(x + 2) * ny);
            for (y, z) in self.pair.iter_mut().enumerate() {
                *z = Complex64::new(first[y], second.map_or(0.0, |row| row[y]));
            }
            self.across[0].process_with_scratch(&mut self.pair, &mut self.scratch);
            for ky in 0..=ny / 2 {
                let (z, mirrored) = (self.pair[ky], self.pair[(ny - ky) % ny].conj());
                spectrum[ky * nx + x] = 0.5 * (z + mirrored);
                if second.is_some() {
                    let twice = z - mirrored;
                    spectrum[ky * nx + x + 1] = Complex64::new(0.5 * twice.im, -0.5 * twice.re);
                }
            }
        }
        self.along[0].process_with_scratch(spectrum, &mut self.scratch);
    }

    /// Undoes [`Self::forward`]. Leaves something else in `spectrum`.
    pub fn inverse(&mut self, spectrum: &mut [Complex64], picture: &mut [f64]) {
        let (nx, ny) = (self.nx, self.ny);
        self.along[1].process_with_scratch(spectrum, &mut self.scratch);
        let share = 1.0 / (nx * ny) as f64;
        for x in (0..nx).step_by(2) {
            let has_second = x + 1 < nx;
            for ky in 0..=ny / 2 {
                let first = spectrum[ky * nx + x];
                let second = if has_second { spectrum[ky * nx + x + 1] } else { Complex64::ZERO };
                let times_i = |z: Complex64| Complex64::new(-z.im, z.re);
                if ky > 0 {
                    self.pair[ny - ky] = first.conj() + times_i(second.conj());
                }
                if ky < ny / 2 || ky == 0 {
                    self.pair[ky] = first + times_i(second);
                }
            }
            self.across[1].process_with_scratch(&mut self.pair, &mut self.scratch);
            for (y, z) in self.pair.iter().enumerate() {
                picture[x * ny + y] = share * z.re;
                if has_second {
                    picture[(x + 1) * ny + y] = share * z.im;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::f64::consts::TAU;

    use super::*;

    #[test]
    fn it_finds_a_wave_and_gets_the_picture_back() {
        for (nx, ny) in [(1, 8), (3, 10), (6, 4)] {
            let mut fft = RealFft2::new(nx, ny);
            let mut spectrum = vec![Complex64::ZERO; fft.spectrum_len()];
            let picture: Vec<f64> = (0..nx * ny).map(|i| ((i * i) % 7) as f64 - 1.3 * (i % 5) as f64).collect();
            fft.forward(&picture, &mut spectrum);
            for kx in 0..nx {
                for ky in 0..=ny / 2 {
                    let sum: Complex64 = (0..nx * ny)
                        .map(|i| {
                            let turns = (kx * (i / ny)) as f64 / nx as f64 + (ky * (i % ny)) as f64 / ny as f64;
                            Complex64::from_polar(picture[i], -TAU * turns)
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
