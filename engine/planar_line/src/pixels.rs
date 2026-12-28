//! [`Grid`], the pixels that a period of the line is cut into, and [`Copper`], how much of each is copper.

use std::collections::HashMap;

use crate::line::{PlanarHatch, PlanarLine, Sheets};

/// Pixels across the narrowest bar, gap or trace, and between two sheets.
const PIXELS_ACROSS: f64 = 4.0;
/// Pixels are made larger if there would be more than this on a sheet.
const MAX_PIXELS: f64 = 160e3;
/// Room beside the outermost copper, for a line that is open on one side, in heights above the plane.
const HEIGHTS_BESIDE: f64 = 15.0;
/// The same between two planes, in distances between the planes. The field fades much sooner there.
const SPACINGS_BESIDE: f64 = 3.0;
/// The least room in periods of the hatch: open on one side, and between two planes.
const PERIODS_BESIDE: [f64; 2] = [3.0, 1.5];

/// A period of the line, `nx` by `ny` pixels. It repeats in both directions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    pub nx: usize,
    pub ny: usize,
    /// Along the line and across it (metres).
    pub period_m: f64,
    pub width_m: f64,
}

/// The next even number that an FFT is quick with.
fn quick_size(at_least: f64) -> usize {
    let mut size = (at_least.ceil() as usize).max(2).next_multiple_of(2);
    loop {
        let mut rest = size;
        for factor in [2, 3, 5] {
            while rest.is_multiple_of(factor) {
                rest /= factor;
            }
        }
        if rest == 1 {
            return size;
        }
        size += 2;
    }
}

impl Grid {
    pub fn new(line: &PlanarLine, sheets: &Sheets) -> Self {
        let hatches = || sheets.hatches.iter().flatten();
        let thickness = |slabs: &[(f64, f64)]| slabs.iter().map(|slab| slab.0).sum::<f64>();
        let between = &sheets.between;
        let planes = between.outside.iter().filter(|(_, is_solid)| *is_solid).map(|(slabs, _)| thickness(slabs));
        // To the hatched and the solid planes
        let heights: Vec<f64> = between.inside.iter().map(|slabs| thickness(slabs)).chain(planes).collect();
        let sides = line.strips.iter().flat_map(|strip| strip.y_m).filter(|y| y.is_finite());
        let reach = sides.map(f64::abs).fold(0.0, f64::max);
        let is_shielded = between.outside.iter().zip([0, sheets.hatches.len() - 1]).all(|((_, is_solid), sheet)| {
            *is_solid || sheets.hatches[sheet].is_some()
        });

        let period_m = hatches().map(PlanarHatch::period_m).next();
        let hatch_m = |periods: f64| periods * period_m.unwrap_or(0.0);
        let beside = if is_shielded {
            (SPACINGS_BESIDE * heights.iter().sum::<f64>()).max(hatch_m(PERIODS_BESIDE[1]))
        } else {
            (HEIGHTS_BESIDE * heights.iter().copied().fold(0.0, f64::max)).max(hatch_m(PERIODS_BESIDE[0]))
        };
        let mut width_m = line.width_m.unwrap_or(2.0 * (reach + beside));
        if let Some(period_m) = period_m {
            // The hatch has to fit
            width_m = (width_m / period_m - 1e-6).ceil().max(1.0) * period_m;
        }

        let strips = line.strips.iter().filter(|strip| !strip.is_flood()).map(|strip| strip.y_m[1] - strip.y_m[0]);
        let gaps = line.strips.windows(2).map(|pair| pair[1].y_m[0] - pair[0].y_m[1]);
        let bars = hatches().flat_map(|hatch| [hatch.bar_m, hatch.gap_m]);
        let smallest = strips.chain(gaps).chain(bars).chain(heights.iter().copied()).fold(f64::INFINITY, f64::min);
        let area = width_m * period_m.unwrap_or(0.0);
        let pixel_m = line.pixel_m.unwrap_or((smallest / PIXELS_ACROSS).max((area / MAX_PIXELS).sqrt()));
        let ny = quick_size(width_m / pixel_m);
        let nx = period_m.map_or(1, |period_m| quick_size(period_m / pixel_m));
        Self { nx, ny, period_m: period_m.unwrap_or(width_m / ny as f64), width_m }
    }

    /// The same across a line that is the same all along.
    pub fn uniform_along(self) -> Self {
        Self { nx: 1, period_m: self.width_m / self.ny as f64, ..self }
    }

    pub fn pixels(&self) -> usize {
        self.nx * self.ny
    }

    /// Size of a pixel along the line and across it.
    pub fn pixel_m(&self) -> [f64; 2] {
        [self.period_m / self.nx as f64, self.width_m / self.ny as f64]
    }

    /// Side of a square with the area of a pixel.
    pub fn side_m(&self) -> f64 {
        let [x, y] = self.pixel_m();
        (x * y).sqrt()
    }

    /// The middle of a pixel. The middle of the line is at 0.
    pub fn middle_m(&self, pixel: usize) -> [f64; 2] {
        let [x, y] = self.pixel_m();
        let (i, j) = (pixel / self.ny, pixel % self.ny);
        [(i as f64 + 0.5) * x, (j as f64 + 0.5) * y - 0.5 * self.width_m]
    }
}

/// An opening of a hatch or a gap beside the strips: no pixel is in this one.
pub(crate) const NO_OPENING: u32 = u32::MAX;

/// The copper on one sheet, per pixel.
pub(crate) struct Copper {
    /// The part that is copper.
    pub share: Vec<f64>,
    /// Which opening of the hatch the pixel is in, also if only partly.
    pub opening: Vec<u32>,
    pub openings: usize,
    /// From the middle of that opening across the line (metres).
    pub from_middle_m: Vec<f64>,
    /// Which strip the pixel is on. Only for the sheet of the strips.
    pub strip: Vec<Option<usize>>,
}

/// The part of a pixel that is copper, whose middle is `inside` an edge by this many pixels.
fn covered(inside: f64) -> f64 {
    (inside + 0.5).clamp(0.0, 1.0)
}

impl Copper {
    /// All copper is wider by `grow` pixels on every side.
    pub fn of_strips(line: &PlanarLine, grid: &Grid, grow: f64) -> Self {
        let [_, pixel_m] = grid.pixel_m();
        let across: Vec<(f64, Option<usize>)> = (0..grid.ny)
            .map(|j| {
                let [_, y] = grid.middle_m(j);
                let on = line.strips.iter().enumerate().map(|(i, strip)| {
                    let inside = (y - strip.y_m[0]).min(strip.y_m[1] - y) / pixel_m + grow;
                    // One that is narrower than a pixel can't cover all of it
                    (covered(inside).min((strip.y_m[1] - strip.y_m[0]) / pixel_m), i)
                });
                on.filter(|on| on.0 > 0.0).max_by(|a, b| a.0.total_cmp(&b.0)).map_or((0.0, None), |(share, i)| (share, Some(i)))
            })
            .collect();
        let all = || (0..grid.nx).flat_map(|_| across.iter());
        Self {
            share: all().map(|on| on.0).collect(),
            opening: vec![NO_OPENING; grid.pixels()],
            openings: 0,
            from_middle_m: vec![0.0; grid.pixels()],
            strip: all().map(|on| on.1).collect(),
        }
    }

    /// Like [`Self::of_strips`].
    pub fn of_hatch(hatch: &PlanarHatch, grid: &Grid, grow: f64) -> Self {
        let (pitch_m, side_m) = (hatch.pitch_m(), grid.side_m());
        let half_diagonal = std::f64::consts::FRAC_1_SQRT_2;
        // How often the hatch repeats across the line
        let repeats = (grid.width_m / hatch.period_m()).round() as i64;
        let mut ids = HashMap::new();
        let mut copper = Self {
            share: Vec::with_capacity(grid.pixels()),
            opening: Vec::with_capacity(grid.pixels()),
            openings: 0,
            from_middle_m: Vec::with_capacity(grid.pixels()),
            strip: vec![None; grid.pixels()],
        };
        for pixel in 0..grid.pixels() {
            let [x, y] = grid.middle_m(pixel);
            let y = y + hatch.shift_m;
            let [u, v] = if hatch.is_diagonal { [half_diagonal * (x + y), half_diagonal * (y - x)] } else { [x, y] };
            // The opening that is nearest, and how far inside its edges
            let [i, j] = [u, v].map(|at| (at / pitch_m).floor());
            let [middle_u, middle_v] = [i, j].map(|at| (at + 0.5) * pitch_m);
            let open = |from_middle: f64| covered((0.5 * hatch.gap_m - from_middle.abs()) / side_m - grow);
            let share = 1.0 - open(u - middle_u) * open(v - middle_v);
            let (i, j) = (i as i64, j as i64);
            // The same after a period along the line and after the width
            let (key, middle_y) = if hatch.is_diagonal {
                (((i - j).rem_euclid(2), (i + j).rem_euclid(2 * repeats)), half_diagonal * (middle_u + middle_v))
            } else {
                ((0, j.rem_euclid(repeats)), middle_v)
            };
            let next = ids.len() as u32;
            copper.opening.push(if share < 1.0 { *ids.entry(key).or_insert(next) } else { NO_OPENING });
            copper.from_middle_m.push(y - middle_y);
            copper.share.push(share);
        }
        copper.openings = ids.len();
        copper
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quick_sizes_are_even_and_not_much_larger() {
        for at_least in 1..2000 {
            let size = quick_size(f64::from(at_least));
            assert!(size.is_multiple_of(2) && size >= at_least as usize && size <= at_least as usize + at_least as usize / 8 + 2);
        }
    }

    #[test]
    fn a_hatch_has_its_share_of_copper_and_whole_openings() {
        for is_diagonal in [false, true] {
            let hatch = PlanarHatch { bar_m: 0.2e-3, gap_m: 0.6e-3, is_diagonal, shift_m: 0.13e-3, thickness_m: 0.0 };
            let grid = Grid { nx: 40, ny: 120, period_m: hatch.period_m(), width_m: 3.0 * hatch.period_m() };
            let copper = Copper::of_hatch(&hatch, &grid, 0.0);
            let share = copper.share.iter().sum::<f64>() / grid.pixels() as f64;
            assert!((share - 0.4375).abs() < 0.01, "{share}");
            // Two per period at 45°, as each is a square on its corner
            assert_eq!(copper.openings, if is_diagonal { 6 } else { 3 });
            for opening in 0..copper.openings as u32 {
                let count = copper.opening.iter().filter(|&&at| at == opening).count();
                let expected = 0.36e-6 / grid.side_m().powi(2);
                assert!((count as f64 / expected - 1.0).abs() < 0.25, "{count} of {expected}");
            }
            let furthest = copper.from_middle_m.iter().fold(0.0_f64, |most, y| most.max(y.abs()));
            assert!(furthest <= 0.51 * hatch.period_m(), "{furthest}");
        }
    }
}
