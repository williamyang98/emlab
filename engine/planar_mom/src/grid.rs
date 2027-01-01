//! [`Grid`], the cells that a period of the line is cut into, and [`Copper`], how much of each is copper.
//!
//! @design(solver/planar_mom#one-period-in-cells)

use std::collections::HashMap;

use crate::line::{PlanarHatch, PlanarLine, Sheets};

/// Cells across the narrowest bar, gap or trace, and between two sheets.
const CELLS_ACROSS: f64 = 4.0;
/// Cells are made larger if there would be more than this on a sheet.
const MAX_CELLS: f64 = 160e3;
/// Room beside the outermost copper, for a line that is open on one side, in heights above the plane.
const HEIGHTS_BESIDE: f64 = 15.0;
/// The same between two planes, in distances between the planes. The field fades much sooner there.
const SPACINGS_BESIDE: f64 = 3.0;
/// The least room in periods of the hatch: open on one side, and between two planes.
const PERIODS_BESIDE: [f64; 2] = [3.0, 1.5];

/// Half a period of the line, `nx` by `ny` cells. A hatch looks the same in both directions along the line, from where
/// its bars cross and from the middle of an opening. So the other half is the mirror image of this one, and so are the
/// charge and the current on it. Across the line, it repeats.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    pub nx: usize,
    pub ny: usize,
    /// Along the line and across it (metres).
    pub half_period_m: f64,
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
        let on_planes = line.plane_strips_m.iter().flatten().copied();
        let sides = line.strips.iter().flat_map(|strip| strip.y_m).filter(|y| y.is_finite()).chain(on_planes);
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
        let strips = strips.chain(line.plane_strips_m.iter().map(|[from, to]| to - from));
        let gaps = line.strips.windows(2).map(|pair| pair[1].y_m[0] - pair[0].y_m[1]);
        let bars = hatches().flat_map(|hatch| [hatch.bar_m, hatch.gap_m]);
        let smallest = strips.chain(gaps).chain(bars).chain(heights.iter().copied()).fold(f64::INFINITY, f64::min);
        let area = width_m * period_m.unwrap_or(0.0);
        let cell_m = line.cell_m.unwrap_or((smallest / CELLS_ACROSS).max((area / MAX_CELLS).sqrt()));
        let ny = quick_size(width_m / cell_m);
        let nx = period_m.map_or(1, |period_m| quick_size(period_m / cell_m) / 2);
        Self { nx, ny, half_period_m: period_m.map_or(width_m / ny as f64, |period_m| 0.5 * period_m), width_m }
    }

    /// The same across a line that is the same all along.
    pub fn uniform_along(self) -> Self {
        Self { nx: 1, half_period_m: self.width_m / self.ny as f64, ..self }
    }

    pub fn cells(&self) -> usize {
        self.nx * self.ny
    }

    /// Size of a cell along the line and across it.
    pub fn cell_m(&self) -> [f64; 2] {
        [self.half_period_m / self.nx as f64, self.width_m / self.ny as f64]
    }

    /// Side of a square with the area of a cell.
    pub fn side_m(&self) -> f64 {
        let [x, y] = self.cell_m();
        (x * y).sqrt()
    }

    /// Turns a sum over the cells of something per area into that per metre of the line.
    pub fn sum_to_per_metre(&self) -> f64 {
        self.cell_m()[1] / self.nx as f64
    }

    /// The cell on the other side of the line.
    pub fn across_the_line(&self, cell: usize) -> usize {
        let j = cell % self.ny;
        cell - j + (self.ny - 1 - j)
    }

    /// The middle of a cell. The middle of the line is at 0.
    pub fn middle_m(&self, cell: usize) -> [f64; 2] {
        let [x, y] = self.cell_m();
        let (i, j) = (cell / self.ny, cell % self.ny);
        [(i as f64 + 0.5) * x, (j as f64 + 0.5) * y - 0.5 * self.width_m]
    }
}

/// An opening of a hatch or a gap beside the strips: no cell is in this one.
pub(crate) const NO_OPENING: u32 = u32::MAX;

/// The copper on one sheet, per cell.
pub(crate) struct Copper {
    /// The part that is copper.
    pub share: Vec<f64>,
    /// Which opening of the hatch the cell is in, also if only partly. A strip across one leaves two.
    pub opening: Vec<u32>,
    pub openings: usize,
    /// From the middle of that opening across the line (metres).
    pub from_middle_m: Vec<f64>,
    /// Which strip the cell is on. Only for the sheet of the strips.
    pub strip: Vec<Option<usize>>,
}

/// The part of a cell that is copper, whose middle is `inside` an edge by this many cells.
fn covered(inside: f64) -> f64 {
    (inside + 0.5).clamp(0.0, 1.0)
}

/// The part of a cell that a straight strip covers, which is wider by `grow` cells on both sides. The middle of the cell
/// is at `y`.
fn covered_by_strip(y: f64, [from, to]: [f64; 2], cell_m: f64, grow: f64) -> f64 {
    let inside = (y - from).min(to - y) / cell_m + grow;
    // One that is narrower than a cell can't cover all of it
    covered(inside).min((to - from) / cell_m)
}

impl Copper {
    /// All copper is wider by `grow` cells on every side.
    pub fn of_strips(line: &PlanarLine, grid: &Grid, grow: f64) -> Self {
        let [_, cell_m] = grid.cell_m();
        let of_row: Vec<(f64, Option<usize>)> = (0..grid.ny)
            .map(|j| {
                let [_, y] = grid.middle_m(j);
                let on = line.strips.iter().enumerate();
                let on = on.map(|(i, strip)| (covered_by_strip(y, strip.y_m, cell_m, grow), i));
                on.filter(|on| on.0 > 0.0).max_by(|a, b| a.0.total_cmp(&b.0)).map_or((0.0, None), |(share, i)| (share, Some(i)))
            })
            .collect();
        let all = || (0..grid.nx).flat_map(|_| of_row.iter());
        Self {
            share: all().map(|on| on.0).collect(),
            opening: vec![NO_OPENING; grid.cells()],
            openings: 0,
            from_middle_m: vec![0.0; grid.cells()],
            strip: all().map(|on| on.1).collect(),
        }
    }

    /// Like [`Self::of_strips`], with `strips` of copper over the hatch.
    pub fn of_hatch(hatch: &PlanarHatch, strips: &[[f64; 2]], grid: &Grid, grow: f64) -> Self {
        let (pitch_m, side_m) = (hatch.pitch_m(), grid.side_m());
        let [_, cell_m] = grid.cell_m();
        // How many strips there are up to `y`, as they repeat after the width too
        let strips_upto = |y: f64| {
            let turns = (y / grid.width_m + 0.5).floor();
            let within = y - turns * grid.width_m;
            let passed = strips.iter().filter(|[from, to]| 0.5 * (from + to) <= within).count();
            turns as i64 * strips.len() as i64 + passed as i64
        };
        let half_diagonal = std::f64::consts::FRAC_1_SQRT_2;
        // How often the hatch repeats across the line
        let repeats = (grid.width_m / hatch.period_m()).round() as i64;
        let mut ids = HashMap::new();
        // Most cells are in the same opening as the one before
        let mut last = None;
        let mut copper = Self {
            share: Vec::with_capacity(grid.cells()),
            opening: Vec::with_capacity(grid.cells()),
            openings: 0,
            from_middle_m: Vec::with_capacity(grid.cells()),
            strip: vec![None; grid.cells()],
        };
        for cell in 0..grid.cells() {
            let [x, from_line] = grid.middle_m(cell);
            let y = from_line + hatch.shift_m;
            let [u, v] = if hatch.is_diagonal { [half_diagonal * (x + y), half_diagonal * (y - x)] } else { [x, y] };
            // The opening that is nearest, and how far inside its edges
            let [i, j] = [u, v].map(|at| (at / pitch_m).floor());
            let [middle_u, middle_v] = [i, j].map(|at| (at + 0.5) * pitch_m);
            let open = |from_middle: f64| covered((0.5 * hatch.gap_m - from_middle.abs()) / side_m - grow);
            let on_strip = strips.iter().map(|&strip| covered_by_strip(from_line, strip, cell_m, grow)).fold(0.0, f64::max);
            let share = 1.0 - open(u - middle_u) * open(v - middle_v) * (1.0 - on_strip);
            let middle_y = if hatch.is_diagonal { half_diagonal * (middle_u + middle_v) } else { middle_v };
            copper.from_middle_m.push(y - middle_y);
            copper.share.push(share);
            if share >= 1.0 {
                copper.opening.push(NO_OPENING);
                continue;
            }
            let (i, j) = (i as i64, j as i64);
            // The same after a period along the line and after the width
            let place = if hatch.is_diagonal {
                ((i - j).rem_euclid(2), (i + j).rem_euclid(2 * repeats))
            } else {
                (0, j.rem_euclid(repeats))
            };
            // On which side of a strip that crosses the opening
            let part = strips_upto(from_line) - strips_upto(middle_y - hatch.shift_m);
            let key = (place, part);
            let opening = match last {
                Some((last, opening)) if last == key => opening,
                _ => {
                    let next = ids.len() as u32;
                    *ids.entry(key).or_insert(next)
                }
            };
            last = Some((key, opening));
            copper.opening.push(opening);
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
            let grid = Grid { nx: 20, ny: 120, half_period_m: 0.5 * hatch.period_m(), width_m: 3.0 * hatch.period_m() };
            let copper = Copper::of_hatch(&hatch, &[], &grid, 0.0);
            let share = copper.share.iter().sum::<f64>() / grid.cells() as f64;
            assert!((share - 0.4375).abs() < 0.01, "{share}");
            // Two per period at 45°, as each is a square on its corner
            assert_eq!(copper.openings, if is_diagonal { 6 } else { 3 });
            for opening in 0..copper.openings as u32 {
                let count = copper.opening.iter().filter(|&&at| at == opening).count();
                // Half of it is in the other half of the period
                let expected = 0.18e-6 / grid.side_m().powi(2);
                assert!((count as f64 / expected - 1.0).abs() < 0.25, "{count} of {expected}");
            }
            let furthest = copper.from_middle_m.iter().fold(0.0_f64, |most, y| most.max(y.abs()));
            assert!(furthest <= 0.51 * hatch.period_m(), "{furthest}");
        }
    }

    /// Two cells have the same opening if there is a way between them that isn't blocked by copper, and only then.
    #[test]
    fn strips_over_a_hatch_cut_its_openings_in_two() {
        for is_diagonal in [false, true] {
            for (gap_m, inner, outer) in [(0.6e-3, 0.3e-3, 0.7e-3), (0.6e-3, 0.45e-3, 0.52e-3), (2.0e-3, 0.3e-3, 0.5e-3)] {
                let hatch = PlanarHatch { bar_m: 0.2e-3, gap_m, is_diagonal, shift_m: 0.13e-3, thickness_m: 0.0 };
                let period_m = hatch.period_m();
                let grid = Grid { nx: (0.5 * period_m / 0.02e-3) as usize, ny: (3.0 * period_m / 0.02e-3) as usize, half_period_m: 0.5 * period_m, width_m: 3.0 * period_m };
                let strips = [[-outer, -inner], [inner, outer]];
                let plain = Copper::of_hatch(&hatch, &[], &grid, 0.0);
                let copper = Copper::of_hatch(&hatch, &strips, &grid, 0.0);
                let mut found = vec![None; copper.openings];
                let mut seen = vec![false; grid.cells()];
                for start in 0..grid.cells() {
                    let y = grid.middle_m(start)[1].abs();
                    if y > inner + 0.02e-3 && y < outer - 0.02e-3 {
                        assert_eq!((copper.share[start], copper.opening[start]), (1.0, NO_OPENING));
                    } else if y < inner - 0.02e-3 || y > outer + 0.02e-3 {
                        assert_eq!(copper.share[start], plain.share[start]);
                    }
                    if seen[start] || copper.share[start] > 0.0 {
                        continue;
                    }
                    let opening = copper.opening[start];
                    assert_eq!(found[opening as usize].replace(start), None, "one opening in two places");
                    let mut next = vec![start];
                    seen[start] = true;
                    while let Some(cell) = next.pop() {
                        assert_eq!(copper.opening[cell], opening);
                        let (i, j) = (cell / grid.ny, cell % grid.ny);
                        let beside = [((i + 1).min(grid.nx - 1), j), (i.saturating_sub(1), j), (i, j + 1), (i, j + grid.ny - 1)];
                        for at in beside.map(|(i, j)| i * grid.ny + j % grid.ny) {
                            if !seen[at] && copper.share[at] == 0.0 {
                                seen[at] = true;
                                next.push(at);
                            }
                        }
                    }
                }
                assert!(copper.openings > plain.openings, "{} of {}", copper.openings, plain.openings);
            }
        }
    }
}
