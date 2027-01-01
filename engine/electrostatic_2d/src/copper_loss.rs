//! How much resistance the copper of a line has, from the field that was solved for its impedance.
//!
//! At high frequency the current only flows in a thin skin. Its field reaches into the copper as if every surface was a
//! little further back, so the resistance is how much the inductance grows when all surfaces recede (Wheeler's rule).
//! That is a derivative of the energy of the field, and to first order the field itself stays as it is. So nothing is
//! solved again.
//!
//! The usual way is to add up the square of the current along the surface, but at a sharp corner that has no limit on
//! any grid. Here the cells between two surfaces share the stretch, and the one at the corner hardly changes.
//!
//! The sides of etched copper are slanted. The grid lines through the two ends of such a side move with its corners,
//! and those between them in proportion. The side goes there too, so its place between the nodes stays the same.
//!
//! @design(solver/via_25d#loss-in-the-copper)

use crate::{DiscreteScene2d, NetId};

/// How fast a grid line goes when all copper recedes by a metre each second, where that is given.
type Given = Vec<Option<f64>>;

/// The speeds of all `lines`: those between two given ones go in proportion. The outer lines stay.
fn fill_in(lines: &[f64], given: &[Option<f64>]) -> Vec<f64> {
    let last = lines.len() - 1;
    let mut speeds = vec![0.0; lines.len()];
    let mut before = 0;
    for next in 1..=last {
        let Some(to) = (if next == last { Some(0.0) } else { given[next] }) else { continue };
        let from = speeds[before];
        for line in before + 1..=next {
            let share = (lines[line] - lines[before]) / (lines[next] - lines[before]);
            speeds[line] = from + share * (to - from);
        }
        before = next;
    }
    speeds
}

/// Which way the surface goes between a cell and the one after it.
fn surface_between(is_metal_before: bool, is_metal_after: bool) -> Option<f64> {
    match (is_metal_before, is_metal_after) {
        (false, true) => Some(1.0),
        (true, false) => Some(-1.0),
        _ => None,
    }
}

/// Of one line, from two places along it. `Err` if it would have to go two ways.
fn agree(a: Option<f64>, b: Option<f64>) -> Result<Option<f64>, ()> {
    match (a, b) {
        (Some(a), Some(b)) if (a - b).abs() > 1e-6 => Err(()),
        _ => Ok(a.or(b)),
    }
}

/// The cells that a slanted side goes through: from column and row `from` up to `to`.
struct SlantCells {
    from: [usize; 2],
    to: [usize; 2],
    /// Grid line along `y`, and row, of both ends.
    ends: [[usize; 2]; 2],
    inward: [f64; 2],
}

/// The copper of a scene on its grid.
struct Copper<'a> {
    scene: &'a DiscreteScene2d,
    slants: Vec<SlantCells>,
}

impl<'a> Copper<'a> {
    fn new(scene: &'a DiscreteScene2d) -> Option<Self> {
        let grid = scene.grid();
        let nearest = |lines: &[f64], at: f64| {
            let after = lines.partition_point(|&line| line < at).min(lines.len() - 1);
            let before = after.saturating_sub(1);
            if at - lines[before] < lines[after] - at { before } else { after }
        };
        let slants = scene.slants.as_ref()?.iter().map(|slant| {
            let ends = slant.ends.map(|[x, y]| [nearest(grid.x_lines(), x), nearest(grid.y_lines(), y)]);
            let [a, b] = ends;
            SlantCells {
                from: [a[0].min(b[0]), a[1].min(b[1])],
                to: [a[0].max(b[0]), a[1].max(b[1])],
                ends,
                inward: slant.inward,
            }
        });
        // One that leans by less than a cell is upright on the grid
        let slants = slants.filter(|slant| slant.from[0] < slant.to[0] && slant.from[1] < slant.to[1]).collect();
        Some(Self { scene, slants })
    }

    fn net(&self, i: usize, j: usize) -> Option<NetId> {
        self.scene.node_net(i, j)
    }

    fn is_metal(&self, i: usize, j: usize) -> bool {
        let own = self.net(i, j);
        let others = [self.net(i + 1, j), self.net(i, j + 1), self.net(i + 1, j + 1)];
        own.is_some() && others.iter().all(|other| *other == own)
    }

    fn is_slanted(&self, i: usize, j: usize) -> bool {
        let is_in = |s: &SlantCells| (s.from[0]..s.to[0]).contains(&i) && (s.from[1]..s.to[1]).contains(&j);
        self.slants.iter().any(is_in)
    }

    /// The surface between two cells, apart from slanted ones.
    fn surface(&self, before: [usize; 2], after: [usize; 2]) -> Option<f64> {
        let [a, b] = [before, after];
        let surface = surface_between(self.is_metal(a[0], a[1]), self.is_metal(b[0], b[1]))?;
        let is_straight = !self.is_slanted(a[0], a[1]) && !self.is_slanted(b[0], b[1]);
        is_straight.then_some(surface)
    }

    /// Whether the node is on copper without thickness.
    fn is_sheet(&self, i: usize, j: usize) -> bool {
        let grid = self.scene.grid();
        let near = |k: usize, count: usize| k.saturating_sub(1)..=k.min(count - 1);
        let has_metal = |ci: usize, cj: usize| self.is_metal(ci, cj) || self.is_slanted(ci, cj);
        self.net(i, j).is_some() && !near(j, grid.ny()).any(|cj| near(i, grid.nx()).any(|ci| has_metal(ci, cj)))
    }

    /// The speeds of the grid lines along `x`.
    fn speeds_y(&self) -> Option<Vec<f64>> {
        let grid = self.scene.grid();
        let (nx, ny) = (grid.nx(), grid.ny());
        let mut given: Given = vec![None; ny + 1];
        for (j, given) in given.iter_mut().enumerate().take(ny).skip(1) {
            for i in 0..nx {
                *given = agree(*given, self.surface([i, j - 1], [i, j])).ok()?;
            }
            // Along a sheet, its nodes can move without changing it. Its ends can't, nor can it move sideways
            let holds = |i: usize| self.is_sheet(i, j) && !is_inside(self.net(i, j - 1), self.net(i, j + 1));
            if given.is_none() && (0..=nx).any(holds) {
                *given = Some(0.0);
            }
        }
        Some(fill_in(grid.y_lines(), &given))
    }

    /// The speeds of the nodes along `x`, for each grid line along `x`. Copper on another layer can have its sides
    /// elsewhere, so they differ. Between the layers, each node goes in proportion.
    fn speeds_x(&self, speeds_y: &[f64]) -> Option<Vec<Vec<f64>>> {
        let grid = self.scene.grid();
        let (nx, ny) = (grid.nx(), grid.ny());
        let mut rows: Vec<Given> = Vec::with_capacity(ny);
        for j in 0..ny {
            let mut row: Given = vec![None; nx + 1];
            for (i, given) in row.iter_mut().enumerate().take(nx).skip(1) {
                *given = self.surface([i - 1, j], [i, j]);
            }
            for slant in self.slants.iter().filter(|slant| (slant.from[1]..slant.to[1]).contains(&j)) {
                for [i, end_j] in slant.ends {
                    // How far a surface recedes is how far it goes inwards. Up or down, the corner goes with the
                    // horizontal surface there
                    let inward = slant.inward;
                    let speed = (1.0 - speeds_y[end_j] * inward[1]) / inward[0];
                    row[i] = agree(row[i], Some(speed)).ok()?;
                }
            }
            rows.push(row);
        }

        let mut lines: Vec<Option<Vec<f64>>> = Vec::with_capacity(ny + 1);
        for j in 0..=ny {
            let mut given: Given = vec![None; nx + 1];
            for row in &rows[j.saturating_sub(1)..=j.min(ny - 1)] {
                for (given, other) in given.iter_mut().zip(row) {
                    *given = agree(*given, *other).ok()?;
                }
            }
            for (i, given) in given.iter_mut().enumerate().take(nx).skip(1) {
                let is_end = || self.is_sheet(i, j) && !is_inside(self.net(i - 1, j), self.net(i + 1, j));
                if given.is_none() && is_end() {
                    *given = Some(0.0);
                }
            }
            lines.push(given.iter().any(Option::is_some).then(|| fill_in(grid.x_lines(), &given)));
        }
        Some(fill_between(grid.y_lines(), lines).unwrap_or_else(|| vec![vec![0.0; nx + 1]; ny + 1]))
    }
}

fn is_inside(before: Option<NetId>, after: Option<NetId>) -> bool {
    before.is_some() && before == after
}

/// Gives the lines without speeds those of the lines around them, in proportion. `None` if there are none at all.
fn fill_between(at: &[f64], lines: Vec<Option<Vec<f64>>>) -> Option<Vec<Vec<f64>>> {
    let known: Vec<usize> = (0..lines.len()).filter(|&j| lines[j].is_some()).collect();
    let (first, last) = (*known.first()?, *known.last()?);
    let speeds = |j: usize| lines[j].as_ref().expect("a line with speeds");
    let fill = |j: usize| {
        let after = known.partition_point(|&k| k < j);
        let next = known.get(after).copied().unwrap_or(last);
        let before = if next == j { j } else { after.checked_sub(1).map_or(first, |k| known[k]) };
        if before == next {
            return speeds(next).clone();
        }
        let share = (at[j] - at[before]) / (at[next] - at[before]);
        speeds(before).iter().zip(speeds(next)).map(|(a, b)| a + share * (b - a)).collect()
    };
    Some((0..lines.len()).map(fill).collect())
}

/// Resistance of a metre of the line for each ohm that a square of its surface has: how many squares lie one after the
/// other in a metre. That of a wide trace is about `2 / width`. All copper counts, the ground too. Copper without
/// thickness doesn't, as a perfect sheet has no loss.
///
/// `volts` is the field in vacuum, with 1 V between what carries the current out and what carries it back. `None` for
/// copper that is neither made of rectangles nor of traces with slanted sides.
pub(crate) fn squares_per_m(scene: &DiscreteScene2d, volts: &[f64]) -> Option<f64> {
    let grid = scene.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    let copper = Copper::new(scene)?;
    let speed_y = copper.speeds_y()?;
    let speed_x = copper.speeds_x(&speed_y)?;

    let (dx, dy) = (grid.dx(), grid.dy());
    let stretch_y: Vec<f64> = speed_y.windows(2).map(|pair| pair[1] - pair[0]).collect();
    let stretch_x = |i: usize, j: usize| speed_x[j][i + 1] - speed_x[j][i];
    // Halfway between two lines along `x`
    let stretch_x_above = |i: usize, j: usize| 0.5 * (stretch_x(i, j) + stretch_x(i, j + 1));
    // Half of the cells on both sides of a node
    let around = |size: &dyn Fn(usize) -> f64, k: usize, count: usize| {
        let after = if k < count { size(k) } else { 0.0 };
        0.5 * (after + if k > 0 { size(k - 1) } else { 0.0 })
    };
    let at = |i: usize, j: usize| volts[grid.node_index(i, j)];
    // Of the energy in the field over ε0, and how fast it changes
    let (mut energy, mut change) = (0.0, 0.0);
    // An edge with a slanted side on it is only open in part, and that part stretches like all of it
    let mut add = |volts: f64, open: f64, [length, width]: [f64; 2], [longer, wider]: [f64; 2]| {
        let weight = 0.5 * volts * volts / (open * length);
        energy += weight * width;
        change += weight * (wider - width * longer / length);
    };
    for j in 0..=ny {
        let widths = [around(&|k| dy[k], j, ny), around(&|k| stretch_y[k], j, ny)];
        for (i, &length) in dx.iter().enumerate() {
            let sizes = [length, widths[0]];
            add(at(i + 1, j) - at(i, j), scene.open_fraction_x(i, j), sizes, [stretch_x(i, j), widths[1]]);
        }
    }
    for i in 0..=nx {
        let width = around(&|k| dx[k], i, nx);
        for j in 0..ny {
            let wider = around(&|k| stretch_x_above(k, j), i, nx);
            add(at(i, j + 1) - at(i, j), scene.open_fraction_y(i, j), [dy[j], width], [stretch_y[j], wider]);
        }
    }
    // Where the lines above and below go to different places, the cells between them lean
    for (j, &height) in dy.iter().enumerate() {
        for (i, &length) in dx.iter().enumerate() {
            let slope = |i: usize| speed_x[j + 1][i] - speed_x[j][i];
            let lean = 0.5 * (slope(i) + slope(i + 1)) / height;
            if lean != 0.0 {
                let along_x = |j: usize| (at(i + 1, j) - at(i, j)) / (scene.open_fraction_x(i, j) * length);
                let along_y = |i: usize| (at(i, j + 1) - at(i, j)) / (scene.open_fraction_y(i, j) * height);
                let product = 0.25 * (along_x(j) + along_x(j + 1)) * (along_y(i) + along_y(i + 1));
                change -= product * lean * length * height;
            }
        }
    }
    // With C = 2 ε0 energy, L = μ0 ε0 / C and R = Rs / μ0 * dL
    (energy > 0.0).then(|| -0.5 * change / (energy * energy))
}
