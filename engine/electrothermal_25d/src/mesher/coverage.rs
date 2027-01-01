//! How much of the sides between cells is copper.
//!
//! @design(solver/electrothermal_25d#from-shapes-to-resistors)

use planar_shapes::{Interval, paint};

use crate::{NetId, SheetOp, network::Grid};

/// How many cuts share the shapes that they may cross.
const CUTS_IN_BAND: usize = 32;

/// The shapes of a layer, by where they are.
pub(super) struct Painted<'a> {
    ops: &'a [SheetOp],
    boxes: Vec<([f64; 2], [f64; 2])>,
}

impl<'a> Painted<'a> {
    pub fn new(ops: &'a [SheetOp]) -> Self {
        Self { ops, boxes: ops.iter().map(|op| op.shape().aabb()).collect() }
    }

    /// Those that reach into the band from `first` to `last` along an axis.
    pub fn near(&self, axis: usize, first: f64, last: f64) -> Vec<&'a SheetOp> {
        let is_near = |(min, max): &([f64; 2], [f64; 2])| min[axis] <= last && max[axis] >= first;
        self.boxes.iter().zip(self.ops).filter(|(bounds, _)| is_near(bounds)).map(|(_, op)| op).collect()
    }
}

/// What a cut through `middle` goes over, up to `half` to both sides of it along x or y.
pub(super) fn cut(ops: &[&SheetOp], middle: [f64; 2], along_y: bool, half: f64) -> Vec<Interval<Option<NetId>>> {
    let direction = if along_y { [0.0, 1.0] } else { [1.0, 0.0] };
    let steps = ops.iter().map(|op| {
        let hits = op.shape().intersect_cut_line(middle, direction, half);
        (hits, if let SheetOp::Add { net, .. } = op { Some(*net) } else { None })
    });
    paint(steps, |net, next| net == next)
}

/// How much of the line between each node and the next copper covers, 0 to 1: in x, and in y. The line is `at` of the way
/// from one node to the other. There are `kinds` of copper, and `kind_of` a net says which it is, or `None` to leave it out.
pub(super) fn covered(
    ops: &[SheetOp],
    grid: &Grid,
    at: f64,
    kinds: usize,
    kind_of: impl Fn(Option<NetId>) -> Option<usize>,
) -> Vec<[Vec<f64>; 2]> {
    scope::scope!("covered");
    let cell = grid.cell_m;
    let mut shares = vec![[vec![0.0; grid.nodes()], vec![0.0; grid.nodes()]]; kinds];
    let painted = Painted::new(ops);
    for is_y in [false, true] {
        // A cut goes along all lines between two columns, or two rows
        let (cuts, along) = if is_y { (grid.ny - 1, grid.nx) } else { (grid.nx - 1, grid.ny) };
        let half = 0.5 * along as f64 * cell;
        let axis = usize::from(is_y);
        let across = |cut: usize| (cut as f64 + at) * cell;
        let mut band = Vec::new();
        for index in 0..cuts {
            if index % CUTS_IN_BAND == 0 {
                let [first, last] = [index, index + CUTS_IN_BAND].map(|cut| grid.origin[axis] + across(cut));
                band = painted.near(axis, first, last);
            }
            let mut middle = grid.origin;
            middle[axis] += across(index);
            middle[1 - axis] += half - 0.5 * cell;
            for interval in cut(&band, middle, !is_y, half) {
                let Some(kind) = kind_of(interval.of) else { continue };
                for (k, share) in cells_of(&interval, half, cell, along) {
                    let node = if is_y { grid.index(k, index) } else { grid.index(index, k) };
                    let sum = &mut shares[kind][axis][node];
                    *sum = f64::min(*sum + share, 1.0);
                }
            }
        }
    }
    shares
}

/// How much of each cell along a cut an interval covers. The cut has `along` of them, and goes `half` to both sides.
fn cells_of<T>(interval: &Interval<T>, half: f64, cell: f64, along: usize) -> impl Iterator<Item = (usize, f64)> + use<T> {
    let [start, end] = [interval.u0, interval.u1].map(|u| ((u + half) / cell).clamp(0.0, along as f64));
    let share = move |k: usize| (end.min(k as f64 + 1.0) - start.max(k as f64)).max(0.0);
    (start as usize..(end.ceil() as usize).min(along)).map(move |k| (k, share(k)))
}

/// How much of the area of each cell is copper, 0 to 1, from some lines through it.
pub(super) fn of_cells(ops: &[SheetOp], grid: &Grid) -> Vec<f64> {
    const LINES: usize = 8;
    let half = 0.5 * grid.nx as f64 * grid.cell_m;
    let painted = Painted::new(ops);
    let mut shares = vec![0.0; grid.nodes()];
    for j in 0..grid.ny {
        let near = painted.near(1, grid.y(j) - 0.5 * grid.cell_m, grid.y(j) + 0.5 * grid.cell_m);
        for line in 0..LINES {
            let y = grid.y(j) + ((line as f64 + 0.5) / LINES as f64 - 0.5) * grid.cell_m;
            for interval in cut(&near, [grid.origin[0] + half - 0.5 * grid.cell_m, y], false, half) {
                for (i, share) in cells_of(&interval, half, grid.cell_m, grid.nx) {
                    shares[grid.index(i, j)] += share / LINES as f64;
                }
            }
        }
    }
    shares
}
