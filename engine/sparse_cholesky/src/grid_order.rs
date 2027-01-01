//! The order in which to eliminate the unknowns of a grid, for its sparse Cholesky factorisation.
//!
//! It decides how many entries the factor has, and so how long everything takes. This is nested dissection:
//! a line of nodes that parts the grid in two comes last, and each half is ordered in the same way. A node is only
//! connected to the four next to it, so a diagonal line parts them too, with about 1.4 times fewer nodes for the same
//! area than a straight one. The usual approximate minimum degree order doesn't know that the matrix is of a grid. For
//! the cross-sections of two real traces it gives about 10 % more entries, and takes several times as long to find.
//!
//! For several grids on top of each other, take the order of one, with all that are above each other in place of each node.

/// The order in which to eliminate the unknowns of a grid of `mx` by `my` nodes. `unknowns` has the one of each node,
/// row by row, and `None` where there is none.
pub fn grid_order(mx: usize, my: usize, unknowns: &[Option<usize>]) -> Vec<usize> {
    scope::scope!("grid_order");
    let mut order = Vec::with_capacity(mx * my);
    order_block(&|i, j| unknowns[j * mx + i], [0, mx], [0, my], &mut order);
    order
}

/// The unknown at column `i` and row `j`.
type UnknownAt<'a> = &'a dyn Fn(usize, usize) -> Option<usize>;

/// Orders the nodes in two ranges. Long blocks are cut across until they aren't, as [`Diagonals`] needs memory for the
/// square of their length.
fn order_block(unknown_at: UnknownAt<'_>, x: [usize; 2], y: [usize; 2], order: &mut Vec<usize>) {
    let [width, height] = [x[1] - x[0], y[1] - y[0]];
    if width > 3 * height.max(1) {
        let middle = x[0] + width / 2;
        order_block(unknown_at, [x[0], middle], y, order);
        order_block(unknown_at, [middle + 1, x[1]], y, order);
        order.extend((y[0]..y[1]).filter_map(|j| unknown_at(middle, j)));
    } else if height > 3 * width.max(1) {
        order_block(&|j, i| unknown_at(i, j), y, x, order);
    } else if width > 0 && height > 0 {
        let diagonals = Diagonals::new(unknown_at, x, y);
        diagonals.order([0, diagonals.side], [0, diagonals.side], order);
    }
}

/// The nodes of a block by the two diagonals that they are on: `u = i + j`, and `v = i - j` from the lowest one. Going
/// to the next node changes both by one.
struct Diagonals {
    /// How many there are in each direction.
    side: usize,
    /// The unknown at `(u, v)`, row by row in `v`, or [`Self::NONE`].
    unknowns: Vec<u32>,
    /// How many unknowns have a lower `u` and a lower `v`, with one more row and column than there are.
    counts: Vec<u32>,
}

impl Diagonals {
    const NONE: u32 = u32::MAX;

    fn new(unknown_at: UnknownAt<'_>, x: [usize; 2], y: [usize; 2]) -> Self {
        let [width, height] = [x[1] - x[0], y[1] - y[0]];
        let side = width + height - 1;
        let mut unknowns = vec![Self::NONE; side * side];
        for j in 0..height {
            for i in 0..width {
                if let Some(unknown) = unknown_at(x[0] + i, y[0] + j) {
                    unknowns[(i + height - 1 - j) * side + i + j] = unknown as u32;
                }
            }
        }
        let mut counts = vec![0; (side + 1) * (side + 1)];
        for v in 0..side {
            let mut in_row = 0;
            for u in 0..side {
                in_row += u32::from(unknowns[v * side + u] != Self::NONE);
                counts[(v + 1) * (side + 1) + u + 1] = counts[v * (side + 1) + u + 1] + in_row;
            }
        }
        Self { side, unknowns, counts }
    }

    fn count(&self, u: [usize; 2], v: [usize; 2]) -> u32 {
        let below = |u: usize, v: usize| self.counts[v * (self.side + 1) + u];
        below(u[1], v[1]) + below(u[0], v[0]) - below(u[0], v[1]) - below(u[1], v[0])
    }

    fn push(&self, u: [usize; 2], v: [usize; 2], order: &mut Vec<usize>) {
        for v in v[0]..v[1] {
            let row = &self.unknowns[v * self.side + u[0]..v * self.side + u[1]];
            order.extend(row.iter().filter(|&&unknown| unknown != Self::NONE).map(|&unknown| unknown as usize));
        }
    }

    fn order(&self, u: [usize; 2], v: [usize; 2], order: &mut Vec<usize>) {
        let total = self.count(u, v);
        if total <= 2 {
            return self.push(u, v, order);
        }
        // The line with the fewest nodes for how evenly it parts the others
        let mut best = (0.0, true, u[0]);
        for is_u in [true, false] {
            let [start, end] = if is_u { u } else { v };
            let mut before = 0;
            for line in start..end {
                let with_line = if is_u { self.count([start, line + 1], v) } else { self.count(u, [start, line + 1]) };
                let (on_line, after) = (with_line - before, total - with_line);
                let score = f64::from(before + 1) * f64::from(after + 1) / f64::from(on_line.max(1));
                if score > best.0 {
                    best = (score, is_u, line);
                }
                before = with_line;
            }
        }
        let (_, is_u, line) = best;
        let parts = |[start, end]: [usize; 2]| [[start, line], [line + 1, end], [line, line + 1]];
        if is_u {
            let [before, after, on_line] = parts(u);
            self.order(before, v, order);
            self.order(after, v, order);
            self.push(on_line, v, order);
        } else {
            let [before, after, on_line] = parts(v);
            self.order(u, before, order);
            self.order(u, after, order);
            self.push(u, on_line, order);
        }
    }
}

#[cfg(test)]
mod tests {
    use faer::sparse::SparseColMat;
    use super::*;
    use crate::Cholesky;

    /// Numbers the nodes of a grid that `is_free` picks.
    fn unknowns(mx: usize, my: usize, is_free: impl Fn(usize, usize) -> bool) -> Vec<Option<usize>> {
        let mut next = 0..;
        let nodes = (0..my).flat_map(|j| (0..mx).map(move |i| (i, j)));
        nodes.map(|(i, j)| if is_free(i, j) { next.next() } else { None }).collect()
    }

    #[test]
    fn every_unknown_is_eliminated_once() {
        let is_free = |i: usize, j: usize| !((3..9).contains(&i) && (2..5).contains(&j)) && (i * j) % 7 != 3;
        for (mx, my) in [(1, 1), (2, 1), (1, 40), (40, 1), (20, 30), (200, 11), (11, 200)] {
            for unknowns in [unknowns(mx, my, |_, _| true), unknowns(mx, my, is_free), unknowns(mx, my, |_, _| false)] {
                let mut order = grid_order(mx, my, &unknowns);
                order.sort_unstable();
                assert!(order.into_iter().eq(0..unknowns.iter().flatten().count()), "{mx} x {my}");
            }
        }
    }

    /// The matrix of a grid with grounded walls.
    fn matrix(m: usize) -> SparseColMat<usize, f64> {
        let entries = (0..m * m).flat_map(|k| {
            let x = (k % m + 1 < m).then_some((k + 1, k, -1.0));
            let y = (k + m < m * m).then_some((k + m, k, -1.0));
            [Some((k, k, 4.0)), x, y].into_iter().flatten()
        });
        let entries: Vec<_> = entries.map(|(row, col, value)| faer::sparse::Triplet::new(row, col, value)).collect();
        SparseColMat::try_new_from_triplets(m * m, m * m, &entries).unwrap()
    }

    #[test]
    fn the_factor_is_smaller_than_with_the_usual_order() {
        const M: usize = 150;
        let matrix = matrix(M);
        let own = Cholesky::new(&matrix, Some(&grid_order(M, M, &unknowns(M, M, |_, _| true)))).unwrap();
        let usual = Cholesky::new(&matrix, None).unwrap();
        let (own, usual) = (own.entries(), usual.entries());
        assert!(own < usual, "{own} entries instead of {usual}");
    }
}
