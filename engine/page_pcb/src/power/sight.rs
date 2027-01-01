//! Which cell of a mesh is under the pointer in 3D, where layers and vias hide others.

use board_power::Grid;
use pcb_import::geometry::{hypot2, point_to_segment_dist};

/// A via that hides what is behind it.
pub(super) struct Barrel {
    pub(super) position_m: [f64; 2],
    pub(super) radius_m: f64,
}

/// Where the line of sight through the pointer meets a row of the stackup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Crossing {
    pub(super) row: usize,
    /// On the board (metres).
    pub(super) at: [f64; 2],
}

/// The first cell on the way, with its node. `way` starts with the row that is closest to the eye, and `is_cell` tells
/// whether a row has a cell at a node.
pub(super) fn first_cell(
    way: &[Crossing],
    grid: &Grid,
    is_cell: impl Fn(usize, usize) -> bool,
    barrels: &[Barrel],
) -> Option<(Crossing, usize)> {
    let hit = |&crossing: &Crossing| {
        let node = grid.nearest(crossing.at);
        let middle = grid.position(node);
        let is_in_cell = (0..2).all(|k| (crossing.at[k] - middle[k]).abs() <= 0.5 * grid.cell_m);
        (is_in_cell && is_cell(crossing.row, node)).then_some((crossing, node))
    };
    let (crossing, node) = way.iter().find_map(hit)?;
    let (from, to) = (way[0].at, crossing.at);
    // The cells that a via goes through are inside it
    let is_before = |barrel: &Barrel| {
        let [dx, dy] = [0, 1].map(|k| barrel.position_m[k] - to[k]);
        point_to_segment_dist(barrel.position_m, from, to) < barrel.radius_m && hypot2(dx, dy) > barrel.radius_m
    };
    (!barrels.iter().any(is_before)).then_some((crossing, node))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_cell_on_the_way_is_picked_unless_a_via_is_before_it() {
        let grid = Grid { origin: [0.0; 2], cell_m: 1.0, nx: 10, ny: 1 };
        // The upper row only has a cell at 5
        let is_cell = |row: usize, node: usize| row == 2 || node == 5;
        let picked = |from: f64, to: f64, barrels: &[Barrel]| {
            let way = [(0, from), (2, to)].map(|(row, x)| Crossing { row, at: [x, 0.0] });
            first_cell(&way, &grid, is_cell, barrels).map(|(crossing, node)| (crossing.row, node))
        };
        assert_eq!(picked(5.2, 3.0, &[]), Some((0, 5)));
        assert_eq!(picked(4.2, 2.9, &[]), Some((2, 3)));
        assert_eq!(picked(4.2, -3.0, &[]), None, "beside the grid");
        let via = [Barrel { position_m: [7.0, 0.0], radius_m: 0.4 }];
        assert_eq!(picked(8.0, 6.0, &via), None);
        assert_eq!(picked(8.0, 7.2, &via), Some((2, 7)), "the cell that it goes through");
    }
}
