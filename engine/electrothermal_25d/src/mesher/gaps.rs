//! Gaps that the cells are too large to show.
//!
//! A cell is one node, so two pieces of copper that reach into the same one are joined, also if there is a gap between them
//! within it. Fine lines through each cell tell how many pieces there are.
//!
//! @design(solver/electrothermal_25d#from-shapes-to-resistors)

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use super::{coverage::{Painted, cut}, grid_over};
use crate::{ContinuousScene25d, ElectrothermalError, LayerId, NetId, SheetOp, network::Grid};

/// How many lines go through each cell. A gap has to be wider than the distance between them to be found.
const LINES: usize = 8;
/// In cells. Less than that is no copper, and no gap.
const TOUCHING: f64 = 1e-6;

/// A gap within a net, which current can cross in the mesh.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BridgedGap {
    pub layer: LayerId,
    pub net: NetId,
    /// Of the cell in its middle.
    pub position_m: [f64; 2],
    /// About how far along it the cells are joined (metres). Next to where copper really meets at a sharp angle, there is
    /// always one that is a cell or two long.
    pub length_m: f64,
}

pub(super) fn find(scene: &ContinuousScene25d, cell_m: f64) -> Result<Vec<BridgedGap>, ElectrothermalError> {
    scope::scope!("bridged_gaps");
    let ends = scene.resistors().iter().flat_map(|resistor| &resistor.ends);
    let contacts = scene.ports().iter().flat_map(|port| port.contacts()).chain(ends);
    let nets: BTreeSet<NetId> = contacts.map(|contact| contact.net).collect();
    let nets: Vec<NetId> = nets.into_iter().collect();
    let bounds = scene.bounds_of(|net| net.is_some_and(|net| nets.contains(&net)));
    let Some((min, max)) = bounds else { return Ok(Vec::new()) };
    let grid = grid_over(min, max, cell_m, nets.len())?;
    let mut gaps = Vec::new();
    for (layer, sheet) in scene.sheets() {
        // Lines in one direction miss a narrow trace along them, so both have to agree
        let [in_x, in_y] = [false, true].map(|along_y| divided(&sheet.ops, &grid, &nets, along_y));
        for ((&net, in_x), in_y) in nets.iter().zip(in_x).zip(in_y) {
            let divided = in_x.intersection(&in_y).copied().collect();
            gaps.extend(clusters(divided, &grid).into_iter().map(|cells| BridgedGap {
                layer,
                net,
                position_m: grid.position(cells[cells.len() / 2]),
                length_m: cells.len() as f64 * cell_m,
            }));
        }
    }
    gaps.sort_by(|a, b| b.length_m.total_cmp(&a.length_m));
    Ok(gaps)
}

/// For each net, the cells in which its copper is in more than one piece.
fn divided(ops: &[SheetOp], grid: &Grid, nets: &[NetId], along_y: bool) -> Vec<BTreeSet<usize>> {
    let axis = usize::from(!along_y);
    let (rows, along) = if along_y { (grid.nx, grid.ny) } else { (grid.ny, grid.nx) };
    let half = 0.5 * along as f64 * grid.cell_m;
    let painted = Painted::new(ops);
    let mut divided = vec![BTreeSet::new(); nets.len()];
    for row in 0..rows {
        let center = grid.origin[axis] + row as f64 * grid.cell_m;
        let near = painted.near(axis, center - 0.5 * grid.cell_m, center + 0.5 * grid.cell_m);
        if near.is_empty() {
            continue;
        }
        // For each net and line, in cells
        let mut lines: Vec<Vec<Vec<[f64; 2]>>> = vec![Vec::new(); nets.len()];
        for line in 0..LINES {
            lines.iter_mut().for_each(|lines| lines.push(Vec::new()));
            let mut middle = grid.origin;
            middle[axis] = center + ((line as f64 + 0.5) / LINES as f64 - 0.5) * grid.cell_m;
            middle[1 - axis] += half - 0.5 * grid.cell_m;
            for interval in cut(&near, middle, along_y, half) {
                let Some(net) = interval.of.and_then(|net| nets.binary_search(&net).ok()) else { continue };
                let own = lines[net].last_mut().expect("there is one for each line");
                own.push([interval.u0, interval.u1].map(|u| (u + half) / grid.cell_m));
            }
        }
        for (lines, divided) in lines.iter().zip(&mut divided) {
            // How many lines have copper all through each cell, as the change from the one before. Only those where some but
            // not all do, or where some copper ends, can have more than one piece
            let mut changes = vec![0i32; along + 1];
            let mut has_end = vec![false; along];
            for &[start, end] in lines.iter().flatten() {
                let (first, last) = (start.max(0.0).ceil() as usize, (end.max(0.0) as usize).min(along));
                if first < last {
                    changes[first] += 1;
                    changes[last] -= 1;
                }
                [start, end].into_iter().for_each(|end| has_end[(end.max(0.0) as usize).min(along - 1)] = true);
            }
            let mut full = 0;
            for cell in 0..along {
                full += changes[cell];
                if (has_end[cell] || (1..LINES as i32).contains(&full)) && pieces(lines, cell) > 1 {
                    divided.insert(if along_y { grid.index(row, cell) } else { grid.index(cell, row) });
                }
            }
        }
    }
    divided
}

/// How many separate pieces of copper reach to the sides of a cell.
fn pieces(lines: &[Vec<[f64; 2]>], cell: usize) -> usize {
    let (low, high) = (cell as f64, cell as f64 + 1.0);
    // The part of each interval in the cell, its piece, and whether it is at a side
    let mut parts: Vec<([f64; 2], usize, bool)> = Vec::new();
    let mut before = 0..0;
    for (index, line) in lines.iter().enumerate() {
        let first = parts.len();
        let from = line.partition_point(|[_, end]| *end <= low);
        for &[start, end] in line[from..].iter().take_while(|[start, _]| *start < high) {
            let own = [start.max(low), end.min(high)];
            if own[1] - own[0] <= TOUCHING {
                continue;
            }
            let is_at_side = index == 0 || index + 1 == lines.len() || own[0] <= low + TOUCHING || own[1] >= high - TOUCHING;
            let piece = parts.len();
            parts.push((own, piece, is_at_side));
            for other in before.clone() {
                let ([from, to], joined, _) = parts[other];
                if from < own[1] && own[0] < to {
                    let own_piece = parts[piece].1;
                    parts.iter_mut().filter(|part| part.1 == joined).for_each(|part| part.1 = own_piece);
                }
            }
        }
        before = first..parts.len();
    }
    parts.iter().filter(|part| part.2).map(|part| part.1).collect::<BTreeSet<usize>>().len()
}

/// Those next to each other, also at a corner.
fn clusters(mut cells: BTreeSet<usize>, grid: &Grid) -> Vec<Vec<usize>> {
    let mut clusters = Vec::new();
    while let Some(first) = cells.pop_first() {
        let mut cluster = vec![first];
        let mut next = 0;
        while let Some(&cell) = cluster.get(next) {
            next += 1;
            let (i, j) = (cell % grid.nx, cell / grid.nx);
            for (i, j) in (j.saturating_sub(1)..=j + 1).flat_map(|j| (i.saturating_sub(1)..=i + 1).map(move |i| (i, j))) {
                if i < grid.nx && cells.remove(&grid.index(i, j)) {
                    cluster.push(grid.index(i, j));
                }
            }
        }
        cluster.sort_unstable();
        clusters.push(cluster);
    }
    clusters
}
