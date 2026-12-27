//! How much resistance the copper of a line has, from the field that was solved for its impedance.
//!
//! At high frequency the current only flows in a thin skin. Its field reaches into the copper as if every surface was a
//! little further back, so the resistance is how much the inductance grows when all surfaces recede (Wheeler's rule).
//! That is a derivative of the energy of the field, and to first order the field itself stays as it is. So nothing is
//! solved again.
//!
//! The usual way is to add up the square of the current along the surface, but at a sharp corner that has no limit on
//! any grid. Here the cells between two surfaces share the stretch, and the one at the corner hardly changes.

use crate::{DiscreteScene2d, NetId};

/// How the grid lines of one axis move when all copper recedes by a metre: `None` if the surfaces on one line would
/// have to go both ways. `is_metal(line, across)` is about the cell after a line, and `is_held(line)` is whether copper
/// without thickness keeps a line between the first and last where it is.
fn line_speeds(
    lines: &[f64],
    across: usize,
    is_metal: impl Fn(usize, usize) -> bool,
    is_held: impl Fn(usize) -> bool,
) -> Option<Vec<f64>> {
    let last = lines.len() - 1;
    // The outer lines stay
    let mut fixed = vec![Some(0.0); lines.len()];
    for (line, fixed) in fixed.iter_mut().enumerate().take(last).skip(1) {
        let speeds = (0..across).filter_map(|k| match (is_metal(line - 1, k), is_metal(line, k)) {
            (false, true) => Some(1.0),
            (true, false) => Some(-1.0),
            _ => None,
        });
        let (least, most) = speeds.fold((1.0_f64, -1.0_f64), |(a, b), speed| (a.min(speed), b.max(speed)));
        *fixed = match least.total_cmp(&most) {
            // One line can't go both ways
            std::cmp::Ordering::Less => return None,
            std::cmp::Ordering::Equal => Some(least),
            // Nothing recedes from here
            std::cmp::Ordering::Greater => is_held(line).then_some(0.0),
        };
    }

    let mut speeds = vec![0.0; lines.len()];
    let mut before = 0;
    for next in 1..lines.len() {
        let Some(to) = fixed[next] else { continue };
        let from = speeds[before];
        for line in before + 1..=next {
            let share = (lines[line] - lines[before]) / (lines[next] - lines[before]);
            speeds[line] = from + share * (to - from);
        }
        before = next;
    }
    Some(speeds)
}

/// Resistance of a metre of the line for each ohm that a square of its surface has: how many squares lie one after the
/// other in a metre. That of a wide trace is about `2 / width`. All copper counts, the ground too. Copper without
/// thickness doesn't, as a perfect sheet has no loss.
///
/// `volts` is the field in vacuum, with 1 V between what carries the current out and what carries it back. `None` for
/// copper that isn't made of rectangles.
pub(crate) fn squares_per_m(scene: &DiscreteScene2d, volts: &[f64]) -> Option<f64> {
    let grid = scene.grid();
    let (nx, ny) = (grid.nx(), grid.ny());
    if scene.open_x.iter().chain(&scene.open_y).any(|&open| open < 1.0) {
        return None;
    }
    let net = |i: usize, j: usize| -> Option<NetId> { scene.node_net(i, j) };
    let is_metal = |i: usize, j: usize| {
        let own = net(i, j);
        own.is_some() && [net(i + 1, j), net(i, j + 1), net(i + 1, j + 1)].iter().all(|other| *other == own)
    };
    let has_metal = |i: usize, j: usize| {
        let near = |k: usize, count: usize| k.saturating_sub(1)..=k.min(count - 1);
        near(j, ny).any(|cj| near(i, nx).any(|ci| is_metal(ci, cj)))
    };
    let is_sheet = |i: usize, j: usize| net(i, j).is_some() && !has_metal(i, j);
    // Along the sheet, its nodes can move without changing it. Its ends can't, nor can it move sideways
    let is_inside = |before: Option<NetId>, after: Option<NetId>| before.is_some() && before == after;
    let holds_x = |i: usize| (0..=ny).any(|j| is_sheet(i, j) && !is_inside(net(i - 1, j), net(i + 1, j)));
    let holds_y = |j: usize| (0..=nx).any(|i| is_sheet(i, j) && !is_inside(net(i, j - 1), net(i, j + 1)));
    let speed_x = line_speeds(grid.x_lines(), ny, is_metal, holds_x)?;
    let speed_y = line_speeds(grid.y_lines(), nx, |line, across| is_metal(across, line), holds_y)?;

    let stretch = |speeds: &[f64]| -> Vec<f64> { speeds.windows(2).map(|pair| pair[1] - pair[0]).collect() };
    let (dx, dy) = (grid.dx(), grid.dy());
    let (stretch_x, stretch_y) = (stretch(&speed_x), stretch(&speed_y));
    // Half of the cells on both sides of a node
    let around = |sizes: &[f64], k: usize| {
        let after = sizes.get(k).copied().unwrap_or(0.0);
        0.5 * (after + if k > 0 { sizes[k - 1] } else { 0.0 })
    };
    let at = |i: usize, j: usize| volts[grid.node_index(i, j)];
    // Of the energy in the field over ε0, and how fast it changes
    let (mut energy, mut change) = (0.0, 0.0);
    let mut add = |volts: f64, [length, width]: [f64; 2], [longer, wider]: [f64; 2]| {
        let weight = 0.5 * volts * volts / length;
        energy += weight * width;
        change += weight * (wider - width * longer / length);
    };
    for j in 0..=ny {
        let widths = [around(dy, j), around(&stretch_y, j)];
        for i in 0..nx {
            add(at(i + 1, j) - at(i, j), [dx[i], widths[0]], [stretch_x[i], widths[1]]);
        }
    }
    for i in 0..=nx {
        let widths = [around(dx, i), around(&stretch_x, i)];
        for j in 0..ny {
            add(at(i, j + 1) - at(i, j), [dy[j], widths[0]], [stretch_y[j], widths[1]]);
        }
    }
    // With C = 2 ε0 energy, L = μ0 ε0 / C and R = Rs / μ0 * dL
    (energy > 0.0).then(|| -0.5 * change / (energy * energy))
}
