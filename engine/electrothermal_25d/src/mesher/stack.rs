//! The stack as levels of nodes, which heat goes along, and from each to the next.
//!
//! With nodes only at the sheets, each would have half of the dielectric next to it, and heat could spread in all of that
//! without getting to it first. A narrow trace on a thick board would be a third too cool. So a thick dielectric has levels
//! of its own.
//!
//! Few are enough, as heat that got further down has also spread out further. What goes along each level and what is
//! between them are chosen on their own, and both get thicker away from a sheet in even steps: a strip of 0.2 mm on 0.2 mm
//! cells is within 10 % of what many thin slices give, and one of 0.5 mm within 5 %.
//!
//! @design(solver/electrothermal_25d#levels-within-a-dielectric)

use crate::{ContinuousScene25d, Layer, LayerId};

/// Two levels are never closer than this (metres), or there would be no limit to what flows between them.
const MIN_DISTANCE_M: f64 = 1e-6;
/// How much of a thick dielectric next to it a sheet has, in cells. That is about how deep the heat of the narrowest
/// traces gets before it spreads.
const OF_SHEET: f64 = 0.4;

/// Where the heat network has nodes: at a sheet, or within a thick dielectric.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Level {
    /// Of the sheets from the top. `None` within a dielectric.
    pub sheet: Option<usize>,
    /// Below the top of the stack (metres).
    pub depth_m: f64,
    /// How well heat goes along what is not copper, for a strip as wide as it is long (W/K).
    pub along_w_k: f64,
}

#[derive(Clone, Debug, Default)]
pub(super) struct Stack {
    /// From the top.
    pub levels: Vec<Level>,
    /// Of a square metre of what is between each level and the next (K m²/W).
    pub resistances: Vec<f64>,
}

impl Stack {
    /// For cells of this size. With `None`, no dielectric has levels of its own.
    pub fn new(scene: &ContinuousScene25d, sheets: &[LayerId], cell_m: Option<f64>) -> Self {
        let all = scene.layers();
        let mut stack = Self::default();
        let mut top_m = 0.0;
        for at in 0..=sheets.len() {
            let from = if at == 0 { 0 } else { sheets[at - 1].index() + 1 };
            let to = sheets.get(at).map_or(all.len(), |sheet| sheet.index());
            let dielectric = Dielectric { scene, layers: &all[from..to] };
            let thickness_m = dielectric.thickness_m();
            let cells = cell_m.map_or(0.0, |cell_m| thickness_m / cell_m);
            let Split { along, through } = Split::new(cells, [at > 0, at < sheets.len()]);

            let mut depth = 0.0;
            let mut along = along.into_iter().map(|part| {
                depth += part;
                dielectric.part((depth - part) * thickness_m, depth * thickness_m).0
            });
            // The first is at the sheet above, or at the top
            let mut next = along.next().unwrap_or_default();
            match stack.levels.last_mut() {
                Some(sheet) => {
                    sheet.along_w_k += next;
                    next = 0.0;
                }
                None if through.is_empty() => {}
                None => {
                    stack.levels.push(Level { sheet: None, depth_m: 0.0, along_w_k: next });
                    next = 0.0;
                }
            }
            let mut depth = 0.0;
            for (index, part) in through.iter().enumerate() {
                let resistance = dielectric.part(depth * thickness_m, (depth + part) * thickness_m).1;
                let least = MIN_DISTANCE_M / scene.material(all[from.saturating_sub(1)].fill).heat_w_mk[0];
                stack.resistances.push(resistance.max(least));
                depth += part;
                next = along.next().unwrap_or_default();
                // The last is at the sheet below, or at the bottom
                if index + 1 < through.len() || at == sheets.len() {
                    stack.levels.push(Level { sheet: None, depth_m: top_m + depth * thickness_m, along_w_k: next });
                }
            }
            top_m += thickness_m;

            if let Some(sheet) = sheets.get(at) {
                let layer = &all[sheet.index()];
                let own = scene.material(layer.fill).heat_w_mk[1] * layer.thickness_m;
                let depth_m = top_m + 0.5 * layer.thickness_m;
                stack.levels.push(Level { sheet: Some(at), depth_m, along_w_k: next + own });
                top_m += layer.thickness_m;
            }
        }
        stack
    }
}

/// What is between two sheets, or between one and a face.
struct Dielectric<'a> {
    scene: &'a ContinuousScene25d,
    layers: &'a [Layer],
}

impl Dielectric<'_> {
    fn thickness_m(&self) -> f64 {
        self.layers.iter().map(|layer| layer.thickness_m).sum()
    }

    /// Between two depths below its top (metres): how well heat goes along it (W/K), and what it resists through a square
    /// metre (K m²/W).
    fn part(&self, from: f64, to: f64) -> (f64, f64) {
        let (mut along_w_k, mut resistance, mut top) = (0.0, 0.0, 0.0);
        for layer in self.layers {
            let bottom = top + layer.thickness_m;
            let inside = (bottom.min(to) - top.max(from)).max(0.0);
            let [through, along] = self.scene.material(layer.fill).heat_w_mk;
            along_w_k += along * inside;
            resistance += inside / through;
            top = bottom;
        }
        (along_w_k, resistance)
    }
}

/// How the levels share a dielectric, as parts of its thickness from the top.
struct Split {
    /// What heat goes along at each level, with the sheets or faces on both ends.
    along: Vec<f64>,
    /// What is between each level and the next. Empty if the only sheet next to it has all of it.
    through: Vec<f64>,
}

impl Split {
    /// For a thickness in cells, and whether there is a sheet above and below.
    fn new(cells: f64, has_sheet: [bool; 2]) -> Self {
        let is_between = has_sheet == [true, true];
        let steps = match (is_between, cells) {
            (true, ..1.0) => 1,
            (true, ..6.0) => 2,
            (true, _) => 4,
            (false, ..0.6) => return Self { along: vec![1.0], through: Vec::new() },
            (false, ..2.0) => 1,
            (false, ..5.0) => 2,
            (false, _) => 3,
        };
        if steps == 1 && is_between {
            return Self { along: vec![0.5; 2], through: vec![1.0] };
        }
        let split = |ratio: f64| {
            let from_sheet = |k: usize, last: usize| match has_sheet {
                [true, true] => k.min(last - k),
                [false, true] => last - k,
                _ => k,
            };
            let parts = |count: usize, more: i32| -> Vec<f64> {
                let parts: Vec<f64> = (0..count).map(|k| ratio.powi(2 * from_sheet(k, count - 1) as i32 + more)).collect();
                let sum: f64 = parts.iter().sum();
                parts.into_iter().map(|part| part / sum).collect()
            };
            Self { along: parts(steps + 1, 0), through: parts(steps, 1) }
        };
        // The ratio at which a sheet has as much as it should
        let of_sheet = |split: &Self| if has_sheet[0] { split.along[0] } else { split.along[steps] };
        let (mut low, mut high) = (1.0, 64.0);
        for _ in 0..40 {
            let ratio = 0.5 * (low + high);
            *(if of_sheet(&split(ratio)) * cells > OF_SHEET { &mut low } else { &mut high }) = ratio;
        }
        split(0.5 * (low + high))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Material25d;

    #[test]
    fn a_dielectric_is_shared_out() {
        for cells in [0.0, 0.5, 0.8, 1.5, 3.0, 5.5, 8.0, 40.0] {
            for has_sheet in [[true, true], [true, false], [false, true]] {
                let Split { along, through } = Split::new(cells, has_sheet);
                println!("{cells} cells, {has_sheet:?}: {along:.3?} {through:.3?}");
                assert_eq!(along.len(), through.len() + 1);
                assert!((along.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                assert!(through.is_empty() || (through.iter().sum::<f64>() - 1.0).abs() < 1e-12);
                if through.len() > 1 && cells > 2.0 {
                    let ends = [along[0], along[along.len() - 1]];
                    for (own, _) in ends.into_iter().zip(has_sheet).filter(|(_, has_sheet)| *has_sheet) {
                        assert!((own * cells - OF_SHEET).abs() < 1e-6, "{own}");
                    }
                }
            }
        }
    }

    /// Whatever the levels are, all of the board is there, once.
    #[test]
    fn a_stack_has_all_of_the_board() {
        let mut scene = ContinuousScene25d::new();
        let copper = scene.add_material(Material25d::copper());
        let fr4 = scene.add_material(Material25d::insulator("FR4", 0.3, 0.5));
        let mask = scene.add_material(Material25d::insulator("mask", 0.2, 0.2));
        scene.add_dielectric("mask", mask, 20e-6);
        let top = scene.add_sheet("top", copper, mask, 35e-6);
        scene.add_dielectric("prepreg", fr4, 0.2e-3);
        scene.add_dielectric("core", mask, 1.0e-3);
        let bottom = scene.add_sheet("bottom", copper, fr4, 35e-6);
        scene.add_dielectric("back", fr4, 0.5e-3);
        let along = 0.2 * (20e-6 + 35e-6 + 1.0e-3) + 0.5 * (0.2e-3 + 35e-6 + 0.5e-3);
        for cell_m in [Some(0.1e-3), Some(0.3e-3), Some(0.2), None] {
            let stack = Stack::new(&scene, &[top, bottom], cell_m);
            println!("{stack:?}");
            let sum: f64 = stack.levels.iter().map(|level| level.along_w_k).sum();
            assert!((sum / along - 1.0).abs() < 1e-12, "{sum} instead of {along}");
            assert_eq!(stack.resistances.len() + 1, stack.levels.len());
            assert!(stack.levels.is_sorted_by(|a, b| a.depth_m < b.depth_m));
            let places = [0, 1].map(|sheet| stack.levels.iter().position(|level| level.sheet == Some(sheet)).unwrap());
            let between: f64 = stack.resistances[places[0]..places[1]].iter().sum();
            assert!((between / (0.2e-3 / 0.3 + 1.0e-3 / 0.2) - 1.0).abs() < 1e-12);
            let distance = stack.levels[places[1]].depth_m - stack.levels[places[0]].depth_m;
            assert!((distance - scene.distance_m(top, bottom)).abs() < 1e-12);
            assert_eq!(places[0], 0, "the mask is thin");
            assert_eq!(places[1] + 1 == stack.levels.len(), cell_m.is_none_or(|cell_m| cell_m > 1e-3));
        }
    }
}
