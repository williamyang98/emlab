//! [`PlanarLine`]: the line and its board, and [`HatchEffect`], what is solved.

use serde::{Deserialize, Serialize};

use crate::{
    grid::Grid,
    layers::{Between, Slab},
    solve::{Solved, solve},
};

/// The pattern of a hatched plane: bars with square openings between them.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarHatch {
    /// Width of each bar (metres).
    pub bar_m: f64,
    /// Side of each opening (metres).
    pub gap_m: f64,
    /// Bars at 45° to the line on either side, instead of along it and across it.
    pub is_diagonal: bool,
    /// How far `y = 0` is from where bars cross (metres).
    pub shift_m: f64,
    /// Of its copper (metres). Only the loss depends on it.
    pub thickness_m: f64,
}

impl PlanarHatch {
    pub(crate) fn pitch_m(&self) -> f64 {
        self.bar_m + self.gap_m
    }

    /// After this distance the hatch repeats, both along the line and across it (metres).
    pub(crate) fn period_m(&self) -> f64 {
        self.pitch_m() * if self.is_diagonal { std::f64::consts::SQRT_2 } else { 1.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum PlanarLayer {
    Dielectric { thickness_m: f64, epsilon_r: f64 },
    SolidPlane,
    HatchedPlane(PlanarHatch),
    /// The sheet with the [`Strip`]s.
    Strips,
}

/// Straight copper on the layer of the traces, from `y_m[0]` to `y_m[1]`. A flood goes on to infinity on its far side.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Strip {
    pub y_m: [f64; 2],
    /// A trace. Others are at ground, all along the line.
    pub is_signal: bool,
}

impl Strip {
    pub(crate) fn is_flood(&self) -> bool {
        self.y_m.iter().any(|y| y.is_infinite())
    }
}

/// A line whose copper is all flat sheets. All planes are ground.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarLine {
    /// From the bottom to the top. Below and above them is air. Sheets of copper need a dielectric between them.
    pub layers: Vec<PlanarLayer>,
    pub strips: Vec<Strip>,
    /// Straight copper over the hatch of every hatched plane, from where to where across the line. The openings end there.
    pub plane_strips_m: Vec<[f64; 2]>,
    /// Of the copper of `strips` (metres). Only the loss depends on it.
    pub strip_thickness_m: f64,
    /// Size of the cells, or `None` for what the line needs (metres).
    pub cell_m: Option<f64>,
    /// What is solved repeats across the line after about this distance. `None` for what the line needs (metres).
    pub width_m: Option<f64>,
}

/// Of the signals over ground, per metre: `[row][column]` in the order of the strips.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PlanarMatrices {
    /// F/m
    pub capacitance: Vec<Vec<f64>>,
    /// H/m
    pub inductance: Vec<Vec<f64>>,
}

/// By how much the capacitance and the inductance of a mode change.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModeFactors {
    pub capacitance: f64,
    pub inductance: f64,
}

impl ModeFactors {
    pub fn impedance(&self) -> f64 {
        (self.inductance / self.capacitance).sqrt()
    }

    pub fn eps_eff(&self) -> f64 {
        self.inductance * self.capacitance
    }
}

/// The line with its hatched planes, to the same line over solid ones.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct HatchEffect {
    /// Of a single trace, or of the odd mode of a pair.
    pub signal: ModeFactors,
    /// Of the even mode of a pair.
    pub even: Option<ModeFactors>,
    /// How much more is lost in all copper by the current of `signal`. `None` if some copper has no thickness.
    pub copper_loss: Option<f64>,
    /// How long the solver took, added up if it ran in several places at once (seconds).
    pub solve_s: f64,
}

impl HatchEffect {
    pub(crate) fn new(hatched: &Solved, solid: &Solved, solve_s: f64) -> Result<Self, String> {
        let mode = |of: fn(&[Vec<f64>]) -> f64| ModeFactors {
            capacitance: of(&hatched.matrices.capacitance) / of(&solid.matrices.capacitance),
            inductance: of(&hatched.matrices.inductance) / of(&solid.matrices.inductance),
        };
        let (signal, even) = match hatched.matrices.capacitance.len() {
            1 => (mode(|m| m[0][0]), None),
            2 => (
                mode(|m| m[0][0] + m[1][1] - m[0][1] - m[1][0]),
                Some(mode(|m| m[0][0] + m[1][1] + m[0][1] + m[1][0])),
            ),
            traces => return Err(format!("a line has one or two traces, not {traces}")),
        };
        let copper_loss = hatched.squares_per_m.zip(solid.squares_per_m).map(|(hatched, solid)| hatched / solid);
        Ok(Self { signal, even, copper_loss, solve_s })
    }

    /// The squares of copper in a metre of the line (see `rf_math::LineCopper`), from those with solid planes. `None` if
    /// they aren't known.
    pub fn squares_per_m(&self, solid: Option<f64>) -> Option<f64> {
        Some(solid? * self.copper_loss?)
    }
}

/// What is between the solid planes that are nearest to the traces, as nothing gets past those.
pub(crate) struct Sheets {
    pub between: Between,
    /// The hatch of each sheet with unknowns, or `None` for that of the strips.
    pub hatches: Vec<Option<PlanarHatch>>,
    /// Which of them has the strips.
    pub strips: usize,
}

impl PlanarLine {
    pub fn is_hatched(&self) -> bool {
        self.layers.iter().any(|layer| matches!(layer, PlanarLayer::HatchedPlane(_)))
    }

    /// Whether it can be solved.
    pub fn validate(&self) -> Result<(), String> {
        self.sheets().map(|_| ())
    }

    pub fn with_solid_planes(&self) -> Self {
        let mut line = self.clone();
        for layer in &mut line.layers {
            if matches!(layer, PlanarLayer::HatchedPlane(_)) {
                *layer = PlanarLayer::SolidPlane;
            }
        }
        line.plane_strips_m.clear();
        line
    }

    pub(crate) fn sheets(&self) -> Result<Sheets, String> {
        let is_strips = |layer: &PlanarLayer| *layer == PlanarLayer::Strips;
        let at = self.layers.iter().position(is_strips).ok_or("the line has no layer with strips")?;
        if self.layers[at + 1..].iter().any(is_strips) {
            return Err("the line has more than one layer with strips".to_owned());
        }
        type Side = (Vec<Vec<Slab>>, Vec<PlanarHatch>, bool);
        // From the strips outwards: the slabs before each sheet and those behind the last
        fn walk<'a>(layers: impl Iterator<Item = &'a PlanarLayer>) -> Result<Side, String> {
            let (mut slabs, mut hatches) = (vec![Vec::new()], Vec::new());
            for layer in layers {
                match *layer {
                    PlanarLayer::Dielectric { thickness_m, epsilon_r } => {
                        if !(thickness_m.is_finite() && thickness_m >= 0.0 && epsilon_r.is_finite() && epsilon_r >= 1.0) {
                            return Err(format!("a layer can't have {thickness_m} m of εr {epsilon_r}"));
                        }
                        if thickness_m > 0.0 {
                            slabs.last_mut().expect("there is always one").push((thickness_m, epsilon_r));
                        }
                    }
                    PlanarLayer::Strips => unreachable!("there is only one"),
                    PlanarLayer::SolidPlane | PlanarLayer::HatchedPlane(_) => {
                        if slabs.last().is_some_and(Vec::is_empty) {
                            return Err("there must be a dielectric between two layers of copper".to_owned());
                        }
                        let PlanarLayer::HatchedPlane(hatch) = *layer else { return Ok((slabs, hatches, true)) };
                        hatches.push(hatch);
                        slabs.push(Vec::new());
                    }
                }
            }
            Ok((slabs, hatches, false))
        }
        let (mut below, hatches_below, is_solid_below) = walk(self.layers[..at].iter().rev())?;
        let (mut above, hatches_above, is_solid_above) = walk(self.layers[at + 1..].iter())?;
        if hatches_below.len() > 1 || hatches_above.len() > 1 {
            return Err("only the planes right below and above the traces can be hatched".to_owned());
        }
        if !(is_solid_below || is_solid_above) && hatches_below.is_empty() && hatches_above.is_empty() {
            return Err("the line has no plane".to_owned());
        }
        let outside = [(below.pop().unwrap_or_default(), is_solid_below), (above.pop().unwrap_or_default(), is_solid_above)];
        // Those below were listed downwards
        let upwards = below.into_iter().map(|slabs| slabs.into_iter().rev().collect());
        let strips = hatches_below.len();
        let hatches = hatches_below.into_iter().map(Some).chain([None]).chain(hatches_above.into_iter().map(Some));
        let sheets = Sheets {
            between: Between { outside, inside: upwards.chain(above).collect() },
            hatches: hatches.collect(),
            strips,
        };
        self.validate_copper(&sheets)?;
        Ok(sheets)
    }

    fn validate_copper(&self, sheets: &Sheets) -> Result<(), String> {
        let mut last = f64::NEG_INFINITY;
        for (i, strip) in self.strips.iter().enumerate() {
            let [from, to] = strip.y_m;
            let is_in_order = if i == 0 { from < to } else { from > last && from < to };
            if !is_in_order || (strip.is_signal && strip.is_flood()) {
                return Err("strips must be wider than 0, from left to right, and not touch".to_owned());
            }
            last = to;
        }
        if !self.strips.iter().any(|strip| strip.is_signal) {
            return Err("the line has no trace".to_owned());
        }
        let mut last = f64::NEG_INFINITY;
        for &[from, to] in &self.plane_strips_m {
            if !(from.is_finite() && to.is_finite() && from > last && from < to) {
                return Err("strips on a hatched plane must be wider than 0, from left to right, and not touch".to_owned());
            }
            last = to;
        }
        let mut pattern: Option<PlanarHatch> = None;
        for hatch in sheets.hatches.iter().flatten() {
            if !(hatch.bar_m > 0.0 && hatch.gap_m > 0.0 && hatch.period_m().is_finite() && hatch.shift_m.is_finite()) {
                return Err("the bars and gaps of a hatched plane must be wider than 0".to_owned());
            }
            let first = *pattern.get_or_insert(*hatch);
            if first.is_diagonal != hatch.is_diagonal || (first.pitch_m() - hatch.pitch_m()).abs() > 1e-9 {
                return Err("two hatched planes need the same angle, and the same sum of bar and gap".to_owned());
            }
        }
        let mut thicknesses = sheets.hatches.iter().map(|hatch| hatch.map_or(self.strip_thickness_m, |hatch| hatch.thickness_m));
        if thicknesses.any(|thickness_m| !(thickness_m.is_finite() && thickness_m >= 0.0)) {
            return Err("copper can't be thinner than 0".to_owned());
        }
        for (name, value) in [("cells", self.cell_m), ("width", self.width_m)] {
            if value.is_some_and(|value| !(value.is_finite() && value > 0.0)) {
                return Err(format!("the {name} must be more than 0"));
            }
        }
        Ok(())
    }

    /// The capacitance and inductance of the line itself. Copper without thickness has less of the first and more of
    /// the second than real copper, so [`Self::hatch_effect`] is more useful.
    pub fn matrices(&self) -> Result<PlanarMatrices, String> {
        let sheets = self.sheets()?;
        Ok(solve(self, &sheets, Grid::new(self, &sheets))?.matrices)
    }

    /// What the hatches do to the line.
    pub fn hatch_effect(&self) -> Result<HatchEffect, String> {
        scope::scope!("planar::hatch_effect");
        let started_ns = scope::timing::now_ns();
        let sheets = self.sheets()?;
        let grid = Grid::new(self, &sheets);
        let hatched = solve(self, &sheets, grid)?;
        let solid = self.solve_solid(grid)?;
        HatchEffect::new(&hatched, &solid, 1e-9 * (scope::timing::now_ns() - started_ns) as f64)
    }

    /// The line over solid planes, with the same cells across as with the hatched ones, so that what they do to the
    /// edges of the traces cancels.
    pub(crate) fn solve_solid(&self, grid: Grid) -> Result<Solved, String> {
        let line = self.with_solid_planes();
        solve(&line, &line.sheets()?, grid.uniform_along())
    }
}
