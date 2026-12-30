//! [`LineNumbers`]: what a solved cross-section says about a line.

use line_design::LineConfig;
use rf_math::{LineCopper, LineLoss, LineModes};

use crate::LineResults2d;

/// The numbers of [`LineResults2d`], without its fields.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineNumbers {
    pub modes: LineModes,
    /// See [`crate::TemResults2d::loss_tangent`].
    pub loss_tangent: f64,
    /// See [`crate::TemResults2d::squares_per_m`].
    pub squares_per_m: Option<f64>,
}

impl From<&LineResults2d> for LineNumbers {
    fn from(results: &LineResults2d) -> Self {
        Self {
            modes: results.modes(),
            loss_tangent: results.loss_tangent,
            squares_per_m: results.squares_per_m,
        }
    }
}

impl LineNumbers {
    /// The loss of `line`, which has these numbers: that of its only mode, or of the differential one. `None` if that
    /// of the copper isn't known, see [`crate::TemResults2d::squares_per_m`].
    pub fn loss(&self, line: &LineConfig) -> Option<LineLoss> {
        let mode = self.modes.single.or_else(|| self.modes.differential())?;
        let copper = match line.copper_surface() {
            Some(surface) => Some(LineCopper { surface, squares_per_m: self.squares_per_m? }),
            None => None,
        };
        Some(LineLoss { mode, loss_tangent: self.loss_tangent, copper })
    }

    /// The same without that of the copper, which is always known.
    pub fn dielectric_loss(&self) -> Option<LineLoss> {
        let mode = self.modes.single.or_else(|| self.modes.differential())?;
        Some(LineLoss { mode, loss_tangent: self.loss_tangent, copper: None })
    }
}
