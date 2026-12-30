//! How a trace is cut and solved.

use pcb_features::TraceConfig;
use serde::{Deserialize, Serialize};

/// How the cuts across a trace are placed, and solved in 2D.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossSectionConfig {
    /// The furthest that a cut reaches to each side (metres). Where the plane has a gap, the return current runs far
    /// beside the trace, and a narrow window reads too high. The default is within 1 % for a gap that is 4 mm wide.
    /// With ground right above or below the trace, a cut is narrower.
    pub half_width_m: f64,
    /// Cell size near signal traces in the 2D electrostatic mesh (metres). It is 8 times finer at the
    /// corners of the copper, where the field peaks.
    pub resolution_m: f64,
    /// Maximum graded cell size far from signal traces (metres).
    pub max_cell_m: f64,
    /// Air padding above the top layer and below the bottom layer (metres). The field stops at its edge,
    /// so a few times the height of the trace over its plane is needed, or the impedance reads too high: with
    /// 0.8 mm by 3 % for a trace 0.48 mm above its plane, and by 7 % over a gap.
    pub air_margin_m: f64,
    /// Longitudinal sampling step along each trace span (metres).
    pub sample_step_m: f64,
}

impl Default for CrossSectionConfig {
    fn default() -> Self {
        Self {
            half_width_m: 6.0e-3,
            resolution_m: 0.025e-3,
            max_cell_m: 0.25e-3,
            air_margin_m: 3.0e-3,
            sample_step_m: 0.5e-3,
        }
    }
}

/// All there is to choose for the impedance of a trace: what is tested, and how it is solved.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileConfig {
    pub trace: TraceConfig,
    pub cuts: CrossSectionConfig,
}

impl ProfileConfig {
    /// With cuts that are `sample_step_m` apart, and the defaults for the rest.
    pub fn with_step(sample_step_m: f64) -> Self {
        Self { cuts: CrossSectionConfig { sample_step_m, ..Default::default() }, ..Default::default() }
    }
}
