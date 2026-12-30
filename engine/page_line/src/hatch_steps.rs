//! The steps from the impedance over solid planes to that over hatched ones. Draws nothing.

use rf_math::{LineMode, LineModes};
use transmission_line_2d::{HatchEffect, ModeFactors, PlanarMode};

/// The impedance over solid planes, what the openings change, and the impedance over hatched ones.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HatchSteps {
    pub solid: LineMode,
    /// With the thickness of the copper.
    pub factors: ModeFactors,
    pub hatched: LineMode,
}

/// The mode of a line that a [`PlanarMode`] drives.
pub fn driven_mode(modes: &LineModes, mode: PlanarMode) -> Option<LineMode> {
    match mode {
        PlanarMode::Signal => modes.single.or(modes.odd),
        PlanarMode::Even => modes.even,
    }
}

impl HatchSteps {
    /// `modes` are those that 2D gives for the line with its hatched planes.
    pub fn new(modes: &LineModes, mode: PlanarMode, effect: &HatchEffect) -> Option<Self> {
        let (hatched, factors) = (driven_mode(modes, mode)?, effect.factors(mode)?);
        let solid = LineMode {
            z0_ohms: hatched.z0_ohms / factors.impedance(),
            eps_eff: hatched.eps_eff / factors.eps_eff(),
        };
        Some(Self { solid, factors, hatched })
    }
}

#[cfg(test)]
mod tests {
    use line_design::{LineConfig, LinePreset, PlaneHatch};
    use transmission_line_2d::Line2d;

    use super::*;

    #[test]
    fn the_steps_start_at_the_impedance_over_solid_planes() {
        let mut line = LineConfig::from_preset(LinePreset::MicrostripDifferential);
        let solid = Line2d(line.clone()).solve().unwrap().modes();
        line.hatch_below = Some(PlaneHatch::default());
        let hatched = Line2d(line).solve().unwrap();
        for mode in [PlanarMode::Signal, PlanarMode::Even] {
            let steps = HatchSteps::new(&hatched.modes(), mode, hatched.hatch.as_ref().unwrap()).unwrap();
            let expected = driven_mode(&solid, mode).unwrap();
            assert!((steps.solid.z0_ohms / expected.z0_ohms - 1.0).abs() < 1e-4, "{steps:?}, not {expected:?}");
            assert!((steps.solid.eps_eff / expected.eps_eff - 1.0).abs() < 1e-4);
            assert!(steps.factors.capacitance < 1.0 && steps.factors.inductance > 1.0);
        }
    }
}
