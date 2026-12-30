//! What can be varied on a trace or pair over a board, what can be asked of it, and which way one
//! moves the other. Shared by the designs that answer it with different solvers.

use crate::{LineModes, search::Monotonicity};

/// A number to aim for on a uniform line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineTarget {
    Z0,
    ZDiff,
    ZComm,
    Z0Even,
    Z0Odd,
    CouplingK,
    /// Effective permittivity of a single trace, or of a pair's odd mode.
    EpsEff,
}

impl LineTarget {
    /// The targets that a single trace or a pair has.
    pub fn available(is_pair: bool) -> Vec<Self> {
        if is_pair {
            vec![
                Self::ZDiff,
                Self::ZComm,
                Self::Z0Even,
                Self::Z0Odd,
                Self::CouplingK,
                Self::EpsEff,
            ]
        } else {
            vec![Self::Z0, Self::EpsEff]
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Z0 => "Z0",
            Self::ZDiff => "Zdiff",
            Self::ZComm => "Zcommon",
            Self::Z0Even => "Zeven",
            Self::Z0Odd => "Zodd",
            Self::CouplingK => "Coupling",
            Self::EpsEff => "Effective εr",
        }
    }

    /// `"Ω"`, or nothing for a plain number.
    pub fn unit(self) -> &'static str {
        if self.is_impedance() { "Ω" } else { "" }
    }

    pub fn is_impedance(self) -> bool {
        !matches!(self, Self::CouplingK | Self::EpsEff)
    }

    /// Reads this target from a formula's modes or a solved line's.
    pub fn read(self, modes: &LineModes) -> Option<f64> {
        match self {
            Self::Z0 => modes.single.map(|m| m.z0_ohms),
            Self::ZDiff => modes.differential().map(|m| m.z0_ohms),
            Self::ZComm => modes.common().map(|m| m.z0_ohms),
            Self::Z0Even => modes.even.map(|m| m.z0_ohms),
            Self::Z0Odd => modes.odd.map(|m| m.z0_ohms),
            Self::CouplingK => modes.coupling_k(),
            Self::EpsEff => modes.single.or(modes.odd).map(|m| m.eps_eff),
        }
    }
}

/// A dimension or material constant of a trace over a board. Layers are counted from the top.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineParam {
    TraceWidth,
    PairGap,
    GuardGap,
    /// How far broadside traces are moved apart sideways.
    BroadsideOffset,
    /// Width of the copper bars of a hatched plane.
    HatchBar,
    /// Between the bars of a hatched plane.
    HatchGap,
    LayerThickness(usize),
    LayerEpsilonR(usize),
}

/// Layer indices, from the top, of the trace and the reference planes next to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinePlanes {
    pub signal: usize,
    pub above: Option<usize>,
    pub below: Option<usize>,
}

impl LineParam {
    pub fn is_length(self) -> bool {
        !matches!(self, Self::LayerEpsilonR(_))
    }

    /// A range around the `current` value that can still be manufactured.
    pub fn bounds(self, current: f64) -> (f64, f64) {
        let around =
            |down: f64, up: f64, max: f64| ((current * down).max(0.05e-3), (current * up).min(max));
        match self {
            Self::TraceWidth => around(0.2, 4.0, 8.0e-3),
            Self::PairGap => around(0.2, 4.0, 5.0e-3),
            Self::GuardGap => around(0.25, 4.0, 4.0e-3),
            Self::BroadsideOffset => (0.01e-3, (4.0 * current).clamp(1.0e-3, 5.0e-3)),
            // Those of flexible boards can be finer than anything else
            Self::HatchBar => ((0.25 * current).max(current.min(0.05e-3)), (4.0 * current).min(2.0e-3)),
            Self::HatchGap => ((0.25 * current).max(current.min(0.05e-3)), (4.0 * current).min(5.0e-3)),
            Self::LayerThickness(_) => around(0.25, 3.5, 6.0e-3),
            Self::LayerEpsilonR(_) => (1.5, 12.0),
        }
    }

    /// Whether `target` rises or falls with this parameter.
    pub fn trend(self, target: LineTarget, planes: LinePlanes) -> Monotonicity {
        use LineTarget::{CouplingK, EpsEff, Z0Even, Z0Odd, ZComm, ZDiff};
        use Monotonicity::{AutoDetect, Decreasing, Increasing};
        match (self, target) {
            (Self::TraceWidth, EpsEff) => Increasing,
            (Self::TraceWidth, _) => Decreasing,

            (Self::PairGap, ZDiff | Z0Odd) => Increasing,
            (Self::PairGap, ZComm | Z0Even | CouplingK) => Decreasing,
            (Self::PairGap, _) => AutoDetect,

            (Self::GuardGap, CouplingK | EpsEff) => AutoDetect,
            (Self::GuardGap, _) => Increasing,

            (Self::BroadsideOffset, _) => AutoDetect,

            // The openings add inductance, and take away capacitance. Which of them wins depends on the board
            (Self::HatchBar | Self::HatchGap, EpsEff) => AutoDetect,
            (Self::HatchBar, _) => Decreasing,
            (Self::HatchGap, _) => Increasing,

            (Self::LayerThickness(i), _) => {
                let LinePlanes {
                    signal,
                    above,
                    below,
                } = planes;
                let is_substrate = below.is_some_and(|plane| i > signal && i < plane)
                    || above.is_some_and(|plane| i > plane && i < signal);
                let is_cover = above.is_none() && i < signal;
                match target {
                    EpsEff if is_substrate => Decreasing,
                    _ if is_substrate => Increasing,
                    EpsEff if is_cover => Increasing,
                    CouplingK => AutoDetect,
                    _ if is_cover => Decreasing,
                    _ => AutoDetect,
                }
            }

            (Self::LayerEpsilonR(_), EpsEff) => Increasing,
            (Self::LayerEpsilonR(_), CouplingK) => AutoDetect,
            (Self::LayerEpsilonR(_), _) => Decreasing,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_layer_matters_by_where_it_lies() {
        // Mask, trace, core, plane, core, plane.
        let planes = LinePlanes {
            signal: 1,
            above: None,
            below: Some(3),
        };
        let trend = |layer| LineParam::LayerThickness(layer).trend(LineTarget::Z0, planes);
        assert_eq!(trend(0), Monotonicity::Decreasing);
        assert_eq!(trend(2), Monotonicity::Increasing);
        assert_eq!(trend(4), Monotonicity::AutoDetect);
    }
}
