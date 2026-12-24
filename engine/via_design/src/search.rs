//! What a search can vary and read on this via. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching, starting from the 2D solve of the via's core ([`ViaConfig::coax_z0_2d`]).


use pcb_stackup::{DielectricKind, StackupLayerKind};
use rf_math::{FrequencyEval, Monotonicity, SearchDesign};

use crate::{
    config::{FeedEnd, TraceWidth, ViaConfig, ViaTopology},
    results::ViaResults,
};

/// Target electrical metric to goal-seek on a 3D via transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaSearchTarget {
    /// Two-plane coaxial section impedance `Z0(f)` (needs return vias through the core).
    CoaxViaZ0,
    /// Median TDR impedance half way down the via core.
    TdrCoaxZ,
    /// Minimum TDR impedance between the ports (capacitive dip).
    TdrMinZ,
    /// Maximum TDR impedance between the ports (inductive peak).
    TdrMaxZ,
}

/// Design parameter on [`ViaConfig`] that can be varied during parametric search.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ViaSearchParam {
    ViaPitch,
    TraceGap,
    /// Radius of the return via ring.
    RingRadius,
    BarrelRadius,
    /// Radius of each return via.
    ReturnViaRadius,
    AntipadRadius,
    /// Separate antipad radius for exit-side / bottom-stub ground planes.
    ExitAntipadRadius,
    /// Width of the trace at one port. Only offered by the multi-parameter optimisers (`ViaOptimiser` /
    /// `Via25dOptimiser`): none of the 1D search targets measure the traces.
    TraceWidth(FeedEnd),
    /// Via pad diameter. Only offered by the multi-parameter optimisers (`ViaOptimiser` / `Via25dOptimiser`).
    PadDiameter,
    LayerThickness(usize),
    LayerEpsilonR(usize),
}

impl ViaSearchParam {
    /// Name to show in messages and tables.
    pub fn label(self, config: &ViaConfig) -> String {
        let layer = |idx: usize| {
            let layer = config.stackup.layers.get(idx);
            layer.map_or("Dielectric", |l| l.name.as_str())
        };
        let symbol = self.symbol(config);
        match self {
            Self::ViaPitch => format!("Via pitch {symbol}"),
            Self::TraceGap => format!("Trace gap {symbol}"),
            Self::RingRadius => format!("Return ring radius {symbol}"),
            Self::BarrelRadius => format!("Barrel radius {symbol}"),
            Self::ReturnViaRadius => format!("Return via radius {symbol}"),
            Self::AntipadRadius => format!("Antipad radius {symbol}"),
            Self::ExitAntipadRadius => format!("Exit antipad radius {symbol}"),
            Self::TraceWidth(_) => format!("Trace width {symbol}"),
            Self::PadDiameter => format!("Pad diameter {symbol}"),
            Self::LayerThickness(idx) => format!("{} Height {symbol}", layer(idx)),
            Self::LayerEpsilonR(idx) => format!("{} {symbol}", layer(idx)),
        }
    }

    /// The short name in the stackup diagram and the Calculator.
    pub fn symbol(self, config: &ViaConfig) -> String {
        match self {
            Self::ViaPitch => "P".to_owned(),
            Self::TraceGap => "S".to_owned(),
            Self::RingRadius => "Rc".to_owned(),
            Self::BarrelRadius => "Rb".to_owned(),
            Self::ReturnViaRadius => "Rr".to_owned(),
            Self::AntipadRadius => "Ra".to_owned(),
            Self::ExitAntipadRadius => "Ra2".to_owned(),
            Self::TraceWidth(end) => config.trace_width_symbol(end).to_string(),
            Self::PadDiameter => "Dp".to_owned(),
            Self::LayerThickness(idx) => format!("H{idx}"),
            Self::LayerEpsilonR(idx) => format!("ER{idx}"),
        }
    }
}

impl SearchDesign for ViaConfig {
    type Param = ViaSearchParam;
    type Target = ViaSearchTarget;
    type Results = ViaResults;

    const MIN_LENGTH_STEP_M: f64 = 5e-6;
    const MAX_RUNS: usize = 8;

    fn param_value(&self, param: ViaSearchParam) -> Option<f64> {
        match param {
            ViaSearchParam::ViaPitch => self.via_pitch_m(),
            ViaSearchParam::TraceGap => self.trace_gap_m(),
            ViaSearchParam::RingRadius => Some(self.return_vias.radius_m),
            ViaSearchParam::BarrelRadius => Some(self.barrel_radius_m),
            ViaSearchParam::ReturnViaRadius => Some(self.return_vias.via.radius_m),
            ViaSearchParam::AntipadRadius => Some(self.antipad_radius_m),
            ViaSearchParam::ExitAntipadRadius => Some(self.exit_antipad_radius_effective_m()),
            ViaSearchParam::TraceWidth(end) => self.trace_width_at(end).ok(),
            ViaSearchParam::PadDiameter => Some(self.pad_diameter_m),
            ViaSearchParam::LayerThickness(i) => self.stackup.layer_thickness_m(i),
            ViaSearchParam::LayerEpsilonR(i) => self.stackup.layer_epsilon_r(i),
        }
    }

    fn set_param(&mut self, param: ViaSearchParam, value: f64) {
        match param {
            ViaSearchParam::ViaPitch => {
                if let ViaTopology::Differential { via_pitch_m, .. } = &mut self.topology {
                    *via_pitch_m = value;
                }
            }
            ViaSearchParam::TraceGap => {
                if let ViaTopology::Differential { trace_gap_m, .. } = &mut self.topology {
                    *trace_gap_m = value;
                }
            }
            ViaSearchParam::RingRadius => self.return_vias.radius_m = value,
            ViaSearchParam::BarrelRadius => self.barrel_radius_m = value,
            ViaSearchParam::ReturnViaRadius => self.return_vias.via.radius_m = value,
            ViaSearchParam::AntipadRadius => self.antipad_radius_m = value,
            ViaSearchParam::ExitAntipadRadius => self.exit_antipad_radius_m = Some(value),
            ViaSearchParam::TraceWidth(FeedEnd::Entry) => {
                // The exit trace keeps its own width.
                self.exit_trace_width.get_or_insert(self.trace_width);
                self.trace_width = TraceWidth::FixedM(value);
            }
            ViaSearchParam::TraceWidth(FeedEnd::Exit) => {
                self.exit_trace_width = Some(TraceWidth::FixedM(value));
            }
            ViaSearchParam::PadDiameter => self.pad_diameter_m = value,
            ViaSearchParam::LayerThickness(i) => self.stackup.set_layer_thickness_m(i, value),
            ViaSearchParam::LayerEpsilonR(i) => self.stackup.set_layer_epsilon_r(i, value),
        }
    }

    fn is_length(param: ViaSearchParam) -> bool {
        !matches!(param, ViaSearchParam::LayerEpsilonR(_))
    }

    fn param_bounds(&self, param: ViaSearchParam) -> (f64, f64) {
        let cur = self.param_value(param).unwrap_or(0.5e-3);
        let half_p = 0.5 * self.via_pitch_m().unwrap_or(0.0);
        // Return ring radius and via reach (round radius or square half-diagonal).
        let (rc, rr) = (self.return_vias.radius_m, self.return_vias.via.reach_m());
        // Half the narrowest angle between neighbouring return vias, which sets how close they
        // come as the ring shrinks or they grow (pi / n for an even ring of n).
        let half_gap = self.return_via_angles_deg().ok().and_then(|mut deg| {
            if deg.len() < 2 {
                return None;
            }
            deg.sort_by(f64::total_cmp);
            let wrap = deg[0] + 360.0 - deg[deg.len() - 1];
            let gap = deg.windows(2).map(|w| w[1] - w[0]).fold(wrap, f64::min);
            Some(0.5 * gap.to_radians())
        });
        match param {
            ViaSearchParam::ViaPitch => {
                let lo = (self.pad_diameter_m + 0.05e-3)
                    .max(2.0 * self.barrel_radius_m + 0.10e-3)
                    .max(0.45e-3);
                let cage_r = rc + rr;
                let hi = (self.board_width_m - 2.0 * cage_r - 0.4e-3)
                    .min(3.5e-3)
                    .max(lo + 0.3e-3);
                (lo, hi)
            }
            ViaSearchParam::TraceGap => (0.08e-3, 1.5e-3),
            ViaSearchParam::RingRadius => {
                let min_barrel = self.barrel_radius_m + rr + 0.08e-3;
                let min_antipad = self.max_antipad_radius_m() + rr + 0.05e-3;
                let min_neigh = match half_gap {
                    Some(h) if h > 1e-6 => rr / h.sin() + 0.05e-3,
                    _ => 0.0,
                };
                let min_clear = min_barrel.max(min_antipad).max(min_neigh).max(0.25e-3);
                let max_board = (0.44 * self.board_width_m - half_p).min(3.0e-3);
                (min_clear, max_board.max(min_clear + 0.2e-3))
            }
            ViaSearchParam::BarrelRadius => {
                let pitch_cap = self
                    .via_pitch_m()
                    .map_or(f64::INFINITY, |p| 0.5 * p - 0.05e-3);
                let max_clear = (rc - rr - 0.08e-3)
                    .min(self.antipad_radius_m - 0.05e-3)
                    .min(self.exit_antipad_radius_effective_m() - 0.05e-3)
                    .min(0.5 * self.pad_diameter_m)
                    .min(pitch_cap)
                    .max(0.1e-3);
                (0.05e-3_f64.min(max_clear * 0.5), max_clear)
            }
            ViaSearchParam::ReturnViaRadius => {
                let by_barrel = rc - self.barrel_radius_m - 0.08e-3;
                let by_antipad = rc - self.max_antipad_radius_m() - 0.04e-3;
                let by_neigh = half_gap.map_or(0.4e-3, |h| rc * h.sin() - 0.04e-3);
                let max_clear = by_barrel.min(by_antipad).min(by_neigh).clamp(0.08e-3, 0.5e-3);
                (0.04e-3_f64.min(max_clear * 0.5), max_clear)
            }
            ViaSearchParam::AntipadRadius | ViaSearchParam::ExitAntipadRadius => {
                let lo = (self.barrel_radius_m + 0.08e-3).max(0.15e-3);
                let hi = (rc - rr - 0.04e-3).max(lo + 0.1e-3).min(2.5e-3);
                (lo, hi.max(lo + 0.1e-3))
            }
            ViaSearchParam::TraceWidth(_) => {
                let room = match self.trace_gap_m() {
                    Some(gap) => 0.5 * (self.board_width_m - gap),
                    None => self.board_width_m,
                };
                (0.08e-3, (0.6 * room).max(0.1e-3))
            }
            ViaSearchParam::PadDiameter => {
                // 0.1 mm annular ring up to the antipad edge (or the neighbouring pad).
                let lo = 2.0 * self.barrel_radius_m + 0.2e-3;
                let hi = (2.0 * self.antipad_radius_m)
                    .min(self.via_pitch_m().map_or(f64::INFINITY, |p| p - 0.1e-3));
                (lo, hi.max(lo + 0.05e-3))
            }
            ViaSearchParam::LayerEpsilonR(_) => (1.5, 12.0),
            ViaSearchParam::LayerThickness(i) => {
                let is_mask = matches!(
                    self.stackup.layers.get(i).map(|l| &l.kind),
                    Some(StackupLayerKind::Dielectric {
                        kind: DielectricKind::SolderMask,
                        ..
                    })
                );
                if is_mask {
                    (0.005e-3, 0.2e-3)
                } else {
                    ((cur * 0.35).max(0.1e-3), (cur * 2.5).min(6.0e-3))
                }
            }
        }
    }

    fn param_trend(&self, param: ViaSearchParam, target: ViaSearchTarget) -> Monotonicity {
        match (param, target) {
            (ViaSearchParam::ViaPitch | ViaSearchParam::RingRadius, _) => Monotonicity::Increasing,
            (
                ViaSearchParam::BarrelRadius
                | ViaSearchParam::ReturnViaRadius
                | ViaSearchParam::TraceWidth(_)
                | ViaSearchParam::PadDiameter
                | ViaSearchParam::LayerEpsilonR(_),
                _,
            ) => Monotonicity::Decreasing,
            (
                ViaSearchParam::AntipadRadius,
                ViaSearchTarget::TdrMinZ | ViaSearchTarget::TdrCoaxZ,
            ) => Monotonicity::Increasing,
            _ => Monotonicity::AutoDetect,
        }
    }

    /// Only the core's `Z0(f)` depends on `freq`. Without one, takes the median over the band.
    fn measure(
        target: ViaSearchTarget,
        results: &ViaResults,
        freq: Option<FrequencyEval>,
    ) -> Option<f64> {
        match target {
            ViaSearchTarget::CoaxViaZ0 => {
                let core = results.via_impedance.as_ref()?;
                freq.and_then(|freq| freq.eval_curve(&core.curve_ghz_ohms))
                    .or(core.median_z0_ohms)
            }
            ViaSearchTarget::TdrCoaxZ => results.tdr.as_ref()?.via_core_ohms,
            ViaSearchTarget::TdrMinZ => results.tdr.as_ref()?.z_min_ohms,
            ViaSearchTarget::TdrMaxZ => results.tdr.as_ref()?.z_max_ohms,
        }
    }

    /// The 2D solve knows the core's cross-section and nothing else.
    fn estimate(&self, param: ViaSearchParam, target: ViaSearchTarget) -> Option<f64> {
        let changes_core = matches!(
            param,
            ViaSearchParam::ViaPitch
                | ViaSearchParam::RingRadius
                | ViaSearchParam::BarrelRadius
                | ViaSearchParam::ReturnViaRadius
                | ViaSearchParam::LayerEpsilonR(_)
        );
        let reads_core = matches!(
            target,
            ViaSearchTarget::CoaxViaZ0 | ViaSearchTarget::TdrCoaxZ
        );
        if changes_core && reads_core {
            self.coax_z0_2d()?.ok()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use rf_math::{SearchEstimate, SearchSpec};

    use super::*;

    #[test]
    fn the_2d_core_solve_reaches_the_target() {
        let single = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
        let pair = ViaConfig::diff_coax_4layer(ViaConfig::SWEEP_M[1]);
        for (config, param, ohms) in [
            (single, ViaSearchParam::RingRadius, 50.0),
            (pair, ViaSearchParam::ViaPitch, 100.0),
        ] {
            let spec = SearchSpec::new(&config, param, ViaSearchTarget::CoaxViaZ0, ohms, 0.25);
            let estimate = SearchEstimate::solve(&config, &spec).unwrap();
            assert!((estimate.target_value - ohms).abs() < 0.2, "{estimate:?}");
            assert!(estimate.slope.unwrap() > 0.0);
        }
    }

    #[test]
    fn there_is_no_estimate_for_what_the_2d_solve_leaves_out() {
        let config = ViaConfig::coax_4layer_default();
        let (antipad, cage) = (ViaSearchParam::AntipadRadius, ViaSearchParam::RingRadius);
        assert!(
            config
                .estimate(antipad, ViaSearchTarget::CoaxViaZ0)
                .is_none()
        );
        assert!(config.estimate(cage, ViaSearchTarget::TdrMinZ).is_none());
    }
}
