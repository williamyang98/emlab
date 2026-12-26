//! What a search can vary and read on this via. [`ParamSearch`](rf_math::ParamSearch) does the
//! searching, starting from the 2D solve of the via's core ([`ViaConfig::coax_z0_2d`]).


use pcb_stackup::{DielectricKind, StackupLayerKind};
use rf_math::{FrequencyEval, Monotonicity, SearchDesign};

use crate::{
    config::{FeedEnd, MIN_COPPER_CLEARANCE_M, TraceWidth, ViaConfig, ViaTopology},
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
    /// Between a pair's traces at one port. The exit's gap moves with the entry's until it is set.
    TraceGap(FeedEnd),
    /// From the centre of the signal via to that of each return via.
    RingDistance,
    /// Of the signal via.
    DrillDiameter,
    /// Of each return via's drill.
    ReturnViaDiameter,
    AntipadDiameter,
    /// Separate antipad diameter for exit-side / bottom-stub ground planes.
    ExitAntipadDiameter,
    /// Of one copper layer (see [`ViaConfig::antipad_layers`]), which then no longer follows the others.
    LayerAntipad(usize),
    /// Width of the trace at one port. Only offered by the multi-parameter optimisers (`ViaOptimiser`):
    /// none of the 1D search targets measure the traces.
    TraceWidth(FeedEnd),
    /// Via pad diameter. Only offered by the multi-parameter optimisers (`ViaOptimiser`).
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
            Self::TraceGap(_) => format!("Trace gap {symbol}"),
            Self::RingDistance => format!("Return via distance {symbol}"),
            Self::DrillDiameter => format!("Drill diameter {symbol}"),
            Self::ReturnViaDiameter => format!("Return via diameter {symbol}"),
            Self::AntipadDiameter => format!("Antipad diameter {symbol}"),
            Self::ExitAntipadDiameter => format!("Exit antipad diameter {symbol}"),
            Self::LayerAntipad(idx) => format!("Antipad diameter on L{idx}"),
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
            Self::TraceGap(end) => config.trace_gap_symbol(end),
            Self::RingDistance => "Rc".to_owned(),
            Self::DrillDiameter => "Dd".to_owned(),
            Self::ReturnViaDiameter => "Dr".to_owned(),
            Self::AntipadDiameter => "Da".to_owned(),
            Self::ExitAntipadDiameter => "Da2".to_owned(),
            Self::LayerAntipad(idx) => format!("Da L{idx}"),
            Self::TraceWidth(end) => config.trace_width_symbol(end).to_string(),
            Self::PadDiameter => "Dp".to_owned(),
            Self::LayerThickness(idx) => format!("H{idx}"),
            Self::LayerEpsilonR(idx) => format!("ER{idx}"),
        }
    }

    /// The end whose trace it sets, if that is what it does.
    pub fn trace_end(self) -> Option<FeedEnd> {
        match self {
            Self::TraceWidth(end) | Self::TraceGap(end) => Some(end),
            _ => None,
        }
    }

    /// Whether it opens the antipads, of all layers or of some.
    pub fn is_antipad(self) -> bool {
        matches!(self, Self::AntipadDiameter | Self::ExitAntipadDiameter | Self::LayerAntipad(_))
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
            ViaSearchParam::TraceGap(end) => self.trace_gap_at(end),
            ViaSearchParam::RingDistance => Some(self.return_vias.distance_m),
            ViaSearchParam::DrillDiameter => Some(self.drill_diameter_m),
            ViaSearchParam::ReturnViaDiameter => Some(self.return_vias.via.diameter_m),
            ViaSearchParam::AntipadDiameter => Some(self.antipad_diameter_m),
            ViaSearchParam::ExitAntipadDiameter => {
                let nearest = self.exit_planes().first().map(|&i| self.antipad_diameter_at(i));
                nearest.or(Some(self.antipad_diameter_m))
            },
            ViaSearchParam::LayerAntipad(i) => {
                self.antipad_layers().contains(&i).then(|| self.antipad_diameter_at(i))
            }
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
            ViaSearchParam::TraceGap(end) => {
                if let ViaTopology::Differential { trace_gap_m, .. } = &mut self.topology {
                    match end {
                        FeedEnd::Entry => *trace_gap_m = value,
                        FeedEnd::Exit => self.exit_trace_gap_m = Some(value),
                    }
                }
            }
            ViaSearchParam::RingDistance => self.return_vias.distance_m = value,
            ViaSearchParam::DrillDiameter => self.drill_diameter_m = value,
            ViaSearchParam::ReturnViaDiameter => self.return_vias.via.diameter_m = value,
            ViaSearchParam::AntipadDiameter => self.antipad_diameter_m = value,
            ViaSearchParam::ExitAntipadDiameter => self.set_exit_antipads(Some(value)),
            ViaSearchParam::LayerAntipad(i) => {
                if self.antipad_layers().contains(&i) {
                    self.edit_layer(i, |own| own.antipad_diameter_m = Some(value));
                }
            }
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

    /// A diameter counts double, as it moves the copper by half as much.
    fn min_length_step_m(param: ViaSearchParam) -> f64 {
        match param {
            _ if param.is_antipad() => 2.0 * Self::MIN_LENGTH_STEP_M,
            ViaSearchParam::DrillDiameter
            | ViaSearchParam::ReturnViaDiameter
            | ViaSearchParam::PadDiameter => 2.0 * Self::MIN_LENGTH_STEP_M,
            _ => Self::MIN_LENGTH_STEP_M,
        }
    }

    fn param_bounds(&self, param: ViaSearchParam) -> (f64, f64) {
        let cur = self.param_value(param).unwrap_or(0.5e-3);
        let half_p = 0.5 * self.via_pitch_m().unwrap_or(0.0);
        // Distance and reach of the return vias (round radius or square half-diagonal).
        let (rc, rr) = (self.return_vias.distance_m, self.return_vias.via.reach_m());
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
        // The clearances below are to radii.
        let diameters = |lo: f64, hi: f64| (2.0 * lo, 2.0 * hi);
        match param {
            ViaSearchParam::ViaPitch => {
                let lo = (self.pad_diameter_m + 0.05e-3)
                    .max(self.drill_diameter_m + 0.10e-3)
                    .max(0.45e-3);
                let cage_r = rc + rr;
                let hi = (self.board_width_m - 2.0 * cage_r - 0.4e-3)
                    .min(3.5e-3)
                    .max(lo + 0.3e-3);
                (lo, hi)
            }
            ViaSearchParam::TraceGap(_) => (0.08e-3, 1.5e-3),
            ViaSearchParam::RingDistance => {
                let min_barrel = self.barrel_radius_m() + rr + 0.08e-3;
                let min_antipad = self.max_antipad_radius_m() + rr + 0.05e-3;
                let min_neigh = match half_gap {
                    Some(h) if h > 1e-6 => rr / h.sin() + 0.05e-3,
                    _ => 0.0,
                };
                let min_clear = min_barrel.max(min_antipad).max(min_neigh).max(0.25e-3);
                let max_board = (0.44 * self.board_width_m - half_p).min(3.0e-3);
                (min_clear, max_board.max(min_clear + 0.2e-3))
            }
            ViaSearchParam::DrillDiameter => {
                let pitch_cap = self
                    .via_pitch_m()
                    .map_or(f64::INFINITY, |p| 0.5 * p - 0.05e-3);
                let backdrills = [self.backdrill_top, self.backdrill_bottom].into_iter().flatten();
                let backdrill_cap = backdrills.map(|b| b.radius_m() - 0.025e-3).fold(f64::INFINITY, f64::min);
                let own = self.layers.keys().map(|&i| self.antipad_radius_at(i));
                let min_antipad = own.fold(self.antipad_radius_m(), f64::min);
                let max_clear = (rc - rr - 0.08e-3)
                    .min(min_antipad - 0.05e-3)
                    .min(0.5 * self.pad_diameter_m)
                    .min(pitch_cap)
                    .min(backdrill_cap)
                    .max(0.1e-3);
                diameters(0.05e-3_f64.min(max_clear * 0.5), max_clear)
            }
            ViaSearchParam::ReturnViaDiameter => {
                let by_barrel = rc - self.barrel_radius_m() - 0.08e-3;
                let by_antipad = rc - self.max_antipad_radius_m() - 0.04e-3;
                let by_neigh = half_gap.map_or(0.4e-3, |h| rc * h.sin() - 0.04e-3);
                let max_clear = by_barrel.min(by_antipad).min(by_neigh).clamp(0.08e-3, 0.5e-3);
                diameters(0.04e-3_f64.min(max_clear * 0.5), max_clear)
            }
            ViaSearchParam::AntipadDiameter | ViaSearchParam::ExitAntipadDiameter | ViaSearchParam::LayerAntipad(_) => {
                let follows = |i: usize| self.layers.get(&i).is_none_or(|own| own.antipad_diameter_m.is_none());
                let opens_pour = self.drilled_pour().any(|i| match param {
                    ViaSearchParam::LayerAntipad(layer) => layer == i,
                    ViaSearchParam::AntipadDiameter => follows(i),
                    _ => false,
                });
                let pad = if opens_pour { 0.5 * self.pad_diameter_m + MIN_COPPER_CLEARANCE_M } else { 0.0 };
                let lo = (self.barrel_radius_m() + 0.08e-3).max(0.15e-3).max(pad);
                let hi = (rc - rr - 0.04e-3).max(lo + 0.1e-3).min(2.5e-3);
                diameters(lo, hi.max(lo + 0.1e-3))
            }
            ViaSearchParam::TraceWidth(end) => {
                let room = match self.trace_gap_at(end) {
                    Some(gap) => 0.5 * (self.board_width_m - gap),
                    None => self.board_width_m,
                };
                (0.08e-3, (0.6 * room).max(0.1e-3))
            }
            ViaSearchParam::PadDiameter => {
                // 0.1 mm annular ring up to the antipad edge, the pour or the neighbouring pad.
                let lo = self.drill_diameter_m + 0.2e-3;
                let pour = self.drilled_pour().map(|i| self.antipad_diameter_at(i) - 2.0 * MIN_COPPER_CLEARANCE_M);
                let hi = pour
                    .fold(self.antipad_diameter_m, f64::min)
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
            (ViaSearchParam::ViaPitch | ViaSearchParam::RingDistance, _) => Monotonicity::Increasing,
            (
                ViaSearchParam::DrillDiameter
                | ViaSearchParam::ReturnViaDiameter
                | ViaSearchParam::TraceWidth(_)
                | ViaSearchParam::PadDiameter
                | ViaSearchParam::LayerEpsilonR(_),
                _,
            ) => Monotonicity::Decreasing,
            (
                ViaSearchParam::AntipadDiameter | ViaSearchParam::LayerAntipad(_),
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
                | ViaSearchParam::RingDistance
                | ViaSearchParam::DrillDiameter
                | ViaSearchParam::ReturnViaDiameter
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
    fn the_gaps_of_a_pair_are_set_apart_once_the_exit_has_its_own() {
        let [entry, exit] = FeedEnd::ALL.map(ViaSearchParam::TraceGap);
        let mut pair = ViaConfig::diff_coax_4layer(ViaConfig::SWEEP_M[1]);
        let gaps = |c: &ViaConfig| [entry, exit].map(|param| c.param_value(param).unwrap());
        assert_eq!([entry, exit].map(|param| param.symbol(&pair)), ["S0", "S6"]);
        pair.set_param(entry, 0.3e-3);
        assert_eq!(gaps(&pair), [0.3e-3; 2]);
        pair.set_param(exit, 0.4e-3);
        pair.set_param(entry, 0.2e-3);
        assert_eq!(gaps(&pair), [0.2e-3, 0.4e-3]);

        let mut single = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
        single.set_param(exit, 0.4e-3);
        assert_eq!((single.param_value(exit), single.exit_trace_gap_m), (None, None));
    }

    #[test]
    fn the_2d_core_solve_reaches_the_target() {
        let single = ViaConfig::coax_4layer(ViaConfig::SWEEP_M[1]);
        let pair = ViaConfig::diff_coax_4layer(ViaConfig::SWEEP_M[1]);
        for (config, param, ohms) in [
            (single, ViaSearchParam::RingDistance, 50.0),
            (pair, ViaSearchParam::ViaPitch, 100.0),
        ] {
            let spec = SearchSpec::new(&config, param, ViaSearchTarget::CoaxViaZ0, ohms, 0.25);
            let estimate = SearchEstimate::solve(&config, &spec).unwrap();
            assert!((estimate.target_value - ohms).abs() < 0.2, "{estimate:?}");
            assert!(estimate.slope.unwrap() > 0.0);
        }
    }

    #[test]
    fn a_layer_with_an_antipad_can_be_varied_alone() {
        let config = ViaConfig::from_preset(crate::ViaPreset::FourLayer);
        let layers = config.antipad_layers();
        assert!(layers.contains(&2) && !layers.contains(&1), "{layers:?}");
        let mut opened = config.clone();
        opened.set_param(ViaSearchParam::LayerAntipad(2), 1.6e-3);
        opened.set_param(ViaSearchParam::LayerAntipad(1), 1.6e-3);
        let changed: Vec<_> = config
            .copper_indices()
            .into_iter()
            .filter(|&i| opened.antipad_diameter_at(i) != config.antipad_diameter_at(i))
            .collect();
        assert_eq!((changed, opened.layers.contains_key(&1)), (vec![2], false));
        assert_eq!(opened.param_value(ViaSearchParam::LayerAntipad(2)), Some(1.6e-3));
        assert_eq!(opened.param_value(ViaSearchParam::LayerAntipad(1)), None);
        // The opening in a pour starts outside the pad
        let poured = config.with_poured_signal_layers();
        let lo = poured.param_bounds(ViaSearchParam::LayerAntipad(0)).0;
        assert!(lo > poured.pad_diameter_m && poured.param_bounds(ViaSearchParam::LayerAntipad(2)).0 < lo);
    }

    #[test]
    fn there_is_no_estimate_for_what_the_2d_solve_leaves_out() {
        let config = ViaConfig::coax_4layer_default();
        let (antipad, cage) = (ViaSearchParam::AntipadDiameter, ViaSearchParam::RingDistance);
        assert!(
            config
                .estimate(antipad, ViaSearchTarget::CoaxViaZ0)
                .is_none()
        );
        assert!(config.estimate(cage, ViaSearchTarget::TdrMinZ).is_none());
    }
}
