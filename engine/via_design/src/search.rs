//! The sizes of a via that the [`ViaOptimiser`](crate::ViaOptimiser) can vary, and the range that the rest of the
//! design leaves each of them.
//!
//! @design(analysis/via_tuning#extending-it)

use pcb_stackup::{DielectricKind, StackupLayerKind};

use crate::config::{FeedEnd, MIN_COPPER_CLEARANCE_M, RingAngles, TraceWidth, ViaConfig, ViaTopology};

/// A size or material of a [`ViaConfig`]. The optimiser can vary all but [`Self::LayerEpsilonR`].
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
    /// Width of the trace at one port.
    TraceWidth(FeedEnd),
    PadDiameter,
    /// Of the pad on one copper layer (see [`ViaConfig::pad_layers`]), which then no longer follows the others.
    LayerPad(usize),
    /// Height of one dielectric.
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
            Self::LayerPad(idx) => format!("Pad diameter on L{idx}"),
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
            Self::LayerPad(idx) => format!("Dp L{idx}"),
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

    /// Whether it widens the pads, of all layers or of one.
    pub fn is_pad(self) -> bool {
        matches!(self, Self::PadDiameter | Self::LayerPad(_))
    }
}

impl ViaConfig {
    /// `None` if the via has no such parameter.
    pub fn param_value(&self, param: ViaSearchParam) -> Option<f64> {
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
            ViaSearchParam::LayerPad(i) => self.has_pad(i).then(|| self.pad_diameter_at(i)),
            ViaSearchParam::LayerThickness(i) => self.stackup.layer_thickness_m(i),
            ViaSearchParam::LayerEpsilonR(i) => self.stackup.layer_epsilon_r(i),
        }
    }

    /// Does nothing if the via has no such parameter.
    pub fn set_param(&mut self, param: ViaSearchParam, value: f64) {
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
            ViaSearchParam::LayerPad(i) => {
                if self.has_pad(i) {
                    self.edit_layer(i, |own| own.pad_diameter_m = Some(value));
                }
            }
            ViaSearchParam::LayerThickness(i) => self.stackup.set_layer_thickness_m(i, value),
            ViaSearchParam::LayerEpsilonR(i) => self.stackup.set_layer_epsilon_r(i, value),
        }
    }

    /// This via with one size changed and all others as they are, to see what that size does. A trace keeps its width
    /// when its gap changes, also an automatic one, which would undo the change. That width is the exact one once the
    /// trace is solved.
    pub fn with_size(&self, param: ViaSearchParam, value: f64) -> Self {
        let mut via = self.clone();
        if let ViaSearchParam::TraceGap(end) = param {
            // The gap at the entry is that of both traces until the exit has its own
            let is_shared = end == FeedEnd::Entry && self.exit_trace_gap_m.is_none();
            for other in FeedEnd::ALL.into_iter().filter(|&other| other == end || is_shared) {
                if let Ok(width_m) = self.trace_width_at(other) {
                    via.set_param(ViaSearchParam::TraceWidth(other), width_m);
                }
            }
        }
        via.set_param(param, value);
        via
    }

    /// Range in which the rest of the via leaves room for the parameter.
    pub fn param_bounds(&self, param: ViaSearchParam) -> (f64, f64) {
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
        // How far a return via is from the middle of a slot, as a share of its distance to the barrel. Those with
        // automatic places move out of its way.
        let clear = match &self.return_vias.angles {
            RingAngles::Auto { .. } => 1.0,
            _ if !self.has_slots() => 1.0,
            _ => {
                let angles = self.return_via_angles_deg().unwrap_or_default();
                let beside_slot = angles.into_iter().map(f64::to_radians).filter(|a| a.sin() < 0.0);
                beside_slot.map(|a| a.cos().abs()).fold(1.0, f64::min).max(0.1)
            }
        };
        let slot_r = self.slot_layers().into_iter().map(|i| self.antipad_radius_at(i)).reduce(f64::max);
        // The clearances below are to radii.
        let diameters = |lo: f64, hi: f64| (2.0 * lo, 2.0 * hi);
        match param {
            ViaSearchParam::ViaPitch => {
                let lo = (self.pad_diameter_range_m().1 + 0.05e-3)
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
                let min_slot = slot_r.map_or(0.0, |r| (r + rr + 0.05e-3) / clear);
                let min_antipad = (self.max_antipad_radius_m() + rr + 0.05e-3).max(min_slot);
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
                // A ring of copper around the hole, unless it has a narrower one already
                let max_in_pad = (0.5 * self.pad_diameter_range_m().0 - 0.1e-3).max(0.5 * self.drill_diameter_m);
                let max_clear = (rc - rr - 0.08e-3)
                    .min(min_antipad - 0.05e-3)
                    .min(max_in_pad)
                    .min(pitch_cap)
                    .min(backdrill_cap)
                    .max(0.1e-3);
                diameters(0.05e-3_f64.min(max_clear * 0.5), max_clear)
            }
            ViaSearchParam::ReturnViaDiameter => {
                let by_barrel = rc - self.barrel_radius_m() - 0.08e-3;
                let by_slot = slot_r.map_or(f64::INFINITY, |r| clear * rc - r);
                let by_antipad = (rc - self.max_antipad_radius_m()).min(by_slot) - 0.04e-3;
                let by_neigh = half_gap.map_or(0.4e-3, |h| rc * h.sin() - 0.04e-3);
                let max_clear = by_barrel.min(by_antipad).min(by_neigh).clamp(0.08e-3, 0.5e-3);
                diameters(0.04e-3_f64.min(max_clear * 0.5), max_clear)
            }
            ViaSearchParam::AntipadDiameter | ViaSearchParam::ExitAntipadDiameter | ViaSearchParam::LayerAntipad(_) => {
                let follows = |i: usize| self.layers.get(&i).is_none_or(|own| own.antipad_diameter_m.is_none());
                let opened_pour = self.drilled_pour().filter(|&i| match param {
                    ViaSearchParam::LayerAntipad(layer) => layer == i,
                    ViaSearchParam::AntipadDiameter => follows(i),
                    _ => false,
                });
                let pad = opened_pour.map(|i| self.pad_radius_at(i) + MIN_COPPER_CLEARANCE_M).fold(0.0, f64::max);
                let lo = (self.barrel_radius_m() + 0.08e-3).max(0.15e-3).max(pad);
                let is_slotted = match param {
                    ViaSearchParam::LayerAntipad(layer) => self.has_slot_at(layer),
                    ViaSearchParam::ExitAntipadDiameter => self.exit_planes().into_iter().any(|i| self.has_slot_at(i)),
                    _ => self.slot_layers().into_iter().any(follows),
                };
                let clear = if is_slotted { clear } else { 1.0 };
                let hi = (clear * rc - rr - 0.04e-3).max(lo + 0.1e-3).min(2.5e-3);
                diameters(lo, hi.max(lo + 0.1e-3))
            }
            ViaSearchParam::TraceWidth(end) => {
                let room = match self.trace_gap_at(end) {
                    Some(gap) => 0.5 * (self.board_width_m - gap),
                    None => self.board_width_m,
                };
                (0.08e-3, (0.6 * room).max(0.1e-3))
            }
            ViaSearchParam::PadDiameter | ViaSearchParam::LayerPad(_) => {
                // 0.1 mm annular ring up to the antipad edge, the ground on its layers or the neighbouring pad.
                let lo = self.drill_diameter_m + 0.2e-3;
                let sets = |i: usize| match param {
                    ViaSearchParam::LayerPad(layer) => layer == i,
                    _ => !self.has_own_pad_size(i),
                };
                let in_ground = self.antipad_layers().into_iter().filter(|&i| self.has_pad(i) && sets(i));
                let hi = in_ground
                    .map(|i| self.antipad_diameter_at(i) - 2.0 * MIN_COPPER_CLEARANCE_M)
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
                    ((cur * 0.35).max(cur.min(0.1e-3)), (cur * 2.5).min(6.0e-3))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trace_keeps_its_width_when_its_gap_changes() {
        let pair = ViaConfig::diff_coax_4layer_default();
        let gap = |end| ViaSearchParam::TraceGap(end);
        let widths = |via: &ViaConfig| FeedEnd::ALL.map(|end| via.trace_width_at(end).unwrap());
        let is_auto = |via: &ViaConfig| FeedEnd::ALL.map(|end| via.has_auto_width(end));

        let both = pair.with_size(gap(FeedEnd::Entry), 0.3e-3);
        assert_eq!(FeedEnd::ALL.map(|end| both.trace_gap_at(end)), [Some(0.3e-3); 2]);
        assert_eq!((widths(&both), is_auto(&both)), (widths(&pair), [false, false]));

        let exit = pair.with_size(gap(FeedEnd::Exit), 0.3e-3);
        assert_eq!(FeedEnd::ALL.map(|end| exit.trace_gap_at(end)), [pair.trace_gap_at(FeedEnd::Entry), Some(0.3e-3)]);
        assert_eq!((widths(&exit), is_auto(&exit)), (widths(&pair), [true, false]));
    }

    /// The return vias beside the slot come closer to it than to the barrels.
    #[test]
    fn a_slot_leaves_less_room_beside_it() {
        let mut pair = ViaConfig::diff_coax_4layer(ViaConfig::SWEEP_M[1]);
        pair.return_vias.angles = RingAngles::Explicit(vec![60.0, 120.0, 340.0]);
        pair.return_vias.distance_m = 1.0e-3;
        pair.antipad_diameter_m = 0.8e-3;
        let slotted = ViaConfig { antipad_shape: crate::AntipadShape::Slot, ..pair.clone() };
        for param in [ViaSearchParam::AntipadDiameter, ViaSearchParam::RingDistance] {
            let ([lo, hi], round) = (<[f64; 2]>::from(slotted.param_bounds(param)), pair.param_bounds(param));
            // The tight end of each
            let (value, is_tighter) =
                if param == ViaSearchParam::RingDistance { (lo, lo > round.0) } else { (hi, hi < round.1) };
            assert!(is_tighter, "{param:?}: {lo} {hi} {round:?}");
            slotted.with_size(param, value).validate().unwrap();
        }
    }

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
    fn a_layer_with_a_pad_can_be_varied_alone() {
        let mut via = ViaConfig::from_preset(crate::ViaPreset::FourLayer);
        let [top, plane, bottom] = [0, 2, 6];
        assert_eq!(via.pad_layers(), [top, bottom]);
        let shared_m = via.pad_diameter_m;
        via.set_param(ViaSearchParam::LayerPad(bottom), 0.5e-3);
        // A plane without a pad has none to vary
        via.set_param(ViaSearchParam::LayerPad(plane), 0.5e-3);
        assert_eq!(via.param_value(ViaSearchParam::LayerPad(plane)), None);
        assert_eq!([top, plane, bottom].map(|i| via.pad_diameter_at(i)), [shared_m, shared_m, 0.5e-3]);
        assert_eq!(via.pad_size_on(bottom).symbol(&via), "Dp L6");
        // All others still follow the shared one
        via.set_param(ViaSearchParam::PadDiameter, 0.7e-3);
        assert_eq!([top, bottom].map(|i| via.pad_diameter_at(i)), [0.7e-3, 0.5e-3]);

        // The drill has to fit the smallest pad, and a pair the largest
        let drill_hi = via.param_bounds(ViaSearchParam::DrillDiameter).1;
        assert!((drill_hi - 0.3e-3).abs() < 1e-12, "{drill_hi}");
        // An unused pad stays clear of the plane that it is in
        via.edit_layer(plane, |own| (own.pad, own.antipad_diameter_m) = (Some(true), Some(0.9e-3)));
        let hi = via.param_bounds(ViaSearchParam::LayerPad(plane)).1;
        assert!((hi - (0.9e-3 - 2.0 * MIN_COPPER_CLEARANCE_M)).abs() < 1e-12, "{hi}");
        assert!(via.with_size(ViaSearchParam::LayerPad(plane), hi).has_pad(plane));
    }
}
