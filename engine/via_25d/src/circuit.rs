//! The circuit of a via as a list of parts, in the order that a signal passes them: what each one is, its value, and
//! the solved field that this comes from.
//!
//! [`ViaNetworkModel`] is what the solver calculates with. This is for whoever wants to look at it.
//!
//! @design(solver/via_25d#looking-at-the-circuit)

use serde::{Deserialize, Serialize};
use via_design::{FeedEnd, ViaConfig};

use crate::{
    cascade::{CascadeElement, FeedSegment, StubCascade, ViaNetworkModel},
    slices::{layer_z_bins, physical_barrel_z_range, physical_layer_z_spans},
};

/// One part of the circuit of a via, see [`ViaNetworkModel::circuit`]. All values are those without loss.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ViaPart {
    pub kind: ViaPartKind,
    /// Row of the stackup: the dielectric that a barrel is in, the copper layer of a trace, pad or coupling, and the
    /// layer that a bend or stub starts from.
    pub layer: usize,
    /// Of a trace, or how much of the via's height it is (metres). 0 for what the model puts in one point.
    pub length_m: f64,
    /// The heights that it stands for in the field from the side (metres, 0 at the bottom of the lowest copper).
    /// Infinite where that is all above or below. `None` for what isn't in that field.
    pub z_m: Option<[f64; 2]>,
}

/// What a [`ViaPart`] is to a signal. All values are those between the two sides of a pair, if it is one.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ViaPartKind {
    /// The line between a port and the via.
    Trace { end: FeedEnd, z0_ohms: f64, vp_m_s: f64 },
    /// Capacitance to ground on a copper layer that the barrel alone doesn't have, from pads and planes: `charge_f`,
    /// which the field has at the heights of this layer, less `barrel_f`, which a plain barrel has there.
    Pad { farads: f64, charge_f: f64, barrel_f: f64 },
    /// Inductance of the turn from the trace into the barrel, from a formula.
    Bend { henries: f64 },
    /// A line through one dielectric. With `has_leak`, some of the signal leaves it between two planes, which
    /// [`crate::ParallelPlateCavity`] has.
    Barrel { z0_ohms: f64, vp_m_s: f64, has_leak: bool },
    /// What is drilled beyond the trace, across the path of the signal: its capacitance at low frequency, and what it
    /// is made of, from the trace to its open end.
    Stub { farads: f64, parts: Vec<ViaPart> },
    /// Capacitance between the two sides of a pair at one of its ends, which `via_25d` leaves out. The vias of an
    /// imported board have it.
    Coupling { farads: f64 },
}

/// The solved field that the value of a [`ViaPart`] comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaField {
    /// Around one barrel, from the side.
    Side,
    /// Across the barrels, from above.
    Core,
    /// Across the trace at one end. It isn't kept, only its impedance and speed.
    Trace(FeedEnd),
}

impl ViaField {
    /// Where it is in [`crate::Via25dResults::slices`], if it is kept.
    pub fn slice(self) -> Option<usize> {
        match self {
            Self::Side => Some(0),
            Self::Core => Some(1),
            Self::Trace(_) => None,
        }
    }
}

impl ViaPart {
    /// `None` if it is from a formula, or from a model without a field of the via.
    pub fn field(&self) -> Option<ViaField> {
        match self.kind {
            ViaPartKind::Trace { end, .. } => Some(ViaField::Trace(end)),
            ViaPartKind::Barrel { .. } => Some(ViaField::Core),
            ViaPartKind::Pad { .. } | ViaPartKind::Stub { .. } => Some(ViaField::Side),
            ViaPartKind::Bend { .. } | ViaPartKind::Coupling { .. } => None,
        }
    }
}

/// Where the layers and the barrel of a via are.
struct Heights {
    spans: Vec<(f64, f64)>,
    bins: Vec<(usize, [f64; 2])>,
    barrel: Option<(f64, f64)>,
}

impl Heights {
    fn new(via: &ViaConfig) -> Self {
        let spans = physical_layer_z_spans(via).unwrap_or_default();
        Self { bins: layer_z_bins(via, &spans), barrel: physical_barrel_z_range(via, &spans), spans }
    }

    /// The drilled part of a dielectric.
    fn of_barrel(&self, layer: usize) -> Option<[f64; 2]> {
        let (&(low, high), (barrel_low, barrel_high)) = self.spans.get(layer).zip(self.barrel)?;
        Some([low.max(barrel_low), high.min(barrel_high)])
    }

    /// Those whose charge counts as that of a copper layer.
    fn of_copper(&self, layer: usize) -> Option<[f64; 2]> {
        self.bins.iter().find(|(l, _)| *l == layer).map(|(_, bin)| *bin)
    }

    fn above(&self, layer: usize) -> Option<[f64; 2]> {
        Some([self.spans.get(layer)?.1, self.barrel?.1])
    }

    fn below(&self, layer: usize) -> Option<[f64; 2]> {
        Some([self.barrel?.0, self.spans.get(layer)?.0])
    }
}

impl ViaNetworkModel {
    /// Everything from port 1 to port 2, of the `via` that this is the model of.
    pub fn circuit(&self, via: &ViaConfig) -> Vec<ViaPart> {
        let trace = |end: FeedEnd, feed: &FeedSegment| ViaPart {
            kind: ViaPartKind::Trace { end, z0_ohms: feed.z0_ohms, vp_m_s: feed.vp_m_s },
            layer: via.feed_idx(end).unwrap_or(0),
            length_m: feed.length_m,
            z_m: None,
        };
        let mut parts = vec![trace(FeedEnd::Entry, &self.entry_feed)];
        parts.extend(self.via_parts(via));
        parts.push(trace(FeedEnd::Exit, &self.exit_feed));
        parts
    }

    /// [`Self::circuit`] without the traces.
    pub fn via_parts(&self, via: &ViaConfig) -> Vec<ViaPart> {
        let heights = Heights::new(via);
        let [entry, exit] = FeedEnd::ALL.map(|end| via.feed_idx(end).unwrap_or(0));
        let mut parts = Vec::new();
        parts.extend(self.top_stub.as_ref().map(|stub| self.stub_part(&heights, stub, entry, heights.above(entry))));
        let mut bends = [entry, exit].into_iter();
        for element in &self.main_path {
            parts.push(self.part(&heights, element, || bends.next().unwrap_or(exit)));
        }
        parts.extend(self.bottom_stub.as_ref().map(|stub| self.stub_part(&heights, stub, exit, heights.below(exit))));
        parts
    }

    /// `bend_layer` is only asked for a bend, as that element doesn't know its layer.
    fn part(&self, heights: &Heights, element: &CascadeElement, bend_layer: impl FnOnce() -> usize) -> ViaPart {
        let barrel = |layer: usize, length_m: f64, z0_ohms: f64, vp_m_s: f64, has_leak: bool| ViaPart {
            kind: ViaPartKind::Barrel { z0_ohms, vp_m_s, has_leak },
            layer,
            length_m,
            z_m: heights.of_barrel(layer),
        };
        match *element {
            CascadeElement::BarrelLine { layer_idx, length_m, z0_ohms, vp_m_s, .. } => {
                barrel(layer_idx, length_m, z0_ohms, vp_m_s, false)
            }
            CascadeElement::ParallelPlateBarrel { layer_idx, length_m, z0_ohms, vp_m_s, .. } => {
                barrel(layer_idx, length_m, z0_ohms, vp_m_s, true)
            }
            CascadeElement::ShuntCap { layer_idx, capacitance_f, .. } => {
                let from = self.layer_caps.iter().find(|cap| cap.layer == layer_idx);
                let [charge_f, barrel_f] = from.map_or([capacitance_f, 0.0], |cap| [cap.charge_f, cap.barrel_f]);
                ViaPart {
                    kind: ViaPartKind::Pad { farads: capacitance_f, charge_f, barrel_f },
                    layer: layer_idx,
                    length_m: 0.0,
                    z_m: heights.of_copper(layer_idx),
                }
            }
            CascadeElement::SeriesInd { inductance_h } => ViaPart {
                kind: ViaPartKind::Bend { henries: inductance_h },
                layer: bend_layer(),
                length_m: 0.0,
                z_m: None,
            },
        }
    }

    fn stub_part(&self, heights: &Heights, stub: &StubCascade, layer: usize, z_m: Option<[f64; 2]>) -> ViaPart {
        ViaPart {
            kind: ViaPartKind::Stub {
                farads: stub.capacitance_f(),
                parts: stub.elements.iter().map(|element| self.part(heights, element, || layer)).collect(),
            },
            layer,
            length_m: stub.total_length_m,
            z_m,
        }
    }
}

#[cfg(test)]
mod tests {
    use via_design::ViaPreset;

    use super::*;
    use crate::{Abcd, Via25dConfig, solve_sync};

    /// Of the preset without loss.
    fn circuit_of(preset: ViaPreset) -> (ViaConfig, ViaNetworkModel, Vec<ViaPart>) {
        let mut config = Via25dConfig::from_preset(preset);
        config.via.stackup = config.via.stackup.without_loss();
        config.via.copper_roughness_m = None;
        let solved = solve_sync(&config).unwrap();
        let parts = solved.network.circuit(&solved.config.via);
        (solved.config.via, solved.network, parts)
    }

    fn abcd(part: &ViaPart, freq_hz: f64) -> Abcd {
        match &part.kind {
            &(ViaPartKind::Trace { z0_ohms, vp_m_s, .. } | ViaPartKind::Barrel { z0_ohms, vp_m_s, .. }) => {
                Abcd::tline(z0_ohms, vp_m_s, part.length_m, freq_hz)
            }
            &(ViaPartKind::Pad { farads, .. } | ViaPartKind::Coupling { farads }) => Abcd::shunt_c(farads, freq_hz),
            &ViaPartKind::Bend { henries } => Abcd::series_l(henries, freq_hz),
            ViaPartKind::Stub { parts, .. } => {
                let stub = parts.iter().fold(Abcd::IDENTITY, |m, part| m * abcd(part, freq_hz));
                Abcd::shunt_y(stub.open_input_admittance())
            }
        }
    }

    /// Nothing is missing and the order is right: the parts alone give the same results. Without the leak, which only
    /// single vias have, and without loss, which the parts don't show.
    #[test]
    fn the_parts_of_a_pair_give_its_s_parameters() {
        for preset in [ViaPreset::TwoLayerDifferential, ViaPreset::FourLayerToInnerDifferential] {
            let (_, network, parts) = circuit_of(preset);
            assert!(matches!(parts[0].kind, ViaPartKind::Trace { end: FeedEnd::Entry, .. }));
            assert!(matches!(parts.last().unwrap().kind, ViaPartKind::Trace { end: FeedEnd::Exit, .. }));
            for freq_hz in [1e9, 9e9, 30e9] {
                let whole = parts.iter().fold(Abcd::IDENTITY, |m, part| m * abcd(part, freq_hz));
                let (s11, s21) = whole.to_sparams(network.port_ohms);
                let (want_11, want_21) = network.sparams_at(freq_hz);
                assert!((s11 - want_11).norm() < 1e-9 && (s21 - want_21).norm() < 1e-9, "{preset:?} at {freq_hz}");
            }
        }
    }

    #[test]
    fn each_part_says_which_heights_and_layer_it_stands_for() {
        let (via, _, parts) = circuit_of(ViaPreset::SixLayerStub);
        let ViaPartKind::Stub { farads, parts: in_stub } = &parts[parts.len() - 2].kind else {
            panic!("the stub comes before the out trace: {parts:?}")
        };
        // At low frequency only the capacitances count, and those of its barrel
        let pads_f = |parts: &[ViaPart]| -> f64 {
            parts.iter().map(|p| if let ViaPartKind::Pad { farads, .. } = p.kind { farads } else { 0.0 }).sum()
        };
        assert!(pads_f(in_stub) > 0.0 && *farads > pads_f(in_stub));

        let bends = parts.iter().filter(|part| matches!(part.kind, ViaPartKind::Bend { .. }));
        assert_eq!(bends.map(|part| part.layer).collect::<Vec<_>>(), [via.entry_layer, via.exit_layer]);
        assert!(parts.iter().any(|part| matches!(part.kind, ViaPartKind::Barrel { has_leak: true, .. })));

        let all: Vec<&ViaPart> = parts.iter().chain(in_stub).collect();
        let layers: Vec<usize> = all.iter().filter(|part| part.length_m == 0.0).map(|part| part.layer).collect();
        assert_eq!(layers, [0, 0, 2, 4, 4, 6, 8, 10], "a pad or bend for each copper layer, from the top down");
        for part in all {
            match part.kind {
                ViaPartKind::Pad { farads, charge_f, barrel_f } => {
                    assert!(((charge_f - barrel_f) / farads - 1.0).abs() < 1e-9 && barrel_f > 0.0, "{part:?}");
                    assert_eq!(part.field(), Some(ViaField::Side));
                }
                ViaPartKind::Barrel { .. } => {
                    let [low, high] = part.z_m.unwrap();
                    assert!((high - low - part.length_m).abs() < 1e-12, "{part:?}");
                    assert_eq!(part.field(), Some(ViaField::Core));
                }
                ViaPartKind::Bend { .. } => assert_eq!((part.field(), part.z_m), (None, None)),
                _ => {}
            }
        }
    }

    #[test]
    fn a_drilled_away_stub_ends_where_the_barrel_does() {
        let (via, _, parts) = circuit_of(ViaPreset::SixLayerBackdrilled);
        let stub = &parts[parts.len() - 2];
        let ViaPartKind::Stub { parts: in_stub, .. } = &stub.kind else { panic!("{parts:?}") };
        let [low, high] = in_stub[0].z_m.unwrap();
        assert!((high - low - in_stub[0].length_m).abs() < 1e-12);
        let dielectric_m = via.stackup.layers[in_stub[0].layer].thickness_m;
        assert!(in_stub[0].length_m < 0.99 * dielectric_m, "only a part of it is left");
        assert_eq!(stub.z_m.unwrap()[0], low);
    }

    #[test]
    fn the_fields_are_where_the_parts_say() {
        let solved = solve_sync(&Via25dConfig::from_preset(ViaPreset::FourLayer)).unwrap();
        let name = |field: ViaField| solved.slices[field.slice().unwrap()].name.as_str();
        assert!(name(ViaField::Side).contains("Side") && name(ViaField::Core).contains("Core"));
        assert_eq!(ViaField::Trace(FeedEnd::Entry).slice(), None);
    }
}
