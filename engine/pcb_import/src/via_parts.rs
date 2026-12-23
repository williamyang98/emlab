//! The parts that the model of a via is a cascade of, in the order that a signal passes them.
//!
//! @design(trace_impedance)

use std::f64::consts::PI;

use via_25d::{
    CascadeElement, StubCascade, ViaConfig, ViaNetworkModel,
    slices::{layer_z_bins, physical_barrel_z_range, physical_layer_z_spans},
};

/// One part of a via, see [`crate::ViaJumpResult::parts`].
#[derive(Clone, Debug, PartialEq)]
pub struct ViaPart {
    pub kind: ViaPartKind,
    /// Row of the stackup: the dielectric that a barrel is in, the copper layer of a pad or coupling, and the
    /// layer that a bend or stub starts from.
    pub layer: usize,
    /// How much of the via's height it is (metres). 0 for what the model puts in one point.
    pub length_m: f64,
    /// The heights that it stands for in the field from the side (metres, 0 at the bottom of the lowest copper).
    /// Infinite where that is all above or below. `None` for what has no field.
    pub z_m: Option<[f64; 2]>,
}

/// What a [`ViaPart`] is to a signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ViaPartKind {
    /// Capacitance between the two sides of a pair.
    Coupling { farads: f64 },
    /// Capacitance to ground on a copper layer that the barrel alone doesn't have, from pads and planes.
    Pad { farads: f64 },
    /// Inductance of the turn from the trace into the barrel, from a formula.
    Bend { henries: f64 },
    /// A line through one dielectric.
    Barrel { z0_ohms: f64 },
    /// What is drilled beyond the trace, by its capacitance at low frequency. The model has it as a line.
    Stub { farads: f64 },
}

/// Which of [`crate::TraceProfileResults::via_fields`] a part comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViaField {
    /// Around one barrel, from the side.
    Side,
    /// Across the barrels, from above.
    Core,
}

impl ViaPart {
    /// `None` if it is from a formula, or from a model without a field of the via.
    pub fn field(&self) -> Option<ViaField> {
        match self.kind {
            ViaPartKind::Barrel { .. } => Some(ViaField::Core),
            ViaPartKind::Pad { .. } | ViaPartKind::Stub { .. } => Some(ViaField::Side),
            ViaPartKind::Bend { .. } | ViaPartKind::Coupling { .. } => None,
        }
    }
}

/// The parts of `network`, which goes from the top down. `coupling_f` is that of
/// [`crate::ViaJumpResult::pair_coupling_f`].
pub(crate) fn via_parts(
    via: &ViaConfig,
    network: &ViaNetworkModel,
    coupling_f: [f64; 2],
    [entry_layer, exit_layer]: [usize; 2],
) -> Vec<ViaPart> {
    let spans = physical_layer_z_spans(via).unwrap_or_default();
    let bins = layer_z_bins(via, &spans);
    let barrel = physical_barrel_z_range(via, &spans);
    let (top, bottom) = (entry_layer.min(exit_layer), entry_layer.max(exit_layer));

    let stub_part = |stub: &StubCascade, layer: usize| {
        const LOW_HZ: f64 = 1.0e6;
        let z_m = barrel.zip(spans.get(layer)).map(|((low, high), &(layer_low, layer_high))| {
            if layer == top { [layer_high, high] } else { [low, layer_low] }
        });
        ViaPart {
            kind: ViaPartKind::Stub { farads: stub.input_admittance(LOW_HZ).im / (2.0 * PI * LOW_HZ) },
            layer,
            length_m: stub.total_length_m,
            z_m,
        }
    };
    let mut parts = Vec::new();
    parts.extend(network.top_stub.as_ref().map(|stub| stub_part(stub, top)));
    // The first bend is at the top
    let mut bends = [top, bottom].into_iter();
    parts.extend(network.main_path.iter().map(|element| match *element {
        CascadeElement::BarrelLine { layer_idx, length_m, z0_ohms, .. }
        | CascadeElement::ParallelPlateBarrel { layer_idx, length_m, z0_ohms, .. } => ViaPart {
            kind: ViaPartKind::Barrel { z0_ohms },
            layer: layer_idx,
            length_m,
            z_m: spans.get(layer_idx).map(|&(low, high)| [low, high]),
        },
        CascadeElement::ShuntCap { layer_idx, capacitance_f } => ViaPart {
            kind: ViaPartKind::Pad { farads: capacitance_f },
            layer: layer_idx,
            length_m: 0.0,
            z_m: bins.iter().find(|(layer, _)| *layer == layer_idx).map(|(_, bin)| *bin),
        },
        CascadeElement::SeriesInd { inductance_h } => ViaPart {
            kind: ViaPartKind::Bend { henries: inductance_h },
            layer: bends.next().unwrap_or(bottom),
            length_m: 0.0,
            z_m: None,
        },
    }));
    parts.extend(network.bottom_stub.as_ref().map(|stub| stub_part(stub, bottom)));
    if entry_layer > exit_layer {
        parts.reverse();
    }

    let coupling = |farads: f64, layer: usize| {
        (farads > 0.0).then_some(ViaPart { kind: ViaPartKind::Coupling { farads }, layer, length_m: 0.0, z_m: None })
    };
    let before = coupling(coupling_f[0], entry_layer);
    before.into_iter().chain(parts).chain(coupling(coupling_f[1], exit_layer)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{CrossSectionConfig, PcbBoard, analyze_trace_single_ended};

    #[test]
    fn the_parts_of_a_via_are_in_the_order_of_the_signal() {
        let board = PcbBoard::demo_4layer_single_ended();
        let results = analyze_trace_single_ended(&board, "SIG1", &CrossSectionConfig::default()).unwrap();
        let via = &results.via_jumps[0];
        assert_eq!(results.via_fields.len(), 1);
        assert!(results.via_fields[0].len() >= 2, "from the side and from above");

        let of_layer = |part: &ViaPart| part.layer;
        let layers: Vec<usize> = via.parts.iter().map(of_layer).collect();
        assert!(layers.is_sorted(), "it goes down: {layers:?}");
        assert!(matches!(via.parts[0].kind, ViaPartKind::Pad { .. }));
        assert!(matches!(via.parts.last().unwrap().kind, ViaPartKind::Pad { .. }));
        let is_bend = |part: &&ViaPart| matches!(part.kind, ViaPartKind::Bend { .. });
        let bends: Vec<usize> = via.parts.iter().filter(is_bend).map(of_layer).collect();
        assert_eq!(bends, [via.entry_layer, via.exit_layer]);

        // The dielectrics between the two traces, without the planes between them
        let height_m: f64 = via.parts.iter().map(|part| part.length_m).sum();
        assert!(height_m > 0.9 * via.length_m && height_m <= via.length_m, "{height_m} of {}", via.length_m);

        // The heights that the pads stand for leave nothing out
        let pads = via.parts.iter().filter(|part| matches!(part.kind, ViaPartKind::Pad { .. }));
        let bins: Vec<[f64; 2]> = pads.filter_map(|part| part.z_m).collect();
        assert_eq!(bins[0][1], f64::INFINITY);
        assert!(bins.windows(2).all(|pair| pair[0][0] >= pair[1][1]));
    }
}
