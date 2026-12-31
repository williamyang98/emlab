//! Which copper carries the return current: ground, and the power planes that capacitors tie to it.
//!
//! @design(trace_impedance)

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use pcb_import::{
    CopperShape, FeatureRole, PcbBoard, PcbImportError, Polarity, board::CopperLayer, triangulate::polygon_signed_area,
};

/// A net with a pour of at least this area has a plane (square metres). Smaller ones are pads and
/// teardrops drawn as pours.
pub(crate) const MIN_PLANE_AREA_M2: f64 = 25.0e-6;

/// The nets that count as ground in an analysis (0 V), from [`TraceConfig::reference_nets`](crate::TraceConfig::reference_nets).
///
/// The other nets with a plane float: their copper stays, without a net charge or return current. What
/// is left are traces, whose drivers hold them at 0 V too.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ReferenceNets {
    /// `None` goes by the names.
    chosen: Option<Vec<String>>,
    planes: Vec<String>,
}

impl ReferenceNets {
    /// `chosen` are the nets that count as ground. `None` goes by the names.
    pub fn new(board: &PcbBoard, chosen: Option<&[String]>) -> Self {
        let (mut chosen, planes) = (chosen.map(<[String]>::to_vec), plane_nets(board));
        // Names that say nothing: all planes count, as one of them has to be ground
        if chosen.is_none() && !planes.iter().any(|net| is_ground_name(net) || is_power_name(net)) {
            let mut nets = board.net_names();
            nets.retain(|net| planes.contains(net) || is_ground_name(net));
            chosen = Some(nets);
        }
        Self { chosen, planes }
    }

    /// Like [`Self::new`], if the board has all the nets that are chosen.
    pub fn checked(board: &PcbBoard, chosen: Option<&[String]>) -> Result<Self, PcbImportError> {
        let names = board.net_names();
        if let Some(unknown) = chosen.into_iter().flatten().find(|net| !names.contains(net)) {
            return Err(PcbImportError::InvalidBoard(format!(
                "the reference net '{unknown}' isn't on the board, which has planes of {}",
                plane_nets(board).join(", ")
            )));
        }
        Ok(Self::new(board, chosen))
    }

    /// Whether `net` counts as ground.
    pub fn holds(&self, net: &str) -> bool {
        match &self.chosen {
            Some(chosen) => chosen.iter().any(|name| name == net),
            None => is_ground_name(net) || (is_power_name(net) && self.has_plane(net)),
        }
    }

    /// Whether copper of `net` counts as ground. A pour without a net does.
    pub fn holds_copper(&self, net: Option<&str>, role: FeatureRole) -> bool {
        net.map_or(role == FeatureRole::Pour, |net| self.holds(net))
    }

    pub fn floats(&self, net: &str) -> bool {
        self.has_plane(net) && !self.holds(net)
    }

    fn has_plane(&self, net: &str) -> bool {
        self.planes.iter().any(|name| name == net)
    }
}

/// The nets that count as ground unless others are chosen: those named like ground, and those named like a supply that
/// have a plane.
pub fn reference_nets(board: &PcbBoard) -> Vec<String> {
    let nets = ReferenceNets::new(board, None);
    board.net_names().into_iter().filter(|net| nets.holds(net)).collect()
}

/// The nets with a pour large enough to carry a return current.
pub fn plane_nets(board: &PcbBoard) -> Vec<String> {
    let mut largest_m2: BTreeMap<&str, f64> = BTreeMap::new();
    for layer in &board.layers {
        for (net, area_m2) in pour_areas_m2(layer) {
            let Some(net) = net else { continue };
            let largest = largest_m2.entry(net).or_default();
            *largest = largest.max(area_m2);
        }
    }
    largest_m2.retain(|_, area_m2| *area_m2 >= MIN_PLANE_AREA_M2);
    largest_m2.into_keys().map(str::to_owned).collect()
}

/// How much pour each net has on `layer`, before anything is cut out of it.
pub(crate) fn pour_areas_m2(layer: &CopperLayer) -> BTreeMap<Option<&str>, f64> {
    let mut areas_m2 = BTreeMap::new();
    for feat in layer.features.iter().filter(|f| f.role == FeatureRole::Pour && f.polarity == Polarity::Dark) {
        *areas_m2.entry(feat.net.as_deref()).or_default() += pour_area_m2(&feat.shape);
    }
    areas_m2
}

fn pour_area_m2(shape: &CopperShape) -> f64 {
    if let CopperShape::Polygon { outer, holes } = shape {
        return polygon_signed_area(outer).abs() - holes.iter().map(|h| polygon_signed_area(h).abs()).sum::<f64>();
    }
    let (min, max) = shape.aabb();
    (max[0] - min[0]) * (max[1] - min[1])
}

/// Also the names that [`pcb_import::infer_missing_nets`] gives to large pours.
pub fn is_ground_name(net: &str) -> bool {
    let net = net.to_ascii_uppercase();
    net.contains("GND") || net.contains("GROUND") || net.starts_with("VSS") || net == "0V" || net.starts_with("PLANE_")
}

/// `+3.3V`, `VCC`, `VDD_IO`, `3V3`, `P1V8`, `5V`
pub(crate) fn is_power_name(net: &str) -> bool {
    let net = net.rsplit('/').next().unwrap_or(net).to_ascii_uppercase();
    let is_voltage = net.as_bytes().windows(2).any(|pair| pair[0].is_ascii_digit() && pair[1] == b'V');
    let has_name = ["+", "VCC", "VDD", "VBUS", "VBAT", "VIN", "VSYS", "PWR"].iter().any(|name| net.starts_with(name));
    is_voltage || has_name
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_tell_ground_and_supplies_from_signals() {
        for net in ["GND", "AGND", "GND_A", "/power/DGND", "VSS", "PLANE_2"] {
            assert!(is_ground_name(net), "{net}");
        }
        for net in ["+3.3V", "3V3", "VCC", "VDD_IO", "/power/+5V", "P1V8"] {
            assert!(is_power_name(net) && !is_ground_name(net), "{net}");
        }
        for net in ["/D+", "SIG1", "USB_DP", "/GPIO5\\SPI_CS", "Net-(D3-K)", "NET_1"] {
            assert!(!is_power_name(net) && !is_ground_name(net), "{net}");
        }
    }
}
