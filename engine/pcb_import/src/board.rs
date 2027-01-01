//! Canonical solver-agnostic [`PcbBoard`] intermediate representation (IR) and JSON manifest I/O.
//!
//! Both Gerber/Excellon/`.gbrjob` imports and programmatic/KiCad builders lower into [`PcbBoard`].
//! Downstream 2D cross-section slicers, 2.5D via-jump cascades, and (later) 3D FDTD corridor
//! builders all consume this single IR.

use std::{collections::BTreeSet, f64::consts::TAU};

use pcb_stackup::{CopperContent, PcbStackup, StackupLayerKind};
use serde::{Deserialize, Serialize};

use crate::{
    error::PcbImportError,
    geometry::{CopperFeature, CopperShape, FeatureRole, Polarity, hypot2, intersect_layer_cut},
    reference::ReferenceNets,
};

/// One copper layer in a [`PcbBoard`], mapped to a copper row in [`PcbBoard::stackup`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CopperLayer {
    /// Human / CAD layer name (e.g. `"F.Cu"`, `"In1.Cu"`, `"B.Cu"`).
    pub name: String,
    /// Index into [`PcbBoard::stackup`]`::layers` (must be `StackupLayerKind::Copper`).
    pub stackup_row: usize,
    /// Ordered painter's-algorithm copper features (`Dark` adds copper, `Clear` carves cutouts).
    pub features: Vec<CopperFeature>,
}

/// A plated (PTH) or non-plated (NPTH) drill hole, slot or via spanning copper layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DrillHole {
    /// Centre `(x, y)` in board coordinates (metres).
    pub center: [f64; 2],
    /// Of the finished hole, or the width of a slot (metres). Impedances take it as the outside of the barrel.
    pub drill_diameter_m: f64,
    /// For a slot, how far its rounded ends are from the middle: they are at `center` ± this (metres).
    /// Vias are calculated as if they were round.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot_half_m: Option<[f64; 2]>,
    /// Optional via pad diameter (metres). When `None`, measured from circular pads at `center`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pad_diameter_m: Option<f64>,
    /// `true` for plated through-hole / via; `false` for non-plated mounting/tooling hole.
    #[serde(default = "default_true")]
    pub plated: bool,
    /// Topmost connected copper stackup row.
    pub start_layer: usize,
    /// Bottommost connected copper stackup row.
    pub end_layer: usize,
    /// Optional backdrill stop layer (stackup row where the unused stub is drilled away).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backdrill_to_layer: Option<usize>,
    /// Optional net name (from CAD / Gerber X2 / connectivity scan).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<String>,
}

impl DrillHole {
    /// The rounded ends of a slot. Both are the centre for a round hole.
    pub fn ends(&self) -> [[f64; 2]; 2] {
        let ([x, y], [dx, dy]) = (self.center, self.slot_half_m.unwrap_or_default());
        [[x - dx, y - dy], [x + dx, y + dy]]
    }

    /// The hole, seen from above.
    pub fn shape(&self) -> CopperShape {
        let [a, b] = self.ends();
        CopperShape::Segment { a, b, width_m: self.drill_diameter_m }
    }

    /// Its size as text, such as `Ø0.30 mm`, or `0.60 × 1.40 mm` for a slot.
    pub fn size_label(&self) -> String {
        let width_mm = self.drill_diameter_m * 1e3;
        match self.slot_half_m {
            Some([dx, dy]) => format!("{width_mm:.2} × {:.2} mm", width_mm + 2e3 * hypot2(dx, dy)),
            None => format!("Ø{width_mm:.2} mm"),
        }
    }
}

fn default_true() -> bool {
    true
}

/// Port definition on a [`PcbBoard`] for single-ended or differential impedance measurement.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PortSpec {
    SingleEnded {
        name: String,
        pos: [f64; 2],
        /// Copper stackup row where this port sits.
        layer: usize,
        #[serde(default = "default_single_z0")]
        z0_ohms: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        net: Option<String>,
    },
    Differential {
        name: String,
        pos_p: [f64; 2],
        pos_n: [f64; 2],
        /// Copper stackup row where this differential port sits.
        layer: usize,
        #[serde(default = "default_diff_z0")]
        z_diff_ohms: f64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        net_p: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        net_n: Option<String>,
    },
}

fn default_single_z0() -> f64 {
    50.0
}

fn default_diff_z0() -> f64 {
    100.0
}

/// Summary of one source file ingested into a [`PcbBoard`] (for fabrication audit).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceFileInfo {
    pub filename: String,
    pub role: String,
    pub item_count: usize,
}

/// What a board lacks because one of its files couldn't be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MissingPart {
    /// The stackup is a default one.
    Stackup,
    /// The copper layer on this stackup row is empty.
    CopperLayer { stackup_row: usize },
    Outline,
    Drills,
    /// Some holes of a drill file, while the others are there.
    SomeDrills,
    /// Zones of a KiCad board that were saved without their copper.
    Pours,
    /// It isn't known what the file was for.
    Unknown,
}

/// A file that couldn't be used while the rest of the board was imported.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportProblem {
    /// The file, unless the problem is that there is none.
    pub file: Option<String>,
    pub reason: String,
    pub missing: MissingPart,
}

impl ImportProblem {
    /// What this means for the board, as a sentence.
    pub fn effect(&self) -> &'static str {
        match self.missing {
            MissingPart::Stackup => {
                "The stackup is a guess: check its thicknesses and dielectric constants."
            }
            MissingPart::CopperLayer { .. } => "This copper layer is empty.",
            MissingPart::Outline => "The board has no outline, so its size is that of the copper.",
            MissingPart::Drills => "The vias and holes in this file are missing.",
            MissingPart::SomeDrills => {
                "The other vias and holes in this file are there. Traces that need the missing ones end early."
            }
            MissingPart::Pours => {
                "Their copper is missing. Fill all zones in KiCad, save the board and open it again."
            }
            MissingPart::Unknown => {
                "It was left out. If it is a copper layer, others may be on the wrong stackup row."
            }
        }
    }

    /// Whether impedances and simulations of this board may be wrong.
    pub fn affects_results(&self) -> bool {
        self.missing != MissingPart::Outline
    }
}

impl std::fmt::Display for ImportProblem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.file {
            Some(file) => write!(f, "{file}: {}", self.reason),
            None => f.write_str(&self.reason),
        }
    }
}

/// Canonical 2D-vector + stackup representation of a PCB.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcbBoard {
    pub name: String,
    pub stackup: PcbStackup,
    /// Closed board outline polygon (`Edge.Cuts`) in metres.
    #[serde(default)]
    pub outline: Vec<[f64; 2]>,
    /// Closed rings inside [`Self::outline`] where there is no board (metres).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cutouts: Vec<Vec<[f64; 2]>>,
    pub layers: Vec<CopperLayer>,
    #[serde(default)]
    pub drills: Vec<DrillHole>,
    #[serde(default)]
    pub ports: Vec<PortSpec>,
    /// The parts that sit on the bottom, such as `U4`. Gerber files don't say, so it is empty then.
    #[serde(default, skip_serializing_if = "BTreeSet::is_empty")]
    pub parts_below: BTreeSet<String>,
    /// Offset subtracted from raw CAD/Gerber coordinates when normalized to board-relative origin.
    #[serde(default)]
    pub origin_offset_m: [f64; 2],
    /// Fabrication files parsed to construct this board (empty for synthetic/demo boards).
    #[serde(default)]
    pub source_files: Vec<SourceFileInfo>,
    /// Non-fatal parser or import warnings recorded while loading this board.
    #[serde(default)]
    pub import_warnings: Vec<String>,
    /// Files that couldn't be used, so that parts of this board are missing or guessed.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub import_problems: Vec<ImportProblem>,
}

/// Rejects thicknesses, dielectric constants and loss tangents that no layer can have.
pub(crate) fn check_stackup(stackup: &PcbStackup) -> Result<(), PcbImportError> {
    for row in &stackup.layers {
        let has_thickness = row.thickness_m.is_finite() && row.thickness_m >= 0.0;
        let has_loss = row.loss_tangent().is_none_or(|tan| tan.is_finite() && tan >= 0.0);
        if !has_thickness || !has_loss || row.epsilon_r().is_some_and(|er| !(er.is_finite() && er > 0.0)) {
            return Err(PcbImportError::InvalidBoard(format!(
                "stackup layer '{}' has an invalid thickness, dielectric constant or loss tangent",
                row.name
            )));
        }
    }
    Ok(())
}

/// Sets whether the layer's row in the stackup carries signals, ground or both, from its copper.
pub(crate) fn set_copper_content(stackup: &mut PcbStackup, layer: &CopperLayer) {
    let has = |role| layer.features.iter().any(|f| f.role == role);
    if let StackupLayerKind::Copper { content, .. } = &mut stackup.layers[layer.stackup_row].kind {
        *content = match (has(FeatureRole::Trace), has(FeatureRole::Pour)) {
            (true, true) => CopperContent::SIGNAL_AND_GROUND,
            (true, false) => CopperContent::SIGNAL,
            (false, true) => CopperContent::GROUND,
            (false, false) => *content,
        };
    }
}

impl PcbBoard {
    /// Serialises this board / manifest to pretty-printed JSON.
    pub fn to_json(&self) -> Result<String, PcbImportError> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Parses and validates a board / manifest from JSON.
    pub fn from_json(json: &str) -> Result<Self, PcbImportError> {
        let board: Self = serde_json::from_str(json)?;
        board.validate()?;
        Ok(board)
    }

    /// Validates stackup consistency, copper layer indices, drill spans, and ports early.
    pub fn validate(&self) -> Result<(), PcbImportError> {
        if self.stackup.layers.is_empty() {
            return Err(PcbImportError::InvalidBoard(
                "stackup has no layers".into(),
            ));
        }
        if self.layers.is_empty() {
            return Err(PcbImportError::InvalidBoard(
                "board has no copper layers".into(),
            ));
        }
        check_stackup(&self.stackup)?;
        for cl in &self.layers {
            if let Some(idx) = cl.features.iter().position(|f| !f.shape.has_valid_size()) {
                return Err(PcbImportError::InvalidBoard(format!(
                    "shape #{idx} on copper layer '{}' has a negative or unreadable size",
                    cl.name
                )));
            }
            let Some(row) = self.stackup.layers.get(cl.stackup_row) else {
                return Err(PcbImportError::InvalidBoard(format!(
                    "copper layer '{}' references stackup row {} (len {})",
                    cl.name,
                    cl.stackup_row,
                    self.stackup.layers.len()
                )));
            };
            if !matches!(row.kind, StackupLayerKind::Copper { .. }) {
                return Err(PcbImportError::InvalidBoard(format!(
                    "copper layer '{}' references non-copper stackup row {} ('{}')",
                    cl.name, cl.stackup_row, row.name
                )));
            }
        }
        if let Some(idx) = self.cutouts.iter().position(|ring| ring.len() < 3) {
            return Err(PcbImportError::InvalidBoard(format!("cut-out #{idx} has fewer than 3 corners")));
        }
        for (idx, drill) in self.drills.iter().enumerate() {
            if !drill.drill_diameter_m.is_finite() || drill.drill_diameter_m <= 0.0 {
                return Err(PcbImportError::InvalidBoard(format!(
                    "drill #{idx} has non-positive diameter {}",
                    drill.drill_diameter_m
                )));
            }
            if drill.slot_half_m.is_some_and(|half| !half.iter().all(|v| v.is_finite())) {
                return Err(PcbImportError::InvalidBoard(format!("slot #{idx} has an unreadable length")));
            }
            if drill.start_layer >= self.stackup.layers.len()
                || drill.end_layer >= self.stackup.layers.len()
            {
                return Err(PcbImportError::InvalidBoard(format!(
                    "drill #{idx} layer span {}..={} out of bounds",
                    drill.start_layer, drill.end_layer
                )));
            }
        }
        Ok(())
    }

    /// Axis-aligned bounding box `(min, max)` of the board outline (or all copper features if no
    /// outline is present), in metres.
    pub fn bounds_m(&self) -> Option<([f64; 2], [f64; 2])> {
        let mut min = [f64::INFINITY, f64::INFINITY];
        let mut max = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for p in &self.outline {
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
        }
        if !min[0].is_finite() {
            for layer in &self.layers {
                for f in &layer.features {
                    let (a, b) = f.shape.aabb();
                    min[0] = min[0].min(a[0]);
                    min[1] = min[1].min(a[1]);
                    max[0] = max[0].max(b[0]);
                    max[1] = max[1].max(b[1]);
                }
            }
        }
        min[0].is_finite().then_some((min, max))
    }

    /// Finds the copper layer mapped to `stackup_row`.
    pub fn layer_by_row(&self, stackup_row: usize) -> Option<&CopperLayer> {
        self.layers.iter().find(|l| l.stackup_row == stackup_row)
    }

    /// Lists all distinct non-empty net names referenced by features or drills.
    pub fn net_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self
            .layers
            .iter()
            .flat_map(|l| l.features.iter())
            .filter_map(|f| f.net.clone())
            .chain(self.drills.iter().filter_map(|d| d.net.clone()))
            .filter(|n| !n.is_empty())
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// Measures how far the ground on `stackup_row`, a plane or a pour, stays from `center` (metres),
    /// past the pads and traces of `signals`. `None` if there is none around it.
    ///
    /// This is the median of 16 directions, so that a trace that leaves the pad, or the clearance of the
    /// other via of a pair, doesn't count.
    pub fn measure_ground_radius_m(
        &self,
        center: [f64; 2],
        stackup_row: usize,
        signals: &[&str],
        references: &ReferenceNets,
    ) -> Option<f64> {
        const DIRECTIONS: usize = 16;
        const MAX_RADIUS_M: f64 = 4.0e-3;
        let layer = self.layer_by_row(stackup_row)?;
        let mut radii: Vec<f64> = (0..DIRECTIONS)
            .filter_map(|k| {
                let (sin, cos) = (TAU * k as f64 / DIRECTIONS as f64).sin_cos();
                let cut = intersect_layer_cut(&layer.features, center, [cos, sin], MAX_RADIUS_M);
                let mut ground = cut.iter().filter(|iv| {
                    let is_signal = iv.net.as_deref().is_some_and(|net| signals.contains(&net));
                    !is_signal && references.holds_copper(iv.net.as_deref(), iv.role)
                });
                ground.find(|iv| iv.u1 > 1e-6).map(|iv| iv.u0.max(0.0))
            })
            .collect();
        radii.sort_by(f64::total_cmp);
        // Ground on one side only isn't around it
        (radii.len() > DIRECTIONS / 2).then(|| radii[radii.len() / 2])
    }

    /// How far the ground on `stackup_row` stays from the line between the vias of a pair at `barrels` (metres), square
    /// to that line and halfway along it: 0 if there is ground on it, and `None` if there is none beside it. Two round
    /// antipads are narrower there than beside the vias, and a slot isn't.
    pub fn measure_opening_between_m(
        &self,
        [p, n]: [[f64; 2]; 2],
        stackup_row: usize,
        signals: &[&str],
        references: &ReferenceNets,
    ) -> Option<f64> {
        const MAX_WIDTH_M: f64 = 4.0e-3;
        let layer = self.layer_by_row(stackup_row)?;
        let along = [n[0] - p[0], n[1] - p[1]];
        let pitch_m = along[0].hypot(along[1]);
        if pitch_m <= 0.0 {
            return None;
        }
        let across = [-along[1] / pitch_m, along[0] / pitch_m];
        // A bridge of copper between the vias need not be exactly halfway
        let openings = [0.4, 0.5, 0.6].into_iter().flat_map(|share| {
            let at = [p[0] + share * along[0], p[1] + share * along[1]];
            let cut = intersect_layer_cut(&layer.features, at, across, MAX_WIDTH_M);
            let ground = cut.into_iter().filter(|iv| {
                let is_signal = iv.net.as_deref().is_some_and(|net| signals.contains(&net));
                !is_signal && references.holds_copper(iv.net.as_deref(), iv.role)
            });
            ground.map(|iv| iv.u0.max(-iv.u1).max(0.0)).collect::<Vec<_>>()
        });
        openings.min_by(f64::total_cmp)
    }

    /// Measures the circular pad diameter at `center` on `stackup_row` (if a circular pad sits there).
    pub fn measure_pad_diameter_m(
        &self,
        center: [f64; 2],
        stackup_row: usize,
        signal_net: Option<&str>,
    ) -> Option<f64> {
        let layer = self.layer_by_row(stackup_row)?;
        let mut best: Option<f64> = None;
        for feat in &layer.features {
            if feat.polarity != Polarity::Dark {
                continue;
            }
            if let Some(net) = signal_net
                && feat.net.as_deref().is_some_and(|n| n != net)
            {
                continue;
            }
            if let CopperShape::Circle {
                center: c,
                radius_m,
            } = feat.shape
                && hypot2(c[0] - center[0], c[1] - center[1]) <= 0.15e-3
            {
                let d = 2.0 * radius_m;
                best = Some(best.map_or(d, |b| b.max(d)));
            }
        }
        best
    }

    /// Synthetic 4-layer single-ended demo board (`F.Cu` -> PTH via -> `B.Cu`) with a 45-degree
    /// bend, a ground-plane cutout slot on `In1.Cu`, and 2 ground return vias around the via jump.
    pub fn demo_4layer_single_ended() -> Self {
        let mm = 1e-3;
        let stackup = PcbStackup::standard_4layer(0.2 * mm, 4.4, 1.2 * mm, 4.4, 35e-6);
        let w = 0.34 * mm; // ~50 ohm microstrip on 0.2 mm FR-4
        let via_pos = [12.0 * mm, 2.0 * mm];
        let r_ring = 0.85 * mm;
        let r_antipad = 0.55 * mm;

        // F.Cu (row 0): 0 -> (6, 0) -> 45-deg bend to (8, 2) -> (12, 2) via pad
        let f_cu = CopperLayer {
            name: "F.Cu".into(),
            stackup_row: 0,
            features: vec![
                CopperFeature::trace_segment([0.0, 0.0], [6.0 * mm, 0.0], w, "SIG1"),
                CopperFeature::trace_segment([6.0 * mm, 0.0], [8.0 * mm, 2.0 * mm], w, "SIG1"),
                CopperFeature::trace_segment([8.0 * mm, 2.0 * mm], via_pos, w, "SIG1"),
                CopperFeature::round_pad(via_pos, 0.60 * mm, Some("SIG1".into())),
            ],
        };

        // In1.Cu (row 2): solid GND plane with a 2 mm reference-plane cutout at x in [3, 5] mm
        // and a 0.55 mm antipad around the signal via.
        let in1_cu = CopperLayer {
            name: "In1.Cu".into(),
            stackup_row: 2,
            features: vec![
                CopperFeature::rect_pour([-4.0 * mm, -6.0 * mm], [24.0 * mm, 8.0 * mm], "GND"),
                CopperFeature::clear_rect([3.0 * mm, -2.0 * mm], [5.0 * mm, 2.0 * mm]),
                CopperFeature::clear_circle(via_pos, r_antipad),
            ],
        };

        // In2.Cu (row 4): solid GND plane with 0.55 mm antipad around the signal via.
        let in2_cu = CopperLayer {
            name: "In2.Cu".into(),
            stackup_row: 4,
            features: vec![
                CopperFeature::rect_pour([-4.0 * mm, -6.0 * mm], [24.0 * mm, 8.0 * mm], "GND"),
                CopperFeature::clear_circle(via_pos, r_antipad),
            ],
        };

        // B.Cu (row 6): via pad -> straight 8 mm exit trace to (20, 2)
        let b_cu = CopperLayer {
            name: "B.Cu".into(),
            stackup_row: 6,
            features: vec![
                CopperFeature::round_pad(via_pos, 0.60 * mm, Some("SIG1".into())),
                CopperFeature::trace_segment(via_pos, [20.0 * mm, 2.0 * mm], w, "SIG1"),
            ],
        };

        let drills = vec![
            DrillHole {
                center: via_pos,
                drill_diameter_m: 0.30 * mm,
                slot_half_m: None,
                pad_diameter_m: Some(0.60 * mm),
                plated: true,
                start_layer: 0,
                end_layer: 6,
                backdrill_to_layer: None,
                net: Some("SIG1".into()),
            },
            DrillHole {
                center: [via_pos[0], via_pos[1] + r_ring],
                drill_diameter_m: 0.30 * mm,
                slot_half_m: None,
                pad_diameter_m: Some(0.55 * mm),
                plated: true,
                start_layer: 0,
                end_layer: 6,
                backdrill_to_layer: None,
                net: Some("GND".into()),
            },
            DrillHole {
                center: [via_pos[0], via_pos[1] - r_ring],
                drill_diameter_m: 0.30 * mm,
                slot_half_m: None,
                pad_diameter_m: Some(0.55 * mm),
                plated: true,
                start_layer: 0,
                end_layer: 6,
                backdrill_to_layer: None,
                net: Some("GND".into()),
            },
        ];

        Self {
            name: "demo_4layer_single_ended".into(),
            stackup,
            outline: vec![
                [-4.0 * mm, -6.0 * mm],
                [24.0 * mm, -6.0 * mm],
                [24.0 * mm, 8.0 * mm],
                [-4.0 * mm, 8.0 * mm],
            ],
            cutouts: Vec::new(),
            layers: vec![f_cu, in1_cu, in2_cu, b_cu],
            drills,
            ports: vec![
                PortSpec::SingleEnded {
                    name: "P1".into(),
                    pos: [0.0, 0.0],
                    layer: 0,
                    z0_ohms: 50.0,
                    net: Some("SIG1".into()),
                },
                PortSpec::SingleEnded {
                    name: "P2".into(),
                    pos: [20.0 * mm, 2.0 * mm],
                    layer: 6,
                    z0_ohms: 50.0,
                    net: Some("SIG1".into()),
                },
            ],
            origin_offset_m: [0.0, 0.0],
            source_files: Vec::new(),
            import_warnings: Vec::new(),
            import_problems: Vec::new(),
            parts_below: BTreeSet::new(),
        }
    }

    /// Synthetic 4-layer differential pair demo board (`USB_DP` / `USB_DN`, 100 ohm target)
    /// routing on `F.Cu`, fanning out to a differential via pair (pitch 0.80 mm) with 4 ground
    /// return vias, and continuing on `B.Cu`.
    pub fn demo_4layer_differential() -> Self {
        let mm = 1e-3;
        let stackup = PcbStackup::standard_4layer(0.2 * mm, 4.4, 1.2 * mm, 4.4, 35e-6);
        let w = 0.24 * mm;
        let gap = 0.18 * mm;
        let half_p = 0.5 * (w + gap); // coupled trace half-pitch = 0.21 mm
        let half_via_p = 0.40 * mm; // differential via pair pitch = 0.80 mm
        let via_x = 10.0 * mm;
        let via_p = [via_x, half_via_p];
        let via_n = [via_x, -half_via_p];
        let r_antipad = 0.50 * mm;

        let f_cu = CopperLayer {
            name: "F.Cu".into(),
            stackup_row: 0,
            features: vec![
                // Coupled section 0 -> 8 mm, then short fan-out 8 -> 10 mm to via pads
                CopperFeature::trace_segment([0.0, half_p], [8.0 * mm, half_p], w, "USB_DP"),
                CopperFeature::trace_segment([8.0 * mm, half_p], via_p, w, "USB_DP"),
                CopperFeature::round_pad(via_p, 0.55 * mm, Some("USB_DP".into())),
                CopperFeature::trace_segment([0.0, -half_p], [8.0 * mm, -half_p], w, "USB_DN"),
                CopperFeature::trace_segment([8.0 * mm, -half_p], via_n, w, "USB_DN"),
                CopperFeature::round_pad(via_n, 0.55 * mm, Some("USB_DN".into())),
            ],
        };

        let in1_cu = CopperLayer {
            name: "In1.Cu".into(),
            stackup_row: 2,
            features: vec![
                CopperFeature::rect_pour([-4.0 * mm, -6.0 * mm], [24.0 * mm, 6.0 * mm], "GND"),
                CopperFeature::clear_circle(via_p, r_antipad),
                CopperFeature::clear_circle(via_n, r_antipad),
            ],
        };

        let in2_cu = CopperLayer {
            name: "In2.Cu".into(),
            stackup_row: 4,
            features: vec![
                CopperFeature::rect_pour([-4.0 * mm, -6.0 * mm], [24.0 * mm, 6.0 * mm], "GND"),
                CopperFeature::clear_circle(via_p, r_antipad),
                CopperFeature::clear_circle(via_n, r_antipad),
            ],
        };

        let b_cu = CopperLayer {
            name: "B.Cu".into(),
            stackup_row: 6,
            features: vec![
                CopperFeature::round_pad(via_p, 0.55 * mm, Some("USB_DP".into())),
                CopperFeature::trace_segment(via_p, [12.0 * mm, half_p], w, "USB_DP"),
                CopperFeature::trace_segment([12.0 * mm, half_p], [20.0 * mm, half_p], w, "USB_DP"),
                CopperFeature::round_pad(via_n, 0.55 * mm, Some("USB_DN".into())),
                CopperFeature::trace_segment(via_n, [12.0 * mm, -half_p], w, "USB_DN"),
                CopperFeature::trace_segment(
                    [12.0 * mm, -half_p],
                    [20.0 * mm, -half_p],
                    w,
                    "USB_DN",
                ),
            ],
        };

        let mut drills = vec![
            DrillHole {
                center: via_p,
                drill_diameter_m: 0.25 * mm,
                slot_half_m: None,
                pad_diameter_m: Some(0.55 * mm),
                plated: true,
                start_layer: 0,
                end_layer: 6,
                backdrill_to_layer: None,
                net: Some("USB_DP".into()),
            },
            DrillHole {
                center: via_n,
                drill_diameter_m: 0.25 * mm,
                slot_half_m: None,
                pad_diameter_m: Some(0.55 * mm),
                plated: true,
                start_layer: 0,
                end_layer: 6,
                backdrill_to_layer: None,
                net: Some("USB_DN".into()),
            },
        ];
        // 4 symmetric GND return vias around the differential pair
        for (dx, dy) in [
            (-0.85 * mm, 1.05 * mm),
            (0.85 * mm, 1.05 * mm),
            (-0.85 * mm, -1.05 * mm),
            (0.85 * mm, -1.05 * mm),
        ] {
            drills.push(DrillHole {
                center: [via_x + dx, dy],
                drill_diameter_m: 0.30 * mm,
                slot_half_m: None,
                pad_diameter_m: Some(0.55 * mm),
                plated: true,
                start_layer: 0,
                end_layer: 6,
                backdrill_to_layer: None,
                net: Some("GND".into()),
            });
        }

        Self {
            name: "demo_4layer_differential".into(),
            stackup,
            outline: vec![
                [-4.0 * mm, -6.0 * mm],
                [24.0 * mm, -6.0 * mm],
                [24.0 * mm, 6.0 * mm],
                [-4.0 * mm, 6.0 * mm],
            ],
            cutouts: Vec::new(),
            layers: vec![f_cu, in1_cu, in2_cu, b_cu],
            drills,
            ports: vec![
                PortSpec::Differential {
                    name: "P1".into(),
                    pos_p: [0.0, half_p],
                    pos_n: [0.0, -half_p],
                    layer: 0,
                    z_diff_ohms: 100.0,
                    net_p: Some("USB_DP".into()),
                    net_n: Some("USB_DN".into()),
                },
                PortSpec::Differential {
                    name: "P2".into(),
                    pos_p: [20.0 * mm, half_p],
                    pos_n: [20.0 * mm, -half_p],
                    layer: 6,
                    z_diff_ohms: 100.0,
                    net_p: Some("USB_DP".into()),
                    net_n: Some("USB_DN".into()),
                },
            ],
            origin_offset_m: [0.0, 0.0],
            source_files: Vec::new(),
            import_warnings: Vec::new(),
            import_problems: Vec::new(),
            parts_below: BTreeSet::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_boards_validate_and_roundtrip_json() {
        for board in [
            PcbBoard::demo_4layer_single_ended(),
            PcbBoard::demo_4layer_differential(),
        ] {
            board.validate().expect("demo board should validate");
            let json = board.to_json().expect("serialize");
            let back = PcbBoard::from_json(&json).expect("deserialize");
            assert_eq!(board, back);
        }
    }

    #[test]
    fn antipad_measurement_recovers_exact_radius() {
        let board = PcbBoard::demo_4layer_single_ended();
        let references = ReferenceNets::new(&board, &crate::CrossSectionConfig::default());
        let r = board
            .measure_ground_radius_m([12.0e-3, 2.0e-3], 2, &["SIG1"], &references)
            .expect("antipad on In1.Cu");
        assert!((r - 0.55e-3).abs() < 1e-6, "got {r}");
    }
}
