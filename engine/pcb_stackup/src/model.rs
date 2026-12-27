//! Pure-CPU ordered multi-layer PCB stackup data model.
//!
//! Layers are ordered **top-to-bottom** (`index 0` is the top of the board, `len - 1` is the
//! bottom), matching standard PCB CAD stackup tables. Physical `z` coordinates are computed
//! bottom-up (`+z` points toward `index 0`).

use serde::{Deserialize, Serialize};

/// Standard annealed copper bulk conductivity (S/m).
pub const COPPER_CONDUCTIVITY_S_M: f32 = 5.8e7;

/// Display & editing unit for PCB stackup and trace dimensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum LengthUnit {
    #[default]
    Mm,
    Mil,
    Um,
}

impl LengthUnit {
    pub const ALL: [Self; 3] = [Self::Mm, Self::Mil, Self::Um];

    pub fn label(self) -> &'static str {
        match self {
            Self::Mm => "mm",
            Self::Mil => "mil",
            Self::Um => "µm",
        }
    }

    pub fn meters_per_unit(self) -> f64 {
        match self {
            Self::Mm => 1e-3,
            Self::Mil => 25.4e-6,
            Self::Um => 1e-6,
        }
    }

    pub fn from_m(self, meters: f64) -> f64 {
        meters / self.meters_per_unit()
    }

    pub fn to_m(self, value: f64) -> f64 {
        value * self.meters_per_unit()
    }

    pub fn format(self, meters: f64) -> String {
        let v = self.from_m(meters);
        match self {
            Self::Mm => {
                if v.abs() < 0.1 && v != 0.0 {
                    format!("{v:.3} mm")
                } else {
                    format!("{v:.2} mm")
                }
            }
            Self::Mil => format!("{v:.2} mil"),
            Self::Um => format!("{v:.1} µm"),
        }
    }

    pub fn drag_speed_in_unit(self) -> f64 {
        match self {
            Self::Mm => 0.01,
            Self::Mil => 0.25,
            Self::Um => 5.0,
        }
    }
}

/// Display & editing unit for copper pour thickness.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum CopperUnit {
    #[default]
    Oz,
    Mm,
    Um,
    Mil,
}

impl CopperUnit {
    pub const ALL: [Self; 4] = [Self::Oz, Self::Mm, Self::Um, Self::Mil];

    pub fn label(self) -> &'static str {
        match self {
            Self::Oz => "oz",
            Self::Mm => "mm",
            Self::Um => "µm",
            Self::Mil => "mil",
        }
    }

    pub fn meters_per_unit(self) -> f64 {
        match self {
            Self::Oz => 35.0e-6,
            Self::Mm => 1e-3,
            Self::Um => 1e-6,
            Self::Mil => 25.4e-6,
        }
    }

    pub fn from_m(self, meters: f64) -> f64 {
        meters / self.meters_per_unit()
    }

    pub fn to_m(self, value: f64) -> f64 {
        value * self.meters_per_unit()
    }

    pub fn format(self, meters: f64) -> String {
        if meters == 0.0 {
            return "0 (PEC)".to_owned();
        }
        let v = self.from_m(meters);
        match self {
            Self::Oz => format!("{v:.2} oz"),
            Self::Mm => format!("{v:.3} mm"),
            Self::Um => format!("{v:.1} µm"),
            Self::Mil => format!("{v:.2} mil"),
        }
    }

    pub fn drag_speed_in_unit(self) -> f64 {
        match self {
            Self::Oz => 0.25,
            Self::Mm => 0.005,
            Self::Um => 2.5,
            Self::Mil => 0.1,
        }
    }
}

/// Common PCB dielectric presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DielectricPreset {
    Fr4,
    Rogers4350B,
    Rogers4003C,
    Megtron6,
    SolderMask,
    Polyimide,
    Air,
}

impl DielectricPreset {
    pub const ALL: [Self; 7] = [
        Self::Fr4,
        Self::Rogers4350B,
        Self::Rogers4003C,
        Self::Megtron6,
        Self::SolderMask,
        Self::Polyimide,
        Self::Air,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::Fr4 => "FR-4",
            Self::Rogers4350B => "RO4350B",
            Self::Rogers4003C => "RO4003C",
            Self::Megtron6 => "Megtron 6",
            Self::SolderMask => "Solder Mask",
            Self::Polyimide => "Polyimide",
            Self::Air => "Air",
        }
    }

    pub fn epsilon_r(self) -> f32 {
        match self {
            Self::Fr4 => 4.4,
            Self::Rogers4350B => 3.48,
            Self::Rogers4003C => 3.38,
            Self::Megtron6 => 3.4,
            Self::SolderMask => 3.5,
            Self::Polyimide => 3.4,
            Self::Air => 1.0,
        }
    }

    /// At about 10 GHz, from the data sheets. FR-4 and solder mask differ a lot between makers, so theirs are typical.
    pub fn loss_tangent(self) -> f32 {
        match self {
            Self::Fr4 | Self::SolderMask => 0.02,
            Self::Rogers4350B => 0.0037,
            Self::Rogers4003C => 0.0027,
            Self::Megtron6 => 0.004,
            Self::Polyimide => 0.003,
            Self::Air => 0.0,
        }
    }
}

/// Standard PCB copper weights (plus 0-thickness 2D PEC sheet).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CopperWeight {
    PecSheet,
    HalfOz,
    OneOz,
    TwoOz,
}

impl CopperWeight {
    pub const ALL: [Self; 4] = [Self::PecSheet, Self::HalfOz, Self::OneOz, Self::TwoOz];

    pub fn label(self) -> &'static str {
        match self {
            Self::PecSheet => "2D PEC (0)",
            Self::HalfOz => "0.5 oz (17.5 µm)",
            Self::OneOz => "1 oz (35 µm)",
            Self::TwoOz => "2 oz (70 µm)",
        }
    }

    pub fn thickness_m(self) -> f64 {
        match self {
            Self::PecSheet => 0.0,
            Self::HalfOz => 17.5e-6,
            Self::OneOz => 35.0e-6,
            Self::TwoOz => 70.0e-6,
        }
    }
}

/// What a copper layer carries, as bits: signal traces, ground, or both (traces with ground
/// poured round them). Ground alone is a solid reference plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CopperContent(u8);

impl CopperContent {
    /// Signal traces.
    pub const SIGNAL: Self = Self(1 << 0);
    /// Ground (or another reference): a solid plane on its own, a pour beside traces.
    pub const GROUND: Self = Self(1 << 1);
    /// Signal traces with ground poured round them.
    pub const SIGNAL_AND_GROUND: Self = Self(Self::SIGNAL.0 | Self::GROUND.0);
    /// What a copper layer can carry, as the editor offers it.
    pub const ALL: [Self; 3] = [Self::SIGNAL, Self::GROUND, Self::SIGNAL_AND_GROUND];

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    pub const fn has_signal(self) -> bool {
        self.contains(Self::SIGNAL)
    }

    pub const fn has_ground(self) -> bool {
        self.contains(Self::GROUND)
    }

    /// Ground alone: a solid plane.
    pub const fn is_plane(self) -> bool {
        self.0 == Self::GROUND.0
    }

    pub fn label(self) -> &'static str {
        match self.0 {
            1 => "Signal",
            2 => "Ground",
            _ => "Signal + ground",
        }
    }
}

impl std::ops::BitOr for CopperContent {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Classification of a dielectric layer.
///
/// Interior dielectrics are always [`Self::Dielectric`] (automatically striped in diagrams);
/// [`Self::SolderMask`] is permitted only on the top or bottom surface of the stackup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DielectricKind {
    Dielectric,
    SolderMask,
}

impl DielectricKind {
    pub const ALL: [Self; 2] = [Self::Dielectric, Self::SolderMask];

    pub fn label(self) -> &'static str {
        match self {
            Self::Dielectric => "Dielectric",
            Self::SolderMask => "Solder Mask",
        }
    }
}

/// Material and electrical classification of a single stackup layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum StackupLayerKind {
    Copper {
        content: CopperContent,
        conductivity_s_m: f32,
    },
    Dielectric {
        material: String,
        epsilon_r: f32,
        /// Share of the field's energy that turns into heat, `tan δ`. `None` if it isn't known.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        loss_tangent: Option<f32>,
        kind: DielectricKind,
    },
}

/// One physical layer in a top-to-bottom ordered [`PcbStackup`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StackupLayer {
    pub name: String,
    /// Layer thickness in metres (`0.0` is allowed for 2D PEC copper sheets).
    pub thickness_m: f64,
    pub kind: StackupLayerKind,
}

impl StackupLayer {
    pub fn signal(name: impl Into<String>, thickness_m: f64) -> Self {
        Self {
            name: name.into(),
            thickness_m,
            kind: StackupLayerKind::Copper {
                content: CopperContent::SIGNAL,
                conductivity_s_m: COPPER_CONDUCTIVITY_S_M,
            },
        }
    }

    pub fn plane(name: impl Into<String>, thickness_m: f64) -> Self {
        Self {
            name: name.into(),
            thickness_m,
            kind: StackupLayerKind::Copper {
                content: CopperContent::GROUND,
                conductivity_s_m: COPPER_CONDUCTIVITY_S_M,
            },
        }
    }

    /// A signal layer with ground poured round its traces.
    pub fn poured_signal(name: impl Into<String>, thickness_m: f64) -> Self {
        Self {
            name: name.into(),
            thickness_m,
            kind: StackupLayerKind::Copper {
                content: CopperContent::SIGNAL_AND_GROUND,
                conductivity_s_m: COPPER_CONDUCTIVITY_S_M,
            },
        }
    }

    pub fn dielectric(
        name: impl Into<String>,
        material: impl Into<String>,
        thickness_m: f64,
        epsilon_r: f32,
        kind: DielectricKind,
    ) -> Self {
        Self {
            name: name.into(),
            thickness_m,
            kind: StackupLayerKind::Dielectric {
                material: material.into(),
                epsilon_r,
                loss_tangent: None,
                kind,
            },
        }
    }

    /// The dielectric that the editors add: 0.25 mm of FR-4.
    pub fn added_dielectric() -> Self {
        Self::dielectric("Dielectric", "FR-4", 0.25e-3, 4.2, DielectricKind::Dielectric)
            .with_loss_tangent(Some(DielectricPreset::Fr4.loss_tangent()))
    }

    /// This layer with a loss tangent, if it is a dielectric.
    pub fn with_loss_tangent(mut self, value: Option<f32>) -> Self {
        if let StackupLayerKind::Dielectric { loss_tangent, .. } = &mut self.kind {
            *loss_tangent = value;
        }
        self
    }

    pub fn is_copper(&self) -> bool {
        matches!(self.kind, StackupLayerKind::Copper { .. })
    }

    /// What it carries, if it is copper.
    pub fn copper_content(&self) -> Option<CopperContent> {
        match self.kind {
            StackupLayerKind::Copper { content, .. } => Some(content),
            StackupLayerKind::Dielectric { .. } => None,
        }
    }

    /// Copper that carries signal traces (poured round with ground or not).
    pub fn is_signal(&self) -> bool {
        self.copper_content().is_some_and(CopperContent::has_signal)
    }

    /// A solid reference plane: ground and no traces.
    pub fn is_plane(&self) -> bool {
        self.copper_content().is_some_and(CopperContent::is_plane)
    }

    /// Copper that carries ground: a plane, or a signal layer poured with it.
    pub fn is_ground(&self) -> bool {
        self.copper_content().is_some_and(CopperContent::has_ground)
    }

    /// A signal layer with ground poured round its traces.
    pub fn is_poured_signal(&self) -> bool {
        self.copper_content() == Some(CopperContent::SIGNAL_AND_GROUND)
    }

    pub fn is_dielectric(&self) -> bool {
        matches!(self.kind, StackupLayerKind::Dielectric { .. })
    }

    pub fn epsilon_r(&self) -> Option<f32> {
        match self.kind {
            StackupLayerKind::Dielectric { epsilon_r, .. } => Some(epsilon_r),
            StackupLayerKind::Copper { .. } => None,
        }
    }

    /// `None` for copper, and if it isn't known.
    pub fn loss_tangent(&self) -> Option<f32> {
        match self.kind {
            StackupLayerKind::Dielectric { loss_tangent, .. } => loss_tangent,
            StackupLayerKind::Copper { .. } => None,
        }
    }

    /// Of a copper layer, in S/m.
    pub fn conductivity_s_m(&self) -> Option<f32> {
        match self.kind {
            StackupLayerKind::Copper { conductivity_s_m, .. } => Some(conductivity_s_m),
            StackupLayerKind::Dielectric { .. } => None,
        }
    }
}

/// Summary of the dielectric sub-stack between two layer indices.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DielectricSummary {
    /// Total physical dielectric thickness (metres).
    pub total_thickness_m: f64,
    /// Series-capacitance effective permittivity `sum(h_i) / sum(h_i / er_i)`.
    pub effective_er: f64,
    /// Maximum relative permittivity across the sub-layers.
    pub max_er: f32,
    /// Number of dielectric layers in the span.
    pub layer_count: usize,
    /// `true` when all dielectric layers in the span have the same `epsilon_r`.
    pub is_homogeneous: bool,
}

/// Ordered multi-layer PCB stackup (index `0` = top layer, `len - 1` = bottom layer).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PcbStackup {
    pub layers: Vec<StackupLayer>,
}

impl Default for PcbStackup {
    fn default() -> Self {
        Self::microstrip_2layer(0.8e-3, 4.4, 0.2e-3, None)
    }
}

impl PcbStackup {
    /// 2-layer microstrip stackup: optional top solder mask/coverlay, L1 Signal, Substrate, L2 GND.
    pub fn microstrip_2layer(
        substrate_height_m: f64,
        epsilon_r: f32,
        copper_thickness_m: f64,
        coverlay: Option<(f64, f32)>,
    ) -> Self {
        let mut layers = Vec::with_capacity(4);
        if let Some((cov_h, cov_er)) = coverlay {
            layers.push(StackupLayer::dielectric(
                "Solder Mask",
                "Solder Mask",
                cov_h,
                cov_er,
                DielectricKind::SolderMask,
            ));
        }
        layers.push(StackupLayer::signal("Signal", copper_thickness_m));
        layers.push(StackupLayer::dielectric(
            "Substrate",
            "FR-4",
            substrate_height_m,
            epsilon_r,
            DielectricKind::Dielectric,
        ));
        layers.push(StackupLayer::plane("GND", copper_thickness_m));
        Self { layers }
    }

    /// 3-layer stripline stackup: L1 GND, Upper Dielectric, L2 Signal, Lower Dielectric, L3 GND.
    pub fn stripline_3layer(
        height_below_m: f64,
        er_below: f32,
        height_above_m: f64,
        er_above: f32,
        copper_thickness_m: f64,
    ) -> Self {
        Self {
            layers: vec![
                StackupLayer::plane("GND", copper_thickness_m),
                StackupLayer::dielectric(
                    "Upper Dielectric",
                    "FR-4",
                    height_above_m,
                    er_above,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::signal("Signal", copper_thickness_m),
                StackupLayer::dielectric(
                    "Lower Dielectric",
                    "FR-4",
                    height_below_m,
                    er_below,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::plane("GND", copper_thickness_m),
            ],
        }
    }

    /// Standard 4-layer PCB stackup: L1 Signal, Prepreg, L2 GND, Core, L3 GND, Prepreg, L4 Signal.
    pub fn standard_4layer(
        prepreg_h_m: f64,
        prepreg_er: f32,
        core_h_m: f64,
        core_er: f32,
        copper_thickness_m: f64,
    ) -> Self {
        Self {
            layers: vec![
                StackupLayer::signal("Top Signal", copper_thickness_m),
                StackupLayer::dielectric(
                    "Top Prepreg",
                    "FR-4",
                    prepreg_h_m,
                    prepreg_er,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::plane("GND", copper_thickness_m),
                StackupLayer::dielectric(
                    "Core",
                    "FR-4",
                    core_h_m,
                    core_er,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::plane("GND", copper_thickness_m),
                StackupLayer::dielectric(
                    "Bottom Prepreg",
                    "FR-4",
                    prepreg_h_m,
                    prepreg_er,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::signal("Bot Signal", copper_thickness_m),
            ],
        }
    }

    /// Standard 6-layer PCB stackup: Sig / GND / Sig (Stripline) / GND / Sig / GND.
    pub fn standard_6layer(copper_thickness_m: f64) -> Self {
        Self {
            layers: vec![
                StackupLayer::signal("Top Signal", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 1", "FR-4", 0.2e-3, 4.2, DielectricKind::Dielectric),
                StackupLayer::plane("GND", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 2", "FR-4", 0.35e-3, 4.4, DielectricKind::Dielectric),
                StackupLayer::signal("Inner Signal", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 3", "FR-4", 0.35e-3, 4.2, DielectricKind::Dielectric),
                StackupLayer::plane("GND", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 4", "FR-4", 0.35e-3, 4.4, DielectricKind::Dielectric),
                StackupLayer::signal("Inner Signal", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 5", "FR-4", 0.2e-3, 4.2, DielectricKind::Dielectric),
                StackupLayer::plane("Bot GND", copper_thickness_m),
            ],
        }
    }

    /// Total physical thickness of all layers combined (metres).
    pub fn total_thickness_m(&self) -> f64 {
        self.layers.iter().map(|l| l.thickness_m).sum()
    }

    /// Bottom-up `(z_lo, z_hi)` physical elevation for each layer index `0..self.layers.len()`,
    /// where the bottom of the bottommost layer sits at `z = 0.0`.
    pub fn z_spans_from_bottom(&self) -> Vec<(f64, f64)> {
        let mut spans = vec![(0.0, 0.0); self.layers.len()];
        let mut z = 0.0;
        for idx in (0..self.layers.len()).rev() {
            let h = self.layers[idx].thickness_m;
            spans[idx] = (z, z + h);
            z += h;
        }
        spans
    }

    /// The dielectric that fills the space beside the copper of the layer at `layer_idx`: solder mask
    /// over a surface layer, the dielectric above an inner one. `None` on a bare surface layer, with
    /// air beside its copper.
    pub fn copper_fill_index(&self, layer_idx: usize) -> Option<usize> {
        let kind = |i: usize| match self.layers.get(i)?.kind {
            StackupLayerKind::Dielectric { kind, .. } => Some(kind),
            StackupLayerKind::Copper { .. } => None,
        };
        let above = layer_idx.checked_sub(1);
        match (above.and_then(kind), kind(layer_idx + 1)) {
            (Some(DielectricKind::SolderMask), _) => above,
            (_, Some(DielectricKind::SolderMask)) => Some(layer_idx + 1),
            (Some(_), Some(_)) => above,
            _ => None,
        }
    }

    /// [`Self::z_spans_from_bottom`], where each dielectric reaches through the copper layers that it
    /// fills, see [`Self::copper_fill_index`].
    pub fn filled_z_spans_from_bottom(&self) -> Vec<(f64, f64)> {
        let spans = self.z_spans_from_bottom();
        let mut filled = spans.clone();
        for (idx, _) in self.layers.iter().enumerate().filter(|(_, layer)| layer.is_copper()) {
            if let Some(fill) = self.copper_fill_index(idx) {
                filled[fill].0 = filled[fill].0.min(spans[idx].0);
                filled[fill].1 = filled[fill].1.max(spans[idx].1);
            }
        }
        filled
    }

    /// This stackup with no loss tangent on any dielectric.
    pub fn without_loss(mut self) -> Self {
        self.set_loss_tangent(None);
        self
    }

    /// Gives every dielectric the same loss tangent.
    pub fn set_loss_tangent(&mut self, value: Option<f32>) {
        for layer in &mut self.layers {
            if let StackupLayerKind::Dielectric { loss_tangent, .. } = &mut layer.kind {
                *loss_tangent = value;
            }
        }
    }

    /// Maximum `epsilon_r` across all dielectric layers (defaults to `1.0`).
    pub fn max_epsilon_r(&self) -> f32 {
        self.layers
            .iter()
            .filter_map(StackupLayer::epsilon_r)
            .fold(1.0f32, f32::max)
    }

    /// Indices of all copper layers that carry signal traces.
    pub fn signal_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.is_signal().then_some(i))
            .collect()
    }

    /// Indices of all solid planes.
    pub fn plane_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.is_plane().then_some(i))
            .collect()
    }

    /// `None` if there is no such layer.
    pub fn layer_thickness_m(&self, layer_idx: usize) -> Option<f64> {
        self.layers.get(layer_idx).map(|l| l.thickness_m)
    }

    /// `None` if there is no such layer, or if it is copper.
    pub fn layer_epsilon_r(&self, layer_idx: usize) -> Option<f64> {
        self.layers.get(layer_idx)?.epsilon_r().map(f64::from)
    }

    /// Does nothing if there is no such layer.
    pub fn set_layer_thickness_m(&mut self, layer_idx: usize, thickness_m: f64) {
        if let Some(layer) = self.layers.get_mut(layer_idx) {
            layer.thickness_m = thickness_m;
        }
    }

    /// Does nothing if there is no such layer, or if it is copper.
    pub fn set_layer_epsilon_r(&mut self, layer_idx: usize, value: f64) {
        if let Some(layer) = self.layers.get_mut(layer_idx)
            && let StackupLayerKind::Dielectric { epsilon_r, .. } = &mut layer.kind
        {
            *epsilon_r = value as f32;
        }
    }

    /// Nearest reference plane **below** `layer_idx` (higher index in top-to-bottom order).
    pub fn nearest_plane_below(&self, layer_idx: usize) -> Option<usize> {
        if layer_idx + 1 >= self.layers.len() {
            return None;
        }
        ((layer_idx + 1)..self.layers.len()).find(|&i| self.layers[i].is_plane())
    }

    /// Nearest reference plane **above** `layer_idx` (lower index in top-to-bottom order).
    pub fn nearest_plane_above(&self, layer_idx: usize) -> Option<usize> {
        (0..layer_idx).rev().find(|&i| self.layers[i].is_plane())
    }

    /// Nearest copper carrying ground (a plane or a poured signal layer) **below** `layer_idx`.
    pub fn nearest_ground_below(&self, layer_idx: usize) -> Option<usize> {
        ((layer_idx + 1)..self.layers.len()).find(|&i| self.layers[i].is_ground())
    }

    /// Nearest copper carrying ground (a plane or a poured signal layer) **above** `layer_idx`.
    pub fn nearest_ground_above(&self, layer_idx: usize) -> Option<usize> {
        (0..layer_idx).rev().find(|&i| self.layers[i].is_ground())
    }

    /// Summarises all dielectric layers strictly between `idx_top` and `idx_bot` (`idx_top < idx_bot`).
    pub fn dielectric_between(&self, idx_top: usize, idx_bot: usize) -> Option<DielectricSummary> {
        if idx_top >= idx_bot || idx_bot >= self.layers.len() {
            return None;
        }
        let mut total_h = 0.0;
        let mut inv_cap_sum = 0.0;
        let mut max_er = 1.0f32;
        let mut first_er: Option<f32> = None;
        let mut is_homogeneous = true;
        let mut count = 0usize;

        for layer in &self.layers[(idx_top + 1)..idx_bot] {
            if let StackupLayerKind::Dielectric { epsilon_r, .. } = layer.kind
                && layer.thickness_m > 0.0
            {
                total_h += layer.thickness_m;
                inv_cap_sum += layer.thickness_m / f64::from(epsilon_r);
                max_er = max_er.max(epsilon_r);
                match first_er {
                    None => first_er = Some(epsilon_r),
                    Some(f) if (f - epsilon_r).abs() > 1e-6 => is_homogeneous = false,
                    _ => {}
                }
                count += 1;
            }
        }
        if count == 0 || total_h <= 0.0 || inv_cap_sum <= 0.0 {
            return None;
        }
        Some(DielectricSummary {
            total_thickness_m: total_h,
            effective_er: total_h / inv_cap_sum,
            max_er,
            layer_count: count,
            is_homogeneous,
        })
    }

    /// Summarises dielectric layers strictly above `signal_idx` (e.g. solder mask / coverlay),
    /// only when there is no reference plane above `signal_idx`.
    pub fn coverlay_above(&self, signal_idx: usize) -> Option<DielectricSummary> {
        if signal_idx == 0 || self.nearest_plane_above(signal_idx).is_some() {
            return None;
        }
        let mut total_h = 0.0;
        let mut inv_cap_sum = 0.0;
        let mut max_er = 1.0f32;
        let mut first_er: Option<f32> = None;
        let mut is_homogeneous = true;
        let mut count = 0usize;

        for layer in &self.layers[0..signal_idx] {
            if let StackupLayerKind::Dielectric { epsilon_r, .. } = layer.kind
                && layer.thickness_m > 0.0
            {
                total_h += layer.thickness_m;
                inv_cap_sum += layer.thickness_m / f64::from(epsilon_r);
                max_er = max_er.max(epsilon_r);
                match first_er {
                    None => first_er = Some(epsilon_r),
                    Some(f) if (f - epsilon_r).abs() > 1e-6 => is_homogeneous = false,
                    _ => {}
                }
                count += 1;
            }
        }
        if count == 0 || total_h <= 0.0 || inv_cap_sum <= 0.0 {
            return None;
        }
        Some(DielectricSummary {
            total_thickness_m: total_h,
            effective_er: total_h / inv_cap_sum,
            max_er,
            layer_count: count,
            is_homogeneous,
        })
    }

    /// Validates every layer's thickness and material parameters.
    pub fn validate(&self) -> Result<(), String> {
        if self.layers.is_empty() {
            return Err("stackup must contain at least one layer".to_owned());
        }
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.thickness_m.is_finite() {
                return Err(format!("layer {} ('{}') has non-finite thickness", i + 1, layer.name));
            }
            match &layer.kind {
                StackupLayerKind::Copper { conductivity_s_m, .. } => {
                    if layer.thickness_m < 0.0 {
                        return Err(format!(
                            "copper layer {} ('{}') thickness must be >= 0",
                            i + 1,
                            layer.name
                        ));
                    }
                    if !conductivity_s_m.is_finite() || *conductivity_s_m <= 0.0 {
                        return Err(format!(
                            "copper layer {} ('{}') conductivity must be positive",
                            i + 1,
                            layer.name
                        ));
                    }
                }
                StackupLayerKind::Dielectric { epsilon_r, loss_tangent, kind, .. } => {
                    if layer.thickness_m <= 0.0 {
                        return Err(format!(
                            "dielectric layer {} ('{}') thickness must be positive",
                            i + 1,
                            layer.name
                        ));
                    }
                    if !epsilon_r.is_finite() || *epsilon_r < 1.0 {
                        return Err(format!(
                            "dielectric layer {} ('{}') epsilon_r must be >= 1.0",
                            i + 1,
                            layer.name
                        ));
                    }
                    if loss_tangent.is_some_and(|tan| !tan.is_finite() || tan < 0.0) {
                        return Err(format!(
                            "dielectric layer {} ('{}') loss_tangent must be >= 0",
                            i + 1,
                            layer.name
                        ));
                    }
                    if *kind == DielectricKind::SolderMask && !self.is_surface_index(i) {
                        return Err(format!(
                            "solder mask layer {} ('{}') is only allowed on top or bottom surface",
                            i + 1,
                            layer.name
                        ));
                    }
                }
            }
            if i + 1 < self.layers.len()
                && layer.is_copper()
                && self.layers[i + 1].is_copper()
            {
                return Err(format!(
                    "copper layers {} ('{}') and {} ('{}') cannot be directly adjacent; insert a dielectric between them",
                    i + 1,
                    layer.name,
                    i + 2,
                    self.layers[i + 1].name
                ));
            }
        }
        Ok(())
    }

    /// Returns `true` when `idx` is the top-most (`0`) or bottom-most (`len - 1`) layer.
    #[inline]
    pub fn is_surface_index(&self, idx: usize) -> bool {
        !self.layers.is_empty() && (idx == 0 || idx + 1 == self.layers.len())
    }

    /// Demotes any interior [`DielectricKind::SolderMask`] layer back to
    /// [`DielectricKind::Dielectric`] (solder mask is only valid on top or bottom surfaces).
    pub fn normalize_soldermasks(&mut self) {
        let len = self.layers.len();
        for (i, layer) in self.layers.iter_mut().enumerate() {
            let is_surface = i == 0 || i + 1 == len;
            if !is_surface
                && let StackupLayerKind::Dielectric { kind, .. } = &mut layer.kind
                && *kind == DielectricKind::SolderMask
            {
                *kind = DielectricKind::Dielectric;
                if layer.name == "Solder Mask" {
                    layer.name = "Dielectric".to_owned();
                }
            }
        }
    }

    /// Returns `true` if removing layer `idx` leaves at least one layer and does not place two
    /// copper layers directly adjacent.
    pub fn can_remove_layer(&self, idx: usize) -> bool {
        if self.layers.len() <= 1 || idx >= self.layers.len() {
            return false;
        }
        if idx > 0 && idx + 1 < self.layers.len() {
            !(self.layers[idx - 1].is_copper() && self.layers[idx + 1].is_copper())
        } else {
            true
        }
    }

    /// Returns `true` if swapping `idx` with `idx - 1` keeps copper layers non-adjacent.
    pub fn can_move_up(&self, idx: usize) -> bool {
        if idx == 0 || idx >= self.layers.len() {
            return false;
        }
        let a_cu = self.layers[idx].is_copper();
        let b_cu = self.layers[idx - 1].is_copper();
        // After swap: `idx - 1` has `a_cu`, `idx` has `b_cu`
        if a_cu && b_cu {
            return false;
        }
        if a_cu && idx >= 2 && self.layers[idx - 2].is_copper() {
            return false;
        }
        if b_cu && idx + 1 < self.layers.len() && self.layers[idx + 1].is_copper() {
            return false;
        }
        true
    }

    /// Returns `true` if swapping `idx` with `idx + 1` keeps copper layers non-adjacent.
    pub fn can_move_down(&self, idx: usize) -> bool {
        idx + 1 < self.layers.len() && self.can_move_up(idx + 1)
    }

    /// Sets every copper layer's thickness to `thickness_m`.
    pub fn set_all_copper_thickness_m(&mut self, thickness_m: f64) {
        for layer in &mut self.layers {
            if layer.is_copper() {
                layer.thickness_m = thickness_m;
            }
        }
    }

    /// Moves `idx` one step up (toward top, lower index). Returns the new index.
    pub fn move_up(&mut self, idx: usize) -> usize {
        if self.can_move_up(idx) {
            self.layers.swap(idx, idx - 1);
            self.normalize_soldermasks();
            idx - 1
        } else {
            idx
        }
    }

    /// Moves `idx` one step down (toward bottom, higher index). Returns the new index.
    pub fn move_down(&mut self, idx: usize) -> usize {
        if self.can_move_down(idx) {
            self.layers.swap(idx, idx + 1);
            self.normalize_soldermasks();
            idx + 1
        } else {
            idx
        }
    }

    /// Ensures `active_signal` (when `Some`) points to an actual signal layer,
    /// retargeting to the first available signal layer if it drifted (e.g. after changing a layer
    /// from `Signal` to `Ground` or inserting a `Signal` layer).
    pub fn reconcile_active_signal(&self, active_signal: &mut Option<usize>) {
        if let Some(sig) = *active_signal
            && !self.layers.get(sig).is_some_and(|l| l.is_signal())
            && let Some(&first_sig) = self.signal_layer_indices().first()
        {
            *active_signal = Some(first_sig);
        }
    }

    /// Changes what copper layer `idx` carries, reconciling `active_signal`.
    /// Returns `true` if the layer was a copper layer and its content changed.
    pub fn set_copper_content(
        &mut self,
        idx: usize,
        new_content: CopperContent,
        active_signal: &mut Option<usize>,
    ) -> bool {
        let Some(layer) = self.layers.get_mut(idx) else {
            return false;
        };
        let StackupLayerKind::Copper { content, .. } = &mut layer.kind else {
            return false;
        };
        if *content == new_content {
            return false;
        }
        // Pouring ground round a signal layer's traces, or clearing it, keeps its name.
        let renamed = content.has_signal() != new_content.has_signal();
        *content = new_content;
        if renamed {
            layer.name = if new_content.has_signal() { "Signal" } else { "GND Plane" }.to_owned();
        }
        if layer.thickness_m > 0.5e-3 {
            layer.thickness_m = 0.035e-3;
        }
        self.reconcile_active_signal(active_signal);
        true
    }

    /// The upper and lower of exactly two signal layers that face each other, as broadside traces
    /// need: no plane may lie between them.
    pub fn broadside_layers(&self) -> Result<[usize; 2], String> {
        let signals = self.signal_layer_indices();
        let &[upper, lower] = signals.as_slice() else {
            return Err(format!("broadside traces need two signal layers (got {})", signals.len()));
        };
        if self.layers[upper..lower].iter().any(StackupLayer::is_plane) {
            return Err("broadside traces need signal layers with no ground between them".to_owned());
        }
        Ok([upper, lower])
    }

    /// Gives the stackup a second signal layer for broadside traces and returns
    /// [`Self::broadside_layers`]. Two signal layers that already face each other stay as they are.
    ///
    /// Below a plane, `signal` gets a partner above the plane under it, as far from that as `signal`
    /// is from its own. Otherwise the plane under it becomes the partner, with a solder mask if
    /// `signal` has one.
    pub fn make_broadside(&mut self, signal: usize) -> Result<[usize; 2], String> {
        if self.signal_layer_indices().len() != 1 {
            return self.broadside_layers();
        }
        let below = self
            .nearest_plane_below(signal)
            .ok_or_else(|| "broadside traces need a layer below the signal layer".to_owned())?;
        let partner = StackupLayer::signal("Signal", self.layers[signal].thickness_m);
        if let Some(above) = self.nearest_plane_above(signal) {
            let mut cover: Vec<_> = self.layers[above + 1..signal].iter().rev().cloned().collect();
            // What was below the signal layer is now between two
            if let ([cover], [core]) = (cover.as_mut_slice(), &mut self.layers[signal + 1..below]) {
                cover.name = std::mem::replace(&mut core.name, "Core".to_owned());
            }
            self.layers.splice(below..below, std::iter::once(partner).chain(cover));
        } else {
            self.layers[below] = partner;
            if below + 1 == self.layers.len()
                && let Some(StackupLayer {
                    thickness_m,
                    kind: StackupLayerKind::Dielectric { kind: DielectricKind::SolderMask, epsilon_r, loss_tangent, .. },
                    ..
                }) = self.layers.first()
            {
                let (thickness_m, epsilon_r, loss) = (*thickness_m, *epsilon_r, *loss_tangent);
                if self.insert_bottom_soldermask(thickness_m, epsilon_r) {
                    let mask = self.layers.pop().map(|mask| mask.with_loss_tangent(loss));
                    self.layers.extend(mask);
                }
            }
        }
        self.broadside_layers()
    }

    /// Changes the [`DielectricKind`] of dielectric layer `idx` (`SolderMask` is only permitted on
    /// surface indices `0` and `len - 1`). Returns `true` if modified.
    pub fn set_dielectric_kind(&mut self, idx: usize, new_kind: DielectricKind) -> bool {
        let is_surface = self.is_surface_index(idx);
        if new_kind == DielectricKind::SolderMask && !is_surface {
            return false;
        }
        let Some(layer) = self.layers.get_mut(idx) else {
            return false;
        };
        let StackupLayerKind::Dielectric {
            material,
            epsilon_r,
            loss_tangent,
            kind,
        } = &mut layer.kind
        else {
            return false;
        };
        if *kind == new_kind {
            return false;
        }
        *kind = new_kind;
        match new_kind {
            DielectricKind::SolderMask => {
                *loss_tangent = Some(DielectricPreset::SolderMask.loss_tangent());
                *material = "Solder Mask".to_owned();
                *epsilon_r = 3.5;
                if layer.thickness_m <= 0.0 || layer.thickness_m > 0.3e-3 {
                    layer.thickness_m = 0.025e-3;
                }
                layer.name = "Solder Mask".to_owned();
            }
            DielectricKind::Dielectric => {
                *loss_tangent = Some(DielectricPreset::Fr4.loss_tangent());
                *material = "FR-4".to_owned();
                if layer.thickness_m <= 0.0 {
                    layer.thickness_m = 0.25e-3;
                }
                layer.name = "Dielectric".to_owned();
            }
        }
        true
    }

    /// Inserts a copper layer at `insert_at`, automatically inserting a separating dielectric layer
    /// before or after it whenever an adjacent layer is already copper. Keeps `active_signal`
    /// synchronized and reconciled. Returns `(copper_idx, total_inserted_count)`.
    pub fn insert_copper_safely(
        &mut self,
        insert_at: usize,
        copper_layer: StackupLayer,
        active_signal: &mut Option<usize>,
    ) -> (usize, usize) {
        let idx = insert_at.min(self.layers.len());
        let prev_is_cu = idx > 0 && self.layers[idx - 1].is_copper();
        let next_is_cu = idx < self.layers.len() && self.layers[idx].is_copper();
        let mut cu_idx = idx;
        let mut added = 0;

        if prev_is_cu {
            self.layers.insert(
                cu_idx,
                StackupLayer::added_dielectric(),
            );
            cu_idx += 1;
            added += 1;
        }
        self.layers.insert(cu_idx, copper_layer);
        added += 1;
        if next_is_cu {
            self.layers.insert(
                cu_idx + 1,
                StackupLayer::added_dielectric(),
            );
            added += 1;
        }
        self.normalize_soldermasks();
        if let Some(sig) = active_signal
            && idx <= *sig
        {
            *sig += added;
        }
        self.reconcile_active_signal(active_signal);
        (cu_idx, added)
    }

    /// Inserts a dielectric layer at `insert_at`, demoting any displaced interior soldermasks and
    /// shifting `active_signal`. Returns the inserted index.
    pub fn insert_dielectric(
        &mut self,
        insert_at: usize,
        layer: StackupLayer,
        active_signal: &mut Option<usize>,
    ) -> usize {
        let idx = insert_at.min(self.layers.len());
        self.layers.insert(idx, layer);
        self.normalize_soldermasks();
        if let Some(sig) = active_signal
            && idx <= *sig
        {
            *sig += 1;
        }
        self.reconcile_active_signal(active_signal);
        idx
    }

    /// Inserts a top surface [`DielectricKind::SolderMask`] at index `0` if one is not already
    /// present. Returns `true` if inserted.
    pub fn insert_top_soldermask(
        &mut self,
        thickness_m: f64,
        epsilon_r: f32,
        active_signal: &mut Option<usize>,
    ) -> bool {
        let has_top = matches!(
            self.layers.first().map(|l| &l.kind),
            Some(StackupLayerKind::Dielectric {
                kind: DielectricKind::SolderMask,
                ..
            })
        );
        if has_top {
            return false;
        }
        self.layers.insert(
            0,
            StackupLayer::dielectric(
                "Solder Mask",
                "Solder Mask",
                thickness_m,
                epsilon_r,
                DielectricKind::SolderMask,
            )
            .with_loss_tangent(Some(DielectricPreset::SolderMask.loss_tangent())),
        );
        if let Some(sig) = active_signal {
            *sig += 1;
        }
        true
    }

    /// Appends a bottom surface [`DielectricKind::SolderMask`] if one is not already present.
    /// Returns `true` if inserted.
    pub fn insert_bottom_soldermask(&mut self, thickness_m: f64, epsilon_r: f32) -> bool {
        let has_bot = self.layers.len() > 1
            && matches!(
                self.layers.last().map(|l| &l.kind),
                Some(StackupLayerKind::Dielectric {
                    kind: DielectricKind::SolderMask,
                    ..
                })
            );
        if has_bot {
            return false;
        }
        let mask = StackupLayer::dielectric(
            "Solder Mask",
            "Solder Mask",
            thickness_m,
            epsilon_r,
            DielectricKind::SolderMask,
        );
        self.layers.push(mask.with_loss_tangent(Some(DielectricPreset::SolderMask.loss_tangent())));
        true
    }

    /// Removes layer `idx` when [`Self::can_remove_layer`] permits, normalizing soldermasks and
    /// remapping `active_signal`. Returns `true` if removed.
    pub fn remove_layer(&mut self, idx: usize, active_signal: &mut Option<usize>) -> bool {
        if !self.can_remove_layer(idx) {
            return false;
        }
        self.layers.remove(idx);
        self.normalize_soldermasks();
        if let Some(sig) = active_signal {
            if *sig == idx {
                *sig = self.signal_layer_indices().first().copied().unwrap_or(0);
            } else if *sig > idx {
                *sig -= 1;
            }
        }
        self.reconcile_active_signal(active_signal);
        true
    }

    /// Moves `idx` one step up (toward top) if [`Self::can_move_up`], updating `active_signal`.
    /// Returns `Some(new_idx)` when moved.
    pub fn move_up_tracking(
        &mut self,
        idx: usize,
        active_signal: &mut Option<usize>,
    ) -> Option<usize> {
        if !self.can_move_up(idx) {
            return None;
        }
        let new_idx = self.move_up(idx);
        if let Some(sig) = active_signal {
            if *sig == idx {
                *sig = new_idx;
            } else if *sig == new_idx {
                *sig = idx;
            }
        }
        Some(new_idx)
    }

    /// Moves `idx` one step down (toward bottom) if [`Self::can_move_down`], updating
    /// `active_signal`. Returns `Some(new_idx)` when moved.
    pub fn move_down_tracking(
        &mut self,
        idx: usize,
        active_signal: &mut Option<usize>,
    ) -> Option<usize> {
        if !self.can_move_down(idx) {
            return None;
        }
        let new_idx = self.move_down(idx);
        if let Some(sig) = active_signal {
            if *sig == idx {
                *sig = new_idx;
            } else if *sig == new_idx {
                *sig = idx;
            }
        }
        Some(new_idx)
    }
}

/// What an edit did to the order of the layers, so that what is set for a layer can follow it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerEdit {
    /// `count` new layers, the first of them at `at`.
    Inserted { at: usize, count: usize },
    Removed { at: usize },
    /// Layer `upper` and the one below it changed places.
    Swapped { upper: usize },
}

impl LayerEdit {
    /// Where `layer` is after the edit, or `None` if it was removed.
    pub fn moved(self, layer: usize) -> Option<usize> {
        match self {
            Self::Inserted { at, count } if layer >= at => Some(layer + count),
            Self::Removed { at } if layer == at => None,
            Self::Removed { at } if layer > at => Some(layer - 1),
            Self::Swapped { upper } if layer == upper => Some(upper + 1),
            Self::Swapped { upper } if layer == upper + 1 => Some(upper),
            _ => Some(layer),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microstrip_2layer_z_spans_and_planes() {
        let s = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.035e-3, None);
        assert!(s.validate().is_ok());
        assert_eq!(s.signal_layer_indices(), vec![0]);
        assert_eq!(s.plane_layer_indices(), vec![2]);
        assert_eq!(s.nearest_plane_below(0), Some(2));
        assert_eq!(s.nearest_plane_above(0), None);
        let d = s.dielectric_between(0, 2).unwrap();
        assert!((d.total_thickness_m - 0.8e-3).abs() < 1e-12);
        assert!((d.effective_er - 4.4).abs() < 1e-6);
        assert!(d.is_homogeneous);

        let spans = s.z_spans_from_bottom();
        // Bottom plane at [0, 0.035 mm], substrate at [0.035, 0.835], signal at [0.835, 0.870]
        assert!((spans[2].0 - 0.0).abs() < 1e-12);
        assert!((spans[2].1 - 0.035e-3).abs() < 1e-12);
        assert!((spans[0].0 - 0.835e-3).abs() < 1e-12);
    }

    #[test]
    fn series_dielectric_effective_er() {
        let mut s = PcbStackup::microstrip_2layer(0.5e-3, 4.0, 0.0, None);
        s.layers.insert(
            2,
            StackupLayer::dielectric("Dielectric 2", "RO4350B", 0.5e-3, 2.0, DielectricKind::Dielectric),
        );
        assert!(s.validate().is_ok());
        let d = s.dielectric_between(0, 3).unwrap();
        assert!((d.total_thickness_m - 1.0e-3).abs() < 1e-12);
        // 1.0 / (0.5/4.0 + 0.5/2.0) = 1.0 / 0.375 = 8/3
        assert!((d.effective_er - 8.0 / 3.0).abs() < 1e-9);
        assert!(!d.is_homogeneous);
    }

    #[test]
    fn rejects_adjacent_copper_and_interior_soldermask() {
        let mut s = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.035e-3, None);
        // Inserting copper directly below copper violates non-adjacent copper invariant
        s.layers.insert(1, StackupLayer::plane("Shorted", 0.035e-3));
        assert!(s.validate().is_err());

        // Surface soldermask is valid, interior soldermask is rejected
        let mut sm = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.035e-3, Some((0.025e-3, 3.5)));
        assert!(sm.validate().is_ok());
        sm.layers.insert(
            2,
            StackupLayer::dielectric("Bad Mask", "Solder Mask", 0.025e-3, 3.5, DielectricKind::SolderMask),
        );
        assert!(sm.validate().is_err());
        sm.normalize_soldermasks();
        assert!(sm.validate().is_ok());
    }

    #[test]
    fn microstrip_to_stripline_edit_retargets_active_signal() {
        // Reproduces the exact UI edit sequence that previously left active_sig stuck on L0 (Ground):
        // Start with 2-layer microstrip: L0 Signal, L1 Dielectric, L2 Ground (active_sig = 0)
        let mut s = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.035e-3, None);
        let mut active_sig = Some(0usize);

        // User changes L0 from Signal to Ground
        assert!(s.set_copper_content(0, CopperContent::GROUND, &mut active_sig));
        assert!(s.validate().is_ok());

        // User selects L1 (Dielectric) and clicks "+ Signal" -> inserts at index 2,
        // auto-inserting a separating dielectric between the new Signal (L2) and L2 Ground (now L4).
        let (cu_idx, _added) =
            s.insert_copper_safely(2, StackupLayer::signal("Signal", 0.035e-3), &mut active_sig);
        assert_eq!(cu_idx, 2);
        assert_eq!(s.layers.len(), 5);
        assert!(s.layers[0].is_plane());
        assert!(s.layers[1].is_dielectric());
        assert!(s.layers[2].is_signal());
        assert!(s.layers[3].is_dielectric());
        assert!(s.layers[4].is_plane());
        assert_eq!(active_sig, Some(2));
        assert!(s.validate().is_ok());
    }

    fn names(s: &PcbStackup) -> Vec<&str> {
        s.layers.iter().map(|l| l.name.as_str()).collect()
    }

    #[test]
    fn making_a_microstrip_broadside_replaces_its_plane() {
        let mut s = PcbStackup::microstrip_2layer(0.2e-3, 4.4, 0.035e-3, Some((0.025e-3, 3.5)));
        assert_eq!(s.make_broadside(1), Ok([1, 3]));
        assert_eq!(names(&s), ["Solder Mask", "Signal", "Substrate", "Signal", "Solder Mask"]);
        assert!(s.plane_layer_indices().is_empty());
        assert!(s.validate().is_ok());
        // It already is
        let before = s.clone();
        assert_eq!(s.make_broadside(1), Ok([1, 3]));
        assert_eq!(s, before);

        // Without a mask on top, there is none below either
        let mut s = PcbStackup::microstrip_2layer(0.2e-3, 4.4, 0.035e-3, None);
        assert_eq!(s.make_broadside(0), Ok([0, 2]));
        assert_eq!(s.layers.len(), 3);
    }

    #[test]
    fn making_a_stripline_broadside_keeps_its_planes() {
        let mut s = PcbStackup::stripline_3layer(0.2e-3, 4.0, 0.15e-3, 3.0, 0.035e-3);
        assert_eq!(s.make_broadside(2), Ok([2, 4]));
        assert_eq!(
            names(&s),
            ["GND", "Upper Dielectric", "Signal", "Core", "Signal", "Lower Dielectric", "GND"]
        );
        let thickness = |i: usize| (s.layers[i].thickness_m, s.layers[i].epsilon_r());
        assert_eq!(thickness(1), thickness(5));
        assert_eq!(thickness(3), (0.2e-3, Some(4.0)));
        assert!(s.validate().is_ok());
    }

    #[test]
    fn broadside_layers_have_to_face_each_other() {
        let mut shielded = PcbStackup::standard_4layer(0.2e-3, 4.2, 0.8e-3, 4.4, 0.035e-3);
        let before = shielded.clone();
        assert!(shielded.make_broadside(0).unwrap_err().contains("no ground between"));
        let mut three = PcbStackup::standard_6layer(0.035e-3);
        assert!(three.make_broadside(0).unwrap_err().contains("(got 3)"));
        let mut floating = PcbStackup::microstrip_2layer(0.2e-3, 4.4, 0.035e-3, None);
        floating.layers.truncate(2);
        assert!(floating.make_broadside(0).is_err());
        assert_eq!((shielded, floating.layers.len()), (before, 2));
    }

    #[test]
    fn edit_sequence_preserves_invariants_and_active_signal() {
        let mut s = PcbStackup::microstrip_2layer(0.8e-3, 4.4, 0.035e-3, None);
        let mut active_sig = Some(0usize);
        // Simple deterministic LCG (no external rand crate needed)
        let mut rng: u64 = 0x5EED_CAFE_1234_5678;
        let mut next_u32 = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        for step in 0..300 {
            let len = s.layers.len();
            let idx = (next_u32() as usize) % len.max(1);
            match next_u32() % 9 {
                0 => {
                    let content = CopperContent::ALL[next_u32() as usize % CopperContent::ALL.len()];
                    s.set_copper_content(idx, content, &mut active_sig);
                }
                1 => {
                    let kind = if next_u32().is_multiple_of(2) {
                        DielectricKind::SolderMask
                    } else {
                        DielectricKind::Dielectric
                    };
                    s.set_dielectric_kind(idx, kind);
                }
                2 if len < 14 => {
                    let insert_at = (next_u32() as usize) % (len + 1);
                    s.insert_copper_safely(
                        insert_at,
                        StackupLayer::signal("Signal", 0.035e-3),
                        &mut active_sig,
                    );
                }
                3 if len < 14 => {
                    let insert_at = (next_u32() as usize) % (len + 1);
                    s.insert_copper_safely(
                        insert_at,
                        StackupLayer::plane("GND Plane", 0.035e-3),
                        &mut active_sig,
                    );
                }
                4 if len < 14 => {
                    let insert_at = (next_u32() as usize) % (len + 1);
                    s.insert_dielectric(
                        insert_at,
                        StackupLayer::dielectric("Dielectric", "FR-4", 0.2e-3, 4.2, DielectricKind::Dielectric),
                        &mut active_sig,
                    );
                }
                5 if len < 14 => {
                    s.insert_top_soldermask(0.025e-3, 3.5, &mut active_sig);
                }
                6 if len < 14 => {
                    s.insert_bottom_soldermask(0.025e-3, 3.5);
                }
                7 => {
                    if next_u32().is_multiple_of(2) {
                        s.move_up_tracking(idx, &mut active_sig);
                    } else {
                        s.move_down_tracking(idx, &mut active_sig);
                    }
                }
                _ => {
                    s.remove_layer(idx, &mut active_sig);
                }
            }

            assert!(
                s.validate().is_ok(),
                "stackup invalid at step {step}: {:?}\nlayers={:?}",
                s.validate(),
                s.layers
            );
            let sigs = s.signal_layer_indices();
            if !sigs.is_empty() {
                let tracked = active_sig.expect("active_sig should remain Some");
                assert!(
                    s.layers.get(tracked).is_some_and(|l| l.is_signal()),
                    "step {step}: active_sig={tracked} does not point to a Signal layer (sigs={sigs:?})"
                );
            }
        }
    }
}
