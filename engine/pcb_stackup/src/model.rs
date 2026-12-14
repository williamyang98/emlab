//! Pure-CPU ordered multi-layer PCB stackup data model.
//!
//! Layers are ordered **top-to-bottom** (`index 0` is the top of the board, `len - 1` is the
//! bottom), matching standard PCB CAD stackup tables. Physical `z` coordinates are computed
//! bottom-up (`+z` points toward `index 0`).

/// Standard annealed copper bulk conductivity (S/m).
pub const COPPER_CONDUCTIVITY_S_M: f32 = 5.8e7;

/// Display & editing unit for PCB stackup and trace dimensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

    pub fn default_kind(self) -> DielectricKind {
        match self {
            Self::SolderMask => DielectricKind::SolderMask,
            _ => DielectricKind::Dielectric,
        }
    }
}

/// Standard PCB copper weights (plus 0-thickness 2D PEC sheet).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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

/// Functional role of a copper layer in a PCB stackup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopperRole {
    /// Carries signal traces (and optional coplanar guard/ground pours).
    Signal,
    /// Solid reference plane (GND / PWR).
    Plane,
}

impl CopperRole {
    pub const ALL: [Self; 2] = [Self::Signal, Self::Plane];

    pub fn label(self) -> &'static str {
        match self {
            Self::Signal => "Signal",
            Self::Plane => "Ground",
        }
    }
}

/// Classification of a dielectric layer.
///
/// Interior dielectrics are always [`Self::Dielectric`] (automatically striped in diagrams);
/// [`Self::SolderMask`] is permitted only on the top or bottom surface of the stackup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Debug, PartialEq)]
pub enum StackupLayerKind {
    Copper {
        role: CopperRole,
        conductivity_s_m: f32,
    },
    Dielectric {
        material: String,
        epsilon_r: f32,
        kind: DielectricKind,
    },
}

/// One physical layer in a top-to-bottom ordered [`PcbStackup`].
#[derive(Clone, Debug, PartialEq)]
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
                role: CopperRole::Signal,
                conductivity_s_m: COPPER_CONDUCTIVITY_S_M,
            },
        }
    }

    pub fn plane(name: impl Into<String>, thickness_m: f64) -> Self {
        Self {
            name: name.into(),
            thickness_m,
            kind: StackupLayerKind::Copper {
                role: CopperRole::Plane,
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
                kind,
            },
        }
    }

    pub fn is_copper(&self) -> bool {
        matches!(self.kind, StackupLayerKind::Copper { .. })
    }

    pub fn is_signal(&self) -> bool {
        matches!(
            self.kind,
            StackupLayerKind::Copper {
                role: CopperRole::Signal,
                ..
            }
        )
    }

    pub fn is_plane(&self) -> bool {
        matches!(
            self.kind,
            StackupLayerKind::Copper {
                role: CopperRole::Plane,
                ..
            }
        )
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
#[derive(Clone, Debug, PartialEq)]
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
        layers.push(StackupLayer::signal("L1 Signal", copper_thickness_m));
        layers.push(StackupLayer::dielectric(
            "Substrate",
            "FR-4",
            substrate_height_m,
            epsilon_r,
            DielectricKind::Dielectric,
        ));
        layers.push(StackupLayer::plane("L2 GND", copper_thickness_m));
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
                StackupLayer::plane("L1 GND", copper_thickness_m),
                StackupLayer::dielectric(
                    "Upper Dielectric",
                    "FR-4",
                    height_above_m,
                    er_above,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::signal("L2 Signal", copper_thickness_m),
                StackupLayer::dielectric(
                    "Lower Dielectric",
                    "FR-4",
                    height_below_m,
                    er_below,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::plane("L3 GND", copper_thickness_m),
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
                StackupLayer::signal("L1 Top Signal", copper_thickness_m),
                StackupLayer::dielectric(
                    "Top Prepreg",
                    "FR-4",
                    prepreg_h_m,
                    prepreg_er,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::plane("L2 GND", copper_thickness_m),
                StackupLayer::dielectric(
                    "Core",
                    "FR-4",
                    core_h_m,
                    core_er,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::plane("L3 GND", copper_thickness_m),
                StackupLayer::dielectric(
                    "Bottom Prepreg",
                    "FR-4",
                    prepreg_h_m,
                    prepreg_er,
                    DielectricKind::Dielectric,
                ),
                StackupLayer::signal("L4 Bot Signal", copper_thickness_m),
            ],
        }
    }

    /// Standard 6-layer PCB stackup: Sig / GND / Sig (Stripline) / GND / Sig / GND.
    pub fn standard_6layer(copper_thickness_m: f64) -> Self {
        Self {
            layers: vec![
                StackupLayer::signal("L1 Top Signal", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 1", "FR-4", 0.2e-3, 4.2, DielectricKind::Dielectric),
                StackupLayer::plane("L2 GND", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 2", "FR-4", 0.35e-3, 4.4, DielectricKind::Dielectric),
                StackupLayer::signal("L3 Inner Signal", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 3", "FR-4", 0.35e-3, 4.2, DielectricKind::Dielectric),
                StackupLayer::plane("L4 GND", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 4", "FR-4", 0.35e-3, 4.4, DielectricKind::Dielectric),
                StackupLayer::signal("L5 Inner Signal", copper_thickness_m),
                StackupLayer::dielectric("Dielectric 5", "FR-4", 0.2e-3, 4.2, DielectricKind::Dielectric),
                StackupLayer::plane("L6 Bot GND", copper_thickness_m),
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

    /// Maximum `epsilon_r` across all dielectric layers (defaults to `1.0`).
    pub fn max_epsilon_r(&self) -> f32 {
        self.layers
            .iter()
            .filter_map(StackupLayer::epsilon_r)
            .fold(1.0f32, f32::max)
    }

    /// Indices of all copper layers with [`CopperRole::Signal`].
    pub fn signal_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.is_signal().then_some(i))
            .collect()
    }

    /// Indices of all copper layers with [`CopperRole::Plane`].
    pub fn plane_layer_indices(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| l.is_plane().then_some(i))
            .collect()
    }

    /// 0-based ordinal among dielectric layers (top-to-bottom), for symbolic labels `H0`/`ER0`,
    /// `H1`/`ER1`, etc.
    pub fn dielectric_symbol_index(&self, layer_idx: usize) -> Option<usize> {
        if !self.layers.get(layer_idx)?.is_dielectric() {
            return None;
        }
        Some(
            self.layers[..layer_idx]
                .iter()
                .filter(|l| l.is_dielectric())
                .count(),
        )
    }

    /// 0-based ordinal among signal copper layers (top-to-bottom), for symbolic labels `T0`, `T1`.
    pub fn signal_symbol_index(&self, layer_idx: usize) -> Option<usize> {
        if !self.layers.get(layer_idx)?.is_signal() {
            return None;
        }
        Some(
            self.layers[..layer_idx]
                .iter()
                .filter(|l| l.is_signal())
                .count(),
        )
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
            if let StackupLayerKind::Dielectric { epsilon_r, .. } = layer.kind {
                if layer.thickness_m > 0.0 {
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
            if let StackupLayerKind::Dielectric { epsilon_r, .. } = layer.kind {
                if layer.thickness_m > 0.0 {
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
                StackupLayerKind::Dielectric { epsilon_r, kind, .. } => {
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
}
