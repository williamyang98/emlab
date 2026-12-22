//! Shared PCB colour palettes (`KiCad`, `Altium`, `Copper`), dielectric appearances, and
//! role-to-depth-priority mapping for all 2D and 3D PCB stackup visualisations.
//!
//! Pure Rust (no GPU or UI dependencies) so headless builders (`pcb_import`, `via_design`),
//! 2D schematic diagrams (`pcb_stackup::ui`), and 3D GPU renderers (`visualiser_ui`,
//! `pcb_import::preview3d`, `via_design::preview3d`) all stay visually consistent and can switch
//! themes live without rebuilding geometry.

use serde::{Deserialize, Serialize};

use crate::DielectricKind;

/// Selectable PCB visualisation colour theme.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PcbTheme {
    /// KiCad-inspired palette: red `F.Cu`, blue `B.Cu`, green/amber/purple/teal inner layers,
    /// darkened pours, and metallic gold vias.
    #[default]
    KiCad,
    /// Altium-inspired palette: red Top, royal blue Bottom, olive/orange/violet inner layers,
    /// darkened pours, and gold vias.
    Altium,
    /// Realistic copper tones across layers with subtle pour contrast and bright gold vias.
    Copper,
}

impl PcbTheme {
    pub const ALL: [Self; 3] = [Self::KiCad, Self::Altium, Self::Copper];

    pub const fn label(self) -> &'static str {
        match self {
            Self::KiCad => "KiCad",
            Self::Altium => "Altium",
            Self::Copper => "Copper",
        }
    }

    pub const fn palette(self) -> &'static PcbPalette {
        match self {
            Self::KiCad => &KICAD_PALETTE,
            Self::Altium => &ALTIUM_PALETTE,
            Self::Copper => &COPPER_PALETTE,
        }
    }
}

/// Visual classification of a dielectric layer in a PCB stackup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DielectricAppearance {
    /// Primary rigid core substrate (light green).
    #[default]
    Core,
    /// Prepreg or alternating inner dielectric (regular green).
    Inner,
    /// Top or bottom solder mask (darker green).
    SolderMask,
    /// Flexible polyimide / Kapton substrate (warm amber-yellow).
    Polyimide,
    /// Air or vacuum gap (very faint neutral tint).
    Air,
}

impl DielectricAppearance {
    /// Classifies a stackup dielectric layer from its [`DielectricKind`], material name, layer
    /// name, alternating stripe index, and whether it is the primary core.
    pub fn classify(
        kind: DielectricKind,
        material: &str,
        layer_name: &str,
        stripe_idx: usize,
        is_core: bool,
    ) -> Self {
        if kind == DielectricKind::SolderMask {
            return Self::SolderMask;
        }
        let mat = material.trim().to_ascii_lowercase();
        let name = layer_name.trim().to_ascii_lowercase();
        if mat.contains("polyimide")
            || mat.contains("kapton")
            || mat.contains("flex")
            || mat == "pi"
            || name.contains("polyimide")
            || name.contains("kapton")
            || name.contains("flex")
        {
            return Self::Polyimide;
        }
        if mat == "air" || mat == "vacuum" {
            return Self::Air;
        }
        if is_core || name.contains("core") {
            return Self::Core;
        }
        if name.contains("prepreg") || name.contains("pp") {
            return Self::Inner;
        }
        if stripe_idx.is_multiple_of(2) {
            Self::Core
        } else {
            Self::Inner
        }
    }
}

/// Semantic feature role used to assign deterministic view-space depth priority across all 3D PCB
/// renderers (`Dielectric < Pour < Other < Trace < Pad < Via`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PcbRole {
    Dielectric,
    Pour,
    #[default]
    Other,
    Trace,
    Pad,
    Via,
}

impl PcbRole {
    /// Normalised `[lo, hi]` priority band in `[0.0, 1.0]` fed into view-space depth bias shaders.
    ///
    /// Higher values win coplanar depth ties without shifting physical vertex positions.
    pub const fn depth_priority_band(self) -> (f32, f32) {
        match self {
            Self::Dielectric => (0.00, 0.00),
            Self::Pour => (0.05, 0.25),
            Self::Other => (0.25, 0.40),
            Self::Trace => (0.40, 0.60),
            Self::Pad => (0.60, 0.80),
            Self::Via => (0.80, 1.00),
        }
    }

    /// Computes a deterministic depth priority in `[0.0, 1.0]` within this role's band using a
    /// normalised per-feature tie-breaker `tie_breaker_01` in `[0.0, 1.0]`.
    pub fn depth_priority(self, tie_breaker_01: f32) -> f32 {
        let (lo, hi) = self.depth_priority_band();
        lo + (hi - lo) * tie_breaker_01.clamp(0.0, 1.0)
    }

    /// Resolves the final depth priority in `[0.0, 1.0]`, honouring an explicit caller override if
    /// provided.
    pub fn resolve_depth_priority(
        self,
        tie_breaker_01: f32,
        explicit_override: Option<f32>,
    ) -> f32 {
        match explicit_override {
            Some(p) => p.clamp(0.0, 1.0),
            None => self.depth_priority(tie_breaker_01),
        }
    }
}

/// Complete colour palette for a [`PcbTheme`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PcbPalette {
    /// Distinct copper layer RGB colours (indexed by copper layer order, wrapping modulo 8).
    pub copper_layers: [[f32; 3]; 8],
    /// Multiplicative darkening factor applied to copper pours so traces & pads stand out.
    pub pour_darken: f32,
    /// Metallic gold RGB for plated through-hole / blind / buried vias.
    pub via_gold: [f32; 3],
    /// Highlight RGB for selected copper features or nets.
    pub highlight: [f32; 3],
    /// Highlight RGB for selected vias.
    pub via_highlight: [f32; 3],
    /// Dimming multiplier for unselected copper pours when a net is highlighted.
    pub dim_pour: f32,
    /// Dimming multiplier for unselected traces/pads when a net is highlighted.
    pub dim_signal: f32,
    /// Dimmed RGB for unselected vias when a net is highlighted.
    pub dim_via: [f32; 3],
    /// Base RGBA for rigid core dielectrics (light green).
    pub dielectric_core: [f32; 4],
    /// Base RGBA for prepreg / inner dielectrics (regular green).
    pub dielectric_inner: [f32; 4],
    /// Base RGBA for solder mask (darker green).
    pub dielectric_soldermask: [f32; 4],
    /// Base RGBA for flexible polyimide / Kapton substrates (warm amber-yellow).
    pub dielectric_polyimide: [f32; 4],
    /// Base RGBA for air / vacuum layers.
    pub dielectric_air: [f32; 4],
    /// Distinct netlist colours for `ColorBy::Net` views.
    pub nets: [[f32; 3]; 10],
}

impl PcbPalette {
    /// Base RGB for copper layer `layer_idx` (wrapping modulo 8).
    pub const fn copper_layer_rgb(&self, layer_idx: usize) -> [f32; 3] {
        self.copper_layers[layer_idx % self.copper_layers.len()]
    }

    /// Effective RGB for a copper feature on `layer_idx`, darkened when `is_pour` is true.
    pub fn copper_rgb(&self, layer_idx: usize, is_pour: bool) -> [f32; 3] {
        let base = self.copper_layer_rgb(layer_idx);
        if is_pour {
            let f = self.pour_darken;
            [base[0] * f, base[1] * f, base[2] * f]
        } else {
            base
        }
    }

    /// Opaque RGBA for a copper feature on `layer_idx`, darkened when `is_pour` is true.
    pub fn copper_rgba(&self, layer_idx: usize, is_pour: bool) -> [f32; 4] {
        let rgb = self.copper_rgb(layer_idx, is_pour);
        [rgb[0], rgb[1], rgb[2], 1.0]
    }

    /// Opaque metallic gold RGBA for vias.
    pub const fn via_rgba(&self) -> [f32; 4] {
        [self.via_gold[0], self.via_gold[1], self.via_gold[2], 1.0]
    }

    /// Translucent RGBA for a dielectric layer with `appearance`.
    pub const fn dielectric_rgba(&self, appearance: DielectricAppearance) -> [f32; 4] {
        match appearance {
            DielectricAppearance::Core => self.dielectric_core,
            DielectricAppearance::Inner => self.dielectric_inner,
            DielectricAppearance::SolderMask => self.dielectric_soldermask,
            DielectricAppearance::Polyimide => self.dielectric_polyimide,
            DielectricAppearance::Air => self.dielectric_air,
        }
    }

    /// Translucent RGBA for a dielectric layer with its alpha scaled by `alpha_scale` (e.g. from a
    /// UI opacity slider).
    pub fn dielectric_rgba_scaled(
        &self,
        appearance: DielectricAppearance,
        alpha_scale: f32,
    ) -> [f32; 4] {
        let mut c = self.dielectric_rgba(appearance);
        c[3] = (c[3] * alpha_scale).clamp(0.0, 1.0);
        c
    }

    /// Distinct RGB colour for netlist index `net_idx`.
    pub const fn net_rgb(&self, net_idx: usize) -> [f32; 3] {
        self.nets[net_idx % self.nets.len()]
    }

    /// Opaque RGBA colour for netlist index `net_idx`.
    pub const fn net_rgba(&self, net_idx: usize) -> [f32; 4] {
        let rgb = self.net_rgb(net_idx);
        [rgb[0], rgb[1], rgb[2], 1.0]
    }

    /// Infers a conventional copper layer index from common PCB layer names (`F.Cu`, `B.Cu`,
    /// `In1.Cu`, `L0`, `Top`, `Bottom`, etc.) when an explicit `layer_index` is not stored.
    pub fn layer_index_from_name(name: &str) -> Option<usize> {
        let s = name.trim();
        let lower = s.to_ascii_lowercase();
        if lower == "f.cu" || lower == "top" || lower == "top copper" || lower == "gtl" {
            return Some(0);
        }
        if lower == "b.cu" || lower == "bottom" || lower == "bottom copper" || lower == "gbl" {
            return Some(1);
        }
        if let Some(rest) = lower.strip_prefix("in") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<usize>()
                && n >= 1
            {
                return Some(n + 1);
            }
        }
        if let Some(rest) = lower.strip_prefix("mid") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<usize>()
                && n >= 1
            {
                return Some(n + 1);
            }
        }
        if let Some(rest) = lower.strip_prefix('l') {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            if let Ok(n) = digits.parse::<usize>() {
                return Some(n);
            }
        }
        None
    }
}

const SHARED_NET_COLORS: [[f32; 3]; 10] = [
    [0.92, 0.34, 0.30], // coral red
    [0.28, 0.62, 0.94], // sky blue
    [0.30, 0.78, 0.48], // emerald
    [0.94, 0.68, 0.22], // amber
    [0.72, 0.46, 0.92], // violet
    [0.24, 0.78, 0.80], // teal
    [0.92, 0.44, 0.72], // pink
    [0.64, 0.78, 0.28], // lime
    [0.94, 0.52, 0.24], // tangerine
    [0.52, 0.66, 0.84], // steel blue
];

const KICAD_PALETTE: PcbPalette = PcbPalette {
    copper_layers: [
        [0.86, 0.30, 0.27], // F.Cu (red)
        [0.27, 0.59, 0.90], // B.Cu / In1 (blue)
        [0.29, 0.73, 0.45], // In2 (green)
        [0.84, 0.61, 0.22], // In3 (amber)
        [0.67, 0.41, 0.86], // In4 (purple)
        [0.27, 0.75, 0.76], // In5 (teal)
        [0.84, 0.40, 0.68], // In6 (magenta)
        [0.62, 0.72, 0.26], // In7 (olive)
    ],
    pour_darken: 0.78,
    via_gold: [0.92, 0.76, 0.28],
    highlight: [1.0, 0.86, 0.25],
    via_highlight: [1.0, 0.92, 0.38],
    dim_pour: 0.35,
    dim_signal: 0.48,
    dim_via: [0.45, 0.38, 0.22],
    dielectric_core: [0.28, 0.60, 0.34, 0.30],
    dielectric_inner: [0.18, 0.48, 0.26, 0.28],
    dielectric_soldermask: [0.08, 0.36, 0.20, 0.20],
    dielectric_polyimide: [0.86, 0.64, 0.16, 0.34],
    dielectric_air: [0.72, 0.78, 0.84, 0.08],
    nets: SHARED_NET_COLORS,
};

const ALTIUM_PALETTE: PcbPalette = PcbPalette {
    copper_layers: [
        [0.85, 0.20, 0.20], // Top (Altium red)
        [0.20, 0.44, 0.88], // Bottom (Altium blue)
        [0.58, 0.64, 0.18], // Mid1 (olive)
        [0.86, 0.48, 0.16], // Mid2 (orange)
        [0.60, 0.30, 0.78], // Mid3 (violet)
        [0.22, 0.68, 0.66], // Mid4 (cyan)
        [0.80, 0.28, 0.56], // Mid5 (rose)
        [0.34, 0.68, 0.34], // Mid6 (green)
    ],
    pour_darken: 0.76,
    via_gold: [0.94, 0.78, 0.26],
    highlight: [1.0, 0.88, 0.28],
    via_highlight: [1.0, 0.94, 0.42],
    dim_pour: 0.34,
    dim_signal: 0.46,
    dim_via: [0.44, 0.37, 0.20],
    dielectric_core: [0.30, 0.62, 0.36, 0.30],
    dielectric_inner: [0.20, 0.50, 0.28, 0.28],
    dielectric_soldermask: [0.07, 0.38, 0.18, 0.20],
    dielectric_polyimide: [0.88, 0.66, 0.14, 0.34],
    dielectric_air: [0.72, 0.78, 0.84, 0.08],
    nets: SHARED_NET_COLORS,
};

const COPPER_PALETTE: PcbPalette = PcbPalette {
    copper_layers: [
        [0.85, 0.53, 0.28], // warm copper
        [0.76, 0.46, 0.24], // deeper copper
        [0.88, 0.60, 0.34], // bright copper
        [0.72, 0.42, 0.22], // bronze copper
        [0.82, 0.56, 0.30],
        [0.74, 0.48, 0.26],
        [0.86, 0.58, 0.32],
        [0.70, 0.44, 0.24],
    ],
    pour_darken: 0.80,
    via_gold: [0.95, 0.80, 0.32],
    highlight: [0.28, 0.86, 1.0],
    via_highlight: [0.45, 0.92, 1.0],
    dim_pour: 0.38,
    dim_signal: 0.50,
    dim_via: [0.48, 0.42, 0.24],
    dielectric_core: [0.28, 0.58, 0.34, 0.32],
    dielectric_inner: [0.18, 0.46, 0.26, 0.30],
    dielectric_soldermask: [0.08, 0.35, 0.20, 0.22],
    dielectric_polyimide: [0.86, 0.64, 0.16, 0.36],
    dielectric_air: [0.72, 0.78, 0.84, 0.08],
    nets: SHARED_NET_COLORS,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_depth_priority_bands_are_strictly_ordered() {
        let roles = [
            PcbRole::Dielectric,
            PcbRole::Pour,
            PcbRole::Other,
            PcbRole::Trace,
            PcbRole::Pad,
            PcbRole::Via,
        ];
        for pair in roles.windows(2) {
            let (_, hi_prev) = pair[0].depth_priority_band();
            let (lo_next, _) = pair[1].depth_priority_band();
            assert!(
                hi_prev <= lo_next,
                "band {:?} (hi={hi_prev}) should not exceed {:?} (lo={lo_next})",
                pair[0],
                pair[1]
            );
        }
        assert_eq!(PcbRole::Pour.resolve_depth_priority(0.5, Some(0.95)), 0.95);
        assert_eq!(PcbRole::Via.resolve_depth_priority(0.5, Some(1.5)), 1.0);
    }

    #[test]
    fn pours_are_darker_than_traces_in_all_themes() {
        for theme in PcbTheme::ALL {
            let pal = theme.palette();
            for idx in 0..8 {
                let trace = pal.copper_rgb(idx, false);
                let pour = pal.copper_rgb(idx, true);
                assert!(pour[0] < trace[0] && pour[1] < trace[1] && pour[2] < trace[2]);
            }
        }
    }

    #[test]
    fn dielectric_classification_recognises_polyimide_soldermask_core_and_prepreg() {
        assert_eq!(
            DielectricAppearance::classify(DielectricKind::SolderMask, "FR-4", "Top Mask", 0, false),
            DielectricAppearance::SolderMask
        );
        assert_eq!(
            DielectricAppearance::classify(DielectricKind::Dielectric, "Polyimide", "Flex Core", 0, true),
            DielectricAppearance::Polyimide
        );
        assert_eq!(
            DielectricAppearance::classify(DielectricKind::Dielectric, "Kapton", "Substrate", 1, false),
            DielectricAppearance::Polyimide
        );
        assert_eq!(
            DielectricAppearance::classify(DielectricKind::Dielectric, "FR-4", "Core", 1, true),
            DielectricAppearance::Core
        );
        assert_eq!(
            DielectricAppearance::classify(DielectricKind::Dielectric, "FR-4", "Prepreg 1", 0, false),
            DielectricAppearance::Inner
        );
        assert_eq!(
            DielectricAppearance::classify(DielectricKind::Dielectric, "Air", "Air Gap", 0, false),
            DielectricAppearance::Air
        );
    }

    #[test]
    fn layer_name_inference_handles_kicad_altium_and_numeric_names() {
        assert_eq!(PcbPalette::layer_index_from_name("F.Cu"), Some(0));
        assert_eq!(PcbPalette::layer_index_from_name("B.Cu"), Some(1));
        assert_eq!(PcbPalette::layer_index_from_name("In1.Cu"), Some(2));
        assert_eq!(PcbPalette::layer_index_from_name("In2.Cu"), Some(3));
        assert_eq!(PcbPalette::layer_index_from_name("Top"), Some(0));
        assert_eq!(PcbPalette::layer_index_from_name("Bottom"), Some(1));
        assert_eq!(PcbPalette::layer_index_from_name("Mid1"), Some(2));
        assert_eq!(PcbPalette::layer_index_from_name("L0"), Some(0));
        assert_eq!(PcbPalette::layer_index_from_name("L3"), Some(3));
    }
}
