//! [`ViaPreset`]: the vias most boards need, ready to simulate.

use pcb_stackup::DielectricPreset;

use crate::{Backdrill, ReturnViaRing, RingAngles, ViaConfig};

/// A common via, drilled through as a cheap fab builds it (see [`ViaConfig::fab_through_hole`]).
///
/// Single vias are 50 Ω, pairs 100 Ω. Unless the name says otherwise, the feed layers are poured
/// with ground and stitched by an RF fence, and the return vias are a mirrored pair per single
/// via, or one beside each barrel of a pair, placed clear of the traces. Their FR-4 has loss. The other designs of
/// [`ViaConfig`], such as [`ViaConfig::coax_4layer`], don't have any, as they are compared with lossless results.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViaPreset {
    TwoLayer,
    TwoLayerDifferential,
    FourLayer,
    FourLayerDifferential,
    FourLayerToInner,
    FourLayerToInnerDifferential,
    SixLayerStub,
    SixLayerBackdrilled,
    SixLayerStriplineToStripline,
    FourLayerRingWithoutPour,
}

impl ViaPreset {
    pub const ALL: [Self; 10] = [
        Self::TwoLayer,
        Self::TwoLayerDifferential,
        Self::FourLayer,
        Self::FourLayerDifferential,
        Self::FourLayerToInner,
        Self::FourLayerToInnerDifferential,
        Self::SixLayerStub,
        Self::SixLayerBackdrilled,
        Self::SixLayerStriplineToStripline,
        Self::FourLayerRingWithoutPour,
    ];

    /// The title, such as `2-layer, through-hole`.
    pub fn label(self) -> &'static str {
        match self {
            Self::TwoLayer => "2-layer, through-hole",
            Self::TwoLayerDifferential => "2-layer, through-hole, differential",
            Self::FourLayer => "4-layer, through-hole",
            Self::FourLayerDifferential => "4-layer, through-hole, differential",
            Self::FourLayerToInner => "4-layer, top to inner layer",
            Self::FourLayerToInnerDifferential => "4-layer, top to inner layer, differential",
            Self::SixLayerStub => "6-layer, through via with stub",
            Self::SixLayerBackdrilled => "6-layer, backdrilled",
            Self::SixLayerStriplineToStripline => "6-layer, stripline to stripline",
            Self::FourLayerRingWithoutPour => "4-layer, return ring without pour",
        }
    }

    /// The label as an identifier, such as `2_layer_through_hole`.
    pub fn name(self) -> String {
        self.label()
            .to_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|word| !word.is_empty())
            .collect::<Vec<_>>()
            .join("_")
    }

    /// The preset with this [`Self::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| preset.name() == name)
    }
}

impl ViaConfig {
    /// The preset at 0.05 mm resolution. Its dielectrics and copper have the loss of real ones, with smooth copper.
    pub fn from_preset(preset: ViaPreset) -> Self {
        use ViaPreset as P;

        let res = Self::SWEEP_M[2];
        let fab = |stackup, entry, exit, pair| Self::fab_through_hole(stackup, entry, exit, pair, true, res);
        let bare = |stackup, entry, exit| Self::fab_through_hole(stackup, entry, exit, false, false, res);
        // Its stub, below the stripline, is 1.6 mm long: it notches S21 near 22 GHz.
        let stub = |backdrill: bool| {
            let via = fab(Self::stub_6layer(res).stackup, 0, 4, false);
            Self {
                backdrill_bottom: backdrill.then(|| Backdrill::for_drill(via.drill_diameter_m)),
                duration_s: 1.2e-9,
                ..via
            }
        };
        let mut via = match preset {
            P::TwoLayer => fab(Self::board_2layer(), 0, 2, false),
            P::TwoLayerDifferential => fab(Self::board_2layer(), 0, 2, true),
            P::FourLayer => fab(Self::board_4layer(), 0, 6, false),
            P::FourLayerDifferential => fab(Self::board_4layer(), 0, 6, true),
            // Top to the stripline: the barrel below it is a stub only 0.2 mm long.
            P::FourLayerToInner => fab(Self::board_4layer_inner(), 0, 4, false),
            P::FourLayerToInnerDifferential => fab(Self::board_4layer_inner(), 0, 4, true),
            P::SixLayerStub => stub(false),
            P::SixLayerBackdrilled => stub(true),
            P::SixLayerStriplineToStripline => Self {
                duration_s: 1.2e-9,
                ..bare(Self::board_6layer_striplines(), 4, 6)
            },
            P::FourLayerRingWithoutPour => Self {
                return_vias: ReturnViaRing {
                    angles: RingAngles::Auto { count: 6 },
                    ..ReturnViaRing::default()
                },
                ..bare(Self::board_4layer(), 0, 6)
            },
        };
        via.stackup.set_loss_tangent(Some(DielectricPreset::Fr4.loss_tangent()));
        via.copper_roughness_m = Some(0.0);
        via
    }

    /// Every preset with its label, in the order of [`ViaPreset::ALL`], as the page lists them.
    pub fn presets() -> Vec<(&'static str, Self)> {
        ViaPreset::ALL.into_iter().map(|preset| (preset.label(), Self::from_preset(preset))).collect()
    }

    /// The preset at `index` of [`ViaPreset::ALL`] at `resolution_m`, so picking a preset keeps
    /// the mesh the user chose.
    pub fn preset_at_resolution(index: usize, resolution_m: f64) -> Option<Self> {
        let preset = *ViaPreset::ALL.get(index)?;
        Some(Self { resolution_m, ..Self::from_preset(preset) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_can_switch_between_a_pair_and_a_single_via() {
        let mut failures = Vec::new();
        for (name, preset) in ViaConfig::presets() {
            let pair = preset.is_differential();
            let other = preset.with_differential(!pair);
            assert_eq!(preset.with_differential(pair), preset);
            assert_eq!(other.is_differential(), !pair);
            assert_eq!((&other.stackup, other.drill), (&preset.stackup, preset.drill));
            for (step, config) in [("there", &other), ("back", &other.with_differential(pair))] {
                if let Err(err) = config.validate() {
                    failures.push(format!("{name}, {step}: {err}"));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
    }

    #[test]
    fn presets_are_found_by_name() {
        for preset in ViaPreset::ALL {
            assert_eq!(ViaPreset::from_name(&preset.name()), Some(preset));
            let config = ViaConfig::from_preset(preset);
            // What the name says is what the via has
            let has = |word| preset.name().split('_').any(|part| part == word);
            assert_eq!(config.is_differential(), has("differential"), "{preset:?}");
            assert_eq!(config.backdrill_bottom.is_some(), has("backdrilled"), "{preset:?}");
            let layers = config.copper_indices().len().to_string();
            assert!(preset.name().starts_with(&format!("{layers}_layer_")), "{preset:?}");
            let mut dielectrics = config.stackup.layers.iter().filter(|layer| layer.is_dielectric());
            assert!(dielectrics.all(|layer| layer.loss_tangent() == Some(0.02)), "{preset:?}");
        }
        assert_eq!(ViaPreset::from_name("2-layer, through-hole"), None);
        assert_eq!(ViaPreset::TwoLayer.name(), "2_layer_through_hole");
        assert_eq!(ViaPreset::SixLayerBackdrilled.name(), "6_layer_backdrilled");
    }
}
