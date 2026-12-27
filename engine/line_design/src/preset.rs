//! [`LinePreset`]: the common structures on a typical FR-4 board and a flexible one, ready to solve.

use pcb_stackup::{DielectricKind, DielectricPreset, PcbStackup, StackupLayer};

use crate::{
    CoplanarGuard, FR4_EPSILON_R, GuardStitchingVias, LineConfig, LineTopology, Settings2d, Settings3d, TraceEtch,
};

/// A common structure, with every side etched to 70°. Microstrips lie under solder mask. The dielectrics have the loss
/// of FR-4, or of polyimide on a flexible board, and the copper is smooth.
///
/// Each is close to 50 Ω, or 100 Ω for a pair. Only broadside mirrored pairs are close to 50 Ω too,
/// because each of their nets has two traces.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LinePreset {
    MicrostripSingle,
    MicrostripDifferential,
    MicrostripCoplanarSingle,
    MicrostripCoplanarDifferential,
    StriplineSingle,
    StriplineDifferential,
    StriplineCoplanarSingle,
    StriplineCoplanarDifferential,
    MicrostripBroadsidePair,
    MicrostripBroadsideMirroredPair,
    MicrostripBroadsideCoplanarPair,
    MicrostripBroadsideMirroredCoplanarPair,
    StriplineBroadsidePair,
    StriplineBroadsideMirroredPair,
    StriplineBroadsideCoplanarPair,
    StriplineBroadsideMirroredCoplanarPair,
    /// On a flexible board of polyimide. Its plane is solid here, and often hatched so that the board bends.
    FlexDifferential,
}

impl LinePreset {
    pub const ALL: [Self; 17] = [
        Self::MicrostripSingle,
        Self::MicrostripDifferential,
        Self::MicrostripCoplanarSingle,
        Self::MicrostripCoplanarDifferential,
        Self::StriplineSingle,
        Self::StriplineDifferential,
        Self::StriplineCoplanarSingle,
        Self::StriplineCoplanarDifferential,
        Self::MicrostripBroadsidePair,
        Self::MicrostripBroadsideMirroredPair,
        Self::MicrostripBroadsideCoplanarPair,
        Self::MicrostripBroadsideMirroredCoplanarPair,
        Self::StriplineBroadsidePair,
        Self::StriplineBroadsideMirroredPair,
        Self::StriplineBroadsideCoplanarPair,
        Self::StriplineBroadsideMirroredCoplanarPair,
        Self::FlexDifferential,
    ];

    /// The title, such as `Microstrip Single`.
    pub fn label(self) -> &'static str {
        match self {
            Self::MicrostripSingle => "Microstrip Single",
            Self::MicrostripDifferential => "Microstrip Differential",
            Self::MicrostripCoplanarSingle => "Microstrip Coplanar Single",
            Self::MicrostripCoplanarDifferential => "Microstrip Coplanar Differential",
            Self::StriplineSingle => "Stripline Single",
            Self::StriplineDifferential => "Stripline Differential",
            Self::StriplineCoplanarSingle => "Stripline Coplanar Single",
            Self::StriplineCoplanarDifferential => "Stripline Coplanar Differential",
            Self::MicrostripBroadsidePair => "Microstrip Broadside Pair",
            Self::MicrostripBroadsideMirroredPair => "Microstrip Broadside Mirrored Pair",
            Self::MicrostripBroadsideCoplanarPair => "Microstrip Broadside Coplanar Pair",
            Self::MicrostripBroadsideMirroredCoplanarPair => {
                "Microstrip Broadside Mirrored Coplanar Pair"
            }
            Self::StriplineBroadsidePair => "Stripline Broadside Pair",
            Self::StriplineBroadsideMirroredPair => "Stripline Broadside Mirrored Pair",
            Self::StriplineBroadsideCoplanarPair => "Stripline Broadside Coplanar Pair",
            Self::StriplineBroadsideMirroredCoplanarPair => {
                "Stripline Broadside Mirrored Coplanar Pair"
            }
            Self::FlexDifferential => "Flex Differential",
        }
    }

    /// The label as an identifier, such as `microstrip_single`.
    pub fn name(self) -> String {
        self.label().to_lowercase().replace(' ', "_")
    }

    /// The preset with this [`Self::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|preset| preset.name() == name)
    }
}

impl LineConfig {
    pub fn from_preset(preset: LinePreset) -> Self {
        use LinePreset as P;

        let single = |width_m| LineTopology::SingleEnded { width_m };
        let pair = |width_m| LineTopology::DifferentialPair { width_m, gap_m: 0.2e-3 };
        let (board, topology) = match preset {
            P::MicrostripSingle => (microstrip(), single(0.34e-3)),
            P::MicrostripDifferential => (microstrip(), pair(0.225e-3)),
            P::MicrostripCoplanarSingle => (guarded(microstrip(), 0.2e-3), single(0.295e-3)),
            P::MicrostripCoplanarDifferential => (guarded(microstrip(), 0.2e-3), pair(0.21e-3)),
            P::StriplineSingle => (stripline(), single(0.325e-3)),
            P::StriplineDifferential => (stripline(), pair(0.16e-3)),
            P::StriplineCoplanarSingle => (guarded(stripline(), 0.25e-3), single(0.275e-3)),
            P::StriplineCoplanarDifferential => (guarded(stripline(), 0.25e-3), pair(0.145e-3)),
            P::MicrostripBroadsidePair => (broadside(microstrip()), single(0.155e-3)),
            P::MicrostripBroadsideMirroredPair => (broadside(microstrip()), pair(0.125e-3)),
            P::MicrostripBroadsideCoplanarPair => {
                (broadside(guarded(microstrip(), 0.2e-3)), single(0.148e-3))
            }
            P::MicrostripBroadsideMirroredCoplanarPair => {
                (broadside(guarded(microstrip(), 0.2e-3)), pair(0.122e-3))
            }
            P::StriplineBroadsidePair => (broadside(stripline()), single(0.2e-3)),
            P::StriplineBroadsideMirroredPair => (broadside(stripline()), pair(0.125e-3)),
            P::StriplineBroadsideCoplanarPair => {
                (broadside(guarded(stripline(), 0.25e-3)), single(0.186e-3))
            }
            P::StriplineBroadsideMirroredCoplanarPair => {
                (broadside(guarded(stripline(), 0.25e-3)), pair(0.12e-3))
            }
            P::FlexDifferential => (flex(), LineTopology::DifferentialPair { width_m: 0.071e-3, gap_m: 0.1e-3 }),
        };
        Self { label: preset.label().to_owned(), topology, ..board }
    }

    /// Every [`LinePreset`], in the order of [`LinePreset::ALL`].
    pub fn presets() -> Vec<Self> {
        LinePreset::ALL.into_iter().map(Self::from_preset).collect()
    }
}

/// The lines that 3D starts from. Their copper is as thick as a cell, or has no thickness.
impl LineConfig {
    /// A ~50 Ω microstrip on 0.8 mm of FR-4.
    pub fn microstrip_50ohm_fr4() -> Self {
        Self::microstrip_volumetric("FR-4 Standard (~50 Ω)", 1.4e-3, 0.8e-3, FR4_EPSILON_R, 0.2e-3)
    }

    /// A microstrip of copper that is as thick as a cell.
    pub fn microstrip_volumetric(
        label: impl Into<String>,
        width_m: f64,
        height_m: f64,
        epsilon_r: f32,
        resolution_m: f64,
    ) -> Self {
        let stackup = PcbStackup::microstrip_2layer(height_m, epsilon_r, resolution_m, None);
        Self::for_3d(label, stackup, 0, LineTopology::SingleEnded { width_m }, resolution_m)
    }

    /// A ~100 Ω microstrip pair on FR-4, of copper without thickness.
    pub fn diff_microstrip_100ohm_fr4() -> Self {
        let topology = LineTopology::DifferentialPair { width_m: 1.2e-3, gap_m: 0.9e-3 };
        let stackup = PcbStackup::microstrip_2layer(0.9e-3, FR4_EPSILON_R, 0.0, None);
        Self::for_3d("FR-4 ~100 Ω Diff Microstrip (Modal)", stackup, 0, topology, 0.15e-3)
    }

    /// A ~50 Ω trace in the middle of 1.6 mm of FR-4.
    pub fn stripline_50ohm_fr4() -> Self {
        let topology = LineTopology::SingleEnded { width_m: 0.75e-3 };
        let stackup = PcbStackup::stripline_3layer(0.8e-3, FR4_EPSILON_R, 0.8e-3, FR4_EPSILON_R, 0.0);
        Self::for_3d("FR-4 ~50 Ω Symmetric Stripline", stackup, 2, topology, 0.15e-3)
    }

    /// A ~100 Ω pair in the middle of 1.6 mm of FR-4.
    pub fn diff_stripline_100ohm_fr4() -> Self {
        Self {
            label: "FR-4 ~100 Ω Diff Stripline (Modal)".to_owned(),
            topology: LineTopology::DifferentialPair { width_m: 0.6e-3, gap_m: 0.45e-3 },
            ..Self::stripline_50ohm_fr4()
        }
    }

    /// A grounded coplanar waveguide on FR-4 with stitching vias.
    pub fn gcpw_50ohm_fr4() -> Self {
        let stitching = GuardStitchingVias { pitch_m: 1.5e-3, via_radius_m: 0.15e-3, inset_from_edge_m: 0.45e-3 };
        let topology = LineTopology::SingleEnded { width_m: 1.2e-3 };
        let stackup = PcbStackup::microstrip_2layer(0.8e-3, FR4_EPSILON_R, 0.0, None);
        Self {
            coplanar_guard: Some(CoplanarGuard { gap_m: 0.45e-3, guard_width_m: None, stitching: Some(stitching) }),
            ..Self::for_3d("FR-4 GCPW with Stitching Vias", stackup, 0, topology, 0.15e-3)
        }
    }

    /// A trace on the top layer of a 4-layer board.
    pub fn four_layer_microstrip_50ohm() -> Self {
        let topology = LineTopology::SingleEnded { width_m: 0.48e-3 };
        let stackup = PcbStackup::standard_4layer(0.25e-3, 4.2, 0.8e-3, 4.4, 0.0);
        Self::for_3d("4-Layer PCB (Top Microstrip ~50 Ω)", stackup, 0, topology, 0.10e-3)
    }

    fn for_3d(
        label: impl Into<String>,
        stackup: PcbStackup,
        signal_layer_index: usize,
        topology: LineTopology,
        resolution_m: f64,
    ) -> Self {
        Self {
            label: label.into(),
            stackup,
            signal_layer_index,
            topology,
            settings_3d: Settings3d::with_cells(resolution_m),
            ..Self::default()
        }
    }
}

/// 3D cells of the presets near the copper. With 0.1 mm, striplines read 3 to 5 % low.
const PRESET_CELL_3D_M: f64 = 0.025e-3;

/// With the loss tangent of FR-4 and solder mask.
fn with_loss(mut stackup: PcbStackup) -> PcbStackup {
    stackup.set_loss_tangent(Some(DielectricPreset::Fr4.loss_tangent()));
    stackup
}

/// 0.2 mm of FR-4 over ground, under solder mask.
fn microstrip() -> LineConfig {
    LineConfig {
        stackup: with_loss(PcbStackup::microstrip_2layer(
            0.2e-3,
            FR4_EPSILON_R,
            0.035e-3,
            Some((0.025e-3, 3.5)),
        )),
        signal_layer_index: 1,
        trace_etch: TraceEtch::AngleDeg(70.0),
        copper_roughness_m: Some(0.0),
        settings_2d: Settings2d {
            resolution_m: 0.015e-3,
            max_cell_m: 0.2e-3,
            air_above_m: 2.0e-3,
            side_margin_m: 2.0e-3,
            ..Settings2d::default()
        },
        settings_3d: Settings3d::with_cells(PRESET_CELL_3D_M),
        ..Default::default()
    }
}

/// 0.4 mm of FR-4 to the ground on either side.
fn stripline() -> LineConfig {
    LineConfig {
        stackup: with_loss(PcbStackup::stripline_3layer(
            0.4e-3,
            FR4_EPSILON_R,
            0.4e-3,
            FR4_EPSILON_R,
            0.035e-3,
        )),
        signal_layer_index: 2,
        trace_etch: TraceEtch::AngleDeg(70.0),
        copper_roughness_m: Some(0.0),
        settings_2d: Settings2d {
            resolution_m: 0.025e-3,
            max_cell_m: 0.3e-3,
            air_below_m: 0.3e-3,
            air_above_m: 0.3e-3,
            side_margin_m: 2.0e-3,
            ..Settings2d::default()
        },
        settings_3d: Settings3d::with_cells(PRESET_CELL_3D_M),
        ..Default::default()
    }
}

/// 0.05 mm of polyimide over ground, with a thinner film of it on the outside of both. The copper is half as thick as
/// that of the others.
fn flex() -> LineConfig {
    const COPPER_M: f64 = 0.018e-3;
    let film = |name: &str, thickness_m: f64, kind: DielectricKind| {
        let polyimide = DielectricPreset::Polyimide;
        StackupLayer::dielectric(name, polyimide.name(), thickness_m, polyimide.epsilon_r(), kind)
    };
    let mut stackup = PcbStackup {
        layers: vec![
            film("Top Cover", 0.025e-3, DielectricKind::SolderMask),
            StackupLayer::signal("Signal", COPPER_M),
            film("Core", 0.05e-3, DielectricKind::Dielectric),
            StackupLayer::plane("GND", COPPER_M),
            film("Bottom Cover", 0.025e-3, DielectricKind::SolderMask),
        ],
    };
    stackup.set_loss_tangent(Some(DielectricPreset::Polyimide.loss_tangent()));
    LineConfig {
        stackup,
        signal_layer_index: 1,
        settings_2d: Settings2d {
            resolution_m: 0.005e-3,
            max_cell_m: 0.05e-3,
            air_below_m: 0.1e-3,
            air_above_m: 0.8e-3,
            side_margin_m: 0.8e-3,
            ..Settings2d::default()
        },
        settings_3d: Settings3d::with_cells(0.01e-3),
        ..microstrip()
    }
}

/// With guards that have a via every 0.5 mm along their middle. Without vias they would float in 3D.
fn guarded(line: LineConfig, gap_m: f64) -> LineConfig {
    let vias = GuardStitchingVias { pitch_m: 0.5e-3, via_radius_m: 0.1e-3, inset_from_edge_m: 0.25e-3 };
    let guard = CoplanarGuard { gap_m, guard_width_m: Some(0.5e-3), stitching: Some(vias) };
    LineConfig { coplanar_guard: Some(guard), ..line }
}

fn broadside(mut line: LineConfig) -> LineConfig {
    line.enable_broadside().expect("a trace over ground can be made broadside");
    line
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn presets_are_found_by_name() {
        for preset in LinePreset::ALL {
            assert_eq!(LinePreset::from_name(&preset.name()), Some(preset));
            let config = LineConfig::from_preset(preset);
            config.validate().unwrap();
            // What the name says is what the line has
            let has = |word| preset.name().split('_').any(|part| part == word);
            assert_eq!(config.broadside.is_some(), has("broadside"));
            assert_eq!(config.coplanar_guard.is_some(), has("coplanar"));
            assert_eq!(config.has_pair_per_layer(), has("differential") || has("mirrored"));
            assert_eq!(config.plane_above_index().is_some(), has("stripline"));
        }
        assert_eq!(LinePreset::from_name("Microstrip Single"), None);
        assert_eq!(LinePreset::MicrostripSingle.name(), "microstrip_single");
    }
}
