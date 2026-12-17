//! [`LinePreset`]: the common structures on a typical FR-4 board, ready to solve.

use pcb_stackup::PcbStackup;

use crate::{
    CoplanarGuard2d, SignalTopology2d, TraceEtch, TransmissionLine2dConfig, config::FR4_EPSILON_R,
};

/// A common structure, with every side etched to 70°. Microstrips lie under solder mask.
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
}

impl LinePreset {
    pub const ALL: [Self; 16] = [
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

impl TransmissionLine2dConfig {
    pub fn from_preset(preset: LinePreset) -> Self {
        use LinePreset as P;

        let single = |width_m| SignalTopology2d::SingleEnded { width_m };
        let pair = |width_m| SignalTopology2d::DifferentialPair { width_m, gap_m: 0.2e-3 };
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
        };
        Self { label: preset.label().to_owned(), topology, ..board }
    }

    /// Every [`LinePreset`], in the order of [`LinePreset::ALL`].
    pub fn presets() -> Vec<Self> {
        LinePreset::ALL.into_iter().map(Self::from_preset).collect()
    }
}

/// 0.2 mm of FR-4 over ground, under solder mask.
fn microstrip() -> TransmissionLine2dConfig {
    TransmissionLine2dConfig {
        stackup: PcbStackup::microstrip_2layer(
            0.2e-3,
            FR4_EPSILON_R,
            0.035e-3,
            Some((0.025e-3, 3.5)),
        ),
        signal_layer_index: 1,
        trace_etch: TraceEtch::AngleDeg(70.0),
        resolution_m: 0.015e-3,
        max_cell_m: 0.2e-3,
        air_above_m: 2.0e-3,
        side_margin_m: 2.0e-3,
        ..Default::default()
    }
}

/// 0.4 mm of FR-4 to the ground on either side.
fn stripline() -> TransmissionLine2dConfig {
    TransmissionLine2dConfig {
        stackup: PcbStackup::stripline_3layer(
            0.4e-3,
            FR4_EPSILON_R,
            0.4e-3,
            FR4_EPSILON_R,
            0.035e-3,
        ),
        signal_layer_index: 2,
        trace_etch: TraceEtch::AngleDeg(70.0),
        resolution_m: 0.025e-3,
        max_cell_m: 0.3e-3,
        air_below_m: 0.3e-3,
        air_above_m: 0.3e-3,
        side_margin_m: 2.0e-3,
        ..Default::default()
    }
}

fn guarded(line: TransmissionLine2dConfig, gap_m: f64) -> TransmissionLine2dConfig {
    let guard = CoplanarGuard2d { gap_m, guard_width_m: Some(0.5e-3) };
    TransmissionLine2dConfig { coplanar_guard: Some(guard), ..line }
}

fn broadside(mut line: TransmissionLine2dConfig) -> TransmissionLine2dConfig {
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
            let config = TransmissionLine2dConfig::from_preset(preset);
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
