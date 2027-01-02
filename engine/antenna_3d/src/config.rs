//! [`AntennaConfig`]: any of the antennas. What a run needs to know is the same for all of them.

use ec_fdtd_3d::{COPPER_SIGMA, ContinuousScene, DiscreteScene, MeshReport, Mesher};
use rf_math::{CopperSurface, max_loss_tangent};

use crate::{InvertedFConfig, PatchConfig, SlotConfig};

/// The label of the port that S11 is measured at.
pub(crate) const PORT: &str = "port1";
/// The label of the port with the source, if S11 is measured further along.
pub(crate) const SOURCE: &str = "source";
/// The label of the box that records the far field.
pub(crate) const FAR_FIELD_BOX: &str = "huygens_box";

/// An antenna with the board it is on, and how it is simulated.
#[derive(Clone, Debug, PartialEq)]
pub enum AntennaConfig {
    Patch(PatchConfig),
    InvertedF(InvertedFConfig),
    Slot(SlotConfig),
}

impl From<PatchConfig> for AntennaConfig {
    fn from(config: PatchConfig) -> Self {
        Self::Patch(config)
    }
}

impl From<InvertedFConfig> for AntennaConfig {
    fn from(config: InvertedFConfig) -> Self {
        Self::InvertedF(config)
    }
}

impl From<SlotConfig> for AntennaConfig {
    fn from(config: SlotConfig) -> Self {
        Self::Slot(config)
    }
}

impl AntennaConfig {
    /// The antenna in metres. [`AntennaSimulation`](crate::AntennaSimulation) finds what it needs by these labels:
    /// - The port that S11 is measured at: `"port1"`. It is a lumped port with its own source, or a plane on a line
    /// - The lumped port with the source, for a plane on a line: `"source"`
    /// - The far-field box: `"huygens_box"`
    pub fn build(&self) -> Result<ContinuousScene, String> {
        match self {
            Self::Patch(config) => config.build(),
            Self::InvertedF(config) => config.build(),
            Self::Slot(config) => config.build(),
        }
    }

    pub fn mesher(&self) -> Mesher {
        match self {
            Self::Patch(config) => config.mesher(),
            Self::InvertedF(config) => config.mesher(),
            Self::Slot(config) => config.mesher(),
        }
    }

    /// [`Self::build`], meshed by [`Self::mesher`].
    pub fn mesh(&self) -> Result<(ContinuousScene, DiscreteScene, MeshReport), String> {
        gpu_common::profile_scope!("AntennaConfig::mesh");
        let scene = self.build()?;
        let (discrete, report) = self.mesher().mesh(&scene)?;
        Ok((scene, discrete, report))
    }

    /// The frequency that the antenna is meant for.
    pub fn target_hz(&self) -> f64 {
        match self {
            Self::Patch(config) => config.target_hz,
            Self::InvertedF(config) => config.target_hz,
            Self::Slot(config) => config.target_hz,
        }
    }

    /// Whether a run of `other` gives the same results. The target of a patch is only what they are compared with.
    pub fn gives_the_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Patch(a), Self::Patch(b)) => *a == PatchConfig { target_hz: a.target_hz, ..b.clone() },
            _ => self == other,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Patch(config) => config.validate(),
            Self::InvertedF(config) => config.validate(),
            Self::Slot(config) => config.validate(),
        }
    }

    /// Where it should resonate: by a formula for a patch, and the frequency it is meant for otherwise.
    pub fn expected_resonance_hz(&self) -> f64 {
        match self {
            Self::Patch(config) => config.estimated_resonance_hz(),
            Self::InvertedF(config) => config.target_hz,
            Self::Slot(config) => config.target_hz,
        }
    }

    /// Where its resonance is looked for. The formula of a patch is good enough to leave out its other modes, such as the
    /// ones across its width, which can be matched better.
    pub fn resonance_range_hz(&self) -> (f64, f64) {
        match self {
            Self::Patch(config) => {
                let estimate = config.estimated_resonance_hz();
                (0.8 * estimate, 1.2 * estimate)
            }
            Self::InvertedF(_) | Self::Slot(_) => self.band_hz(),
        }
    }

    /// The frequencies S11 is given for.
    pub fn band_hz(&self) -> (f64, f64) {
        match self {
            Self::Patch(config) => config.band_hz(),
            Self::InvertedF(config) => config.band_hz(),
            Self::Slot(config) => config.band_hz(),
        }
    }

    /// The highest frequency that the pulse and the mesh are made for.
    pub fn f_max_hz(&self) -> f64 {
        match self {
            Self::Patch(config) => config.f_max_hz,
            Self::InvertedF(config) => config.f_max_hz,
            Self::Slot(config) => config.f_max_hz,
        }
    }

    /// What S11 is relative to.
    pub fn z_ref_ohms(&self) -> f64 {
        match self {
            Self::Patch(config) => config.z_ref_ohms,
            Self::InvertedF(config) => config.z_ref_ohms,
            Self::Slot(config) => config.z_ref_ohms,
        }
    }

    /// See [`PatchConfig::copper_roughness_m`].
    pub fn copper_roughness_m(&self) -> Option<f64> {
        match self {
            Self::Patch(config) => config.copper_roughness_m,
            Self::InvertedF(config) => config.copper_roughness_m,
            Self::Slot(config) => config.copper_roughness_m,
        }
    }

    /// The simulated time that a run covers.
    pub fn run_duration_s(&self) -> f64 {
        match self {
            Self::Patch(config) => config.run_duration_s,
            Self::InvertedF(config) => config.run_duration_s,
            Self::Slot(config) => config.run_duration_s,
        }
    }

    /// The middle of the port, halfway up the board.
    pub fn port_center_m(&self) -> [f64; 3] {
        match self {
            Self::Patch(config) => config.port_center_m(),
            Self::InvertedF(config) => config.port_center_m(),
            Self::Slot(config) => config.port_center_m(),
        }
    }
}

/// An error that names the first of `values` that isn't a positive number.
pub(crate) fn all_positive(values: &[(&str, f64)]) -> Result<(), String> {
    match values.iter().find(|(_, v)| !v.is_finite() || *v <= 0.0) {
        Some((name, v)) => Err(format!("{name} must be more than 0 (it is {v})")),
        None => Ok(()),
    }
}

/// Whether the board can be of a material like this.
pub(crate) fn valid_board(epsilon_r: f64, loss_tangent: f64) -> Result<(), String> {
    if !epsilon_r.is_finite() || epsilon_r < 1.0 {
        return Err("The permittivity must be 1 or more".to_owned());
    }
    if !loss_tangent.is_finite() || loss_tangent < 0.0 {
        return Err("The loss tangent must not be negative".to_owned());
    }
    let max = max_loss_tangent(epsilon_r);
    if loss_tangent > max {
        return Err(format!("No material with this permittivity has a loss tangent above {max:.3}"));
    }
    Ok(())
}

/// The surface of copper with this roughness, if it has a loss.
pub(crate) fn copper_surface(roughness_m: Option<f64>) -> Result<Option<CopperSurface>, String> {
    let Some(roughness_m) = roughness_m else { return Ok(None) };
    if !(0.0..=CopperSurface::MAX_ROUGHNESS_M).contains(&roughness_m) {
        return Err(format!("The roughness of the copper must be 0 to {:.0} µm", 1e6 * CopperSurface::MAX_ROUGHNESS_M));
    }
    Ok(Some(CopperSurface { conductivity_s_m: f64::from(COPPER_SIGMA), roughness_m }))
}

/// `count` frequencies from `lowest` to `highest`.
pub(crate) fn evenly_spaced(lowest: f64, highest: f64, count: usize) -> Vec<f64> {
    let step = (highest - lowest) / (count - 1) as f64;
    (0..count).map(|k| lowest + step * k as f64).collect()
}
