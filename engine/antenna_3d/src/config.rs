//! [`AntennaConfig`]: any of the antennas in [`designs`](crate::designs), for what has to hold one without knowing which,
//! such as a page. Running and measuring don't need it.

use ec_fdtd_3d::{ContinuousScene, Mesher};

use crate::{AntennaDesign, AntennaRunSettings, InvertedFConfig, PatchConfig, SlotConfig};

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

/// `$value` for the config of the antenna, whichever it is.
macro_rules! of_each {
    ($antenna:expr, $config:ident => $value:expr) => {
        match $antenna {
            Self::Patch($config) => $value,
            Self::InvertedF($config) => $value,
            Self::Slot($config) => $value,
        }
    };
}

impl AntennaDesign for AntennaConfig {
    fn validate(&self) -> Result<(), String> {
        of_each!(self, config => config.validate())
    }

    fn build(&self) -> Result<ContinuousScene, String> {
        of_each!(self, config => config.build())
    }

    fn mesher(&self) -> Mesher {
        of_each!(self, config => config.mesher())
    }

    fn run_settings(&self) -> AntennaRunSettings {
        of_each!(self, config => config.run_settings())
    }

    fn plane_names(&self) -> [&'static str; 2] {
        of_each!(self, config => config.plane_names())
    }
}

impl AntennaConfig {
    /// The frequency that the antenna is meant for.
    pub fn target_hz(&self) -> f64 {
        of_each!(self, config => config.target_hz)
    }

    /// The resistance of the source, which S11 is relative to.
    pub fn z_ref_ohms(&self) -> f64 {
        of_each!(self, config => config.z_ref_ohms)
    }

    /// See [`PatchConfig::copper_roughness_m`].
    pub fn copper_roughness_m(&self) -> Option<f64> {
        of_each!(self, config => config.copper_roughness_m)
    }

    /// The length that sets the resonance. `None` if it can't be changed, as for a published antenna.
    pub fn length_m(&self) -> Option<f64> {
        self.clone().length_mut().copied()
    }

    pub(crate) fn length_mut(&mut self) -> Option<&mut f64> {
        of_each!(self, config => config.length_mut())
    }

    /// The part by which the whole antenna gets longer for each metre of [`Self::length_m`].
    pub(crate) fn growth_per_m(&self) -> Option<f64> {
        of_each!(self, config => config.growth_per_m())
    }

    /// Whether a run of `other` gives the same results. The target of a patch is only what they are compared with.
    pub fn gives_the_same(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Patch(a), Self::Patch(b)) => *a == PatchConfig { target_hz: a.target_hz, ..b.clone() },
            _ => self == other,
        }
    }
}
