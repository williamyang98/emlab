//! [`Via25dConfig`]: configuration for the fast 2.5D hybrid electrostatic + cascaded ABCD via
//! solver, wrapping [`via_design::ViaConfig`] with 2D meshing settings.

use rf_math::max_loss_tangent;
use serde::{Deserialize, Serialize};
use via_design::{ViaConfig, ViaPreset};

/// Complete descriptor for a 2.5D via solve: a [`ViaConfig`] geometry plus 2D electrostatic
/// meshing parameters for the top and side cross-section slices.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Via25dConfig {
    /// Physical PCB via geometry, stackup, feeds, return vias, and frequency band (`f_max_hz`).
    pub via: ViaConfig,
    /// Fine cell size around signal barrels, pads, antipads, and return vias (metres).
    pub resolution_2d_m: f64,
    /// Maximum outer cell size in stretched 2D regions (metres).
    pub max_cell_2d_m: f64,
    /// Adjacent cell geometric grading ratio (`>= 1.0`).
    pub max_ratio_2d: f64,
}

impl Default for Via25dConfig {
    fn default() -> Self {
        Self::from_preset(ViaPreset::FourLayer)
    }
}

impl Via25dConfig {
    pub const DEFAULT_RESOLUTION_2D_M: f64 = 0.025e-3;
    pub const DEFAULT_MAX_CELL_2D_M: f64 = 0.25e-3;
    pub const DEFAULT_MAX_RATIO_2D: f64 = 1.25;

    pub fn from_via(via: ViaConfig) -> Self {
        Self {
            via,
            resolution_2d_m: Self::DEFAULT_RESOLUTION_2D_M,
            max_cell_2d_m: Self::DEFAULT_MAX_CELL_2D_M,
            max_ratio_2d: Self::DEFAULT_MAX_RATIO_2D,
        }
    }

    pub fn from_preset(preset: ViaPreset) -> Self {
        Self::from_via(ViaConfig::from_preset(preset))
    }

    pub fn presets() -> Vec<(&'static str, Self)> {
        ViaPreset::ALL
            .into_iter()
            .map(|p| (p.label(), Self::from_preset(p)))
            .collect()
    }

    pub fn validate(&self) -> Result<(), String> {
        self.via.validate()?;
        for layer in &self.via.stackup.layers {
            let (er, tan) = (layer.epsilon_r().map_or(1.0, f64::from), layer.loss_tangent().map_or(0.0, f64::from));
            let max = max_loss_tangent(er);
            if tan > max {
                return Err(format!("the loss tangent of '{}' is {tan}, but at most {max:.3} fits its εr", layer.name));
            }
        }
        if !self.resolution_2d_m.is_finite() || self.resolution_2d_m <= 0.0 {
            return Err("resolution_2d_m must be finite and positive".to_owned());
        }
        if !self.max_cell_2d_m.is_finite() || self.max_cell_2d_m < self.resolution_2d_m {
            return Err("max_cell_2d_m must be >= resolution_2d_m".to_owned());
        }
        if !self.max_ratio_2d.is_finite() || self.max_ratio_2d < 1.0 {
            return Err("max_ratio_2d must be >= 1.0".to_owned());
        }
        Ok(())
    }
}
