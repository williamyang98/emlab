//! Materials for [`ContinuousScene`](super::ContinuousScene) shapes.

use rf_math::max_loss_tangent;

use crate::{
    error::{FdtdError, FdtdResult},
    grid::{AIR_EPSILON_R, COPPER_SIGMA, FR4_EPSILON_R, VACUUM_MU_R},
};

/// Index into a [`ContinuousScene`](super::ContinuousScene)'s material palette. The scene
/// assigns these when shapes are added; `MaterialId::AIR` (`0`) is the background medium.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MaterialId(pub u16);

impl MaterialId {
    pub const AIR: Self = Self(0);

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Physical electromagnetic properties of a material.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaterialKind {
    /// Homogeneous dielectric or lossy conductor (`epsilon_r > 0`, `sigma_k >= 0`, `mu_r > 0`).
    Dielectric {
        epsilon_r: f32,
        sigma_k: f32,
        mu_r: f32,
        /// Of the dielectric, at 10 GHz as `epsilon_r` ([`rf_math::dielectric`]). Unlike a conductivity it doesn't
        /// conduct at low frequencies. 0 for none.
        loss_tangent: f32,
    },
    /// Perfect Electric Conductor (zero-thickness `PecSheet` when paired with `Shape::Sheet`,
    /// or volumetric PEC edge constraints when paired with 3D primitives).
    Pec,
}

impl MaterialKind {
    pub fn validate(&self) -> FdtdResult<()> {
        match *self {
            Self::Dielectric {
                epsilon_r,
                sigma_k,
                mu_r,
                loss_tangent,
            } => {
                if !epsilon_r.is_finite() || epsilon_r <= 0.0 {
                    return Err(FdtdError::InvalidMaterial(format!(
                        "epsilon_r must be finite and > 0 (got {epsilon_r})"
                    )));
                }
                if !sigma_k.is_finite() || sigma_k < 0.0 {
                    return Err(FdtdError::InvalidMaterial(format!(
                        "sigma_k must be finite and >= 0 (got {sigma_k})"
                    )));
                }
                if !mu_r.is_finite() || mu_r <= 0.0 {
                    return Err(FdtdError::InvalidMaterial(format!(
                        "mu_r must be finite and > 0 (got {mu_r})"
                    )));
                }
                validate_loss_tangent(epsilon_r, loss_tangent)
            }
            Self::Pec => Ok(()),
        }
    }

    /// Refractive index `sqrt(epsilon_r * mu_r)` used to compute local wavelength sizing.
    pub fn refractive_index(&self) -> f64 {
        match *self {
            Self::Dielectric {
                epsilon_r, mu_r, ..
            } => ((epsilon_r as f64) * (mu_r as f64)).sqrt().max(1.0),
            Self::Pec => 1.0,
        }
    }
}

/// More loss than [`max_loss_tangent`] would need a shorter time step.
pub(crate) fn validate_loss_tangent(epsilon_r: f32, loss_tangent: f32) -> FdtdResult<()> {
    let max = max_loss_tangent(epsilon_r.into());
    // Up to rounding, as in a cell with several materials
    if loss_tangent == 0.0 || (loss_tangent > 0.0 && f64::from(loss_tangent) <= max * (1.0 + 1e-5)) {
        return Ok(());
    }
    Err(FdtdError::InvalidMaterial(format!(
        "loss_tangent must be from 0 to {max:.3} with epsilon_r {epsilon_r} (got {loss_tangent})"
    )))
}

/// Visual appearance metadata carried through to the GPU CSG and Yee-DDA shaders.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MaterialVisual {
    /// Linear RGBA color (`a < 1.0` renders translucent in the DDA shader).
    pub color: [f32; 4],
    /// Metallic sheen factor in `[0.0, 1.0]`.
    pub metallic: f32,
    /// Whether this material is drawn in geometry visualisations (false for background air).
    pub visible: bool,
}

impl MaterialVisual {
    pub const fn new(color: [f32; 4], metallic: f32, visible: bool) -> Self {
        Self {
            color,
            metallic,
            visible,
        }
    }
}

/// Named material combining EM physics parameters and visualisation appearance.
#[derive(Clone, Debug, PartialEq)]
pub struct Material {
    pub name: String,
    pub kind: MaterialKind,
    pub visual: MaterialVisual,
}

impl Material {
    pub fn air() -> Self {
        Self {
            name: "Air".to_owned(),
            kind: MaterialKind::Dielectric {
                epsilon_r: AIR_EPSILON_R,
                sigma_k: 0.0,
                mu_r: VACUUM_MU_R,
                loss_tangent: 0.0,
            },
            visual: MaterialVisual::new([0.0, 0.0, 0.0, 0.0], 0.0, false),
        }
    }

    pub fn dielectric(
        name: impl Into<String>,
        epsilon_r: f32,
        sigma_k: f32,
        mu_r: f32,
        color: [f32; 4],
    ) -> Self {
        Self {
            name: name.into(),
            kind: MaterialKind::Dielectric {
                epsilon_r,
                sigma_k,
                mu_r,
                loss_tangent: 0.0,
            },
            visual: MaterialVisual::new(color, 0.0, true),
        }
    }

    /// Of a dielectric. A perfect conductor has none.
    pub fn with_loss_tangent(mut self, value: f32) -> Self {
        if let MaterialKind::Dielectric { loss_tangent, .. } = &mut self.kind {
            *loss_tangent = value;
        }
        self
    }

    pub fn fr4() -> Self {
        Self::dielectric(
            "FR-4",
            FR4_EPSILON_R,
            0.0,
            VACUUM_MU_R,
            [0.16, 0.45, 0.24, 0.45],
        )
    }

    pub fn rogers_ro4350b() -> Self {
        Self::dielectric(
            "Rogers RO4350B",
            3.48,
            0.0,
            VACUUM_MU_R,
            [0.82, 0.78, 0.65, 0.45],
        )
    }

    pub fn copper() -> Self {
        Self {
            name: "Copper".to_owned(),
            kind: MaterialKind::Dielectric {
                epsilon_r: AIR_EPSILON_R,
                sigma_k: COPPER_SIGMA,
                mu_r: VACUUM_MU_R,
                loss_tangent: 0.0,
            },
            visual: MaterialVisual::new([0.85, 0.50, 0.22, 1.0], 0.9, true),
        }
    }

    pub fn pec() -> Self {
        Self {
            name: "PEC".to_owned(),
            kind: MaterialKind::Pec,
            visual: MaterialVisual::new([0.90, 0.62, 0.25, 1.0], 1.0, true),
        }
    }

    pub fn validate(&self) -> FdtdResult<()> {
        self.kind.validate()?;
        if !self.visual.metallic.is_finite() || self.visual.color.iter().any(|c| !c.is_finite()) {
            return Err(FdtdError::InvalidMaterial(format!(
                "Material '{}' has non-finite visual parameters",
                self.name
            )));
        }
        Ok(())
    }
}
