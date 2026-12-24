use serde::{Deserialize, Serialize};

use crate::ElectrostaticError;

/// Index into a [`ContinuousScene2d`](super::ContinuousScene2d)'s dielectric material palette.
/// Entry `0` (`MaterialId::AIR`) is always the background free-space medium ($\varepsilon_r = 1$).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct MaterialId(pub u16);

impl MaterialId {
    pub const AIR: Self = Self(0);

    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Visual appearance metadata for 2D cross-section rendering.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct MaterialVisual {
    pub color: [f32; 4],
    pub visible: bool,
}

impl MaterialVisual {
    pub const fn new(color: [f32; 4], visible: bool) -> Self {
        Self { color, visible }
    }
}

/// Named dielectric material for [`ContinuousScene2d`](super::ContinuousScene2d).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Material2d {
    pub name: String,
    pub epsilon_r: f64,
    pub visual: MaterialVisual,
}

impl Material2d {
    pub fn air() -> Self {
        Self {
            name: "Air".to_owned(),
            epsilon_r: 1.0,
            visual: MaterialVisual::new([0.0, 0.0, 0.0, 0.0], false),
        }
    }

    pub fn dielectric(name: impl Into<String>, epsilon_r: f64, color: [f32; 4]) -> Self {
        Self {
            name: name.into(),
            epsilon_r,
            visual: MaterialVisual::new(color, true),
        }
    }

    pub fn fr4() -> Self {
        Self::dielectric("FR-4", 4.4, [0.16, 0.45, 0.24, 0.65])
    }

    pub fn rogers_ro4350b() -> Self {
        Self::dielectric("Rogers RO4350B", 3.48, [0.82, 0.78, 0.65, 0.65])
    }

    pub fn soldermask() -> Self {
        Self::dielectric("Soldermask", 3.5, [0.10, 0.55, 0.22, 0.55])
    }

    pub fn validate(&self) -> Result<(), ElectrostaticError> {
        if !self.epsilon_r.is_finite() || self.epsilon_r <= 0.0 {
            return Err(ElectrostaticError::InvalidScene(format!(
                "material '{}' has invalid epsilon_r ({})",
                self.name, self.epsilon_r
            )));
        }
        if self.visual.color.iter().any(|c| !c.is_finite()) {
            return Err(ElectrostaticError::InvalidScene(format!(
                "material '{}' has non-finite color",
                self.name
            )));
        }
        Ok(())
    }
}
