//! Materials the scenarios share.

use ec_fdtd_3d::Material;

/// A conductor of finite conductivity (volumetric copper-like metal).
pub fn conductor(sigma: f32) -> Material {
    Material::dielectric("Conductor", 1.0, sigma, 1.0, [0.85, 0.55, 0.2, 1.0])
}

/// A lossless substrate of relative permittivity `epsilon_r`.
pub fn substrate(epsilon_r: f32) -> Material {
    Material::dielectric("Substrate", epsilon_r, 0.0, 1.0, [0.16, 0.45, 0.24, 0.45])
}
