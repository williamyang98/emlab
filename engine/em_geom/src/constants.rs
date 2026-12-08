//! Physical constants and reference material values shared by every solver adapter.
//!
//! These are defined here (rather than imported from a solver crate) so the geometry core stays
//! independent of any particular solver. Adapters that keep their own copies must assert they
//! match (see `ec_fdtd_geom`'s `constants_match_ec_fdtd_3d` test).

/// Speed of light in vacuum (m/s).
pub const C0: f64 = 299_792_458.0;

/// Relative permittivity of air / vacuum.
pub const AIR_EPSILON_R: f32 = 1.0;

/// Relative permeability of vacuum.
pub const VACUUM_MU_R: f32 = 1.0;

/// Nominal relative permittivity of FR-4 laminate.
pub const FR4_EPSILON_R: f32 = 4.4;

/// Electrical conductivity of annealed copper (S/m).
pub const COPPER_SIGMA: f32 = 5.8e7;
