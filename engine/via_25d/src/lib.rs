//! Fast 2.5D hybrid electrostatic + cascaded ABCD solver for PCB vias.
//!
//! Shares [`via_design::ViaConfig`], [`via_design::ViaPreset`], and [`via_design::TdrResult`] /
//! [`via_design::SParamResult`] with `via_3d`, combining:
//! - 2D feed line cross-sections (`via_design::feed2d`),
//! - Cartesian `(x, y)` Top Core & Antipad electrostatic slices,
//! - Cylindrical `(r, z)` axisymmetric Side electrostatic slice with per-layer excess capacitance
//!   de-embedding,
//! - 2-port ABCD microwave cascade (including open-ended stubs) + synthetic Gaussian-pulse TDR.

pub mod cascade;
pub mod config;
pub mod results;
pub mod runner;
pub mod slices;

pub use cascade::{Abcd, CascadeElement, FeedSegment, StubCascade, ViaNetworkModel};
pub use config::Via25dConfig;
pub use results::{SolvedSlice2d, Via25dResults};
pub use runner::run_sync;
pub use via_design::{
    PortVoltages, SParamResult, TdrResult, ViaConfig, ViaImpedanceResult, ViaPreset, s11_limit_ghz,
};
