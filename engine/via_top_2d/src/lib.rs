//! Cartesian 2D top cross-section quasi-TEM solver for single-ended and differential PCB vias
//! (infinitely long barrels extruded along $z$).
//!
//! Pipeline:
//! ```text
//! ViaTop2dConfig ──► ContinuousScene2d (Cartesian) ──► Mesher2d ──► DiscreteScene2d ──► Solve2d ──► TemResults2d
//! ```

pub mod config;
#[cfg(feature = "ui")]
pub mod page;
pub mod runner;
pub mod search;

pub use config::{
    GroundReturn2d, StitchingCage2d, ViaTop2dConfig, ViaTopAnalytics2d, ViaTopTopology,
};
#[cfg(feature = "ui")]
pub use page::ViaTop2dPage;
pub use electrostatic_2d::TemResults2d;
pub use runner::run_sync;
pub use search::{
    DomainSpace, Monotonicity, SearchStatus, ViaTopAnalyticalSolve, ViaTopSearchParam,
    ViaTopSearchPoint, ViaTopSearchSpec, ViaTopSearchTarget, WeightedBinarySearch,
    build_via_top_search, parametric_search_sync, solve_analytical_via_top,
};
