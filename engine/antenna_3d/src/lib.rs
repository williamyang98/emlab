//! Antennas made of traces on a board, simulated in 3D. Headless. There is a patch, an inverted-F and a slot.
//!
//! One run with a short pulse gives the match over a band of frequencies and the far field at the resonance:
//!
//! ```text
//! AntennaConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► AntennaResults
//! ```
//!
//! [`simulate_antenna`] does all of it. To stop on the way, call [`AntennaConfig::build`], [`AntennaConfig::mesher`],
//! [`AntennaSimulation::from_meshed`] and [`AntennaSimulation::run_to_completion`] one after the other.

pub mod config;
pub mod inverted_f;
pub mod patch;
pub mod report;
pub mod results;
pub mod runner;
pub mod slot;

pub use config::AntennaConfig;
pub use inverted_f::{CopperRect, InvertedFConfig, InvertedFShape, StraightArm};
pub use patch::PatchConfig;
pub use results::{AntennaFarField, AntennaResults, CUT_HALF_SAMPLES, Resonance, SPHERE_N_PHI, SPHERE_N_THETA};
pub use runner::{AntennaRun, AntennaSimulation, simulate_antenna};
pub use slot::{SlotConfig, SlotFeed, SlotMicrostrip};
