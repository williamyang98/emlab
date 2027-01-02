//! Antennas made of traces on a board, simulated in 3D. Headless, and so far only a patch.
//!
//! One run with a short pulse gives the match over a band of frequencies and the far field at the resonance:
//!
//! ```text
//! PatchConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► AntennaResults
//! ```
//!
//! [`simulate_antenna`] does all of it. To stop on the way, call [`PatchConfig::build`], [`PatchConfig::mesher`],
//! [`AntennaSimulation::from_meshed`] and [`AntennaSimulation::run_to_completion`] one after the other.

pub mod patch;
pub mod results;
pub mod runner;

pub use patch::PatchConfig;
pub use results::{AntennaFarField, AntennaResults, CUT_HALF_SAMPLES, Resonance, SPHERE_N_PHI, SPHERE_N_THETA};
pub use runner::{AntennaRun, AntennaSimulation, simulate_antenna};
