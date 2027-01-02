//! Antennas made of traces on a board, simulated in 3D. Headless. There is a patch, an inverted-F with a straight or a
//! folded arm, and a slot.
//!
//! One run with a short pulse gives the match over a band of frequencies, and the far field and the efficiency at the resonance:
//!
//! ```text
//! AntennaConfig ──► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► AntennaResults
//! ```
//!
//! [`simulate_antenna`] does all of it. To stop on the way, call [`AntennaConfig::build`], [`AntennaConfig::mesher`],
//! [`AntennaSimulation::from_meshed`] and [`AntennaSimulation::run_to_completion`] one after the other.
//! [`tune_antenna`] changes the length of an antenna until it resonates where it should.

pub mod config;
pub mod inverted_f;
pub mod patch;
pub mod report;
pub mod results;
pub mod runner;
pub mod slot;
pub mod tuning;

pub use config::AntennaConfig;
pub use inverted_f::{CopperRect, InvertedFConfig, InvertedFShape, MAX_FOLDS, MeanderedArm, StraightArm};
pub use patch::PatchConfig;
pub use results::{AntennaFarField, AntennaPower, AntennaResults, CUT_HALF_SAMPLES, Resonance, SPHERE_N_PHI, SPHERE_N_THETA};
pub use runner::{AntennaRun, AntennaSimulation, simulate_antenna};
pub use slot::{SlotConfig, SlotFeed, SlotMicrostrip};
pub use tuning::{AntennaParam, AntennaTarget, AntennaTuning, tune_antenna};
