//! Antennas made of traces on a board, simulated in 3D. Headless. There is a patch, an inverted-F with a straight or a
//! folded arm, and a slot.
//!
//! One run with a short pulse gives the match over a band of frequencies, and the far field and the efficiency at the resonance:
//!
//! ```text
//! PatchConfig     ─┐
//! InvertedFConfig ─┼─► ContinuousScene ──► Mesher ──► (DiscreteScene, MeshReport) ──► Simulation ──► AntennaResults
//! SlotConfig      ─┘
//!    designs         └────────────────────────── the same for any antenna ──────────────────────────┘
//! ```
//!
//! Each of the [`designs`] only draws its antenna, as an [`AntennaDesign`]. Running and measuring take any scene with a
//! port and a far-field box, and a few [`AntennaRunSettings`], so an antenna of your own needs no change here.
//!
//! [`simulate_antenna`] does all of it. To stop on the way, call [`AntennaDesign::build`], [`AntennaDesign::mesher`],
//! [`AntennaSimulation::from_meshed`] and [`AntennaSimulation::run_to_completion`] one after the other.
//! [`tune_antenna`] changes the length of an antenna until it resonates where it should.

mod checks;
pub mod config;
pub mod design;
pub mod designs;
pub mod report;
pub mod results;
pub mod runner;
pub mod settings;
pub mod tuning;

pub use config::AntennaConfig;
pub use design::{AntennaDesign, FAR_FIELD_LABEL, PORT_LABEL, SOURCE_LABEL};
pub use designs::{
    inverted_f::{CopperRect, InvertedFConfig, InvertedFShape, MAX_FOLDS, MeanderedArm, StraightArm},
    patch::PatchConfig,
    slot::{SlotConfig, SlotFeed, SlotMicrostrip},
};
pub use results::{AntennaFarField, AntennaPower, AntennaResults, CUT_HALF_SAMPLES, Resonance, SPHERE_N_PHI, SPHERE_N_THETA};
pub use runner::{AntennaRun, AntennaSimulation, simulate_antenna};
pub use settings::AntennaRunSettings;
pub use tuning::{AntennaParam, AntennaTarget, AntennaTuning, tune_antenna};
