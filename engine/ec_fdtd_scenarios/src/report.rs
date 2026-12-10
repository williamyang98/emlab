//! Structured evaluation reports (setup info, typed pass/fail metrics, and 2D plot series)
//! shared by headless `cargo test` verification and the live workbench UI.
//!
//! The types live in [`sim_report`] so the UI can draw them without depending on this crate.

pub use sim_report::*;
