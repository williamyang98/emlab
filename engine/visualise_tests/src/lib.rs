//! Visual validation test workbench (`visualise_tests`) complementing headless
//! `cargo test -p ec_fdtd_scenarios`.
//!
//! Built on top of [`visualiser_ui`]'s reusable 3D/2D `egui` + `wgpu` widgets.

pub mod eframe_app;
pub mod scenario_ui;
