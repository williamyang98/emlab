pub mod app;
pub mod camera;
pub mod driver;
pub mod geometry_inspector;
pub mod gizmos;
pub mod ec_fdtd_3d_viewer;
pub mod frame;
pub mod layers;
pub mod lobe_viewer;
pub mod overlays;
pub mod plot_panel;
pub mod running_driver;
pub mod scene_pack;
pub mod scene_viewport;
pub mod shaders;
pub mod ui;
pub mod volume_viewer;

/// Report data drawn by the workbench: metrics, info rows, plots and radiation patterns.
pub use sim_report as report;
