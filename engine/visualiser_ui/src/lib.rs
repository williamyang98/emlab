//! The workbench UI and 3D scene, on `egui` + `egui-wgpu` + `egui_plot`. Platform-agnostic: no
//! `winit`, `eframe` or `ec_fdtd_scenarios`.
//!
//! # The workbench
//!
//! `VisualiserUi` is the shell: standardised `[<Page Tabs>, Workbench, Profiler]` tabs, with
//! Geometry, Layers and Setup docks around the 3D scene in `Workbench`. What it shows comes from
//! two traits in `driver`: `SimSource` (fields, status, stepping, overlay, report and the scene
//! geometry) and `WorkbenchPage` (a page's own views, tabs, menus and toolbar). `PulsedDriver`
//! (`pulsed_driver`) is the `SimSource` behind the pages that run a `PulsedRun` design.
//!
//! # The 3D scene
//!
//! `SceneComposer` stacks `FieldRenderShader` layers over a shared depth buffer: `VolumeLayer`,
//! `Slice3DLayer`, `Lobe3DLayer`, `OverlayLayer`, `CsgGeomLayer` (the declared
//! `ContinuousScene`, rasterized with analytical CSG clipping), `YeeGridLayer` (the meshed grid, optionally coloured per
//! cell) and `GizmoLayer`. A `WorldFrame` (`frame`) places them in cells or in metres along the
//! graded grid lines, so fields, geometry and mesh line up; `Camera3D` / `PhysicalView` is the
//! one camera they share. `scene_pack` packs the CSG and Yee-grid buffers (@pitfall(PIT-003)).
//!
//! # The geometry inspector
//!
//! `GeometryInspector` explains a page's `SceneGeometry` (from `SimSource::scene_geometry`):
//! click to select by scene id, solo / focus / opacity per shape, gizmos, grading rulers, PML
//! outlines, mesh colour modes, cutaways, the selection's `MeshReport` trace, the hovered cell,
//! and the equivalent circuit's R, C and L read back from a bake.
//!
//! Also here: `SceneViewport`, polar plots (drawing `sim_report` data),
//! `SceneOverlay` and the theme. All visualisation shaders live in `shaders/*.wgsl`, each with a
//! binding in `src/shaders/`.

pub mod app;
pub mod camera;
pub mod driver;
pub mod geometry_inspector;
pub mod gizmos;
pub mod frame;
pub mod layers;
pub mod overlays;
pub mod plot_panel;
pub mod probe_readback;
pub mod profiler_panel;
pub mod pulsed_driver;
pub mod scene_pack;
pub mod scene_viewport;
pub mod shaders;
pub mod smith_chart;
pub mod kept_state;
pub mod solver_report;
pub mod ui;
pub mod viewport_3d;
#[cfg(all(feature = "tests", not(target_arch = "wasm32")))]
pub mod kittest;

/// Report data drawn by the workbench: metrics, info rows, plots and radiation patterns.
pub use sim_report as report;
