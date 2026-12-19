//! Shared, stateless workbench widgets.
//!
//! Each component is a free function taking `(ui, props, &mut small_state)`: it reads the data
//! it is given, edits only the small piece of UI state handed to it, and owns no simulation.
//! Changes to state the workbench shell owns are pushed as [`Action`]s instead.
//! Drivers and pages compose these instead of hand-rolling their own badges, tables and plot
//! strips, so every workbench page looks and behaves the same.

pub mod actions;
pub mod chrome;
pub mod dock;
pub mod gallery;
pub mod info;
pub mod material;
pub mod mesher_form;
pub mod metrics;
pub mod plots;
pub mod preset_picker;
pub mod settings;
pub mod shell;
pub mod standard_tabs;
pub mod theme;

pub use actions::{Action, Actions};
pub use chrome::{
    card, chip, list_row, section_header, tab, tab_bar, tab_bar_sides, tone_chip, toolbar_group,
};
pub use dock::{Dock, DockLayout, TabId, TabSpec, ViewId, ViewSpec, dock_label};
pub use gallery::StyleGallery;
pub use info::{data_table, info_grid, sim_setup_grid};
pub use material::{checkbox, filled_button, icon_button, tone_button};
pub use mesher_form::{Mesher3dFields, mesher_3d_form};
pub use metrics::{MetricRow, metrics_table, overall_badge};
pub use crate::overlays::render_overlays_widget as overlay_inspector;
pub use plots::{PlotItem, cartesian_plot, plot_tabs, plot_view, tab_strip};
pub use preset_picker::PresetPicker;
pub use pcb_stackup::LengthUnit;
pub use settings::{LengthSetting, foldable_card, setting_row, with_dirty_outline};
pub use shell::{CalculateAction, calculate_button, camera_bar, cancel_button, playback_bar, run_progress_bar};
pub use standard_tabs::{has_metrics, metrics_tab, plots_tab, setup_tab, tables_tab};
pub use theme::{
    AccentSlider, MaterialIcon, Palette, Tone, ViewportPalette, icon_text, icons, legible,
    progress_bar, series, slider, theme_picker, bold_label, tone_label, tone_text, with_alpha,
};
