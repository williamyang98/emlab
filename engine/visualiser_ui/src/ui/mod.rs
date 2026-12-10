//! Shared, stateless workbench widgets.
//!
//! Each component is a free function taking `(ui, props, &mut small_state)`: it reads the data
//! it is given, edits only the small piece of UI state handed to it, and owns no simulation.
//! Changes to state the workbench shell owns are pushed as [`Action`]s instead.
//! Drivers and pages compose these instead of hand-rolling their own badges, tables and plot
//! strips, so every workbench page looks and behaves the same.

pub mod actions;
pub mod info;
pub mod metrics;
pub mod overlay_controls;
pub mod plots;
pub mod shell;
pub mod theme;

pub use actions::{Action, Actions, Panel};
pub use info::{info_grid, sim_setup_grid};
pub use metrics::{MetricRow, metrics_table, overall_badge};
pub use overlay_controls::{overlay_inspector, overlay_menu};
pub use plots::{PlotItem, cartesian_plot, plot_tabs, plot_view, tab_strip};
pub use shell::{playback_bar, view_switcher};
pub use theme::{Tone, tone_button, tone_label, tone_text};
