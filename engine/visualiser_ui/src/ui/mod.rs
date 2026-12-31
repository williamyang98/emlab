//! Shared, stateless workbench widgets.
//!
//! Each component is a free function taking `(ui, props, &mut small_state)`: it reads the data
//! it is given, edits only the small piece of UI state handed to it, and owns no simulation.
//! Changes to state the workbench shell owns are pushed as [`Action`]s instead.
//! Drivers and pages compose these instead of hand-rolling their own badges, tables and plot
//! strips, so every workbench page looks and behaves the same.

pub mod actions;
pub mod cells;
pub mod chrome;
pub mod comparison;
pub mod describe;
pub mod dock;
pub mod gallery;
pub mod info;
pub mod layer_table;
pub mod material;
pub mod mesher_form;
pub mod metrics;
pub mod panels;
pub mod plots;
pub mod preset_picker;
pub mod search;
pub mod settings;
pub mod shell;
pub mod sketch;
pub mod spotlight;
pub mod standard_tabs;
pub mod theme;
pub mod toast;
pub mod view_bar;

pub use actions::{Action, Actions};
pub use chrome::{
    chip, list_row, page_tabs, page_tabs_sides, section_header, tab, tone_chip,
    toolbar_group,
};
pub use comparison::{ComparedColumn, ComparedRow, comparison_table};
pub use describe::describe_view;
pub use dock::{Dock, DockLayout, TabId, TabSpec, ViewId, ViewSpec, dock_label, is_all_center};
pub use gallery::StyleGallery;
pub use info::{data_table, info_grid, sim_setup_grid};
pub use material::{checkbox, filled_button, icon_button, tone_button};
pub use mesher_form::{Mesher3dFields, mesher_3d_form};
pub use metrics::{MetricRow, metrics_table, overall_badge};
pub use panels::{
    Split, foldable_panel, folded_panel, main_area, padded, panel, panel_body, numbers_button, panel_stack,
    pinned_panel, title_bar,
};
pub use plots::{
    PlotItem, cartesian_plot, cartesian_plot_in_colors, cartesian_plot_with, copy_data_button, plot_tabs, plot_view,
    tab_strip,
};
pub use preset_picker::PresetPicker;
pub use pcb_stackup::LengthUnit;
pub use search::{SearchQuery, search_box};
pub use settings::{
    FIELD_WIDTH, LengthSetting, SettingGrid, number_row, setting_row, with_dirty_outline, with_tone_outline,
};
pub use shell::{CalculateAction, calculate_button, camera_bar, cancel_button, playback_bar, run_progress_bar};
pub use spotlight::Spotlight;
pub use standard_tabs::{has_metrics, metrics_tab, plots_tab, tables_tab};
pub use theme::{
    AccentSlider, MaterialIcon, Palette, Tone, ViewportPalette, icon_text, icons, legible,
    progress_bar, series, slider, theme_picker, bold_label, tone_label, tone_text, viridis, with_alpha,
};
pub use toast::Toast;
pub use view_bar::{OtherParts, PartView, ViewBar, ViewTab, shrink_to_fit};
