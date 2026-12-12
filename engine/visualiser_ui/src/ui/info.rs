//! Key/value info grids, including the standard simulation setup summary.

use egui::{AsIdSalt, Ui};

use crate::overlays::{SceneOverlay, format_length_si, format_time_si};

/// Striped two-column grid of `label | value` rows, values in monospace.
pub fn info_grid<L: AsRef<str>, V: AsRef<str>>(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    rows: impl IntoIterator<Item = (L, V)>,
) {
    egui::Grid::new(id_salt)
        .num_columns(2)
        .striped(true)
        .spacing([12.0, 4.0])
        .show(ui, |ui| {
            for (label, value) in rows {
                ui.label(label.as_ref());
                ui.add(egui::Label::new(value.as_ref()).wrap());
                ui.end_row();
            }
        });
}

/// Step, simulated time, `dt`, grid, physical domain, spacing, CPML and probe samples of the
/// simulation described by `overlay`.
pub fn sim_setup_grid(
    ui: &mut Ui,
    id_salt: impl AsIdSalt,
    overlay: &SceneOverlay,
    current_step: usize,
) {
    let meta = &overlay.metadata;
    let sz = meta.grid_size;
    let spacing = if meta.is_uniform {
        format!(
            "({}, {}, {})",
            format_length_si(meta.cell_spacing_min[0]),
            format_length_si(meta.cell_spacing_min[1]),
            format_length_si(meta.cell_spacing_min[2]),
        )
    } else {
        format!(
            "non-uniform ({}..{})",
            format_length_si(
                meta.cell_spacing_min[0]
                    .min(meta.cell_spacing_min[1])
                    .min(meta.cell_spacing_min[2])
            ),
            format_length_si(
                meta.cell_spacing_max[0]
                    .max(meta.cell_spacing_max[1])
                    .max(meta.cell_spacing_max[2])
            ),
        )
    };
    let pml = &overlay.pml;
    let cpml = if pml.enabled {
        format!(
            "x:({},{}) y:({},{}) z:({},{})",
            pml.x_neg, pml.x_pos, pml.y_neg, pml.y_pos, pml.z_neg, pml.z_pos
        )
    } else {
        "Disabled (PEC)".to_owned()
    };

    info_grid(
        ui,
        id_salt,
        [
            ("Step", current_step.to_string()),
            (
                "Simulated Time",
                format_time_si(current_step as f64 * meta.dt),
            ),
            ("Timestep dt", format_time_si(meta.dt)),
            ("Grid Cells", format!("{} × {} × {}", sz.x, sz.y, sz.z)),
            (
                "Physical Domain",
                format!(
                    "{} × {} × {}",
                    format_length_si(meta.physical_extent[0]),
                    format_length_si(meta.physical_extent[1]),
                    format_length_si(meta.physical_extent[2]),
                ),
            ),
            ("Cell Spacing", spacing),
            ("CPML Slabs", cpml),
            ("Probe Samples", meta.recorded_probe_samples.to_string()),
        ],
    );
}
