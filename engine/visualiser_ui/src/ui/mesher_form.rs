//! The mesher settings that the 3D design pages share.

use std::ops::RangeInclusive;

use egui::{DragValue, Ui, emath::format_with_decimals_in_range};
use pcb_stackup::LengthUnit;

use super::settings::{LengthSetting, number_row, setting_columns, setting_row};

/// The mesher settings of a 3D design, as [`mesher_3d_form`] edits them. A design fills in what its
/// config has.
pub struct Mesher3dFields<'a> {
    pub resolution_m: &'a mut f64,
    pub resolution_range_m: RangeInclusive<f64>,
    /// Cell sizes to pick with one click.
    pub presets_m: &'static [f64],
    pub min_z_step_m: Option<&'a mut f64>,
    /// Highest frequency of the pulse in Hz, for a design with a pulse.
    pub f_max_hz: Option<&'a mut f64>,
    /// How far the model reaches past the structure.
    pub domain: Vec<LengthSetting<'a>>,
    /// The absorbing layer, per axis or one number for all of them.
    pub pml_cells: &'a mut [usize],
}

/// Cells on the left and the domain on the right. Returns whether the user changed anything.
///
/// `auto_scale` is for a design that can derive its frequency and domain from the cell size, and
/// disables those while it is on. The caller does the scaling, when this returns `true`.
pub fn mesher_3d_form(
    ui: &mut Ui,
    unit: LengthUnit,
    fields: Mesher3dFields<'_>,
    auto_scale: Option<&mut bool>,
) -> bool {
    let Mesher3dFields {
        resolution_m,
        resolution_range_m,
        presets_m,
        min_z_step_m,
        f_max_hz,
        domain,
        pml_cells,
    } = fields;
    let manual = !auto_scale.as_deref().copied().unwrap_or(false);
    let (mut cells_changed, mut domain_changed) = (false, false);

    setting_columns(
        ui,
        ("Cells", |ui: &mut Ui| {
            if !presets_m.is_empty() {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    // For all of them on one line
                    ui.spacing_mut().button_padding.x = 6.0;
                    for &preset in presets_m {
                        let selected = (*resolution_m - preset).abs() < 1e-9;
                        let text = format_with_decimals_in_range(unit.from_m(preset), 0..=3);
                        let button = ui
                            .selectable_label(selected, text)
                            .on_hover_text("Use this as the fine cell");
                        if button.clicked() && !selected {
                            *resolution_m = preset;
                            cells_changed = true;
                        }
                    }
                    ui.weak(unit.label());
                });
            }
            cells_changed |= LengthSetting {
                label: "Fine cell",
                help: "Cell size at the conductors. Smaller is more accurate but much slower: half \
                       the size means up to 8 times the cells and twice the time steps.",
                value_m: resolution_m,
                range_m: resolution_range_m,
            }
            .row(ui, unit, false);
            if let Some(value_m) = min_z_step_m {
                cells_changed |= LengthSetting {
                    label: "Thinnest cell in z",
                    help: "Cells through the layers of the board are never thinner than this, even \
                           when the fine cell is. Thin cells need shorter time steps.",
                    value_m,
                    range_m: 0.01e-3..=0.2e-3,
                }
                .row(ui, unit, false);
            }
            if let Some(auto) = auto_scale {
                cells_changed |= setting_row(
                    ui,
                    "Scale the rest with it",
                    "Sets the highest frequency and the domain to go with the fine cell and the board. \
                     Turn this off to set them yourself.",
                    |ui| super::checkbox(ui, auto, ""),
                )
                .changed();
            }
            if let Some(f_max_hz) = f_max_hz {
                let mut ghz = *f_max_hz * 1e-9;
                let number = DragValue::new(&mut ghz)
                    .speed(0.5)
                    .range(1.0..=200.0)
                    .max_decimals(1)
                    .suffix(" GHz");
                let row = ui.add_enabled_ui(manual, |ui| {
                    number_row(
                        ui,
                        "Highest frequency",
                        "Top of the launch pulse's spectrum, and so of the results. The cells away \
                         from the conductors shrink with its wavelength.",
                        false,
                        number,
                    )
                });
                if row.inner.changed() {
                    *f_max_hz = ghz * 1e9;
                    cells_changed = true;
                }
            }
        }),
        ("Domain", |ui: &mut Ui| {
            ui.add_enabled_ui(manual, |ui| {
                for setting in domain {
                    domain_changed |= setting.row(ui, unit, false);
                }
            });
            if !pml_cells.is_empty() {
                let label = if pml_cells.len() > 1 { "PML cells (x, y, z)" } else { "PML cells" };
                let help = "Thickness of the absorbing layer around the model. More cells reflect \
                            less, and cost time.";
                domain_changed |= setting_row(ui, label, help, |ui| {
                    // Rows are laid out from the right
                    let last = pml_cells.len() - 1;
                    let numbers = pml_cells.iter_mut().enumerate().rev().map(|(axis, cells)| {
                        let number = DragValue::new(cells)
                            .speed(0.1)
                            .range(4..=32)
                            .clamp_existing_to_range(false);
                        let number = ui.add(number);
                        ui.ctx().accesskit_node_builder(number.id, |node| {
                            node.set_label(format!("PML cells, axis {axis}"));
                        });
                        // The row gives it to the first of them
                        if axis == last { number } else { number.on_hover_text(help) }
                    });
                    numbers.reduce(|a, b| a | b).expect("at least one axis")
                })
                .changed();
            }
        }),
    );
    cells_changed | domain_changed
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;
    use crate::ui::{foldable_panel, theme};

    struct State {
        resolution_m: f64,
        f_max_hz: f64,
        air_m: f64,
        auto: bool,
        changes: usize,
    }

    fn harness(width: f32) -> Harness<'static, State> {
        let state =
            State { resolution_m: 0.1e-3, f_max_hz: 50.0e9, air_m: 1.0e-3, auto: true, changes: 0 };
        Harness::builder()
            .with_size([width, 400.0])
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, s: &mut State| {
                    foldable_panel(ui, "test:mesher", "Mesher", false, |ui| {
                        let fields = Mesher3dFields {
                            resolution_m: &mut s.resolution_m,
                            resolution_range_m: 0.02e-3..=0.5e-3,
                            presets_m: &[0.1e-3, 0.2e-3],
                            min_z_step_m: None,
                            f_max_hz: Some(&mut s.f_max_hz),
                            domain: vec![LengthSetting {
                                label: "Air above",
                                help: "Air",
                                value_m: &mut s.air_m,
                                range_m: 0.0..=5.0e-3,
                            }],
                            pml_cells: &mut [8, 8, 8],
                        };
                        let changed =
                            mesher_3d_form(ui, LengthUnit::Mm, fields, Some(&mut s.auto));
                        s.changes += usize::from(changed);
                    });
                },
                state,
            )
    }

    /// The settings show without a click, in one column or two, and the header button folds them.
    #[test]
    fn settings_show_by_default_and_fold_away() {
        for width in [280.0, 700.0] {
            let mut h = harness(width);
            h.run();
            for label in ["Cells", "Domain", "Fine cell", "Air above", "PML cells (x, y, z)"] {
                assert!(h.query_by_label(label).is_some(), "{label} at {width}");
            }
            h.get_by_label("Hide Mesher").click();
            h.run();
            assert!(h.query_by_label("Fine cell").is_none());
            h.get_by_label("Show Mesher").click();
            h.run();
            assert!(h.query_by_label("Fine cell").is_some());
            assert_eq!(h.state().changes, 0);
        }
    }

    #[test]
    fn reports_changes_and_explains_settings_on_hover() {
        let mut h = harness(700.0);
        h.run();
        h.get_by_label("0.2").click();
        h.run();
        assert_eq!(h.state().resolution_m, 0.2e-3);
        assert_eq!(h.state().changes, 1);

        h.get_by_label("Highest frequency").hover();
        h.run_steps(60);
        assert!(h.query_by_label_contains("Top of the launch pulse").is_some());
    }
}
