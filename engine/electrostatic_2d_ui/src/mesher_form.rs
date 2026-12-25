//! The mesher settings that the 2D design pages share.

use std::ops::RangeInclusive;

use egui::{DragValue, Ui};
use pcb_stackup::LengthUnit;
use visualiser_ui::ui::{
    foldable_panel,
    settings::{LengthSetting, length_differs, number_row, setting_columns},
};

/// The mesher settings of a 2D design, as [`mesher_2d_panel`] edits them.
pub struct Mesher2dFields<'a> {
    pub resolution_m: &'a mut f64,
    pub resolution_range_m: RangeInclusive<f64>,
    pub max_cell_m: &'a mut f64,
    /// Upper limit for `max_cell_m`.
    pub largest_max_cell_m: f64,
    pub max_ratio: &'a mut f64,
    /// How far the model reaches past the structure.
    pub domain: Vec<LengthSetting<'a>>,
}

/// The panel for a design's mesher settings: cells on the left and the domain on the right. `id` must be
/// unique in the app. `solved` are the settings behind the results, if there are any: what differs from
/// them is outlined.
pub fn mesher_2d_panel(
    ui: &mut Ui,
    id: &str,
    title: &str,
    unit: LengthUnit,
    draft: Mesher2dFields<'_>,
    solved: Option<Mesher2dFields<'_>>,
) {
    let differs = |draft: f64, solved: Option<f64>| solved.is_none_or(|s| length_differs(draft, s));
    let solved = solved.as_ref();
    let resolution_dirty = differs(*draft.resolution_m, solved.map(|s| *s.resolution_m));
    let max_cell_dirty = differs(*draft.max_cell_m, solved.map(|s| *s.max_cell_m));
    let ratio_dirty = differs(*draft.max_ratio, solved.map(|s| *s.max_ratio));
    let domain_dirty: Vec<bool> = draft
        .domain
        .iter()
        .enumerate()
        .map(|(k, setting)| differs(*setting.value_m, solved.map(|s| *s.domain[k].value_m)))
        .collect();
    let any_dirty =
        resolution_dirty || max_cell_dirty || ratio_dirty || domain_dirty.contains(&true);

    foldable_panel(ui, id, title, any_dirty, |ui| {
        setting_columns(
            ui,
            ("Cells", |ui: &mut Ui| {
                let fine = LengthSetting {
                    label: "Fine cell",
                    help: "Cell size at the conductors. Smaller is more accurate and slower: half the \
                           size means up to 4 times the cells.",
                    value_m: &mut *draft.resolution_m,
                    range_m: draft.resolution_range_m,
                };
                if fine.row(ui, unit, resolution_dirty) {
                    *draft.max_cell_m = draft.max_cell_m.max(*draft.resolution_m);
                }
                LengthSetting {
                    label: "Largest cell",
                    help: "Cells grow up to this size away from the conductors, where the field \
                           changes slowly.",
                    value_m: draft.max_cell_m,
                    range_m: *draft.resolution_m..=draft.largest_max_cell_m,
                }
                .row(ui, unit, max_cell_dirty);
                number_row(
                    ui,
                    "Grading ratio",
                    "How much wider each cell may be than the one before it. Closer to 1 is more \
                     accurate and needs more cells.",
                    ratio_dirty,
                    DragValue::new(draft.max_ratio).speed(0.01).range(1.05..=2.0).fixed_decimals(2),
                );
            }),
            ("Domain", |ui: &mut Ui| {
                for (setting, dirty) in draft.domain.into_iter().zip(domain_dirty) {
                    setting.row(ui, unit, dirty);
                }
            }),
        );
    });
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};
    use visualiser_ui::ui::theme;

    use super::*;

    /// Drawing the form must not change the config, not even one with values outside its ranges:
    /// that would mark results as outdated without an edit.
    #[test]
    fn drawing_the_form_changes_nothing() {
        let config = [1.0e-6, 9.0e-3, 3.0, 50.0e-3];
        let mut h = Harness::builder()
            .with_size([600.0, 300.0])
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, [resolution_m, max_cell_m, max_ratio, margin_m]: &mut [f64; 4]| {
                    let fields = Mesher2dFields {
                        resolution_m,
                        resolution_range_m: 5.0e-6..=0.2e-3,
                        max_cell_m,
                        largest_max_cell_m: 5.0e-3,
                        max_ratio,
                        domain: vec![LengthSetting {
                            label: "Margin",
                            help: "Margin",
                            value_m: margin_m,
                            range_m: 0.0..=20.0e-3,
                        }],
                    };
                    mesher_2d_panel(ui, "test:mesher", "Mesher", LengthUnit::Um, fields, None);
                },
                config,
            );
        h.run();
        for label in ["Fine cell", "Largest cell", "Grading ratio", "Margin"] {
            assert!(h.query_by_label(label).is_some(), "{label}");
        }
        assert_eq!(*h.state(), config);
    }
}
