//! The mesher settings that the 2D design pages share.

use std::ops::RangeInclusive;

use egui::{DragValue, Ui};
use pcb_stackup::LengthUnit;
use visualiser_ui::ui::{
    foldable_panel,
    settings::{LengthSetting, SettingGrid, length_differs, number_row, setting_columns},
};

/// The mesher settings of a 2D design, as [`mesher_2d_panel`] edits them.
pub struct Mesher2dFields<'a> {
    pub resolution_m: &'a mut f64,
    pub resolution_range_m: RangeInclusive<f64>,
    pub max_cell_m: &'a mut f64,
    /// Upper limit for `max_cell_m`.
    pub largest_max_cell_m: f64,
    pub max_ratio: &'a mut f64,
    /// How far the model reaches past the structure. Empty for a design that works it out.
    pub domain: Vec<LengthSetting<'a>>,
}

/// The panel for a design's mesher settings: cells on the left and the domain, if it has one, on the right. `id` must
/// be unique in the app. `solved` are the settings behind the results, if there are any: what differs from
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

    let domain = draft.domain;
    let cells_ui = |ui: &mut Ui| {
        let mut grid = SettingGrid::new(ui);
        let fine = LengthSetting {
            label: "Fine cell",
            help: "Cell size at the conductors. Smaller is more accurate and slower: half the size means up to 4 times \
                   the cells.",
            value_m: &mut *draft.resolution_m,
            range_m: draft.resolution_range_m,
        };
        if grid.cell(ui, |ui| fine.row(ui, unit, resolution_dirty)) {
            *draft.max_cell_m = draft.max_cell_m.max(*draft.resolution_m);
        }
        let largest = LengthSetting {
            label: "Largest cell",
            help: "Cells grow up to this size away from the conductors, where the field changes slowly.",
            value_m: draft.max_cell_m,
            range_m: *draft.resolution_m..=draft.largest_max_cell_m,
        };
        grid.cell(ui, |ui| largest.row(ui, unit, max_cell_dirty));
        let help = "How much wider each cell may be than the one before it. Closer to 1 is more accurate and needs \
                    more cells.";
        let ratio = DragValue::new(draft.max_ratio).speed(0.01).range(1.05..=2.0).fixed_decimals(2);
        grid.cell(ui, |ui| number_row(ui, "Grading ratio", help, ratio_dirty, ratio));
    };
    foldable_panel(ui, id, title, any_dirty, |ui| {
        if domain.is_empty() {
            cells_ui(ui);
            return;
        }
        let domain_ui = |ui: &mut Ui| {
            for (setting, dirty) in domain.into_iter().zip(domain_dirty) {
                setting.row(ui, unit, dirty);
            }
        };
        setting_columns(ui, ("Cells", cells_ui), ("Domain", domain_ui));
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
        for has_domain in [false, true] {
            check_the_form(has_domain);
        }
    }

    fn check_the_form(has_domain: bool) {
        let config = [1.0e-6, 9.0e-3, 3.0, 50.0e-3];
        let mut h = Harness::builder()
            .with_size([600.0, 300.0])
            .with_context_setup(theme::install)
            .build_ui_state(
                move |ui, [resolution_m, max_cell_m, max_ratio, margin_m]: &mut [f64; 4]| {
                    let margin = LengthSetting {
                        label: "Margin",
                        help: "Margin",
                        value_m: margin_m,
                        range_m: 0.0..=20.0e-3,
                    };
                    let fields = Mesher2dFields {
                        resolution_m,
                        resolution_range_m: 5.0e-6..=0.2e-3,
                        max_cell_m,
                        largest_max_cell_m: 5.0e-3,
                        max_ratio,
                        domain: if has_domain { vec![margin] } else { Vec::new() },
                    };
                    mesher_2d_panel(ui, "test:mesher", "Mesher", LengthUnit::Um, fields, None);
                },
                config,
            );
        h.run();
        for label in ["Fine cell", "Largest cell", "Grading ratio"] {
            assert!(h.query_by_label(label).is_some(), "{label}");
        }
        for label in ["Cells", "Domain", "Margin"] {
            assert_eq!(h.query_by_label(label).is_some(), has_domain, "{label}");
        }
        assert_eq!(*h.state(), config);
    }
}
