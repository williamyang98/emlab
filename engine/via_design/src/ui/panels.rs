//! The calculator's tables of the layers and the panels under them (signal via, return vias, traces and via
//! fence), reusable across `via_25d` and `via_3d`.

use pcb_stackup::LengthUnit;

use super::{layers, tables};
use crate::{ViaConfig, ViaSearchParam, preview3d::Editing};

/// Result of rendering the tables or the panels under them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanelResponse {
    /// Parameter whose inline `🔍` search button was clicked, if any.
    pub search_param: Option<ViaSearchParam>,
    /// True when structural settings (pour, layers, return vias, fence) changed.
    pub changed: bool,
}

/// What the 3D preview draws attention to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spotlight {
    /// The parameter being dragged or typed into, which the camera turns to.
    pub editing: Option<Editing>,
    /// That of the control under the pointer, which is only marked.
    pub pointed: Option<Editing>,
}

impl Spotlight {
    /// Notes `what` while a control that `add_contents` adds is dragged, typed into or pointed at. The innermost of
    /// nested ones counts.
    pub fn watch<R>(&mut self, ui: &mut egui::Ui, what: Editing, add_contents: impl FnOnce(&mut egui::Ui) -> R) -> R {
        let inner = ui.scope(add_contents);
        let rect = inner.response.rect;
        self.hold(ui, rect, what);
        if self.pointed.is_none() && ui.rect_contains_pointer(rect) {
            self.pointed = Some(what);
        }
        inner.inner
    }

    /// Notes `what` while a control in `rect` is dragged or typed into, unless there is something already.
    pub fn hold(&mut self, ui: &egui::Ui, rect: egui::Rect, what: Editing) {
        if self.editing.is_none() && is_held(ui, rect) {
            self.editing = Some(what);
        }
    }
}

/// Whether a control in `rect` is dragged or typed into.
pub(super) fn is_held(ui: &egui::Ui, rect: egui::Rect) -> bool {
    let ctx = ui.ctx();
    let within = |id| ctx.read_response(id).is_some_and(|r| rect.contains_rect(r.rect));
    let held = [ctx.memory(|m| m.focused()), ctx.dragged_id()];
    held.into_iter().flatten().any(within)
}

/// What the fields of the tables and panels share.
pub(super) struct Fields {
    pub(super) unit: LengthUnit,
    /// The parameter being searched.
    pub(super) searched: Option<ViaSearchParam>,
    pub(super) can_search: bool,
    /// The parameter whose search button was clicked.
    pub(super) picked: Option<ViaSearchParam>,
    pub(super) spotlight: Spotlight,
    /// The sizes that can't be made, and why.
    problems: Vec<(ViaSearchParam, &'static str)>,
}

/// The choice between a single-ended via and a differential pair, below the preset. Returns whether it
/// changed `config`, which then has another impedance and other parameters to search.
pub fn topology_picker(ui: &mut egui::Ui, config: &mut ViaConfig) -> bool {
    let label = |pair| if pair { "differential" } else { "single-ended" };
    let was_pair = config.is_differential();
    let mut pair = was_pair;
    egui::ComboBox::from_id_salt("via_topology")
        .width(ui.available_width())
        .selected_text(label(pair))
        .show_ui(ui, |ui| {
            for choice in [false, true] {
                ui.selectable_value(&mut pair, choice, label(choice));
            }
        });
    if pair != was_pair {
        *config = config.with_differential(pair);
    }
    pair != was_pair
}

/// How the preview shows `param` while it is edited.
fn editing(param: ViaSearchParam) -> Option<Editing> {
    Some(match param {
        ViaSearchParam::LayerThickness(layer) | ViaSearchParam::LayerEpsilonR(layer) => {
            Editing::Dielectric { layer }
        }
        ViaSearchParam::TraceGap => Editing::TraceGap,
        ViaSearchParam::ViaPitch => Editing::ViaPitch,
        ViaSearchParam::DrillDiameter => Editing::DrillDiameter,
        ViaSearchParam::PadDiameter => Editing::PadDiameter,
        ViaSearchParam::AntipadDiameter | ViaSearchParam::ExitAntipadDiameter => Editing::AntipadDiameter,
        ViaSearchParam::LayerAntipad(layer) => Editing::LayerAntipad { layer },
        ViaSearchParam::RingDistance => Editing::RingDistance,
        ViaSearchParam::ReturnViaDiameter => Editing::ReturnViaDiameter,
        ViaSearchParam::TraceWidth(_) => return None,
    })
}

impl Fields {
    /// [`Spotlight::watch`] for the field of `param`.
    pub(super) fn watch<R>(
        &mut self,
        ui: &mut egui::Ui,
        param: ViaSearchParam,
        add_contents: impl FnOnce(&mut egui::Ui) -> R,
    ) -> R {
        match editing(param) {
            Some(what) => self.spotlight.watch(ui, what, add_contents),
            None => add_contents(ui),
        }
    }

    pub(super) fn watch_as<R>(
        &mut self,
        ui: &mut egui::Ui,
        what: Editing,
        add_contents: impl FnOnce(&mut egui::Ui) -> R,
    ) -> R {
        self.spotlight.watch(ui, what, add_contents)
    }

    /// Why the size that `param` stands for can't be made with the others, if so.
    pub(super) fn problem(&self, param: ViaSearchParam) -> Option<&'static str> {
        self.problems.iter().find(|(size, _)| *size == param).map(|(_, why)| *why)
    }
}

/// The tables of the layers, and under them a panel each for the signal via, the return vias round it, the traces and
/// the fence along them. `selected` is the layer that is also selected in the list of layers, and `searched` the
/// parameter being searched.
pub fn parameters_ui(
    ui: &mut egui::Ui,
    config: &mut ViaConfig,
    unit: &mut LengthUnit,
    selected: &mut Option<usize>,
    searched: Option<ViaSearchParam>,
    can_search: bool,
) -> (PanelResponse, Spotlight) {
    let mut fields = Fields {
        unit: *unit,
        searched,
        can_search,
        picked: None,
        spotlight: Spotlight::default(),
        problems: config.size_problems(),
    };
    let mut changed = tables::tables_ui(ui, config, unit, selected, &mut fields);
    changed |= layers::signal_via_ui(ui, config, &mut fields);
    changed |= layers::return_vias_ui(ui, config, &mut fields);
    changed |= layers::traces_ui(ui, config, &mut fields);
    changed |= layers::via_fence_ui(ui, config, &mut fields);
    (PanelResponse { search_param: fields.picked, changed }, fields.spotlight)
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;

    #[test]
    fn the_topology_picker_switches_the_design_to_a_pair_and_back() {
        // The combo box has no name of its own, as elsewhere in these panels
        let mut harness = Harness::builder().with_accessibility_check(false).build_ui_state(
            |ui, (config, changes): &mut (ViaConfig, u32)| {
                *changes += u32::from(topology_picker(ui, config));
            },
            (ViaConfig::through_hole_4layer_default(), 0),
        );
        for (from, to, ohms) in
            [("single-ended", "differential", 100.0), ("differential", "single-ended", 50.0)]
        {
            let before = harness.state().1;
            harness.get_by_value(from).click();
            harness.run();
            harness.get_by_label(to).click();
            harness.run();
            let (config, changes) = harness.state();
            assert_eq!((config.port_ohms, *changes), (ohms, before + 1));
        }
    }

    #[test]
    fn the_backdrill_stays_wider_than_the_drill() {
        let mut harness = Harness::builder()
            .with_size([400.0, 1400.0])
            .with_accessibility_check(false)
            .with_context_setup(visualiser_ui::ui::theme::install)
            .build_ui_state(
                |ui, config: &mut ViaConfig| {
                    parameters_ui(ui, config, &mut LengthUnit::Mm, &mut None, None, false);
                },
                ViaConfig::backdrilled_6layer_default(),
            );
        let common = harness.state().backdrill_bottom.unwrap();
        harness.run();
        assert_eq!(harness.state().backdrill_bottom, Some(common), "looking at it changes nothing");

        harness.state_mut().drill_diameter_m = common.diameter_m + 0.05e-3;
        harness.run();
        let config = harness.state();
        assert!(config.backdrill_bottom.unwrap().diameter_m > config.drill_diameter_m);
    }

    /// Every number and choice of the four panels is in one of two columns, and as wide as the others.
    #[test]
    fn the_fields_of_all_panels_line_up() {
        let mut via = ViaConfig::from_preset(crate::ViaPreset::FourLayerToInnerDifferential);
        via.backdrill_bottom = Some(crate::Backdrill::for_drill(via.drill_diameter_m));
        via.pour.fence = Some(crate::StitchingFence::default());
        let mut harness = Harness::builder()
            .with_size([452.0, 1500.0])
            .with_accessibility_check(false)
            .with_context_setup(visualiser_ui::ui::theme::install)
            .build_ui_state(
                |ui, config: &mut ViaConfig| {
                    parameters_ui(ui, config, &mut LengthUnit::Mm, &mut None, None, false);
                },
                via,
            );
        harness.run();
        let [left, right] = [
            ["Drilled, signal via", "Backdrill Ø, bottom", "Shape, return vias", "Edge offset, via fence"].as_slice(),
            &[
                "Drill Ø, signal via",
                "Pad Ø, signal via",
                "Antipad Ø, signal via",
                "Pitch, signal via",
                "Stub left, bottom",
                "Distance, return vias",
                "Placed, return vias",
                "Count, return vias",
                "Drilled, return vias",
                "Pair gap, traces",
                "Pour gap, traces",
                "Pitch, via fence",
                "Per wavelength, via fence",
                "Up to, via fence",
            ],
        ];
        for column in [left, right] {
            let first = harness.get_by_label(column[0]).rect().x_range();
            for label in column {
                let field = harness.get_by_label(label).rect().x_range();
                let off = [field.min - first.min, field.max - first.max];
                assert!(off.iter().all(|off| off.abs() < 0.5), "{label}: {off:?}");
            }
        }
    }
}
