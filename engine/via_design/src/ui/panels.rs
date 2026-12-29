//! The calculator's tables of the traces and layers and the panels under them (return vias and via fence),
//! reusable across `via_25d` and `via_3d`.

use pcb_stackup::LengthUnit;
use visualiser_ui::ui;

use super::{layers, tables};
use crate::{ViaConfig, ViaSearchParam, preview3d::Editing};

/// Result of rendering the tables or the panels under them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanelResponse {
    /// The size whose `🔍` button was clicked, to tune it alone.
    pub tuned: Option<ViaSearchParam>,
    /// True when structural settings (pour, layers, return vias, fence) changed.
    pub changed: bool,
}

/// What the 3D preview draws attention to.
pub type Spotlight = ui::Spotlight<Editing>;

/// What the fields of the tables and panels share.
pub(super) struct Fields {
    pub(super) unit: LengthUnit,
    /// The size that is or was tuned alone.
    pub(super) tuned: Option<ViaSearchParam>,
    /// Whether a size can be tuned now.
    pub(super) can_tune: bool,
    /// The size whose button was clicked.
    pub(super) picked: Option<ViaSearchParam>,
    pub(super) spotlight: Spotlight,
    /// The sizes that can't be made, and why.
    problems: Vec<(ViaSearchParam, &'static str)>,
}

/// The choice between a single-ended via and a differential pair, below the preset. Returns whether it
/// changed `config`, which then has another impedance and other sizes to tune.
pub fn topology_picker(ui: &mut egui::Ui, config: &mut ViaConfig) -> bool {
    let label = |pair| if pair { "differential" } else { "single-ended" };
    let was_pair = config.is_differential();
    let mut pair = was_pair;
    let combo = egui::ComboBox::from_id_salt("via_topology")
        .width(ui.available_width())
        .selected_text(label(pair))
        .show_ui(ui, |ui| {
            for choice in [false, true] {
                ui.selectable_value(&mut pair, choice, label(choice));
            }
        });
    combo.response.accessible_name("Single-ended or differential").on_hover_text(
        "One via that carries the signal alone, or a pair of vias that carry it as the difference between them",
    );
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
        ViaSearchParam::ViaPitch => Editing::ViaPitch,
        ViaSearchParam::DrillDiameter => Editing::DrillDiameter,
        ViaSearchParam::PadDiameter => Editing::PadDiameter,
        ViaSearchParam::AntipadDiameter | ViaSearchParam::ExitAntipadDiameter => Editing::AntipadDiameter,
        ViaSearchParam::LayerAntipad(layer) => Editing::LayerAntipad { layer },
        ViaSearchParam::LayerPad(layer) => Editing::LayerPad { layer },
        ViaSearchParam::RingDistance => Editing::RingDistance,
        ViaSearchParam::ReturnViaDiameter => Editing::ReturnViaDiameter,
        ViaSearchParam::TraceWidth(_) | ViaSearchParam::TraceGap(_) => return None,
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

/// The tables of the traces and the layers, with the signal via, and under them a panel each for the return vias round
/// it and the fence along the traces. `selected` is the layer that is also selected in the list of layers, and `tuned`
/// the size that is or was tuned alone.
pub fn parameters_ui(
    ui: &mut egui::Ui,
    config: &mut ViaConfig,
    unit: &mut LengthUnit,
    selected: &mut Option<usize>,
    tuned: Option<ViaSearchParam>,
    can_tune: bool,
) -> (PanelResponse, Spotlight) {
    let mut fields = Fields {
        unit: *unit,
        tuned,
        can_tune,
        picked: None,
        spotlight: Spotlight::default(),
        problems: config.size_problems(),
    };
    let mut changed = tables::tables_ui(ui, config, unit, selected, &mut fields);
    changed |= layers::return_vias_ui(ui, config, &mut fields);
    changed |= layers::via_fence_ui(ui, config, &mut fields);
    (PanelResponse { tuned: fields.picked, changed }, fields.spotlight)
}

#[cfg(test)]
mod tests {
    use egui_kittest::{Harness, kittest::Queryable as _};

    use super::*;

    #[test]
    fn the_topology_picker_switches_the_design_to_a_pair_and_back() {
        let mut harness = Harness::builder().build_ui_state(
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

    /// Every number and choice under the tables is in one of two columns, and as wide as the others.
    #[test]
    fn the_fields_of_all_panels_line_up() {
        let mut via = ViaConfig::from_preset(crate::ViaPreset::FourLayerToInnerDifferential);
        via.backdrill_bottom = Some(crate::Backdrill::for_drill(via.drill_diameter_m));
        via.pour.fence = Some(crate::StitchingFence::default());
        let mut harness = Harness::builder()
            .with_size([452.0, 1500.0])
            .with_context_setup(visualiser_ui::ui::theme::install)
            .build_ui_state(
                |ui, config: &mut ViaConfig| {
                    parameters_ui(ui, config, &mut LengthUnit::Mm, &mut None, None, false);
                },
                via,
            );
        harness.run();
        let [left, right] = [
            [
                "Drill Ø, signal via",
                "Drilled, signal via",
                "Backdrill Ø, bottom",
                "Shape, return vias",
                "Edge offset, via fence",
            ]
            .as_slice(),
            &[
                "Pitch, signal via",
                "Stub left, bottom",
                "Distance, return vias",
                "Placed, return vias",
                "Count, return vias",
                "Drilled, return vias",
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
