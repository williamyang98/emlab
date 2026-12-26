//! The calculator's tables of the layers and the Via panel under them (signal via, return vias, traces and via
//! fence), reusable across `via_25d` and `via_3d`.

use egui::RichText;
use pcb_stackup::LengthUnit;
use visualiser_ui::ui;

use super::{layers, param_length_row, tables};
use crate::{ViaConfig, ViaSearchParam, ViaTopology, preview3d::Editing};

/// Result of rendering the tables or the Via panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PanelResponse {
    /// Parameter whose inline `🔍` search button was clicked, if any.
    pub search_param: Option<ViaSearchParam>,
    /// True when structural settings (pour, layers, return vias, fence) changed.
    pub changed: bool,
}

/// The fields with a search button, which sweeps that parameter.
pub(super) struct Fields {
    pub(super) unit: LengthUnit,
    /// The parameter being searched.
    pub(super) searched: Option<ViaSearchParam>,
    pub(super) can_search: bool,
    /// The parameter whose search button was clicked.
    pub(super) picked: Option<ViaSearchParam>,
    /// The parameter being edited.
    pub(super) editing: Option<Editing>,
}

/// Notes `what` in `editing` while a control that `add_contents` adds is dragged or typed into. The
/// innermost of nested ones counts.
pub fn watch_edit<R>(
    ui: &mut egui::Ui,
    editing: &mut Option<Editing>,
    what: Editing,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let inner = ui.scope(add_contents);
    let ctx = ui.ctx();
    let rect = inner.response.rect;
    let within = |id| ctx.read_response(id).is_some_and(|r| rect.contains_rect(r.rect));
    let held = [ctx.memory(|m| m.focused()), ctx.dragged_id()];
    if editing.is_none() && held.into_iter().flatten().any(within) {
        *editing = Some(what);
    }
    inner.inner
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
    /// [`watch_edit`] for the field of `param`.
    fn watch<R>(
        &mut self,
        ui: &mut egui::Ui,
        param: ViaSearchParam,
        add_contents: impl FnOnce(&mut egui::Ui) -> R,
    ) -> R {
        match editing(param) {
            Some(what) => watch_edit(ui, &mut self.editing, what, add_contents),
            None => add_contents(ui),
        }
    }

    fn title(ui: &mut egui::Ui, text: String, help: &str) {
        let label = ui.label(RichText::new(text).strong());
        if !help.is_empty() {
            label.on_hover_text(help);
        }
    }

    #[expect(clippy::too_many_arguments, reason = "one row of a form")]
    fn length(
        &mut self,
        ui: &mut egui::Ui,
        title: &str,
        help: &str,
        symbol: &str,
        value_m: &mut f64,
        range_m: std::ops::RangeInclusive<f64>,
        param: ViaSearchParam,
    ) {
        Self::title(ui, format!("{title} ({})", self.unit.label()), help);
        let active = self.searched == Some(param);
        let (unit, can_search) = (self.unit, self.can_search);
        let (_, search) = self.watch(ui, param, |ui| {
            param_length_row(ui, symbol, value_m, unit, range_m, active, can_search)
        });
        if search {
            self.picked = Some(param);
        }
        ui.add_space(6.0);
    }
}

/// The tables of the copper layers and of the dielectrics. `selected` is the layer that is also selected in the list
/// of layers.
pub fn tables_ui(
    ui: &mut egui::Ui,
    config: &mut ViaConfig,
    unit: &mut LengthUnit,
    selected: &mut Option<usize>,
    searched: Option<ViaSearchParam>,
    can_search: bool,
    editing_out: &mut Option<Editing>,
) -> PanelResponse {
    let mut fields = Fields {
        unit: *unit,
        searched,
        can_search,
        picked: None,
        editing: None,
    };
    let changed = tables::tables_ui(ui, config, unit, selected, &mut fields);
    *editing_out = editing_out.or(fields.editing);
    PanelResponse {
        search_param: fields.picked,
        changed,
    }
}

/// The signal via, the return vias round it, the traces and the fence along them.
pub fn via_ui(
    ui: &mut egui::Ui,
    config: &mut ViaConfig,
    unit: LengthUnit,
    searched: Option<ViaSearchParam>,
    can_search: bool,
    editing_out: &mut Option<Editing>,
) -> PanelResponse {
    let mut fields = Fields {
        unit,
        searched,
        can_search,
        picked: None,
        editing: None,
    };
    let mut changed = false;
    ui::panel(ui, "Via", |ui| {
        ui.label(RichText::new("Signal via").strong());
        ui.add_space(4.0);
        signal_via_sizes_ui(ui, config, &mut fields);
        changed |= watch_edit(ui, &mut fields.editing, Editing::Backdrill, |ui| {
            layers::via_layers_ui(ui, config, unit)
        });

        ui.add_space(12.0);
        ui.label(RichText::new("Return vias").strong()).on_hover_text(
            "Ground vias on a ring round the signal via, carrying its return current between \
             the planes. Through-hole vias are placed on the arcs clear of the traces, pads \
             and pour gaps.",
        );
        let ring = &mut config.return_vias;
        ui.add_space(4.0);
        ui.columns(2, |cols| {
            fields.length(
                &mut cols[0],
                "Return Via Distance",
                "From the centre of the signal via to that of each return via",
                "Rc",
                &mut ring.distance_m,
                0.3e-3..=3.0e-3,
                ViaSearchParam::RingDistance,
            );
            fields.length(
                &mut cols[1],
                "Return Via Diameter",
                "Of the drill (for a square via, of the round one it stands in for)",
                "Dr",
                &mut ring.via.diameter_m,
                0.1e-3..=1.0e-3,
                ViaSearchParam::ReturnViaDiameter,
            );
        });
        changed |= watch_edit(ui, &mut fields.editing, Editing::ReturnVias, |ui| {
            layers::return_vias_ui(ui, config)
        });

        changed |= traces_ui(ui, config, &mut fields);

        ui.add_space(12.0);
        changed |= watch_edit(ui, &mut fields.editing, Editing::Fence, |ui| {
            layers::via_fence_ui(ui, config, unit)
        });
    });
    *editing_out = editing_out.or(fields.editing);
    PanelResponse {
        search_param: fields.picked,
        changed,
    }
}

/// The gap of a pair's traces and that to the ground pour, where there are such.
fn traces_ui(ui: &mut egui::Ui, config: &mut ViaConfig, fields: &mut Fields) -> bool {
    // Where the preview shows the gap
    let poured = config.poured_feed().map(|(_, layer)| layer);
    if poured.is_none() && !config.is_differential() {
        return false;
    }
    let mut changed = false;
    ui.add_space(12.0);
    ui.label(RichText::new("Traces").strong());
    ui.add_space(4.0);
    if let ViaTopology::Differential { trace_gap_m, .. } = &mut config.topology {
        fields.length(
            ui,
            "Trace Gap",
            "Edge-to-edge gap between the parallel entry/exit differential microstrips (45° \
             dogbone fanout connects to the via pads)",
            "S",
            trace_gap_m,
            0.05e-3..=2.0e-3,
            ViaSearchParam::TraceGap,
        );
    }
    if let Some(layer) = poured {
        watch_edit(ui, &mut fields.editing, Editing::PourGap { layer }, |ui| {
            ui::setting_row(ui, "Pour gap", "Clearance from the trace edges to the pour", |ui| {
                let r = layers::length_drag(ui, &mut config.pour.trace_gap_m, fields.unit, 0.05e-3..=3.0e-3);
                changed |= r.changed();
                r
            })
        });
    }
    changed
}

/// The pair's pitch, then the barrel, pad and antipad, two to a row.
fn signal_via_sizes_ui(ui: &mut egui::Ui, config: &mut ViaConfig, fields: &mut Fields) {
    ui.columns(2, |cols| {
        if let ViaTopology::Differential { via_pitch_m, .. } = &mut config.topology {
            fields.length(
                &mut cols[0],
                "Via Pitch",
                "Centre-to-centre spacing between the + and − differential via barrels",
                "P",
                via_pitch_m,
                0.4e-3..=3.5e-3,
                ViaSearchParam::ViaPitch,
            );
        }
        fields.length(
            &mut cols[0],
            "Drill Diameter",
            "",
            "Dd",
            &mut config.drill_diameter_m,
            0.1e-3..=2.0e-3,
            ViaSearchParam::DrillDiameter,
        );
        let unit = fields.unit;
        fields.watch(&mut cols[1], ViaSearchParam::PadDiameter, |ui| {
            pad_diameter_ui(ui, &mut config.pad_diameter_m, unit);
        });
        cols[1].add_space(6.0);
        fields.length(
            &mut cols[1],
            "Antipad Diameter",
            "Opening in the ground copper of each layer that the via passes, except those with one of their own in the \
             table",
            "Da",
            &mut config.antipad_diameter_m,
            0.3e-3..=5.0e-3,
            ViaSearchParam::AntipadDiameter,
        );
    });
}

/// The pad's diameter, which has no search.
fn pad_diameter_ui(ui: &mut egui::Ui, diameter_m: &mut f64, unit: LengthUnit) {
    Fields::title(ui, format!("Pad Diameter ({})", unit.label()), "");
    ui.horizontal(|ui| {
        ui.add_sized([36.0, 24.0], egui::Label::new(RichText::new("Dp").weak()));
        let mut d = unit.from_m(*diameter_m);
        let value = egui::DragValue::new(&mut d)
            .speed(unit.drag_speed_in_unit())
            .range(unit.from_m(0.2e-3)..=unit.from_m(2.5e-3));
        if ui
            .add_sized([ui.available_width().max(54.0), 24.0], value)
            .changed()
        {
            *diameter_m = unit.to_m(d);
        }
    });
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
                    via_ui(ui, config, LengthUnit::Mm, None, false, &mut None);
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
}
