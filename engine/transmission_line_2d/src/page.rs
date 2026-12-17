//! Interactive 2D Electrostatic Transmission Line Designer page (`TransmissionLine2dPage`),
//! hosted inside [`electrostatic_2d_ui::Workbench2dUi`] (`Transmission Line | Workbench | Profiler`).
//!
//! Layout matches `transmission_line_3d`:
//! - `Calculator` (default): full-width 3-column workspace — **Stackup** (presets + topology +
//!   coplanar guard + compact layer list + 2D schematic cross-section), **Parameters** (2-column
//!   symbolic inputs with orange dirty outlines and inline `🔍` goal-seek buttons, with
//!   the mesher settings in a card below), and **Impedance** (`Z0 target` + live key-value readout table + explicit
//!   `Calculate`).
//! - `Parameter Search (N)`: non-blocking weighted binary search (analytical warm-start + 2D
//!   worker solves), convergence graph, and saved search-point table (`Inspect` in Workbench /
//!   `Apply`).

use egui_extras::{Size, StripBuilder};
use electrostatic_2d::{RunningSolve2d, TemResults2d};
use electrostatic_2d_ui::{
    CpuScope, Mesher2dFields, Page2d, PresetPicker, ProfileSession, Workbench2dData, Workbench2dUi,
    mesher_2d_card, param_dielectric_er_row, param_length_row, profile_session,
    record_worker_profile, sub_tab_bar, with_dirty_outline,
};
use pcb_stackup::{
    CopperUnit, LengthUnit, StackupLayerKind,
    ui::{
        DiagramBroadside, DiagramGuard, DiagramOverlay, broadside_stackup_list_ui,
        compact_stackup_list_ui, paint_stackup_diagram, stackup_diagram_ui,
    },
};
use rf_math::{LineMode, LineParam, LineTarget};
use search_ui::{SearchAction, SearchPage as _, SearchPanel, SearchView};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, LengthSetting, MaterialIcon, Tone, icons},
};

use crate::{CoplanarGuard2d, LinePreset, SignalTopology2d, TraceEtch, TransmissionLine2dConfig};

mod search;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Calculator,
    Search,
}

struct TransmissionLine2dDriver {
    active_config: TransmissionLine2dConfig,
    draft_config: TransmissionLine2dConfig,
    preset_picker: PresetPicker,
    runner: Option<RunningSolve2d<TemResults2d>>,
    results: Option<TemResults2d>,
    last_error: Option<String>,
    profile_session: Option<ProfileSession>,

    // Page & Calculator UI state
    sub_tab: PageSubTab,
    unit: LengthUnit,
    copper_unit: CopperUnit,
    selected_layer: Option<usize>,
    show_numeric_diagram: bool,

    search: SearchPanel<TransmissionLine2dConfig>,
}

/// What the shared mesher form edits.
fn mesher_fields(config: &mut TransmissionLine2dConfig) -> Mesher2dFields<'_> {
    Mesher2dFields {
        resolution_m: &mut config.resolution_m,
        resolution_range_m: 0.005e-3..=0.2e-3,
        max_cell_m: &mut config.max_cell_m,
        largest_max_cell_m: 5.0e-3,
        max_ratio: &mut config.max_ratio,
        domain: vec![
            LengthSetting {
                label: "Side margin",
                help: "Board and air past the outermost conductor. The fringing field needs room: try more if Z0 changes with it.",
                value_m: &mut config.side_margin_m,
                range_m: 0.2e-3..=20.0e-3,
            },
            LengthSetting {
                label: "Air above",
                help: "Air between the board and the top of the model.",
                value_m: &mut config.air_above_m,
                range_m: 0.0..=20.0e-3,
            },
            LengthSetting {
                label: "Air below",
                help: "Air between the board and the bottom of the model.",
                value_m: &mut config.air_below_m,
                range_m: 0.0..=20.0e-3,
            },
        ],
    }
}

/// What the stackup diagram shows of `cfg`, as symbols or as values.
fn diagram_overlay(cfg: &TransmissionLine2dConfig, show_numeric_values: bool) -> DiagramOverlay {
    let (trace_widths_m, pair_gap_m, trace_polarities) = match cfg.topology {
        SignalTopology2d::SingleEnded { width_m } => (vec![width_m], None, vec![Some('+')]),
        SignalTopology2d::DifferentialPair { width_m, gap_m } => (
            vec![width_m, width_m],
            Some(gap_m),
            vec![Some('+'), Some('-')],
        ),
    };
    let guard = cfg.coplanar_guard.map(|g| DiagramGuard {
        gap_m: g.gap_m,
        guard_width_m: g.guard_width_m,
        has_stitching_vias: false,
        via_radius_m: 0.0,
        via_inset_m: 0.0,
    });
    let w_top = cfg.trace_top_width_m();
    let trace_top_widths_m = vec![w_top; trace_widths_m.len()];
    let layers = cfg.signal_layers().unwrap_or_default();
    let broadside = cfg.broadside.and_then(|b| {
        Some(DiagramBroadside { lower_layer: *layers.get(1)?, offset_m: b.offset_m })
    });
    DiagramOverlay {
        signal_layer: layers.first().copied(),
        trace_widths_m,
        trace_top_widths_m,
        pair_gap_m,
        trace_polarities,
        guard,
        broadside,
        ref_plane_below: cfg.plane_below_index(),
        ref_plane_above: cfg.plane_above_index(),
        show_numeric_values,
        subtitle: None,
    }
}

impl TransmissionLine2dDriver {
    fn new() -> Self {
        let config = TransmissionLine2dConfig::from_preset(LinePreset::MicrostripSingle);
        let search = SearchPanel::new(&config);
        let selected_layer = Some(config.signal_layer_index);
        Self {
            active_config: config.clone(),
            draft_config: config,
            preset_picker: PresetPicker::default(),
            runner: None,
            results: None,
            last_error: None,
            profile_session: None,
            sub_tab: PageSubTab::Calculator,
            unit: LengthUnit::Mm,
            copper_unit: CopperUnit::Oz,
            selected_layer,
            show_numeric_diagram: false,
            search,
        }
    }

    fn is_dirty(&self) -> bool {
        self.results.is_none() || self.draft_config != self.active_config
    }

    fn spawn_solve(&mut self, cfg: &TransmissionLine2dConfig, ctx: &egui::Context) -> bool {
        let _mesh_scope = CpuScope::new("build_and_mesh_2d");
        let repaint_ctx = ctx.clone();
        match cfg.prepare() {
            Ok(solve) => {
                self.runner = Some(solve.start(move || repaint_ctx.request_repaint()));
                self.last_error = None;
                true
            }
            Err(err) => {
                self.runner = None;
                self.last_error = Some(err);
                false
            }
        }
    }

    fn trigger_solve(&mut self, ctx: &egui::Context) {
        self.search.stop();
        self.search.clear_inspection();
        let next = self.draft_config.clone();
        self.profile_session = Some(profile_session(format!("2D TLine: {}", next.label)));
        if self.spawn_solve(&next, ctx) {
            self.active_config = next;
        } else {
            self.profile_session = None;
        }
    }

    fn trigger_param_search(&mut self, param: Option<LineParam>, ctx: &egui::Context) {
        if let Some(param) = param {
            self.search.select_param(param, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        let title = self.search.title(&self.draft_config);
        self.profile_session = Some(profile_session(format!("2D TLine Search: {title}")));
        let first = {
            let _estimate_scope = CpuScope::new("analytical_warm_start");
            self.search.start(&self.draft_config)
        };
        match first {
            Ok(config) => self.run_search_config(config, ctx),
            Err(err) => {
                self.last_error = Some(err);
                self.profile_session = None;
            }
        }
    }

    fn run_search_config(&mut self, config: TransmissionLine2dConfig, ctx: &egui::Context) {
        if self.spawn_solve(&config, ctx) {
            self.active_config = config;
        } else {
            self.search.fail(self.last_error.clone().unwrap_or_default());
            self.profile_session = None;
        }
    }

    fn stop_search(&mut self) {
        self.search.stop();
        self.runner = None;
        self.profile_session = None;
    }

    fn handle_search_result(&mut self, results: TemResults2d, ctx: &egui::Context) {
        self.results = Some(results.clone());
        match self.search.record(results) {
            Ok(Some(next)) => self.run_search_config(next, ctx),
            Ok(None) => {
                if let Some(best) = self.search.best() {
                    self.draft_config = best.config.clone();
                    self.active_config = best.config.clone();
                    self.results = Some(best.results.clone());
                }
            }
            Err(err) => self.last_error = Some(err),
        }
    }

    // =========================================================================
    // Per-field dirty checks (compares draft_config against last solved config)
    // =========================================================================

    fn field_dirty_f64(&self, a: f64, b: f64) -> bool {
        self.results.is_none() || (a - b).abs() > 1e-12
    }

    fn field_dirty_f32(&self, a: f32, b: f32) -> bool {
        self.results.is_none() || (a - b).abs() > 1e-6
    }

    fn width_is_dirty(&self) -> bool {
        let w = |cfg: &TransmissionLine2dConfig| match cfg.topology {
            SignalTopology2d::SingleEnded { width_m }
            | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
        };
        self.field_dirty_f64(w(&self.draft_config), w(&self.active_config))
    }

    fn gap_is_dirty(&self) -> bool {
        let g = |cfg: &TransmissionLine2dConfig| match cfg.topology {
            SignalTopology2d::DifferentialPair { gap_m, .. } => Some(gap_m),
            SignalTopology2d::SingleEnded { .. } => None,
        };
        self.results.is_none() || g(&self.draft_config) != g(&self.active_config)
    }

    fn broadside_is_dirty(&self) -> bool {
        self.results.is_none() || self.draft_config.broadside != self.active_config.broadside
    }

    fn guard_gap_is_dirty(&self) -> bool {
        self.results.is_none()
            || self.draft_config.coplanar_guard.map(|g| g.gap_m)
                != self.active_config.coplanar_guard.map(|g| g.gap_m)
    }

    fn guard_width_is_dirty(&self) -> bool {
        self.results.is_none()
            || self.draft_config.coplanar_guard.map(|g| g.guard_width_m)
                != self.active_config.coplanar_guard.map(|g| g.guard_width_m)
    }

    fn layer_thickness_is_dirty(&self, idx: usize) -> bool {
        let a = self.draft_config.stackup.layers.get(idx).map(|l| l.thickness_m);
        let b = self.active_config.stackup.layers.get(idx).map(|l| l.thickness_m);
        match (a, b) {
            (Some(x), Some(y)) => self.field_dirty_f64(x, y),
            _ => true,
        }
    }

    fn layer_er_is_dirty(&self, idx: usize) -> bool {
        let a = self
            .draft_config
            .stackup
            .layers
            .get(idx)
            .and_then(|l| l.epsilon_r());
        let b = self
            .active_config
            .stackup
            .layers
            .get(idx)
            .and_then(|l| l.epsilon_r());
        match (a, b) {
            (Some(x), Some(y)) => self.field_dirty_f32(x, y),
            _ => true,
        }
    }

    // =========================================================================
    // CALCULATOR TAB (3-Column StripBuilder + Cards matching transmission_line_3d)
    // =========================================================================

    fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.search.sync_with_config(&self.draft_config);
        let ctx = ui.ctx().clone();
        let mut pending_search_param: Option<LineParam> = None;

        StripBuilder::new(ui)
            .size(Size::relative(0.34).at_least(220.0))
            .size(Size::exact(8.0))
            .size(Size::relative(0.37).at_least(240.0))
            .size(Size::exact(8.0))
            .size(Size::remainder().at_least(200.0))
            .clip(true)
            .horizontal(|mut strip| {
                // COLUMN 1: STACKUP
                strip.cell(|ui| {
                    self.stackup_card_ui(ui, &ctx);
                });

                strip.empty();

                // COLUMN 2: PARAMETERS
                strip.cell(|ui| {
                    self.parameters_card_ui(ui, &mut pending_search_param);
                });

                strip.empty();

                // COLUMN 3: IMPEDANCE
                strip.cell(|ui| {
                    self.impedance_card_ui(ui, &ctx);
                });
            });

        if let Some(param) = pending_search_param {
            self.trigger_param_search(Some(param), &ctx);
        }
    }

    fn stackup_card_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Stackup");
                },
                |ui| {
                    let eye = if self.show_numeric_diagram {
                        icons::ICON_VISIBILITY
                    } else {
                        icons::ICON_VISIBILITY_OFF
                    };
                    if ui
                        .button(ui::icon_text(eye, ""))
                        .on_hover_text(if self.show_numeric_diagram {
                            "Showing numeric values (click for symbolic H0/W/ER0)"
                        } else {
                            "Showing symbolic labels (click for numeric values)"
                        })
                        .clicked()
                    {
                        self.show_numeric_diagram = !self.show_numeric_diagram;
                    }
                },
            );
            ui.add_space(6.0);

            // Preset selector
            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Preset").weak());
                let picked = self.preset_picker.show(
                    ui,
                    "tline_2d",
                    &self.draft_config.label,
                    TransmissionLine2dConfig::presets,
                    |setup| &setup.label,
                    |ui, rect, setup| {
                        let overlay = diagram_overlay(setup, false);
                        paint_stackup_diagram(
                            ui,
                            rect,
                            &setup.stackup,
                            self.unit,
                            &overlay,
                            None,
                            None,
                        );
                    },
                );
                if let Some(setup) = picked {
                    self.draft_config = setup;
                    self.selected_layer = Some(self.draft_config.signal_layer_index);
                    self.search.sync_with_config(&self.draft_config);
                    self.trigger_solve(ctx);
                }
            });
            ui.add_space(4.0);

            // Traces per layer, then the Coplanar guard and Broadside checkboxes
            let mut has_guard = self.draft_config.coplanar_guard.is_some();
            let mut guard_toggled = false;
            let mut topo_changed = false;
            let topo_dirty = self.results.is_none()
                || self.draft_config.has_pair_per_layer()
                    != self.active_config.has_pair_per_layer();
            let guard_toggle_dirty = self.results.is_none()
                || self.draft_config.coplanar_guard.is_some()
                    != self.active_config.coplanar_guard.is_some();
            let broadside_toggle_dirty = self.results.is_none()
                || self.draft_config.broadside.is_some() != self.active_config.broadside.is_some();

            let is_pair = self.draft_config.has_pair_per_layer();
            let [single_label, pair_label] = if self.draft_config.broadside.is_some() {
                ["one trace per layer", "pair on each layer"]
            } else {
                ["single-ended", "differential"]
            };
            with_dirty_outline(ui, topo_dirty, |ui| {
                egui::ComboBox::from_id_salt("tline_2d:topo_combo")
                    .width(ui.available_width())
                    .selected_text(if is_pair { pair_label } else { single_label })
                    .show_ui(ui, |ui| {
                        let width_m = self.draft_config.trace_bottom_width_m();
                        if ui.selectable_label(!is_pair, single_label).clicked() && is_pair {
                            self.draft_config.topology = SignalTopology2d::SingleEnded { width_m };
                            topo_changed = true;
                        }
                        if ui.selectable_label(is_pair, pair_label).clicked() && !is_pair {
                            self.draft_config.topology = SignalTopology2d::DifferentialPair {
                                width_m,
                                gap_m: (0.6 * width_m).clamp(0.15e-3, 1.5e-3),
                            };
                            topo_changed = true;
                        }
                    });
            });
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                with_dirty_outline(ui, guard_toggle_dirty, |ui| {
                    if ui.checkbox(&mut has_guard, "Coplanar guard").changed() {
                        guard_toggled = true;
                    }
                });
                ui.add_space(8.0);
                with_dirty_outline(ui, broadside_toggle_dirty, |ui| self.broadside_checkbox(ui));
            });
            if topo_changed {
                self.search.sync_with_config(&self.draft_config);
            }
            if guard_toggled {
                self.draft_config.coplanar_guard = has_guard.then_some(CoplanarGuard2d {
                    gap_m: 0.25e-3,
                    guard_width_m: Some(self.draft_config.trace_bottom_width_m()),
                });
                self.search.sync_with_config(&self.draft_config);
            }
            ui.add_space(6.0);

            // Compact ordered layer list
            egui::ScrollArea::vertical()
                .id_salt("tline_2d:compact_layers_scroll")
                .max_height(175.0)
                .show(ui, |ui| {
                    let cfg = &mut self.draft_config;
                    let table_resp = if cfg.broadside.is_some() {
                        broadside_stackup_list_ui(ui, &mut cfg.stackup, &mut self.selected_layer)
                    } else {
                        compact_stackup_list_ui(
                            ui,
                            &mut cfg.stackup,
                            &mut self.selected_layer,
                            Some(cfg.signal_layer_index),
                        )
                    };
                    if let Some(new_sig) = table_resp.remapped_active_signal {
                        self.draft_config.signal_layer_index = new_sig;
                    }
                    if table_resp.changed {
                        self.draft_config.open_broadside_air();
                        self.search.sync_with_config(&self.draft_config);
                    }
                });

            // Active signal layer selector when multiple signal layers exist
            let sig_indices = self.draft_config.stackup.signal_layer_indices();
            if sig_indices.len() > 1 && self.draft_config.broadside.is_none() {
                ui.add_space(4.0);
                ui.horizontal(|ui| {
                    ui.weak("Active signal:");
                    let cur_name = self
                        .draft_config
                        .active_signal_layer()
                        .map_or("(invalid)", |l| l.name.as_str());
                    egui::ComboBox::from_id_salt("tline_2d:calc_active_sig")
                        .selected_text(cur_name)
                        .show_ui(ui, |ui| {
                            for idx in sig_indices {
                                let name = format!(
                                    "L{idx}: {}",
                                    self.draft_config.stackup.layers[idx].name
                                );
                                if ui
                                    .selectable_value(
                                        &mut self.draft_config.signal_layer_index,
                                        idx,
                                        name,
                                    )
                                    .changed()
                                {
                                    self.selected_layer = Some(idx);
                                }
                            }
                        });
                });
            }

            ui.add_space(8.0);
            let overlay = diagram_overlay(&self.draft_config, self.show_numeric_diagram);
            stackup_diagram_ui(
                ui,
                &self.draft_config.stackup,
                self.unit,
                &overlay,
                &mut self.selected_layer,
            );
        });
    }

    /// Turns broadside traces on and off, with the second signal layer that they need.
    fn broadside_checkbox(&mut self, ui: &mut egui::Ui) {
        let mut is_on = self.draft_config.broadside.is_some();
        let mut switched = self.draft_config.clone();
        let result = if is_on {
            switched.disable_broadside();
            Ok(())
        } else {
            switched.enable_broadside()
        };
        let checkbox = ui
            .add_enabled(result.is_ok(), egui::Checkbox::new(&mut is_on, "Broadside"))
            .on_hover_text(
                "Traces on two signal layers that face each other. Adds the second signal layer, \
                 and turns it into ground when switched off.",
            );
        if let Err(reason) = &result {
            checkbox.on_disabled_hover_text(format!("Not possible with this stackup: {reason}."));
        } else if checkbox.changed() {
            self.draft_config = switched;
            self.selected_layer = Some(self.draft_config.signal_layer_index);
            self.search.sync_with_config(&self.draft_config);
        }
    }

    fn parameters_card_ui(
        &mut self,
        ui: &mut egui::Ui,
        pending_search_param: &mut Option<LineParam>,
    ) {
        let is_searching = self.search.is_running();
        let active_search_param = self.search.searched_param();

        let width_dirty = self.width_is_dirty();
        let gap_dirty = self.gap_is_dirty();
        let broadside_dirty = self.broadside_is_dirty();
        let guard_dirty = self.guard_gap_is_dirty();
        let guard_width_dirty = self.guard_width_is_dirty();
        let trace_width_m = self.draft_config.trace_bottom_width_m();
        let etch_dirty = self.results.is_none()
            || self.draft_config.trace_etch != self.active_config.trace_etch;
        let diel_indices: Vec<(usize, usize, String, bool, bool)> = self
            .draft_config
            .stackup
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                let di = self.draft_config.stackup.dielectric_symbol_index(i)?;
                Some((
                    i,
                    di,
                    l.name.clone(),
                    self.layer_thickness_is_dirty(i),
                    self.layer_er_is_dirty(i),
                ))
            })
            .collect();
        let sig_idx = self.draft_config.signal_layer_index;
        let cu_dirty = self.layer_thickness_is_dirty(sig_idx);

        egui::ScrollArea::vertical()
            .id_salt("tline_2d:params_scroll")
            .show(ui, |ui| {
                ui::card(ui, Some("Parameters"), |ui| {
                    ui.add_space(4.0);
                    ui.columns(2, |cols| {
                        // --- LEFT SUB-COLUMN: Size Unit, Dielectric Heights (H0..), ER0.. ---
                        {
                            let ui = &mut cols[0];
                            ui.label(egui::RichText::new("Size Unit").strong());
                            egui::ComboBox::from_id_salt("tline_2d:size_unit")
                                .width(ui.available_width())
                                .selected_text(self.unit.label())
                                .show_ui(ui, |ui| {
                                    for &u in &LengthUnit::ALL {
                                        ui.selectable_value(&mut self.unit, u, u.label());
                                    }
                                });
                            ui.add_space(8.0);

                            for (layer_idx, di, name, h_dirty, _) in &diel_indices {
                                let title = format!("{name} Height ({})", self.unit.label());
                                ui.label(egui::RichText::new(title).strong());
                                let param = LineParam::LayerThickness(*layer_idx);
                                let mut val_m =
                                    self.draft_config.stackup.layers[*layer_idx].thickness_m;
                                let (changed, search_clicked) = param_length_row(
                                    ui,
                                    &format!("H{di}"),
                                    &mut val_m,
                                    self.unit,
                                    0.005e-3..=10.0e-3,
                                    active_search_param == Some(param),
                                    !is_searching,
                                    *h_dirty,
                                );
                                if changed {
                                    self.draft_config.stackup.layers[*layer_idx].thickness_m =
                                        val_m;
                                }
                                if search_clicked {
                                    *pending_search_param = Some(param);
                                }
                                ui.add_space(6.0);
                            }

                            if !diel_indices.is_empty() {
                                ui.label(
                                    egui::RichText::new("Dielectric Constant").strong(),
                                );
                                for (layer_idx, di, _, _, er_dirty) in &diel_indices {
                                    let param = LineParam::LayerEpsilonR(*layer_idx);
                                    let (mut er, mut mat_name) = match &self
                                        .draft_config
                                        .stackup
                                        .layers[*layer_idx]
                                        .kind
                                    {
                                        StackupLayerKind::Dielectric {
                                            epsilon_r,
                                            material,
                                            ..
                                        } => (*epsilon_r, material.clone()),
                                        _ => continue,
                                    };
                                    let (changed, search_clicked) = param_dielectric_er_row(
                                        ui,
                                        &format!("ER{di}"),
                                        &mut er,
                                        &mut mat_name,
                                        active_search_param == Some(param),
                                        !is_searching,
                                        *er_dirty,
                                    );
                                    if changed
                                        && let StackupLayerKind::Dielectric {
                                            epsilon_r,
                                            material,
                                            ..
                                        } = &mut self.draft_config.stackup.layers[*layer_idx].kind
                                    {
                                        *epsilon_r = er;
                                        *material = mat_name;
                                    }
                                    if search_clicked {
                                        *pending_search_param = Some(param);
                                    }
                                    ui.add_space(4.0);
                                }
                            }
                        }

                        // --- RIGHT SUB-COLUMN: Copper Unit, W, S, CS, CW, T0, Etch ---
                        {
                            let ui = &mut cols[1];
                            ui.label(egui::RichText::new("Copper Pour Unit").strong());
                            egui::ComboBox::from_id_salt("tline_2d:copper_unit")
                                .width(ui.available_width())
                                .selected_text(self.copper_unit.label())
                                .show_ui(ui, |ui| {
                                    for &u in &CopperUnit::ALL {
                                        ui.selectable_value(&mut self.copper_unit, u, u.label());
                                    }
                                });
                            ui.add_space(8.0);

                            // Trace Width (W)
                            ui.label(
                                egui::RichText::new(format!(
                                    "Trace Width ({})",
                                    self.unit.label()
                                ))
                                .strong(),
                            );
                            let mut w_m = match self.draft_config.topology {
                                SignalTopology2d::SingleEnded { width_m }
                                | SignalTopology2d::DifferentialPair { width_m, .. } => width_m,
                            };
                            let (w_changed, w_search) = param_length_row(
                                ui,
                                "W",
                                &mut w_m,
                                self.unit,
                                0.05e-3..=8.0e-3,
                                active_search_param == Some(LineParam::TraceWidth),
                                !is_searching,
                                width_dirty,
                            );
                            if w_changed {
                                match &mut self.draft_config.topology {
                                    SignalTopology2d::SingleEnded { width_m }
                                    | SignalTopology2d::DifferentialPair { width_m, .. } => {
                                        *width_m = w_m;
                                    }
                                }
                            }
                            if w_search {
                                *pending_search_param = Some(LineParam::TraceWidth);
                            }
                            ui.add_space(6.0);

                            // Pair Spacing (S)
                            if let SignalTopology2d::DifferentialPair { gap_m, .. } =
                                &mut self.draft_config.topology
                            {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Spacing ({})",
                                        self.unit.label()
                                    ))
                                    .strong(),
                                );
                                let (_, s_search) = param_length_row(
                                    ui,
                                    "S",
                                    gap_m,
                                    self.unit,
                                    0.05e-3..=5.0e-3,
                                    active_search_param == Some(LineParam::PairGap),
                                    !is_searching,
                                    gap_dirty,
                                );
                                if s_search {
                                    *pending_search_param = Some(LineParam::PairGap);
                                }
                                ui.add_space(6.0);
                            }

                            // Offset of the lower layer (BS)
                            if let Some(broadside) = &mut self.draft_config.broadside {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Broadside Spacing ({})",
                                        self.unit.label()
                                    ))
                                    .strong(),
                                )
                                .on_hover_text(
                                    "Sideways distance from the centre of an upper trace to that of the trace below it",
                                );
                                let (_, bs_search) = param_length_row(
                                    ui,
                                    "BS",
                                    &mut broadside.offset_m,
                                    self.unit,
                                    0.0..=5.0e-3,
                                    active_search_param == Some(LineParam::BroadsideOffset),
                                    !is_searching,
                                    broadside_dirty,
                                );
                                if bs_search {
                                    *pending_search_param = Some(LineParam::BroadsideOffset);
                                }
                                ui.add_space(6.0);
                            }

                            // Coplanar guard gap (CS) and width (CW)
                            if let Some(guard) = &mut self.draft_config.coplanar_guard {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Guard Gap ({})",
                                        self.unit.label()
                                    ))
                                    .strong(),
                                );
                                let (_, g_search) = param_length_row(
                                    ui,
                                    "CS",
                                    &mut guard.gap_m,
                                    self.unit,
                                    0.05e-3..=4.0e-3,
                                    active_search_param == Some(LineParam::GuardGap),
                                    !is_searching,
                                    guard_dirty,
                                );
                                if g_search {
                                    *pending_search_param = Some(LineParam::GuardGap);
                                }
                                ui.add_space(6.0);

                                ui.label(
                                    egui::RichText::new(format!(
                                        "Guard Width ({})",
                                        self.unit.label()
                                    ))
                                    .strong(),
                                );
                                guard_width_row(
                                    ui,
                                    &mut guard.guard_width_m,
                                    trace_width_m,
                                    self.unit,
                                    guard_width_dirty,
                                );
                                ui.add_space(6.0);
                            }

                            // Trace Height (T0) + PEC zero-thickness checkbox
                            let si = self
                                .draft_config
                                .stackup
                                .signal_symbol_index(sig_idx)
                                .unwrap_or(0);
                            ui.label(
                                egui::RichText::new(format!(
                                    "Trace Height ({})",
                                    self.copper_unit.label()
                                ))
                                .strong(),
                            );
                            let t_label = if self.draft_config.broadside.is_some() {
                                format!("T{si}, T{}", si + 1)
                            } else {
                                format!("T{si}")
                            };
                            if let Some(cur_t_m) = self
                                .draft_config
                                .stackup
                                .layers
                                .get(sig_idx)
                                .map(|l| l.thickness_m)
                            {
                                let mut drag_t: Option<f64> = None;
                                let mut pec_t: Option<f64> = None;
                                let mut pec = self.draft_config.uses_pec_sheets();
                                egui::Sides::new().shrink_left().show(
                                    ui,
                                    |ui| {
                                        ui.add_sized(
                                            [36.0, 22.0],
                                            egui::Label::new(egui::RichText::new(t_label).weak()),
                                        );
                                        let mut val = self.copper_unit.from_m(cur_t_m);
                                        let input_w = ui.available_width().max(54.0);
                                        if with_dirty_outline(ui, cu_dirty, |ui| {
                                            ui.add_sized(
                                                [input_w, 22.0],
                                                egui::DragValue::new(&mut val)
                                                    .speed(self.copper_unit.drag_speed_in_unit())
                                                    .range(
                                                        0.0..=self.copper_unit.from_m(1.0e-3),
                                                    ),
                                            )
                                        })
                                        .changed()
                                        {
                                            drag_t = Some(self.copper_unit.to_m(val).max(0.0));
                                        }
                                    },
                                    |ui| {
                                        if ui
                                            .checkbox(&mut pec, "PEC")
                                            .on_hover_text("Use zero-thickness 2D PEC sheets")
                                            .changed()
                                        {
                                            pec_t = Some(if pec { 0.0 } else { 0.035e-3 });
                                        }
                                    },
                                );
                                if let Some(t_m) = pec_t.or(drag_t) {
                                    self.draft_config
                                        .stackup
                                        .set_all_copper_thickness_m(t_m);
                                }
                                ui.add_space(6.0);
                            }

                            // Trace etch taper (default: sidewall angle θ; toggleable to top width W0)
                            let w_bot = self.draft_config.trace_bottom_width_m();
                            let t_cu = self.draft_config.signal_thickness_m();
                            let is_angle_mode =
                                matches!(self.draft_config.trace_etch, TraceEtch::AngleDeg(_));
                            egui::Sides::new().show(
                                ui,
                                |ui| {
                                    ui.label(egui::RichText::new("Trace Etch").strong());
                                },
                                |ui| {
                                    if ui
                                        .selectable_label(!is_angle_mode, "W0")
                                        .on_hover_text(
                                            "Set the width of the trace at its top, W0",
                                        )
                                        .clicked()
                                        && is_angle_mode
                                    {
                                        self.draft_config.trace_etch = self
                                            .draft_config
                                            .trace_etch
                                            .to_top_width_mode(w_bot, t_cu);
                                    }
                                    if ui
                                        .selectable_label(is_angle_mode, "Angle")
                                        .on_hover_text(
                                            "Sidewall etch angle θ from horizontal (90° = rectangular; physically invariant during sweeps)",
                                        )
                                        .clicked()
                                        && !is_angle_mode
                                    {
                                        self.draft_config.trace_etch = self
                                            .draft_config
                                            .trace_etch
                                            .to_angle_mode(w_bot, t_cu);
                                    }
                                },
                            );

                            let has_thickness = t_cu > 1e-12;
                            ui.add_enabled_ui(has_thickness, |ui| {
                                egui::Sides::new().shrink_left().show(
                                    ui,
                                    |ui| match &mut self.draft_config.trace_etch {
                                        TraceEtch::AngleDeg(deg) => {
                                            ui.add_sized(
                                                [36.0, 22.0],
                                                egui::Label::new(egui::RichText::new("θ").weak()),
                                            );
                                            let input_w = ui.available_width().max(54.0);
                                            with_dirty_outline(ui, etch_dirty, |ui| {
                                                ui.add_sized(
                                                    [input_w, 22.0],
                                                    egui::DragValue::new(deg)
                                                        .speed(0.5)
                                                        .range(30.0..=90.0)
                                                        .fixed_decimals(1)
                                                        .suffix("°"),
                                                )
                                            })
                                            .on_hover_text(
                                                "Copper sidewall etch angle from horizontal, for the trace and the guards (90° = rectangular, 65°–75° = typical FR-4 acid etch)",
                                            );
                                        }
                                        TraceEtch::TopWidthM(w_top) => {
                                            ui.add_sized(
                                                [36.0, 22.0],
                                                egui::Label::new(egui::RichText::new("W0").weak()),
                                            );
                                            let input_w = ui.available_width().max(54.0);
                                            let mut disp = self.unit.from_m(*w_top);
                                            let hi = self.unit.from_m(w_bot).max(0.01);
                                            let lo = self.unit.from_m(0.005e-3).min(hi);
                                            if with_dirty_outline(ui, etch_dirty, |ui| {
                                                ui.add_sized(
                                                    [input_w, 22.0],
                                                    egui::DragValue::new(&mut disp)
                                                        .speed(self.unit.drag_speed_in_unit())
                                                        .range(lo..=hi),
                                                )
                                            })
                                            .on_hover_text(
                                                "Width of the trace at its top (W0 = W is rectangular). Guards get the same slope.",
                                            )
                                            .changed()
                                            {
                                                *w_top = self.unit.to_m(disp);
                                            }
                                        }
                                    },
                                    |_ui| {},
                                );
                            });

                            if !has_thickness {
                                ui.weak("Set copper thickness T > 0 to enable taper.");
                            } else if let Some(ef) = self.draft_config.trace_etch_factor() {
                                let w_top = self.draft_config.trace_top_width_m();
                                let deg = self.draft_config.trace_etch_angle_deg();
                                let summary = match self.draft_config.trace_etch {
                                    TraceEtch::AngleDeg(_) => {
                                        format!("W0 = {} (EF {ef:.2})", self.unit.format(w_top))
                                    }
                                    TraceEtch::TopWidthM(_) => {
                                        format!("θ = {deg:.1}° (EF {ef:.2})")
                                    }
                                };
                                ui.weak(summary);
                            }
                        }
                    });
                });

                let mut solved = self.results.is_some().then(|| self.active_config.clone());
                mesher_2d_card(
                    ui,
                    "tline_2d:mesher",
                    self.unit,
                    mesher_fields(&mut self.draft_config),
                    solved.as_mut().map(mesher_fields),
                );
            });
    }

    fn impedance_card_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let is_searching = self.search.is_running();
        let is_running = self.runner.is_some();
        let dirty = self.is_dirty();
        let validation = self.draft_config.validate();

        ui::card(ui, None, |ui| {
            // Header + status badge
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Impedance");
                },
                |ui| {
                    let (badge, warn_badge) = if is_searching {
                        ("Searching (2D)", false)
                    } else if is_running {
                        ("Solving...", false)
                    } else if !dirty {
                        ("2D Solver", false)
                    } else if self.results.is_none() {
                        ("Not calculated", true)
                    } else {
                        ("Outdated", true)
                    };
                    if warn_badge {
                        ui.colored_label(
                            Tone::Warn.in_ui(ui),
                            egui::RichText::new(badge).strong(),
                        );
                    } else {
                        ui::chip(ui, badge);
                    }
                },
            );
            ui.add_space(6.0);

            // Z0 / Target value input (drives every inline 🔍 button!)
            ui.horizontal(|ui| {
                let target_lbl = match self.search.form.target {
                    LineTarget::Z0 => "Z0 target",
                    LineTarget::ZDiff => "Z_diff target",
                    _ => self.draft_config.target_label(self.search.form.target),
                };
                ui.label(egui::RichText::new(target_lbl).weak());
                ui.add_sized(
                    [ui.available_width(), 24.0],
                    egui::DragValue::new(&mut self.search.form.target_value)
                        .speed(0.5)
                        .range(0.01..=500.0)
                        .suffix(format!(" {}", TransmissionLine2dConfig::target_unit(self.search.form.target))),
                );
            });
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);

            // Key-value impedance & quasi-TEM parameter table
            let rows = self.build_impedance_readout_rows();
            egui::ScrollArea::vertical()
                .id_salt("tline_2d:impedance_rows")
                .auto_shrink([false, true])
                .max_height((ui.available_height() - 104.0).max(120.0))
                .show(ui, |ui| {
                    for (label, value) in rows {
                        egui::Sides::new().show(
                            ui,
                            |ui| {
                                ui.label(egui::RichText::new(label).strong());
                            },
                            |ui| {
                                ui.label(egui::RichText::new(value));
                            },
                        );
                        ui.add_space(4.0);
                    }
                });

            if let Some(err) = &self.last_error {
                ui.add_space(4.0);
                ui.colored_label(ui.visuals().error_fg_color, err);
            } else if let Err(msg) = &validation {
                ui.add_space(4.0);
                ui.colored_label(ui.visuals().error_fg_color, msg);
            } else if dirty && !is_running && !is_searching {
                ui.add_space(4.0);
                ui.colored_label(
                    Tone::Warn.in_ui(ui),
                    egui::RichText::new("Parameters modified — click Calculate to re-solve 2D."),
                );
            }

            // Progress bar while searching
            if let Some((run, max_runs)) = self.search.run_count() {
                ui.add_space(6.0);
                let frac = ((run - 1) as f32 / max_runs as f32).clamp(0.05, 1.0);
                let text = format!("Search #{run}/{max_runs}");
                ui.add(egui::ProgressBar::new(frac).text(text));
            }

            ui.add_space(8.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                if is_searching {
                    if ui
                        .button(ui::icon_text(icons::ICON_STOP, "Stop"))
                        .clicked()
                    {
                        self.stop_search();
                    }
                } else {
                    let clicked = with_dirty_outline(ui, dirty && validation.is_ok(), |ui| {
                        ui.add_enabled(
                            validation.is_ok() && !is_running,
                            egui::Button::new(ui::icon_text(icons::ICON_PLAY_ARROW, "Calculate")),
                        )
                    })
                    .clicked();
                    if clicked {
                        self.trigger_solve(ctx);
                    }
                }
            });
        });
    }

    fn build_impedance_readout_rows(&self) -> Vec<(String, String)> {
        let is_diff = self.draft_config.is_coupled();
        let res = self
            .results
            .as_ref()
            .filter(|r| r.modes().odd.is_some() == is_diff);
        let modes = res.map(|r| r.modes()).unwrap_or_default();

        let ohms = |m: Option<LineMode>| m.map(|m| format!("{:.2} Ω", m.z0_ohms));
        let delay =
            |m: Option<LineMode>| m.map(|m| format!("{:.2} ps/cm", m.delay_s_per_m() * 1e10));
        let inductance =
            |m: Option<LineMode>| m.map(|m| format!("{:.3} nH/cm", m.inductance_h_per_m() * 1e7));
        let capacitance =
            |m: Option<LineMode>| m.map(|m| format!("{:.3} pF/cm", m.capacitance_f_per_m() * 1e10));
        let permittivity = |m: Option<LineMode>| m.map(|m| format!("{:.4}", m.eps_eff));

        let mut rows = Vec::new();
        let mut row = |label: &str, value: Option<String>| {
            rows.push((label.to_owned(), value.unwrap_or_else(|| "—".to_owned())));
        };
        let kind = match (self.draft_config.broadside.is_some(), is_diff) {
            (true, _) => "Broadside Differential",
            (false, true) => "Differential",
            (false, false) => "Single-Ended",
        };
        row("Type", Some(kind.to_owned()));

        if !is_diff {
            row("Impedance (Z0)", ohms(modes.single));
            row("Propagation Delay", delay(modes.single));
            row("Inductance", inductance(modes.single));
            row("Capacitance", capacitance(modes.single));
            row("Effective Dielectric Constant", permittivity(modes.single));
        } else {
            row("Diff Impedance", ohms(modes.differential()));
            row(
                "Coupling Coefficient",
                modes.coupling_k().map(|k| format!("{:.2} %", 100.0 * k)),
            );
            row("Odd Mode Impedance", ohms(modes.odd));
            row("Even Mode Impedance", ohms(modes.even));
            row("Common Mode Impedance", ohms(modes.common()));
            row("Odd Mode Propagation Delay", delay(modes.odd));
            row("Even Mode Propagation Delay", delay(modes.even));
            row("Odd Mode Inductance", inductance(modes.odd));
            row("Odd Mode Capacitance", capacitance(modes.odd));
            row("Effective Dielectric Constant", permittivity(modes.odd.or(modes.even)));
        }

        if let Some(res) = res {
            row("Worker Time", Some(format!("{:.2} ms", res.profile.total_ns as f64 * 1e-6)));
        }
        rows
    }

    // =========================================================================
    // PARAMETER SEARCH TAB
    // =========================================================================

    fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        let view = SearchView {
            unit: self.unit,
            can_run: self.draft_config.validate().is_ok(),
            is_busy: false,
            progress: None,
        };
        match self.search.ui(ui, &self.draft_config, view) {
            Some(SearchAction::Run) => {
                let ctx = ui.ctx().clone();
                self.trigger_param_search(None, &ctx);
            }
            Some(SearchAction::Stop) => self.stop_search(),
            Some(SearchAction::Apply(i)) => {
                let point = &self.search.points()[i];
                self.draft_config = point.config.clone();
                self.active_config = point.config.clone();
                self.results = Some(point.results.clone());
                self.selected_layer = Some(self.draft_config.signal_layer_index);
            }
            None => {}
        }
    }
}

/// The width of the guards, and a checkbox to flood the board with ground instead.
fn guard_width_row(
    ui: &mut egui::Ui,
    width_m: &mut Option<f64>,
    default_width_m: f64,
    unit: LengthUnit,
    is_dirty: bool,
) {
    let was_flood = width_m.is_none();
    let mut flood = was_flood;
    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.add_sized([36.0, 22.0], egui::Label::new(egui::RichText::new("CW").weak()));
            let size = [ui.available_width().max(54.0), 22.0];
            with_dirty_outline(ui, is_dirty, |ui| match width_m {
                Some(width_m) => {
                    let mut value = unit.from_m(*width_m);
                    let number = egui::DragValue::new(&mut value)
                        .speed(unit.drag_speed_in_unit())
                        .range(unit.from_m(0.05e-3)..=unit.from_m(20.0e-3));
                    let number = ui.add_sized(size, number).on_hover_text(
                        "Width of each guard at the bottom of the copper. Its sides slope like the \
                         trace's.",
                    );
                    if number.changed() {
                        *width_m = unit.to_m(value);
                    }
                }
                None => {
                    ui.add_enabled_ui(false, |ui| ui.add_sized(size, egui::Button::new("Board edge")));
                }
            });
        },
        |ui| {
            ui.checkbox(&mut flood, "Flood")
                .on_hover_text("Fill the layer with ground up to the edge of the model");
        },
    );
    if flood != was_flood {
        *width_m = (!flood).then_some(default_width_m);
    }
}

impl Page2d for TransmissionLine2dDriver {
    fn page_title(&self) -> &'static str {
        "Transmission Line"
    }

    fn page_icon(&self) -> MaterialIcon {
        icons::ICON_LINEAR_SCALE
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(runner) = self.runner.as_mut()
            && let Some(outcome) = runner.poll()
        {
            self.runner = None;
            match outcome {
                Ok(res) => {
                    record_worker_profile(&res.profile);
                    self.last_error = None;
                    if self.search.is_running() {
                        self.handle_search_result(res, ctx);
                        if !self.search.is_running() {
                            self.profile_session = None;
                        }
                    } else {
                        self.results = Some(res);
                        self.profile_session = None;
                    }
                }
                Err(err) => {
                    self.last_error = Some(err.clone());
                    self.search.fail(err);
                    self.profile_session = None;
                }
            }
        }
    }

    fn is_running(&self) -> bool {
        self.runner.is_some() || self.search.is_running()
    }

    fn page_ui(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            let search_title = self.search.tab_title();
            sub_tab_bar(
                ui,
                &mut self.sub_tab,
                &[
                    (PageSubTab::Calculator, "Calculator"),
                    (PageSubTab::Search, &search_title),
                ],
            );

            match self.sub_tab {
                PageSubTab::Calculator => self.calculator_ui(ui),
                PageSubTab::Search => self.search_tab_ui(ui),
            }
        });
    }

    fn workbench_data(&self) -> Option<Workbench2dData<'_>> {
        let res = match self.search.inspected() {
            Some((_, point)) => &point.results,
            None => self.results.as_ref()?,
        };
        Some(Workbench2dData {
            scene: Some(&res.scene),
            discrete: &res.discrete,
            report: &res.mesh,
            solutions: &res.solutions,
        })
    }
}

/// Interactive `egui` page for 2D quasi-TEM transmission-line cross-section design,
/// wrapped in [`Workbench2dUi`].
pub struct TransmissionLine2dPage {
    shell: Workbench2dUi<TransmissionLine2dDriver>,
}

impl Default for TransmissionLine2dPage {
    fn default() -> Self {
        Self::new()
    }
}

impl TransmissionLine2dPage {
    pub fn new() -> Self {
        Self {
            shell: Workbench2dUi::new(TransmissionLine2dDriver::new()),
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.shell.set_profiler(profiler);
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.shell.ui(ui);
    }
}

#[cfg(test)]
mod ui_tests {
    use std::time::{Duration, Instant};

    use egui_kittest::{Harness, kittest::{NodeT as _, Queryable as _}};
    use visualiser_ui::ui::theme;

    use super::*;

    fn harness(driver: TransmissionLine2dDriver) -> Harness<'static, TransmissionLine2dDriver> {
        Harness::builder()
            .with_size([1280.0, 800.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, drv: &mut TransmissionLine2dDriver| {
                    drv.poll(ui.ctx());
                    egui::CentralPanel::default().show(ui, |ui| drv.page_ui(ui));
                },
                driver,
            )
    }

    #[test]
    fn mount_does_not_autostart_and_renders_all_tabs() {
        let mut h = harness(TransmissionLine2dDriver::new());
        h.run();
        assert!(h.state().runner.is_none(), "must not auto-start solve on mount");
        assert!(h.state().results.is_none());
        assert!(!h.state().search.is_running());

        h.get_by_label_contains("Parameter Search").click();
        h.run();
        assert_eq!(h.state().sub_tab, PageSubTab::Search);

        h.get_by_label("Calculator").click();
        h.run();
        assert_eq!(h.state().sub_tab, PageSubTab::Calculator);
    }

    #[test]
    fn ui_controls_bind_to_draft_config_and_build_valid_scene() {
        let mut driver = TransmissionLine2dDriver::new();
        driver.draft_config = TransmissionLine2dConfig::default();
        let mut h = harness(driver);
        h.run();

        // Toggle coplanar guard checkbox
        h.get_by_label("Coplanar guard").click();
        h.run();
        let guard = |h: &Harness<'_, TransmissionLine2dDriver>| h.state().draft_config.coplanar_guard;
        let trace_width_m = h.state().draft_config.trace_bottom_width_m();
        assert_eq!(guard(&h).unwrap().guard_width_m, Some(trace_width_m));
        h.state().draft_config.build().expect("guarded scene builds");
        h.get_by_label("Flood").click();
        h.run();
        assert_eq!(guard(&h).unwrap().guard_width_m, None);
        h.state().draft_config.build().expect("GCPW scene builds");
        h.get_by_label("Flood").click();
        h.run();
        assert_eq!(guard(&h).unwrap().guard_width_m, Some(trace_width_m));

        // Toggle Trace Etch between Angle and top width modes
        h.get_by_label("W0").click();
        h.run();
        assert!(matches!(
            h.state().draft_config.trace_etch,
            TraceEtch::TopWidthM(_)
        ));
        h.state().draft_config.build().expect("top width mode scene builds");

        h.get_by_label("Angle").click();
        h.run();
        assert!(matches!(
            h.state().draft_config.trace_etch,
            TraceEtch::AngleDeg(_)
        ));
        h.state()
            .draft_config
            .build()
            .expect("Angle mode scene builds");

        // Add top soldermask via stackup editor and verify signal_layer_index remapping
        h.get_by_label("+ Top Mask").click();
        h.run();
        assert!(matches!(
            h.state().draft_config.stackup.layers[0].kind,
            pcb_stackup::StackupLayerKind::Dielectric {
                kind: pcb_stackup::DielectricKind::SolderMask,
                ..
            }
        ));
        assert_eq!(h.state().draft_config.signal_layer_index, 1);
        h.state()
            .draft_config
            .build()
            .expect("masked scene builds cleanly");
    }

    /// Broadside traces bring their second signal layer, and the layer list keeps both.
    #[test]
    fn broadside_toggle_locks_two_signal_layers() {
        let mut h = harness(TransmissionLine2dDriver::new());
        h.run();
        let original = h.state().draft_config.clone();
        assert!(h.query_by_label_contains("Broadside Spacing").is_none());
        h.get_by_label("Broadside").click();
        h.run();
        let draft = |h: &Harness<'_, TransmissionLine2dDriver>| h.state().draft_config.clone();
        let layers = draft(&h).signal_layers().unwrap();
        assert_eq!(draft(&h).broadside, Some(crate::Broadside2d::default()));
        assert_eq!(draft(&h).plane_below_index(), None);
        assert!(h.query_by_label_contains("Broadside Spacing").is_some());
        assert!(h.query_by_label("Active signal:").is_none());
        // There is no even mode without ground
        assert!(!draft(&h).targets().contains(&LineTarget::ZComm));

        // Neither button can break the pair up, and ground goes below both layers
        h.get_by_label("+ Signal").click_accesskit();
        h.run();
        let remove: Vec<_> = h.query_all_by_label("×").collect();
        assert_eq!(remove.len(), draft(&h).stackup.layers.len());
        remove[layers[0]].click_accesskit();
        h.run();
        assert_eq!(draft(&h).signal_layers().unwrap(), layers);
        h.get_by_label("+ Ground").click_accesskit();
        h.run();
        assert_eq!(draft(&h).signal_layers().unwrap(), layers);
        assert!(draft(&h).plane_below_index().is_some());
        assert!(draft(&h).targets().contains(&LineTarget::ZComm));
        draft(&h).build().expect("broadside scene with ground builds");

        // Back to one layer
        let mut h = harness(TransmissionLine2dDriver::new());
        h.run();
        for _ in 0..2 {
            h.get_by_label("Broadside").click();
            h.run();
        }
        assert_eq!(draft(&h).broadside, None);
        assert_eq!(draft(&h).signal_layers().unwrap(), original.signal_layers().unwrap());
        assert_eq!(draft(&h).plane_below_index(), original.plane_below_index());
    }

    type PageHarness = Harness<'static, TransmissionLine2dDriver>;

    fn setup(label: &str) -> TransmissionLine2dConfig {
        let mut setups = TransmissionLine2dConfig::presets().into_iter();
        setups.find(|setup| setup.label == label).unwrap()
    }

    /// The page with `config` as its design.
    fn page_with(config: TransmissionLine2dConfig) -> PageHarness {
        let mut driver = TransmissionLine2dDriver::new();
        driver.selected_layer = None;
        driver.draft_config = config;
        let mut h = harness(driver);
        h.run();
        h
    }

    /// The middle of every label `text` in the stackup's diagram, which is painted without widgets.
    fn painted(h: &PageHarness, text: &str) -> Vec<egui::Pos2> {
        fn visit(shape: &egui::Shape, text: &str, found: &mut Vec<egui::Pos2>) {
            match shape {
                egui::Shape::Vec(shapes) => shapes.iter().for_each(|s| visit(s, text, found)),
                egui::Shape::Text(t) if t.galley.text() == text => {
                    found.push(t.visual_bounding_rect().center());
                }
                _ => {}
            }
        }
        // The layer list and the parameters have the same symbols. The list is above the diagram,
        // cut off where it scrolls, and the parameters are in the next column.
        let parameters_x = h.get_by_label("Size Unit").rect().left();
        let list = h.get_by_label("L0:").rect();
        let list_clip = h.output().shapes.iter().map(|clipped| clipped.clip_rect);
        let list_bottom = list_clip
            .filter(|clip| clip.contains(list.center()) && clip.height() < 200.0)
            .map(|clip| clip.bottom())
            .fold(list.bottom(), f32::max);
        let mut found = Vec::new();
        h.output().shapes.iter().for_each(|clipped| visit(&clipped.shape, text, &mut found));
        found.retain(|pos| pos.x < parameters_x && pos.y > list_bottom);
        found
    }

    fn pick(h: &mut PageHarness, from: &str, to: &str) {
        h.get_by(|n| {
            n.role() == egui::accesskit::Role::ComboBox && n.value().as_deref() == Some(from)
        })
        .click();
        h.run();
        h.get_by_label(to).click();
        h.run();
    }

    /// One trace or a pair on each layer, with and without guards, all from the controls.
    #[test]
    fn broadside_controls_reach_every_structure() {
        let mut h = page_with(setup("Microstrip Single"));
        h.get_by_label("Broadside").click();
        h.run();
        let draft = |h: &PageHarness| h.state().draft_config.clone();
        assert_eq!(draft(&h).stackup, setup("Microstrip Broadside Pair").stackup);

        pick(&mut h, "one trace per layer", "pair on each layer");
        assert!(draft(&h).has_pair_per_layer() && draft(&h).broadside.is_some());
        assert!(h.query_by_label("Spacing (mm)").is_some());
        draft(&h).build().expect("mirrored pair builds");

        h.get_by_label("Coplanar guard").click();
        h.run();
        assert!(draft(&h).coplanar_guard.is_some() && draft(&h).broadside.is_some());
        draft(&h).build().expect("guarded mirrored pair builds");

        pick(&mut h, "pair on each layer", "one trace per layer");
        assert!(!draft(&h).has_pair_per_layer() && draft(&h).is_coupled());
        assert!(h.query_by_label("Spacing (mm)").is_none());
        draft(&h).build().expect("guarded pair builds");

        // The guards and the traces stay when broadside is switched off
        h.get_by_label("Broadside").click();
        h.run();
        assert!(draft(&h).broadside.is_none() && draft(&h).coplanar_guard.is_some());
        assert!(!draft(&h).is_coupled());
        pick(&mut h, "single-ended", "differential");
        draft(&h).build().expect("guarded pair on one layer builds");
    }

    /// The field changes the design and the diagram.
    #[test]
    fn broadside_spacing_is_edited_and_drawn() {
        let mut h = page_with(setup("Microstrip Broadside Mirrored Pair"));
        assert_eq!((painted(&h, "BS = 0").len(), painted(&h, "BS").len()), (1, 0));
        for label in ["T0", "T1", "H0", "H1", "H2"] {
            assert_eq!(painted(&h, label).len(), 1, "{label}");
        }

        let field = |h: &PageHarness| {
            let label = h.get_by_label("Broadside Spacing (mm)").rect();
            let is_below = |r: egui::Rect| {
                (0.0..30.0).contains(&(r.top() - label.bottom())) && label.x_range().intersects(r.x_range())
            };
            h.get_all_by_role(egui::accesskit::Role::SpinButton)
                .map(|n| n.rect())
                .find(|rect| is_below(*rect))
                .expect("a field for BS")
        };
        let click = |h: &mut PageHarness, pos: egui::Pos2| {
            h.hover_at(pos);
            h.drag_at(pos);
            h.drop_at(pos);
            h.run();
        };
        let pos = field(&h).center();
        click(&mut h, pos);
        h.key_press_modifiers(egui::Modifiers::COMMAND, egui::Key::A);
        h.event(egui::Event::Text("0.3".to_owned()));
        h.key_press(egui::Key::Enter);
        h.run();
        let offset_m = h.state().draft_config.broadside.unwrap().offset_m;
        assert!((offset_m - 0.3e-3).abs() < 1e-9, "{offset_m}");
        assert!(h.state().is_dirty());

        // The label is between the layers
        let y = |text: &str| painted(&h, text)[0].y;
        assert!(y("T0") < y("BS") && y("BS") < y("T1"));
        assert!(painted(&h, "BS = 0").is_empty());

        // With values instead of symbols
        h.state_mut().show_numeric_diagram = true;
        h.run();
        assert_eq!(painted(&h, "0.30 mm").len(), 1);

        // The button beside it searches for the offset
        let mut pos = field(&h).right_center();
        pos.x += 20.0;
        click(&mut h, pos);
        assert_eq!(h.state().search.searched_param(), Some(LineParam::BroadsideOffset));
    }

    /// What is locked while broadside is on, with the stackup's rows in view.
    #[test]
    fn broadside_stackup_rows_are_locked() {
        use egui::accesskit::Role;

        let row_combos = |h: &PageHarness, value: &str| {
            h.get_all_by_role(Role::ComboBox).filter(|n| n.value().as_deref() == Some(value)).count()
        };
        let mut h = page_with(setup("Stripline Single"));
        assert_eq!((row_combos(&h, "Signal"), row_combos(&h, "Ground")), (1, 2));
        assert!(!h.get_by_label("+ Signal").accesskit_node().is_disabled());

        h.get_by_label("Broadside").click();
        h.run();
        assert_eq!((row_combos(&h, "Signal"), row_combos(&h, "Ground")), (0, 0));
        assert!(h.get_by_label("+ Signal").accesskit_node().is_disabled());
        assert!(!h.get_by_label("+ Ground").accesskit_node().is_disabled());
        let layers = h.state().draft_config.signal_layers().unwrap();
        for (i, remove) in h.get_all_by_label("×").enumerate() {
            if layers.contains(&i) {
                assert!(remove.accesskit_node().is_disabled(), "L{i}");
            }
        }
        // The planes can go, and the model then gets air in their place
        h.get_all_by_label("×").next().unwrap().click_accesskit();
        h.run();
        let draft = &h.state().draft_config;
        assert_eq!(draft.plane_above_index(), None);
        assert!(draft.air_above_m >= draft.side_margin_m);
        draft.build().expect("broadside line with one plane builds");

        h.get_by_label("Broadside").click();
        h.run();
        assert!(!h.get_by_label("+ Signal").accesskit_node().is_disabled());
    }

    #[test]
    fn broadside_checkbox_says_why_it_is_disabled() {
        let shielded = TransmissionLine2dConfig {
            stackup: pcb_stackup::PcbStackup::standard_4layer(0.2e-3, 4.2, 0.8e-3, 4.4, 0.035e-3),
            ..Default::default()
        };
        let mut h = page_with(shielded.clone());
        let checkbox = h.get_by_label("Broadside");
        assert!(checkbox.accesskit_node().is_disabled());
        checkbox.hover();
        h.run_steps(40);
        assert!(h.query_by_label_contains("no ground between them").is_some());
        h.get_by_label("Broadside").click();
        h.run();
        assert_eq!(h.state().draft_config, shielded);
    }

    /// Solves from the button, and shows what the line has: no even mode without ground.
    #[test]
    fn broadside_results_are_shown() {
        for (label, missing) in [("Microstrip Broadside Pair", 4), ("Stripline Broadside Pair", 0)] {
            let mut h = page_with(setup(label));
            let is_calculate = |n: &egui_kittest::kittest::AccessKitNode<'_>| {
                n.role() == egui::accesskit::Role::Button
                    && n.label().is_some_and(|l| l.contains("Calculate"))
            };
            h.get_by(is_calculate).click();
            h.run_steps(4);
            let deadline = Instant::now() + Duration::from_secs(30);
            while h.state().results.is_none() && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(15));
                h.step();
            }
            h.run();
            assert!(!h.state().is_dirty() && h.state().last_error.is_none());
            assert!(h.query_by_label("Broadside Differential").is_some());
            assert_eq!(h.query_all_by_label("—").count(), missing, "{label}");
            let results = h.state().results.as_ref().unwrap();
            assert!(results.mesh.warnings.is_empty(), "{:?}", results.mesh.warnings);
            let z_diff = results.modes().differential().unwrap().z0_ohms;
            assert!(h.query_by_label(&format!("{z_diff:.2} Ω")).is_some());
        }
    }

    /// Each setup of the picker can be switched off and on again, and is drawn with both layers.
    #[test]
    fn broadside_setups_load_and_toggle() {
        let setups = TransmissionLine2dConfig::presets();
        let broadside: Vec<_> = setups.into_iter().filter(|s| s.broadside.is_some()).collect();
        assert_eq!(broadside.len(), 8);
        for setup in broadside {
            let mut h = page_with(setup.clone());
            assert_eq!((painted(&h, "T1").len(), painted(&h, "BS = 0").len()), (1, 1));
            h.get_by_label("Broadside").click();
            h.run();
            let off = h.state().draft_config.clone();
            assert_eq!((off.broadside, &off.topology), (None, &setup.topology));
            off.build().unwrap_or_else(|e| panic!("{}: {e}", setup.label));
            assert!(painted(&h, "T1").is_empty() && painted(&h, "BS = 0").is_empty());
            h.get_by_label("Broadside").click();
            h.run();
            let on = &h.state().draft_config;
            assert_eq!(on.broadside, setup.broadside);
            on.build().unwrap_or_else(|e| panic!("{}: {e}", setup.label));
        }
    }

    /// Picking a setup replaces the whole design and solves it.
    #[test]
    fn setup_picker_filters_and_loads_a_setup() {
        let mut h = harness(TransmissionLine2dDriver::new());
        h.run();
        h.get_by_label("Microstrip Single").click();
        h.run();
        for setup in TransmissionLine2dConfig::presets() {
            assert!(h.query_all_by_label(&setup.label).next().is_some(), "{}", setup.label);
        }
        // The search box has the focus
        h.event(egui::Event::Text("strip coplanar diff".to_owned()));
        h.run();
        assert!(h.query_by_label("Stripline Single").is_none());
        assert!(h.query_by_label("Microstrip Coplanar Differential").is_some());
        assert!(h.state().runner.is_none());

        h.get_by_label("Stripline Coplanar Differential").click();
        h.run_steps(4);
        let picked = &h.state().draft_config;
        assert!(TransmissionLine2dConfig::presets().contains(picked));
        assert_eq!(picked.label, "Stripline Coplanar Differential");
        assert!(h.state().runner.is_some() || h.state().results.is_some());
        assert!(h.query_by_label("Microstrip Coplanar Differential").is_none(), "still open");

        // Escape closes it and leaves the design alone
        h.get_by_label("Stripline Coplanar Differential").click();
        h.run_steps(4);
        assert!(h.query_by_label("Stripline Single").is_some());
        h.key_press(egui::Key::Escape);
        h.run_steps(4);
        assert!(h.query_by_label("Stripline Single").is_none());
        assert_eq!(h.state().draft_config.label, "Stripline Coplanar Differential");
    }

    #[test]
    fn calculate_button_runs_solver_and_populates_impedance() {
        let mut h = harness(TransmissionLine2dDriver::new());
        h.run();

        h.get_by(|n| {
            n.role() == egui::accesskit::Role::Button
                && n.label().is_some_and(|l| l.contains("Calculate"))
        })
        .click();
        // Not `run`: the solve can finish, and ask for a repaint, at any moment
        h.run_steps(4);
        assert!(h.state().runner.is_some() || h.state().results.is_some());

        let deadline = Instant::now() + Duration::from_secs(15);
        while h.state().results.is_none() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(15));
            h.step();
        }

        let res = h
            .state()
            .results
            .as_ref()
            .expect("Calculate should complete 2D solve");
        let z0 = res.modes().single.expect("single-ended mode present").z0_ohms;
        assert!(
            (40.0..=60.0).contains(&z0),
            "default 50Ω microstrip Z0 out of range: {z0:.2}"
        );
        assert!(!h.state().is_dirty());
    }

    #[test]
    fn search_button_tunes_the_draft_to_the_target() {
        let mut driver = TransmissionLine2dDriver::new();
        driver.draft_config = TransmissionLine2dConfig::default();
        driver.draft_config.resolution_m = 0.06e-3;
        driver.search.form.target_value = 60.0;
        driver.sub_tab = PageSubTab::Search;
        let mut h = harness(driver);
        h.run();
        h.get_by_label_contains("Run Search").click();
        h.step();
        assert!(h.state().is_running());

        let deadline = Instant::now() + Duration::from_secs(60);
        while h.state().is_running() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(15));
            h.step();
        }
        let page = h.state();
        let best = page.search.best().expect("search should finish");
        assert!(best.target_error.abs() <= page.search.form.tolerance);
        assert_eq!(page.draft_config, best.config);
        assert!(!page.is_dirty());
        let z0 = page.results.as_ref().unwrap().modes().single.unwrap().z0_ohms;
        assert_eq!(z0, best.measured_value);
    }
}
