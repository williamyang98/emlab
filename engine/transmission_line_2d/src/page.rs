//! Interactive 2D Electrostatic Transmission Line Designer page (`TransmissionLine2dPage`),
//! hosted inside [`electrostatic_2d_ui::Workbench2dUi`] (`Transmission Line | Workbench | Profiler`).
//!
//! Layout matches `transmission_line_3d`:
//! - `Calculator` (default): full-width 3-column workspace — **Stackup** (presets + topology +
//!   coplanar guard + compact layer list + 2D schematic cross-section), **Parameters** (2-column
//!   symbolic inputs with orange dirty outlines and inline `🔍` goal-seek buttons + collapsible
//!   mesh settings), and **Impedance** (`Z0 target` + live key-value readout table + explicit
//!   `Calculate`).
//! - `Parameter Search (N)`: non-blocking weighted binary search (analytical warm-start + 2D
//!   worker solves), convergence graph, and saved search-point table (`Inspect` in Workbench /
//!   `Apply`).

use egui_extras::{Size, StripBuilder};
use electrostatic_2d::{RunningSolve2d, TemResults2d};
use electrostatic_2d_ui::{
    CpuScope, Page2d, ProfileSession, Workbench2dData, Workbench2dUi, param_dielectric_er_row,
    param_length_row, profile_session, record_worker_profile, sub_tab_bar, with_dirty_outline,
};
use pcb_stackup::{
    CopperUnit, LengthUnit, StackupLayerKind,
    ui::{DiagramGuard, DiagramOverlay, compact_stackup_list_ui, stackup_diagram_ui},
};
use rf_math::{LineMode, LineParam, LineTarget};
use search_ui::{SearchAction, SearchPage as _, SearchPanel, SearchView};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, MaterialIcon, Tone, icons},
};

use crate::{CoplanarGuard2d, SignalTopology2d, TraceEtch, TransmissionLine2dConfig};

mod search;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Calculator,
    Search,
}

struct TransmissionLine2dDriver {
    active_config: TransmissionLine2dConfig,
    draft_config: TransmissionLine2dConfig,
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
    show_advanced_params: bool,

    search: SearchPanel<TransmissionLine2dConfig>,
}

impl TransmissionLine2dDriver {
    fn new() -> Self {
        let config = TransmissionLine2dConfig::microstrip_50ohm_fr4();
        let search = SearchPanel::new(&config);
        let selected_layer = Some(config.signal_layer_index);
        Self {
            active_config: config.clone(),
            draft_config: config,
            runner: None,
            results: None,
            last_error: None,
            profile_session: None,
            sub_tab: PageSubTab::Calculator,
            unit: LengthUnit::Mm,
            copper_unit: CopperUnit::Oz,
            selected_layer,
            show_numeric_diagram: false,
            show_advanced_params: false,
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

    fn diagram_overlay(&self) -> DiagramOverlay {
        let cfg = &self.draft_config;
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
        DiagramOverlay {
            signal_layer: Some(cfg.signal_layer_index),
            trace_widths_m,
            trace_top_widths_m,
            pair_gap_m,
            trace_polarities,
            guard,
            ref_plane_below: cfg.plane_below_index(),
            ref_plane_above: cfg.plane_above_index(),
            show_numeric_values: self.show_numeric_diagram,
            subtitle: None,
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

    fn guard_gap_is_dirty(&self) -> bool {
        self.results.is_none()
            || self.draft_config.coplanar_guard.map(|g| g.gap_m)
                != self.active_config.coplanar_guard.map(|g| g.gap_m)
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
                egui::ComboBox::from_id_salt("tline_2d:preset")
                    .width((ui.available_width() - 4.0).max(120.0))
                    .selected_text(&self.draft_config.label)
                    .show_ui(ui, |ui| {
                        for preset in TransmissionLine2dConfig::presets() {
                            let selected = preset.label == self.draft_config.label;
                            if ui.selectable_label(selected, &preset.label).clicked() {
                                self.draft_config = preset;
                                self.selected_layer = Some(self.draft_config.signal_layer_index);
                                self.search.sync_with_config(&self.draft_config);
                                self.trigger_solve(ctx);
                            }
                        }
                    });
            });
            ui.add_space(4.0);

            // Single-Ended / Differential + Coplanar Guard checkbox
            let mut has_guard = self.draft_config.coplanar_guard.is_some();
            let mut guard_toggled = false;
            let mut topo_changed = false;
            let topo_dirty = self.results.is_none()
                || self.draft_config.is_coupled() != self.active_config.is_coupled();
            let guard_toggle_dirty = self.results.is_none()
                || self.draft_config.coplanar_guard.is_some()
                    != self.active_config.coplanar_guard.is_some();

            egui::Sides::new().shrink_left().show(
                ui,
                |ui| {
                    let is_diff = self.draft_config.is_coupled();
                    let topo_label = if is_diff {
                        "differential"
                    } else {
                        "single-ended"
                    };
                    let combo_w = (ui.available_width() - 4.0).clamp(100.0, 170.0);
                    with_dirty_outline(ui, topo_dirty, |ui| {
                        egui::ComboBox::from_id_salt("tline_2d:topo_combo")
                            .width(combo_w)
                            .selected_text(topo_label)
                            .show_ui(ui, |ui| {
                                if ui.selectable_label(!is_diff, "single-ended").clicked()
                                    && is_diff
                                {
                                    let w = match self.draft_config.topology {
                                        SignalTopology2d::DifferentialPair { width_m, .. }
                                        | SignalTopology2d::SingleEnded { width_m } => width_m,
                                    };
                                    self.draft_config.topology =
                                        SignalTopology2d::SingleEnded { width_m: w };
                                    topo_changed = true;
                                }
                                if ui.selectable_label(is_diff, "differential").clicked()
                                    && !is_diff
                                {
                                    let w = match self.draft_config.topology {
                                        SignalTopology2d::SingleEnded { width_m }
                                        | SignalTopology2d::DifferentialPair { width_m, .. } => {
                                            width_m
                                        }
                                    };
                                    self.draft_config.topology =
                                        SignalTopology2d::DifferentialPair {
                                            width_m: w,
                                            gap_m: (0.6 * w).clamp(0.15e-3, 1.5e-3),
                                        };
                                    topo_changed = true;
                                }
                            });
                    });
                },
                |ui| {
                    with_dirty_outline(ui, guard_toggle_dirty, |ui| {
                        if ui.checkbox(&mut has_guard, "Coplanar guard").changed() {
                            guard_toggled = true;
                        }
                    });
                },
            );
            if topo_changed {
                self.search.sync_with_config(&self.draft_config);
            }
            if guard_toggled {
                self.draft_config.coplanar_guard = has_guard.then_some(CoplanarGuard2d {
                    gap_m: 0.25e-3,
                    guard_width_m: None,
                });
                self.search.sync_with_config(&self.draft_config);
            }
            ui.add_space(6.0);

            // Compact ordered layer list
            egui::ScrollArea::vertical()
                .id_salt("tline_2d:compact_layers_scroll")
                .max_height(175.0)
                .show(ui, |ui| {
                    let table_resp = compact_stackup_list_ui(
                        ui,
                        &mut self.draft_config.stackup,
                        &mut self.selected_layer,
                        Some(self.draft_config.signal_layer_index),
                    );
                    if let Some(new_sig) = table_resp.remapped_active_signal {
                        self.draft_config.signal_layer_index = new_sig;
                    }
                    if table_resp.changed {
                        self.search.sync_with_config(&self.draft_config);
                    }
                });

            // Active signal layer selector when multiple signal layers exist
            let sig_indices = self.draft_config.stackup.signal_layer_indices();
            if sig_indices.len() > 1 {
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
            let overlay = self.diagram_overlay();
            stackup_diagram_ui(
                ui,
                &self.draft_config.stackup,
                self.unit,
                &overlay,
                &mut self.selected_layer,
            );
        });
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
        let guard_dirty = self.guard_gap_is_dirty();
        let etch_dirty = self.results.is_none()
            || self.draft_config.trace_etch != self.active_config.trace_etch;
        let mesh_dirty = self.field_dirty_f64(
            self.draft_config.resolution_m,
            self.active_config.resolution_m,
        ) || self.field_dirty_f64(
            self.draft_config.max_cell_m,
            self.active_config.max_cell_m,
        ) || self.field_dirty_f64(
            self.draft_config.max_ratio,
            self.active_config.max_ratio,
        ) || self.field_dirty_f64(
            self.draft_config.air_above_m,
            self.active_config.air_above_m,
        ) || self.field_dirty_f64(
            self.draft_config.air_below_m,
            self.active_config.air_below_m,
        ) || self.field_dirty_f64(
            self.draft_config.side_margin_m,
            self.active_config.side_margin_m,
        );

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

        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Parameters");
                },
                |ui| {
                    with_dirty_outline(ui, mesh_dirty, |ui| {
                        let gear_btn = ui
                            .selectable_label(
                                self.show_advanced_params,
                                ui::icon_text(icons::ICON_SETTINGS, ""),
                            )
                            .on_hover_text("Mesh & padding settings");
                        if gear_btn.clicked() {
                            self.show_advanced_params = !self.show_advanced_params;
                        }
                    });
                },
            );
            ui.add_space(6.0);

            egui::ScrollArea::vertical()
                .id_salt("tline_2d:params_scroll")
                .show(ui, |ui| {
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

                        // --- RIGHT SUB-COLUMN: Copper Unit, W, S, G, T0, Etch ---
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

                            // Coplanar Guard Gap (G)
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
                                    "G",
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
                                            egui::Label::new(
                                                egui::RichText::new(format!("T{si}"))
                                                    .weak(),
                                            ),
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

                            // Trace etch taper (default: sidewall angle θ; toggleable to Polar-style top width W2)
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
                                        .selectable_label(!is_angle_mode, "W2")
                                        .on_hover_text(
                                            "Polar-style explicit upper (top) trace width W2",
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
                                                "Copper sidewall etch angle from horizontal (90° = rectangular, 65°–75° = typical FR-4 acid etch)",
                                            );
                                        }
                                        TraceEtch::TopWidthM(w_top) => {
                                            ui.add_sized(
                                                [36.0, 22.0],
                                                egui::Label::new(egui::RichText::new("W2").weak()),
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
                                                "Upper (top) copper width W2 (W2 = W1 is rectangular)",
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
                                        format!("W2 = {} (EF {ef:.2})", self.unit.format(w_top))
                                    }
                                    TraceEtch::TopWidthM(_) => {
                                        format!("θ = {deg:.1}° (EF {ef:.2})")
                                    }
                                };
                                ui.weak(summary);
                            }
                        }
                    });

                    // Collapsible Solver & Mesh Options (gear icon in header)
                    if self.show_advanced_params {
                        ui.add_space(8.0);
                        ui.separator();
                        ui.strong("Mesh & Padding Options");
                        ui.add_space(4.0);

                        egui::Grid::new("tline_2d:adv_grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label("Fine step");
                                let mut res = self.unit.from_m(self.draft_config.resolution_m);
                                let d_res = self.field_dirty_f64(
                                    self.draft_config.resolution_m,
                                    self.active_config.resolution_m,
                                );
                                if with_dirty_outline(ui, d_res, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut res)
                                            .speed(self.unit.drag_speed_in_unit() * 0.25)
                                            .range(
                                                self.unit.from_m(0.005e-3)
                                                    ..=self.unit.from_m(0.2e-3),
                                            )
                                            .suffix(format!(" {}", self.unit.label())),
                                    )
                                })
                                .changed()
                                {
                                    self.draft_config.resolution_m = self.unit.to_m(res);
                                    if self.draft_config.max_cell_m < self.draft_config.resolution_m
                                    {
                                        self.draft_config.max_cell_m =
                                            self.draft_config.resolution_m;
                                    }
                                }
                                ui.end_row();

                                ui.label("Max outer cell");
                                let mut max_c = self.unit.from_m(self.draft_config.max_cell_m);
                                let d_max = self.field_dirty_f64(
                                    self.draft_config.max_cell_m,
                                    self.active_config.max_cell_m,
                                );
                                if with_dirty_outline(ui, d_max, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut max_c)
                                            .speed(self.unit.drag_speed_in_unit())
                                            .range(
                                                self.unit.from_m(self.draft_config.resolution_m)
                                                    ..=self.unit.from_m(5.0e-3),
                                            )
                                            .suffix(format!(" {}", self.unit.label())),
                                    )
                                })
                                .changed()
                                {
                                    self.draft_config.max_cell_m = self.unit.to_m(max_c);
                                }
                                ui.end_row();

                                ui.label("Grading ratio");
                                let d_rat = self.field_dirty_f64(
                                    self.draft_config.max_ratio,
                                    self.active_config.max_ratio,
                                );
                                with_dirty_outline(ui, d_rat, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut self.draft_config.max_ratio)
                                            .speed(0.01)
                                            .range(1.05..=1.6)
                                            .fixed_decimals(2),
                                    )
                                });
                                ui.end_row();

                                ui.label("Side margin");
                                let mut side = self.unit.from_m(self.draft_config.side_margin_m);
                                let d_side = self.field_dirty_f64(
                                    self.draft_config.side_margin_m,
                                    self.active_config.side_margin_m,
                                );
                                if with_dirty_outline(ui, d_side, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut side)
                                            .speed(self.unit.drag_speed_in_unit())
                                            .range(
                                                self.unit.from_m(0.2e-3)
                                                    ..=self.unit.from_m(20.0e-3),
                                            )
                                            .suffix(format!(" {}", self.unit.label())),
                                    )
                                })
                                .changed()
                                {
                                    self.draft_config.side_margin_m = self.unit.to_m(side);
                                }
                                ui.end_row();

                                ui.label("Air above / below");
                                let d_air = self.field_dirty_f64(
                                    self.draft_config.air_above_m,
                                    self.active_config.air_above_m,
                                ) || self.field_dirty_f64(
                                    self.draft_config.air_below_m,
                                    self.active_config.air_below_m,
                                );
                                ui.horizontal(|ui| {
                                    let mut above =
                                        self.unit.from_m(self.draft_config.air_above_m);
                                    let mut below =
                                        self.unit.from_m(self.draft_config.air_below_m);
                                    if with_dirty_outline(ui, d_air, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut above)
                                                .speed(self.unit.drag_speed_in_unit())
                                                .range(0.0..=self.unit.from_m(20.0e-3))
                                                .suffix(format!(" {}", self.unit.label())),
                                        )
                                    })
                                    .changed()
                                    {
                                        self.draft_config.air_above_m = self.unit.to_m(above);
                                    }
                                    ui.label("/");
                                    if with_dirty_outline(ui, d_air, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut below)
                                                .speed(self.unit.drag_speed_in_unit())
                                                .range(0.0..=self.unit.from_m(20.0e-3))
                                                .suffix(format!(" {}", self.unit.label())),
                                        )
                                    })
                                    .changed()
                                    {
                                        self.draft_config.air_below_m = self.unit.to_m(below);
                                    }
                                });
                                ui.end_row();
                            });
                    }
                });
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
        row("Type", Some(if is_diff { "Differential" } else { "Single-Ended" }.to_owned()));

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

    use egui_kittest::{Harness, kittest::Queryable as _};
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
        let mut h = harness(TransmissionLine2dDriver::new());
        h.run();

        // Toggle coplanar guard checkbox
        h.get_by_label("Coplanar guard").click();
        h.run();
        assert!(h.state().draft_config.coplanar_guard.is_some());
        h.state().draft_config.build().expect("GCPW scene builds");

        // Toggle Trace Etch between Angle and Polar W2 modes
        h.get_by_label("W2").click();
        h.run();
        assert!(matches!(
            h.state().draft_config.trace_etch,
            TraceEtch::TopWidthM(_)
        ));
        h.state().draft_config.build().expect("W2 mode scene builds");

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
