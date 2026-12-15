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
use electrostatic_2d_ui::{
    CpuScope, Page2d, ProfileSession, Workbench2dData, Workbench2dUi, param_dielectric_er_row,
    param_length_row, profile_session, record_worker_profile, sub_tab_bar, with_dirty_outline,
};
use pcb_stackup::{
    CopperUnit, LengthUnit, StackupLayerKind,
    ui::{DiagramGuard, DiagramOverlay, compact_stackup_list_ui, stackup_diagram_ui},
};
use rf_math::C0_SI;
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    report::{PlotData, PlotSeries},
    ui::{self, MaterialIcon, Tone, icons},
};

use crate::{
    AnalyticalSolveResult2d, CoplanarGuard2d, Monotonicity, ParametricSearchSpec2d, SearchParam2d,
    SearchPoint2d, SearchStatus, SearchTarget2d, SignalTopology2d, TraceEtch,
    TransmissionLine2dConfig, TransmissionLine2dResults, TransmissionLine2dRunner,
    WeightedBinarySearch, build_2d_search, solve_analytical_2d,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Calculator,
    Search,
}

/// UI-editable state for 2D Parametric Search (shared between inline `🔍` buttons and the
/// `Parameter Search` tab).
struct SearchFormState2d {
    param: SearchParam2d,
    target: SearchTarget2d,
    target_value: f64,
    tolerance: f64,
    bound_min: f64,
    bound_max: f64,
    monotonicity: Monotonicity,
    max_iterations: usize,
}

impl SearchFormState2d {
    fn from_config(config: &TransmissionLine2dConfig) -> Self {
        let target = if config.is_coupled() {
            SearchTarget2d::ZDiff
        } else {
            SearchTarget2d::Z0
        };
        let param = SearchParam2d::TraceWidth;
        let (bound_min, bound_max) = param.default_bounds(config);
        let monotonicity = param.default_monotonicity(target, config);
        Self {
            param,
            target,
            target_value: target.default_target(),
            tolerance: target.default_tolerance(),
            bound_min,
            bound_max,
            monotonicity,
            max_iterations: 10,
        }
    }

    fn sync_with_config(&mut self, config: &TransmissionLine2dConfig) {
        let avail_targets = SearchTarget2d::available_for(config);
        if !avail_targets.contains(&self.target) {
            self.target = avail_targets[0];
            self.target_value = self.target.default_target();
            self.tolerance = self.target.default_tolerance();
            self.monotonicity = self.param.default_monotonicity(self.target, config);
        }
        let avail_params = SearchParam2d::available_for(config);
        if !avail_params.contains(&self.param) {
            self.param = avail_params[0];
            let (lo, hi) = self.param.default_bounds(config);
            self.bound_min = lo;
            self.bound_max = hi;
            self.monotonicity = self.param.default_monotonicity(self.target, config);
        }
    }

    fn select_param(&mut self, param: SearchParam2d, config: &TransmissionLine2dConfig) {
        self.param = param;
        let (lo, hi) = param.default_bounds(config);
        self.bound_min = lo;
        self.bound_max = hi;
        self.monotonicity = param.default_monotonicity(self.target, config);
    }

    fn to_spec(&self) -> ParametricSearchSpec2d {
        let min_step = if self.param.is_length() { 2e-6 } else { 1e-3 };
        ParametricSearchSpec2d {
            param: self.param,
            target: self.target,
            target_value: self.target_value,
            tolerance: self.tolerance,
            bounds: (self.bound_min, self.bound_max),
            monotonicity: self.monotonicity,
            max_iterations: self.max_iterations,
            min_param_step: min_step,
        }
    }
}

/// Active non-blocking 2D electrostatic parametric search session.
struct ActiveSearch2d {
    base_config: TransmissionLine2dConfig,
    spec: ParametricSearchSpec2d,
    engine: WeightedBinarySearch,
    current_x: f64,
    current_config: TransmissionLine2dConfig,
}

struct TransmissionLine2dDriver {
    active_config: TransmissionLine2dConfig,
    draft_config: TransmissionLine2dConfig,
    runner: Option<TransmissionLine2dRunner>,
    results: Option<TransmissionLine2dResults>,
    last_error: Option<String>,
    profile_session: Option<ProfileSession>,

    // Page & Calculator UI state
    sub_tab: PageSubTab,
    unit: LengthUnit,
    copper_unit: CopperUnit,
    selected_layer: Option<usize>,
    show_numeric_diagram: bool,
    show_advanced_params: bool,

    // Parametric search state
    search_form: SearchFormState2d,
    active_search: Option<ActiveSearch2d>,
    search_points: Vec<SearchPoint2d>,
    search_status: Option<SearchStatus>,
    search_spec_snapshot: Option<ParametricSearchSpec2d>,
    analytical_reference: Option<AnalyticalSolveResult2d>,
    inspected_search_point: Option<usize>,
}

impl TransmissionLine2dDriver {
    fn new() -> Self {
        let config = TransmissionLine2dConfig::microstrip_50ohm_fr4();
        let search_form = SearchFormState2d::from_config(&config);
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
            search_form,
            active_search: None,
            search_points: Vec::new(),
            search_status: None,
            search_spec_snapshot: None,
            analytical_reference: None,
            inspected_search_point: None,
        }
    }

    fn is_dirty(&self) -> bool {
        self.results.is_none() || self.draft_config != self.active_config
    }

    fn spawn_solve(&mut self, cfg: &TransmissionLine2dConfig, ctx: &egui::Context) -> bool {
        let _mesh_scope = CpuScope::new("build_and_mesh_2d");
        let repaint_ctx = ctx.clone();
        match TransmissionLine2dRunner::start(cfg, move || {
            repaint_ctx.request_repaint();
        }) {
            Ok(runner) => {
                self.runner = Some(runner);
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
        self.active_search = None;
        self.inspected_search_point = None;
        let next = self.draft_config.clone();
        self.profile_session = Some(profile_session(format!("2D TLine: {}", next.label)));
        if self.spawn_solve(&next, ctx) {
            self.active_config = next;
        } else {
            self.profile_session = None;
        }
    }

    fn trigger_param_search(&mut self, param: Option<SearchParam2d>, ctx: &egui::Context) {
        if let Some(p) = param {
            self.search_form.select_param(p, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        let spec = self.search_form.to_spec();
        self.profile_session = Some(profile_session(format!(
            "2D TLine Search: {} → {}",
            spec.param.label(&self.draft_config),
            spec.target.label()
        )));

        // 1. Instant analytical reference when a closed-form model applies
        {
            let _analytic_scope = CpuScope::new("analytical_warm_start");
            self.analytical_reference = solve_analytical_2d(&self.draft_config, &spec);
        }

        // 2. Launch non-blocking 2D weighted binary search (warm-started from analytical solve)
        match build_2d_search(&self.draft_config, &spec) {
            Ok(engine) => {
                let Some(first_x) = engine.next_candidate() else {
                    self.last_error = Some("search produced no initial candidate".to_owned());
                    self.profile_session = None;
                    return;
                };
                let base_config = self.draft_config.clone();
                let mut first_cfg = base_config.clone();
                spec.param.set(&mut first_cfg, first_x);

                self.search_points.clear();
                self.search_status = Some(SearchStatus::Running);
                self.search_spec_snapshot = Some(spec.clone());
                self.inspected_search_point = None;

                if self.spawn_solve(&first_cfg, ctx) {
                    self.active_config = first_cfg.clone();
                    self.active_search = Some(ActiveSearch2d {
                        base_config,
                        spec,
                        engine,
                        current_x: first_x,
                        current_config: first_cfg,
                    });
                } else {
                    self.search_status = Some(SearchStatus::Failed(
                        self.last_error.clone().unwrap_or_default(),
                    ));
                    self.profile_session = None;
                }
            }
            Err(err) => {
                self.last_error = Some(err.clone());
                self.search_status = Some(SearchStatus::Failed(err));
                self.profile_session = None;
            }
        }
    }

    fn stop_search(&mut self) {
        if let Some(active) = self.active_search.take() {
            self.runner = None;
            self.profile_session = None;
            if let Some(best) = active.engine.best_eval_index() {
                self.search_status = Some(SearchStatus::MaxIterationsReached { best_index: best });
            } else {
                self.search_status = None;
            }
        }
    }

    fn handle_search_result(
        &mut self,
        res: TransmissionLine2dResults,
        ctx: &egui::Context,
    ) {
        let Some(mut active) = self.active_search.take() else {
            self.results = Some(res);
            return;
        };

        let Some(measured) = active.spec.target.extract_from_results(&res) else {
            let msg = format!(
                "Could not extract {} from 2D solve",
                active.spec.target.label()
            );
            self.last_error = Some(msg.clone());
            self.search_status = Some(SearchStatus::Failed(msg));
            self.results = Some(res);
            return;
        };

        let status = active.engine.record(active.current_x, measured);
        let point = SearchPoint2d {
            iteration: self.search_points.len() + 1,
            param_value: active.current_x,
            measured_value: measured,
            target_error: measured - active.spec.target_value,
            bracket: active.engine.current_bracket(),
            config: active.current_config.clone(),
            results: Some(res.clone()),
        };
        self.search_points.push(point);
        self.search_status = Some(status.clone());
        self.results = Some(res);

        if !status.is_finished()
            && let Some(next_x) = active.engine.next_candidate()
        {
            let mut next_cfg = active.base_config.clone();
            active.spec.param.set(&mut next_cfg, next_x);
            active.current_x = next_x;
            active.current_config = next_cfg.clone();
            if self.spawn_solve(&next_cfg, ctx) {
                self.active_config = next_cfg;
                self.active_search = Some(active);
            } else {
                self.search_status = Some(SearchStatus::Failed(
                    self.last_error.clone().unwrap_or_default(),
                ));
            }
        } else if let Some(best_idx) = status.best_index()
            && let Some(best_pt) = self.search_points.get(best_idx)
        {
            self.draft_config = best_pt.config.clone();
            self.active_config = best_pt.config.clone();
            if let Some(best_res) = &best_pt.results {
                self.results = Some(best_res.clone());
            }
            self.inspected_search_point = Some(best_idx);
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
        self.search_form.sync_with_config(&self.draft_config);
        let ctx = ui.ctx().clone();
        let mut pending_search_param: Option<SearchParam2d> = None;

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
                                self.search_form.sync_with_config(&self.draft_config);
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
                self.search_form.sync_with_config(&self.draft_config);
            }
            if guard_toggled {
                self.draft_config.coplanar_guard = has_guard.then_some(CoplanarGuard2d {
                    gap_m: 0.25e-3,
                    guard_width_m: None,
                });
                self.search_form.sync_with_config(&self.draft_config);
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
                        self.search_form.sync_with_config(&self.draft_config);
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
        pending_search_param: &mut Option<SearchParam2d>,
    ) {
        let is_searching = self.active_search.is_some();
        let active_search_param = self
            .active_search
            .as_ref()
            .map(|a| a.spec.param)
            .or_else(|| self.search_spec_snapshot.as_ref().map(|s| s.param));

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
                                let param = SearchParam2d::LayerThickness(*layer_idx);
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
                                    let param = SearchParam2d::LayerEpsilonR(*layer_idx);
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
                                active_search_param == Some(SearchParam2d::TraceWidth),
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
                                *pending_search_param = Some(SearchParam2d::TraceWidth);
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
                                    active_search_param == Some(SearchParam2d::PairGap),
                                    !is_searching,
                                    gap_dirty,
                                );
                                if s_search {
                                    *pending_search_param = Some(SearchParam2d::PairGap);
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
                                    active_search_param == Some(SearchParam2d::GuardGap),
                                    !is_searching,
                                    guard_dirty,
                                );
                                if g_search {
                                    *pending_search_param = Some(SearchParam2d::GuardGap);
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
        let is_searching = self.active_search.is_some();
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
                let target_lbl = match self.search_form.target {
                    SearchTarget2d::Z0 => "Z0 target",
                    SearchTarget2d::ZDiff => "Z_diff target",
                    _ => self.search_form.target.label(),
                };
                ui.label(egui::RichText::new(target_lbl).weak());
                ui.add_sized(
                    [ui.available_width(), 24.0],
                    egui::DragValue::new(&mut self.search_form.target_value)
                        .speed(0.5)
                        .range(0.01..=500.0)
                        .suffix(format!(" {}", self.search_form.target.unit())),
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
            if let Some(active) = &self.active_search {
                ui.add_space(6.0);
                let done = self.search_points.len();
                let max_it = active.spec.max_iterations.max(1);
                let frac = (done as f32 / max_it as f32).clamp(0.05, 1.0);
                let text = format!("Search #{}/{}", done + 1, max_it);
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
        let mut rows = Vec::new();
        let is_diff = self.draft_config.is_coupled();
        rows.push((
            "Type".to_owned(),
            if is_diff {
                "Differential".to_owned()
            } else {
                "Single-Ended".to_owned()
            },
        ));

        let res = self
            .results
            .as_ref()
            .filter(|r| r.z_diff_ohms().is_some() == is_diff);

        let delay_ps_cm = |eps: f64| -> f64 { (eps.max(1.0).sqrt() / C0_SI) * 1e10 };
        let ind_nh_cm = |z: f64, eps: f64| -> f64 { (z * eps.max(1.0).sqrt() / C0_SI) * 1e7 };
        let cap_pf_cm = |z: f64, eps: f64| -> f64 { (eps.max(1.0).sqrt() / (z * C0_SI)) * 1e10 };

        if !is_diff {
            let (z0, eps, c_pf_cm, l_nh_cm) = if let Some(res) = res {
                (
                    res.z0_ohms(),
                    res.eps_eff(),
                    res.c_pf_per_m().map(|v| v * 1e-2),
                    res.l_nh_per_m().map(|v| v * 1e-2),
                )
            } else {
                (None, None, None, None)
            };

            rows.push((
                "Impedance (Z0)".to_owned(),
                z0.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Propagation Delay".to_owned(),
                eps.map_or("—".to_owned(), |e| format!("{:.2} ps/cm", delay_ps_cm(e))),
            ));
            rows.push((
                "Inductance".to_owned(),
                l_nh_cm.map_or("—".to_owned(), |v| format!("{v:.3} nH/cm")),
            ));
            rows.push((
                "Capacitance".to_owned(),
                c_pf_cm.map_or("—".to_owned(), |v| format!("{v:.3} pF/cm")),
            ));
            rows.push((
                "Effective Dielectric Constant".to_owned(),
                eps.map_or("—".to_owned(), |e| format!("{e:.4}")),
            ));
        } else {
            let (z_diff, z_comm, z0o, z0e, k, eps_o, eps_e) = if let Some(res) = res {
                (
                    res.z_diff_ohms(),
                    res.z_comm_ohms(),
                    res.z_odd_ohms(),
                    res.z_even_ohms(),
                    res.coupling_k(),
                    res.eps_eff_odd(),
                    res.eps_eff_even(),
                )
            } else {
                (None, None, None, None, None, None, None)
            };

            rows.push((
                "Diff Impedance".to_owned(),
                z_diff.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Coupling Coefficient".to_owned(),
                k.map_or("—".to_owned(), |v| format!("{:.2} %", 100.0 * v)),
            ));
            rows.push((
                "Odd Mode Impedance".to_owned(),
                z0o.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Even Mode Impedance".to_owned(),
                z0e.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Common Mode Impedance".to_owned(),
                z_comm.map_or("—".to_owned(), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Odd Mode Propagation Delay".to_owned(),
                eps_o.map_or("—".to_owned(), |e| format!("{:.2} ps/cm", delay_ps_cm(e))),
            ));
            rows.push((
                "Even Mode Propagation Delay".to_owned(),
                eps_e.map_or("—".to_owned(), |e| format!("{:.2} ps/cm", delay_ps_cm(e))),
            ));
            rows.push((
                "Odd Mode Inductance".to_owned(),
                match (z0o, eps_o) {
                    (Some(z), Some(e)) => format!("{:.3} nH/cm", ind_nh_cm(z, e)),
                    _ => "—".to_owned(),
                },
            ));
            rows.push((
                "Odd Mode Capacitance".to_owned(),
                match (z0o, eps_o) {
                    (Some(z), Some(e)) => format!("{:.3} pF/cm", cap_pf_cm(z, e)),
                    _ => "—".to_owned(),
                },
            ));
            rows.push((
                "Effective Dielectric Constant".to_owned(),
                eps_o
                    .or(eps_e)
                    .map_or("—".to_owned(), |e| format!("{e:.4}")),
            ));
        }

        if let Some(res) = res {
            rows.push((
                "Worker Time".to_owned(),
                format!("{:.2} ms", res.profile.total_ns as f64 * 1e-6),
            ));
        }

        rows
    }

    // =========================================================================
    // PARAMETER SEARCH TAB
    // =========================================================================

    fn build_search_plot(&self) -> Option<PlotData> {
        let spec = self.search_spec_snapshot.as_ref()?;
        let x_unit = if spec.param.is_length() {
            self.unit.label()
        } else {
            ""
        };
        let to_display_x = |x: f64| -> f64 {
            if spec.param.is_length() {
                self.unit.from_m(x)
            } else {
                x
            }
        };

        let mut pts: Vec<[f64; 2]> = self
            .search_points
            .iter()
            .map(|p| [to_display_x(p.param_value), p.measured_value])
            .collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

        let x_lo = to_display_x(spec.bounds.0);
        let x_hi = to_display_x(spec.bounds.1);

        let mut series = Vec::new();
        if !pts.is_empty() {
            series.push(PlotSeries::solid("2D Solver Search", pts));
        }

        let mut analytic_curve = Vec::new();
        let mut probe = self.draft_config.clone();
        let samples = 36usize;
        for i in 0..=samples {
            let t = i as f64 / samples as f64;
            let x = spec.bounds.0 + t * (spec.bounds.1 - spec.bounds.0);
            spec.param.set(&mut probe, x);
            if let Some(Ok(a)) = probe.analytics()
                && let Some(y) = spec.target.extract_analytical(&a)
                && y.is_finite()
            {
                analytic_curve.push([to_display_x(x), y]);
            }
        }
        if analytic_curve.len() >= 2 {
            series.push(PlotSeries::dashed("Approx. (Analytical)", analytic_curve));
        }

        series.push(PlotSeries::dashed(
            format!("Target ({:.2})", spec.target_value),
            vec![[x_lo, spec.target_value], [x_hi, spec.target_value]],
        ));

        let x_label = if x_unit.is_empty() {
            spec.param.label(&self.draft_config)
        } else {
            format!("{} ({x_unit})", spec.param.label(&self.draft_config))
        };
        let y_unit = spec.target.unit();
        let y_label = if y_unit.is_empty() {
            spec.target.label().to_owned()
        } else {
            format!("{} ({y_unit})", spec.target.label())
        };

        Some(PlotData {
            title: format!("Parametric Search: {}", spec.target.label()),
            x_label,
            y_label,
            series,
        })
    }

    fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        self.search_form.sync_with_config(&self.draft_config);
        let ctx = ui.ctx().clone();
        let is_searching = self.active_search.is_some();

        egui::ScrollArea::vertical()
            .id_salt("tline_2d:search_scroll")
            .show(ui, |ui| {
                ui::card(ui, Some("Weighted Binary Parametric Search"), |ui| {
                    ui.add_enabled_ui(!is_searching, |ui| {
                        egui::Grid::new("tline_2d:search_form")
                            .num_columns(4)
                            .spacing([12.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Target metric");
                                let targets = SearchTarget2d::available_for(&self.draft_config);
                                egui::ComboBox::from_id_salt("tline_2d:search_target")
                                    .selected_text(self.search_form.target.label())
                                    .show_ui(ui, |ui| {
                                        for t in targets {
                                            if ui
                                                .selectable_value(
                                                    &mut self.search_form.target,
                                                    t,
                                                    t.label(),
                                                )
                                                .changed()
                                            {
                                                self.search_form.target_value = t.default_target();
                                                self.search_form.tolerance = t.default_tolerance();
                                                self.search_form.monotonicity = self
                                                    .search_form
                                                    .param
                                                    .default_monotonicity(t, &self.draft_config);
                                            }
                                        }
                                    });

                                ui.label("Target value");
                                ui.horizontal(|ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut self.search_form.target_value)
                                            .speed(0.5)
                                            .suffix(format!(" {}", self.search_form.target.unit())),
                                    );
                                    ui.label("±");
                                    ui.add(
                                        egui::DragValue::new(&mut self.search_form.tolerance)
                                            .speed(0.05)
                                            .range(0.001..=20.0)
                                            .suffix(format!(" {}", self.search_form.target.unit())),
                                    );
                                });
                                ui.end_row();

                                ui.label("Search parameter");
                                let params = SearchParam2d::available_for(&self.draft_config);
                                let cur_param_label =
                                    self.search_form.param.label(&self.draft_config);
                                egui::ComboBox::from_id_salt("tline_2d:search_param")
                                    .selected_text(cur_param_label)
                                    .show_ui(ui, |ui| {
                                        for p in params {
                                            let lbl = p.label(&self.draft_config);
                                            if ui
                                                .selectable_value(
                                                    &mut self.search_form.param,
                                                    p,
                                                    lbl,
                                                )
                                                .changed()
                                            {
                                                self.search_form
                                                    .select_param(p, &self.draft_config);
                                            }
                                        }
                                    });

                                ui.label("Monotonicity");
                                egui::ComboBox::from_id_salt("tline_2d:search_mono")
                                    .selected_text(self.search_form.monotonicity.label())
                                    .show_ui(ui, |ui| {
                                        for m in [
                                            Monotonicity::Increasing,
                                            Monotonicity::Decreasing,
                                            Monotonicity::AutoDetect,
                                        ] {
                                            ui.selectable_value(
                                                &mut self.search_form.monotonicity,
                                                m,
                                                m.label(),
                                            );
                                        }
                                    });
                                ui.end_row();

                                ui.label("Search bounds");
                                ui.horizontal(|ui| {
                                    if self.search_form.param.is_length() {
                                        let mut lo = self.unit.from_m(self.search_form.bound_min);
                                        let mut hi = self.unit.from_m(self.search_form.bound_max);
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut lo)
                                                    .speed(self.unit.drag_speed_in_unit())
                                                    .range(0.01..=1000.0)
                                                    .suffix(format!(" {}", self.unit.label())),
                                            )
                                            .changed()
                                        {
                                            self.search_form.bound_min = self.unit.to_m(lo);
                                        }
                                        ui.label("to");
                                        if ui
                                            .add(
                                                egui::DragValue::new(&mut hi)
                                                    .speed(self.unit.drag_speed_in_unit())
                                                    .range(0.01..=1000.0)
                                                    .suffix(format!(" {}", self.unit.label())),
                                            )
                                            .changed()
                                        {
                                            self.search_form.bound_max = self.unit.to_m(hi);
                                        }
                                    } else {
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.bound_min)
                                                .speed(0.05)
                                                .range(1.0..=20.0),
                                        );
                                        ui.label("to");
                                        ui.add(
                                            egui::DragValue::new(&mut self.search_form.bound_max)
                                                .speed(0.05)
                                                .range(1.0..=20.0),
                                        );
                                    }
                                });

                                ui.label("Max 2D runs");
                                ui.add(
                                    egui::DragValue::new(&mut self.search_form.max_iterations)
                                        .range(2..=24),
                                );
                                ui.end_row();
                            });
                    });

                    ui.add_space(6.0);
                    ui.horizontal_wrapped(|ui| {
                        if is_searching {
                            if ui
                                .button(ui::icon_text(icons::ICON_STOP, "Stop Search"))
                                .clicked()
                            {
                                self.stop_search();
                            }
                            if let Some(active) = &self.active_search {
                                let x_str = format_param_val(
                                    active.spec.param,
                                    active.current_x,
                                    self.unit,
                                );
                                ui.weak(format!(
                                    "Running #{}/{} ({x_str})...",
                                    self.search_points.len() + 1,
                                    active.spec.max_iterations,
                                ));
                            }
                        } else {
                            let valid = self.draft_config.validate().is_ok();
                            if ui
                                .add_enabled(
                                    valid,
                                    egui::Button::new(ui::icon_text(
                                        icons::ICON_SEARCH,
                                        "Run Search",
                                    )),
                                )
                                .clicked()
                            {
                                self.trigger_param_search(None, &ctx);
                            }
                        }
                    });

                    if let Some(ref_solve) = self.analytical_reference
                        && let Some(spec) = &self.search_spec_snapshot
                    {
                        ui.weak(format!(
                            "Approx. warm-start: {} = {} → {:.2} {}",
                            spec.param.label(&self.draft_config),
                            format_param_val(spec.param, ref_solve.param_value, self.unit),
                            ref_solve.target_value,
                            spec.target.unit()
                        ));
                    }

                    if let Some(status) = &self.search_status {
                        match status {
                            SearchStatus::Running => {}
                            SearchStatus::Converged { best_index } => {
                                if let Some(pt) = self.search_points.get(*best_index)
                                    && let Some(spec) = &self.search_spec_snapshot
                                {
                                    ui.colored_label(
                                        Tone::Pass.in_ui(ui),
                                        format!(
                                            "Converged at #{}: {} = {} → {:.2} {} (Δ {:+.2})",
                                            pt.iteration,
                                            spec.param.label(&pt.config),
                                            format_param_val(spec.param, pt.param_value, self.unit),
                                            pt.measured_value,
                                            spec.target.unit(),
                                            pt.target_error
                                        ),
                                    );
                                }
                            }
                            SearchStatus::MaxIterationsReached { best_index } => {
                                if let Some(pt) = self.search_points.get(*best_index)
                                    && let Some(spec) = &self.search_spec_snapshot
                                {
                                    ui.colored_label(
                                        Tone::Warn.in_ui(ui),
                                        format!(
                                            "Max iterations — best #{}: {} = {} → {:.2} {} (Δ {:+.2})",
                                            pt.iteration,
                                            spec.param.label(&pt.config),
                                            format_param_val(spec.param, pt.param_value, self.unit),
                                            pt.measured_value,
                                            spec.target.unit(),
                                            pt.target_error
                                        ),
                                    );
                                }
                            }
                            SearchStatus::OutOfBounds { message, .. } => {
                                ui.colored_label(Tone::Warn.in_ui(ui), message);
                            }
                            SearchStatus::Failed(err) => {
                                ui.colored_label(Tone::Fail.in_ui(ui), err);
                            }
                        }
                    }
                });

                ui.add_space(6.0);

                if let Some(plot) = self.build_search_plot() {
                    ui::card(ui, Some("Search Results Graph"), |ui| {
                        ui.allocate_ui_with_layout(
                            egui::Vec2::new(ui.available_width(), 240.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui::cartesian_plot(ui, "tline_2d_search_plot", &plot);
                            },
                        );
                    });
                    ui.add_space(6.0);
                }

                if !self.search_points.is_empty()
                    && let Some(spec) = self.search_spec_snapshot.clone()
                {
                    let mut apply_idx: Option<usize> = None;
                    let mut inspect_idx: Option<usize> = None;
                    ui::card(ui, Some("Evaluated Search Points (Saved Configs)"), |ui| {
                        egui::Grid::new("tline_2d:search_points_table")
                            .striped(true)
                            .num_columns(6)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.strong("#");
                                ui.strong(spec.param.label(&self.draft_config));
                                ui.strong(spec.target.label());
                                ui.strong("Δ Target");
                                ui.strong("Bracket");
                                ui.strong("Actions");
                                ui.end_row();

                                for (i, pt) in self.search_points.iter().enumerate() {
                                    let is_inspected = self.inspected_search_point == Some(i);
                                    if ui
                                        .selectable_label(is_inspected, format!("#{}", pt.iteration))
                                        .clicked()
                                    {
                                        inspect_idx = Some(i);
                                    }
                                    ui.label(format_param_val(
                                        spec.param,
                                        pt.param_value,
                                        self.unit,
                                    ));
                                    ui.label(format!(
                                        "{:.2} {}",
                                        pt.measured_value,
                                        spec.target.unit()
                                    ));
                                    ui.label(format!("{:+.2}", pt.target_error));
                                    ui.weak(format!(
                                        "[{} .. {}]",
                                        format_param_val(spec.param, pt.bracket.0, self.unit),
                                        format_param_val(spec.param, pt.bracket.1, self.unit)
                                    ));
                                    ui.horizontal(|ui| {
                                        if ui.small_button("Inspect").clicked() {
                                            inspect_idx = Some(i);
                                        }
                                        if ui.small_button("Apply").clicked() {
                                            apply_idx = Some(i);
                                        }
                                    });
                                    ui.end_row();
                                }
                            });
                    });

                    if let Some(i) = inspect_idx {
                        self.inspected_search_point = Some(i);
                    }
                    if let Some(i) = apply_idx
                        && let Some(pt) = self.search_points.get(i)
                    {
                        self.draft_config = pt.config.clone();
                        self.selected_layer = Some(self.draft_config.signal_layer_index);
                        if let Some(res) = &pt.results {
                            self.active_config = pt.config.clone();
                            self.results = Some(res.clone());
                        }
                    }

                    if let Some(i) = self.inspected_search_point
                        && let Some(pt) = self.search_points.get(i)
                    {
                        ui.add_space(6.0);
                        ui::card(
                            ui,
                            Some(&format!("Saved Config — Search Point #{}", pt.iteration)),
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.weak(format!(
                                        "{} = {}  |  {} = {:.2} {}  |  Grid: {}×{}",
                                        spec.param.label(&pt.config),
                                        format_param_val(spec.param, pt.param_value, self.unit),
                                        spec.target.label(),
                                        pt.measured_value,
                                        spec.target.unit(),
                                        pt.results.as_ref().map_or(0, |r| r.mesh.nx),
                                        pt.results.as_ref().map_or(0, |r| r.mesh.ny),
                                    ));
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui.small_button("Clear Inspection").clicked() {
                                                self.inspected_search_point = None;
                                            }
                                        },
                                    );
                                });
                                ui.weak(
                                    "Switch to the Workbench tab to inspect this point's 2D V / E fields and graded mesh.",
                                );
                            },
                        );
                    }
                }
            });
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
                    if self.active_search.is_some() {
                        self.handle_search_result(res, ctx);
                        if self.active_search.is_none() {
                            self.profile_session = None;
                        }
                    } else {
                        self.results = Some(res);
                        self.profile_session = None;
                    }
                }
                Err(err) => {
                    self.last_error = Some(err.clone());
                    if self.active_search.take().is_some() {
                        self.search_status = Some(SearchStatus::Failed(err));
                    }
                    self.profile_session = None;
                }
            }
        }
    }

    fn is_running(&self) -> bool {
        self.runner.is_some() || self.active_search.is_some()
    }

    fn page_ui(&mut self, ui: &mut egui::Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            let search_title = if self.search_points.is_empty() {
                "Parameter Search".to_owned()
            } else {
                format!("Parameter Search ({})", self.search_points.len())
            };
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
        let res = if let Some(idx) = self.inspected_search_point
            && let Some(pt) = self.search_points.get(idx)
            && let Some(r) = &pt.results
        {
            r
        } else {
            self.results.as_ref()?
        };
        Some(Workbench2dData {
            scene: Some(&res.scene),
            discrete: &res.discrete,
            report: &res.mesh,
            solutions: &res.solutions,
        })
    }
}

fn format_param_val(param: SearchParam2d, value: f64, unit: LengthUnit) -> String {
    if param.is_length() {
        unit.format(value)
    } else {
        format!("{value:.3}")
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
        assert!(h.state().active_search.is_none());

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
        h.run();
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
        let z0 = res.z0_ohms().expect("single-ended Z0 present");
        assert!(
            (40.0..=60.0).contains(&z0),
            "default 50Ω microstrip Z0 out of range: {z0:.2}"
        );
        assert!(!h.state().is_dirty());
    }
}
