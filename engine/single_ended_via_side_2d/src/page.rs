//! Interactive 2D Single-Ended Via Side Cross-Section Designer page (`SingleEndedVia2dPage`),
//! hosted inside [`electrostatic_2d_ui::Workbench2dUi`] (`Single-Ended Via | Workbench | Profiler`).
//!
//! Layout matches `transmission_line_2d` / `transmission_line_3d`:
//! - `Calculator` (default): full-width 3-column workspace — **Stackup** (presets + compact layer
//!   list + 2D axisymmetric schematic cross-section), **Parameters** (2-column symbolic inputs with
//!   orange dirty outlines, dielectric presets, and inline `🔍` goal-seek buttons + collapsible
//!   mesh & inductance settings), and **Impedance** (`Z0 target` + key-value readout + explicit
//!   `Calculate`).
//! - `Parameter Search (N)`: non-blocking weighted binary search over antipad/pad/barrel/stackup
//!   parameters, convergence graph, and saved search-point table (`Inspect` in Workbench / `Apply`).

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};
use egui_extras::{Size, StripBuilder};
use electrostatic_2d_ui::{
    CpuScope, Page2d, ProfileSession, Workbench2dData, Workbench2dUi, param_dielectric_er_row,
    param_length_row, profile_session, record_worker_profile, sub_tab_bar, with_dirty_outline,
};
use pcb_stackup::{
    CopperUnit, DielectricKind, LengthUnit, StackupLayerKind,
    ui::{PcbMaterialPalette, compact_stackup_list_ui},
};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    report::{PlotData, PlotSeries},
    ui::{self, MaterialIcon, Tone, icons},
};

use crate::{
    InductanceModel, Monotonicity, SearchStatus, SingleEndedVia2dConfig, SingleEndedVia2dResults,
    SingleEndedVia2dRunner, ViaParametricSearchSpec, ViaSearchParam, ViaSearchPoint,
    ViaSearchTarget, WeightedBinarySearch, build_via_search,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Calculator,
    Search,
}

/// UI-editable state for via parametric search (shared between inline `🔍` buttons and the
/// `Parameter Search` tab).
struct ViaSearchFormState {
    param: ViaSearchParam,
    target: ViaSearchTarget,
    target_value: f64,
    tolerance: f64,
    bound_min: f64,
    bound_max: f64,
    monotonicity: Monotonicity,
    max_iterations: usize,
}

impl ViaSearchFormState {
    fn from_config(config: &SingleEndedVia2dConfig) -> Self {
        let target = ViaSearchTarget::Z0;
        let avail = ViaSearchParam::available_for(config);
        let param = avail
            .iter()
            .copied()
            .find(|p| matches!(p, ViaSearchParam::AntipadDiameter(_)))
            .unwrap_or(ViaSearchParam::BarrelDiameter);
        let (bound_min, bound_max) = param.default_bounds(config);
        let monotonicity = param.default_monotonicity(target);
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

    fn sync_with_config(&mut self, config: &SingleEndedVia2dConfig) {
        let avail = ViaSearchParam::available_for(config);
        if !avail.contains(&self.param) {
            self.param = avail
                .first()
                .copied()
                .unwrap_or(ViaSearchParam::BarrelDiameter);
            let (lo, hi) = self.param.default_bounds(config);
            self.bound_min = lo;
            self.bound_max = hi;
            self.monotonicity = self.param.default_monotonicity(self.target);
        }
    }

    fn select_param(&mut self, param: ViaSearchParam, config: &SingleEndedVia2dConfig) {
        self.param = param;
        let (lo, hi) = param.default_bounds(config);
        self.bound_min = lo;
        self.bound_max = hi;
        self.monotonicity = param.default_monotonicity(self.target);
    }

    fn to_spec(&self) -> ViaParametricSearchSpec {
        let min_step = if self.param.is_length() { 2e-6 } else { 1e-3 };
        ViaParametricSearchSpec {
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

struct ActiveViaSearch {
    base_config: SingleEndedVia2dConfig,
    spec: ViaParametricSearchSpec,
    engine: WeightedBinarySearch,
    current_x: f64,
    current_config: SingleEndedVia2dConfig,
}

struct SingleEndedVia2dDriver {
    active_config: SingleEndedVia2dConfig,
    draft_config: SingleEndedVia2dConfig,
    runner: Option<SingleEndedVia2dRunner>,
    results: Option<SingleEndedVia2dResults>,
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
    search_form: ViaSearchFormState,
    active_search: Option<ActiveViaSearch>,
    search_points: Vec<ViaSearchPoint>,
    search_status: Option<SearchStatus>,
    search_spec_snapshot: Option<ViaParametricSearchSpec>,
    inspected_search_point: Option<usize>,
}

impl SingleEndedVia2dDriver {
    fn new() -> Self {
        let config = SingleEndedVia2dConfig::standard_3layer_fr4();
        let search_form = ViaSearchFormState::from_config(&config);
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
            selected_layer: Some(1),
            show_numeric_diagram: false,
            show_advanced_params: false,
            search_form,
            active_search: None,
            search_points: Vec::new(),
            search_status: None,
            search_spec_snapshot: None,
            inspected_search_point: None,
        }
    }

    fn is_dirty(&self) -> bool {
        self.results.is_none() || self.draft_config != self.active_config
    }

    fn field_dirty_f64(&self, a: f64, b: f64) -> bool {
        self.results.is_none() || (a - b).abs() > 1e-12
    }

    fn spawn_solve(&mut self, cfg: &SingleEndedVia2dConfig, ctx: &egui::Context) -> bool {
        let _mesh_scope = CpuScope::new("build_and_mesh_2d");
        let repaint_ctx = ctx.clone();
        match SingleEndedVia2dRunner::start(cfg, move || {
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
        self.profile_session = Some(profile_session(format!("2D Via: {}", next.label)));
        if self.spawn_solve(&next, ctx) {
            self.active_config = next;
        } else {
            self.profile_session = None;
        }
    }

    fn trigger_param_search(&mut self, param: Option<ViaSearchParam>, ctx: &egui::Context) {
        if let Some(p) = param {
            self.search_form.select_param(p, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        let spec = self.search_form.to_spec();
        self.profile_session = Some(profile_session(format!(
            "2D Via Search: {} → {}",
            spec.param.label(&self.draft_config),
            spec.target.label()
        )));

        match build_via_search(&self.draft_config, &spec) {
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
                    self.active_search = Some(ActiveViaSearch {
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

    fn handle_search_result(&mut self, res: SingleEndedVia2dResults, ctx: &egui::Context) {
        let Some(mut active) = self.active_search.take() else {
            self.results = Some(res);
            return;
        };

        let measured = active.spec.target.extract(&res);
        let status = active.engine.record(active.current_x, measured);
        let point = ViaSearchPoint {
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

    // =========================================================================
    // CALCULATOR TAB (3-Column StripBuilder + Cards)
    // =========================================================================

    fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.search_form.sync_with_config(&self.draft_config);
        let ctx = ui.ctx().clone();
        let mut pending_search_param: Option<ViaSearchParam> = None;

        StripBuilder::new(ui)
            .size(Size::relative(0.34).at_least(220.0))
            .size(Size::exact(8.0))
            .size(Size::relative(0.37).at_least(240.0))
            .size(Size::exact(8.0))
            .size(Size::remainder().at_least(200.0))
            .clip(true)
            .horizontal(|mut strip| {
                strip.cell(|ui| {
                    self.stackup_card_ui(ui, &ctx);
                });

                strip.empty();

                strip.cell(|ui| {
                    self.parameters_card_ui(ui, &mut pending_search_param);
                });

                strip.empty();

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
                            "Showing numeric values (click for symbolic H0/DPn/DAn/DB)"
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

            ui.horizontal(|ui| {
                ui.label(egui::RichText::new("Preset").weak());
                egui::ComboBox::from_id_salt("via_side_2d:preset")
                    .width((ui.available_width() - 4.0).max(120.0))
                    .selected_text(&self.draft_config.label)
                    .show_ui(ui, |ui| {
                        for preset in SingleEndedVia2dConfig::presets() {
                            let selected = preset.label == self.draft_config.label;
                            if ui.selectable_label(selected, &preset.label).clicked() {
                                self.draft_config = preset;
                                self.search_form.sync_with_config(&self.draft_config);
                                self.trigger_solve(ctx);
                            }
                        }
                    });
            });
            ui.add_space(6.0);

            // Compact ordered stackup list (shared with transmission_line_2d / 3d)
            egui::ScrollArea::vertical()
                .id_salt("via_side_2d:layers_scroll")
                .max_height(175.0)
                .show(ui, |ui| {
                    let table_resp = compact_stackup_list_ui(
                        ui,
                        &mut self.draft_config.stackup,
                        &mut self.selected_layer,
                        None,
                    );
                    if table_resp.changed {
                        self.draft_config.sync_copper_specs();
                        self.search_form.sync_with_config(&self.draft_config);
                    }
                });

            ui.add_space(8.0);
            self.draw_via_schematic(ui);
        });
    }

    fn draw_via_schematic(&self, ui: &mut egui::Ui) {
        let cfg = &self.draft_config;
        let pal = ui::Palette::of_ui(ui);
        let avail_w = ui.available_width().max(240.0);
        let avail_h = ui.available_height().clamp(280.0, 420.0);
        let desired = Vec2::new(avail_w, avail_h);
        let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
        let p = ui.painter_at(rect);

        // Theme-aware recessed well background + subtle border
        p.rect_filled(rect, 4.0, pal.well);
        p.rect_stroke(
            rect,
            4.0,
            Stroke::new(1.0, pal.border),
            egui::StrokeKind::Inside,
        );

        let left_margin = if self.show_numeric_diagram { 66.0 } else { 48.0 };
        let right_margin = 14.0;
        let top_margin = 12.0;
        let bottom_margin = 76.0;
        let draw_rect = Rect::from_min_max(
            Pos2::new(rect.left() + left_margin, rect.top() + top_margin),
            Pos2::new(rect.right() - right_margin, rect.bottom() - bottom_margin),
        );

        // Build top-to-bottom visual band list directly from `cfg.stackup.layers` with clamped
        // minimum heights so thin layers (H0, T0, T1, ...) never squash or overlap labels.
        let n_layers = cfg.stackup.layers.len();
        if n_layers == 0 {
            return;
        }
        let bands: Vec<(usize, f64, f32)> = cfg
            .stackup
            .layers
            .iter()
            .enumerate()
            .map(|(idx, layer)| {
                let min_h = match layer.kind {
                    StackupLayerKind::Dielectric {
                        kind: DielectricKind::SolderMask,
                        ..
                    } => 15.0_f32,
                    StackupLayerKind::Dielectric { .. } => 30.0_f32,
                    StackupLayerKind::Copper { .. } => 16.0_f32,
                };
                (idx, layer.thickness_m.max(1e-9), min_h)
            })
            .collect();

        let total_min_h: f32 = bands.iter().map(|b| b.2).sum();
        let total_phys: f64 = bands.iter().map(|b| b.1).sum::<f64>().max(1e-9);
        let extra_h = (draw_rect.height() - total_min_h).max(0.0);
        let scale_down = if total_min_h > draw_rect.height() {
            draw_rect.height() / total_min_h
        } else {
            1.0
        };

        let mut layer_ys: Vec<(f32, f32)> = Vec::with_capacity(n_layers);
        let mut cur_y = draw_rect.top();
        for &(_, phys, min_h) in &bands {
            let h = min_h * scale_down + extra_h * (phys / total_phys) as f32;
            layer_ys.push((cur_y, cur_y + h));
            cur_y += h;
        }

        let cu_indices = cfg.copper_layer_indices();
        let first_cu = cu_indices.first().copied();
        let last_cu = cu_indices.last().copied();
        let y_barrel_top = first_cu.map_or(draw_rect.top(), |i| layer_ys[i].0);
        let y_barrel_bot = last_cu.map_or(draw_rect.bottom(), |i| layer_ys[i].1);

        let cx = draw_rect.center().x;
        let half_w = 0.5 * draw_rect.width();
        let max_feature_d = cu_indices
            .iter()
            .enumerate()
            .map(|(ord, &layer_idx)| {
                let Some(spec) = cfg.copper_specs.get(ord) else {
                    return cfg.barrel_diameter_m;
                };
                let mut d = spec.pad_diameter_m.unwrap_or(cfg.barrel_diameter_m);
                if cfg.stackup.layers[layer_idx].is_plane() {
                    d = d.max(spec.antipad_diameter_m);
                }
                d
            })
            .fold(cfg.barrel_diameter_m * 2.0, f64::max);
        let r_display_max = (0.5 * max_feature_d * 1.45).min(cfg.board_radius_m).max(1e-6);
        let r_scale = half_w as f64 / r_display_max;
        let r_to_dx = |r: f64| -> f32 { (r * r_scale).min(half_w as f64) as f32 };

        let pcb = PcbMaterialPalette::of_ui(ui);
        let mask_col = pcb.soldermask;
        let mask_cu_col = pcb.soldermask_copper;
        let diel_col_a = pcb.core;
        let diel_col_b = pcb.prepreg;
        let antipad_fill = pcb.antipad_fill;
        let fill_col = pcb.barrel_fill;
        let cu_col = pcb.copper_signal;
        let cu_stroke = Stroke::new(0.8, pcb.copper_stroke);
        let plane_col = pcb.copper_plane;
        let dim_col = pal.text;
        let witness_col = pal.text_muted;

        // 1. Continuous dielectric background across inner copper layers (eliminates white antipad voids)
        if let (Some(f_cu), Some(l_cu)) = (first_cu, last_cu) {
            p.rect_filled(
                Rect::from_min_max(
                    Pos2::new(draw_rect.left(), layer_ys[f_cu].0),
                    Pos2::new(draw_rect.right(), layer_ys[l_cu].1),
                ),
                0.0,
                antipad_fill,
            );
        }

        // 2. Individual dielectric & surface soldermask bands + ER labels
        let mut diel_stripe = 0usize;
        for (idx, layer) in cfg.stackup.layers.iter().enumerate() {
            let StackupLayerKind::Dielectric {
                epsilon_r, kind, ..
            } = layer.kind
            else {
                continue;
            };
            let (y0, y1) = layer_ys[idx];
            let r = Rect::from_min_max(
                Pos2::new(draw_rect.left(), y0),
                Pos2::new(draw_rect.right(), y1),
            );
            let di = cfg.stackup.dielectric_symbol_index(idx).unwrap_or(idx);
            let er_lbl = if self.show_numeric_diagram {
                format!("εr {:.2}", epsilon_r)
            } else {
                format!("ER{di}")
            };

            if kind == DielectricKind::SolderMask {
                p.rect_filled(r, 0.0, mask_col);
                // Surface soldermask surround on adjacent surface copper layer
                if idx == 0
                    && let Some(f_cu) = first_cu
                    && f_cu == 1
                {
                    let (cy0, cy1) = layer_ys[f_cu];
                    p.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(draw_rect.left(), cy0),
                            Pos2::new(draw_rect.right(), cy1),
                        ),
                        0.0,
                        mask_cu_col,
                    );
                } else if idx + 1 == n_layers
                    && let Some(l_cu) = last_cu
                    && l_cu + 1 == idx
                {
                    let (cy0, cy1) = layer_ys[l_cu];
                    p.rect_filled(
                        Rect::from_min_max(
                            Pos2::new(draw_rect.left(), cy0),
                            Pos2::new(draw_rect.right(), cy1),
                        ),
                        0.0,
                        mask_cu_col,
                    );
                }
                p.text(
                    Pos2::new(draw_rect.left() + 6.0, 0.5 * (y0 + y1)),
                    Align2::LEFT_CENTER,
                    er_lbl,
                    FontId::proportional(9.5),
                    Color32::WHITE,
                );
            } else {
                let col = if diel_stripe.is_multiple_of(2) {
                    diel_col_a
                } else {
                    diel_col_b
                };
                diel_stripe += 1;
                p.rect_filled(r, 0.0, col);
                p.text(
                    Pos2::new(draw_rect.left() + 6.0, 0.5 * (y0 + y1)),
                    Align2::LEFT_CENTER,
                    er_lbl,
                    FontId::proportional(10.0),
                    pcb.on_dielectric_text,
                );
            }
        }

        // 3. Hollow barrel fill (ERB)
        let r_out = r_to_dx(0.5 * cfg.barrel_diameter_m);
        let r_in = r_to_dx(0.5 * cfg.inner_barrel_diameter_m());
        if r_in > 1.0 {
            let fill_rect = Rect::from_min_max(
                Pos2::new(cx - r_in, y_barrel_top),
                Pos2::new(cx + r_in, y_barrel_bot),
            );
            p.rect_filled(fill_rect, 0.0, fill_col);
            let erb_lbl = if self.show_numeric_diagram {
                format!("{:.2}", cfg.barrel_fill_er)
            } else {
                "ERB".to_owned()
            };
            p.text(
                fill_rect.center(),
                Align2::CENTER_CENTER,
                erb_lbl,
                FontId::proportional(10.0),
                pcb.on_dielectric_text,
            );
        }

        // 4. Copper barrel walls (mirrored)
        for sign in [-1.0_f32, 1.0_f32] {
            let x0 = (cx + sign * r_in).min(cx + sign * r_out);
            let x1 = (cx + sign * r_in).max(cx + sign * r_out);
            let r = Rect::from_min_max(Pos2::new(x0, y_barrel_top), Pos2::new(x1, y_barrel_bot));
            p.rect_filled(r, 0.0, cu_col);
            p.rect_stroke(r, 0.0, cu_stroke, egui::StrokeKind::Inside);
        }

        // 5. Pads and reference planes on each copper layer
        let mut max_pad_d = 0.0_f64;
        let mut max_anti_d = 0.0_f64;
        let mut max_pad_dx = r_out;
        let mut max_anti_dx = r_out;
        for (ord, &layer_idx) in cu_indices.iter().enumerate() {
            let (y0, y1) = layer_ys[layer_idx];
            let Some(spec) = cfg.copper_specs.get(ord) else {
                continue;
            };

            if let Some(dp) = spec.pad_diameter_m {
                max_pad_d = max_pad_d.max(dp);
                let r_pad = r_to_dx(0.5 * dp);
                max_pad_dx = max_pad_dx.max(r_pad);
                for sign in [-1.0_f32, 1.0_f32] {
                    let x0 = (cx + sign * r_out).min(cx + sign * r_pad);
                    let x1 = (cx + sign * r_out).max(cx + sign * r_pad);
                    let r = Rect::from_min_max(Pos2::new(x0, y0), Pos2::new(x1, y1));
                    p.rect_filled(r, 0.0, cu_col);
                    p.rect_stroke(r, 0.0, cu_stroke, egui::StrokeKind::Inside);
                }
            }

            if cfg.stackup.layers[layer_idx].is_plane() {
                let da = spec.antipad_diameter_m;
                max_anti_d = max_anti_d.max(da);
                let r_anti = r_to_dx(0.5 * da);
                max_anti_dx = max_anti_dx.max(r_anti);
                if cx - r_anti > draw_rect.left() {
                    let r = Rect::from_min_max(
                        Pos2::new(draw_rect.left(), y0),
                        Pos2::new(cx - r_anti, y1),
                    );
                    p.rect_filled(r, 0.0, plane_col);
                    p.rect_stroke(r, 0.0, cu_stroke, egui::StrokeKind::Inside);
                }
                if cx + r_anti < draw_rect.right() {
                    let r = Rect::from_min_max(
                        Pos2::new(cx + r_anti, y0),
                        Pos2::new(draw_rect.right(), y1),
                    );
                    p.rect_filled(r, 0.0, plane_col);
                    p.rect_stroke(r, 0.0, cu_stroke, egui::StrokeKind::Inside);
                }
            }
        }

        // 6. Left-side vertical dimension brackets & non-overlapping labels
        let tick_x = draw_rect.left() - 6.0;
        let tick_stroke = Stroke::new(1.0, witness_col);
        for (idx, layer) in cfg.stackup.layers.iter().enumerate() {
            let (y0, y1) = layer_ys[idx];
            let ym = 0.5 * (y0 + y1);
            p.line_segment([Pos2::new(tick_x, y0 + 1.5), Pos2::new(tick_x, y1 - 1.5)], tick_stroke);
            p.line_segment([Pos2::new(tick_x - 2.5, y0 + 1.0), Pos2::new(tick_x + 2.5, y0 + 1.0)], tick_stroke);
            p.line_segment([Pos2::new(tick_x - 2.5, y1 - 1.0), Pos2::new(tick_x + 2.5, y1 - 1.0)], tick_stroke);

            let lbl = if let Some(di) = cfg.stackup.dielectric_symbol_index(idx) {
                if self.show_numeric_diagram {
                    self.unit.format(layer.thickness_m)
                } else {
                    format!("H{di}")
                }
            } else {
                let ord = cfg.copper_ordinal(idx).unwrap_or(0);
                if self.show_numeric_diagram {
                    format!(
                        "{:.1}{}",
                        self.copper_unit.from_m(layer.thickness_m),
                        self.copper_unit.label()
                    )
                } else {
                    format!("T{ord}")
                }
            };
            p.text(
                Pos2::new(tick_x - 5.0, ym),
                Align2::RIGHT_CENTER,
                lbl,
                FontId::proportional(9.5),
                dim_col,
            );
        }

        // 8. Bottom horizontal dimension callouts with dashed vertical witness lines, arrowheads,
        //    and masked label boxes so lines never strike through text.
        let callouts = [
            (
                r_in,
                if self.show_numeric_diagram {
                    self.unit.format(cfg.inner_barrel_diameter_m())
                } else {
                    "DB-2TB".to_owned()
                },
                14.0_f32,
            ),
            (
                r_out,
                if self.show_numeric_diagram {
                    self.unit.format(cfg.barrel_diameter_m)
                } else {
                    "DB".to_owned()
                },
                30.0,
            ),
            (
                max_pad_dx,
                if self.show_numeric_diagram && max_pad_d > 0.0 {
                    self.unit.format(max_pad_d)
                } else {
                    "DPn".to_owned()
                },
                46.0,
            ),
            (
                max_anti_dx,
                if self.show_numeric_diagram && max_anti_d > 0.0 {
                    self.unit.format(max_anti_d)
                } else {
                    "DAn".to_owned()
                },
                62.0,
            ),
        ];

        let dim_stroke = Stroke::new(1.0, dim_col);
        let dash_stroke = Stroke::new(0.8, ui::with_alpha(witness_col, 150));
        let font = FontId::proportional(9.5);
        for (half_span, label, dy) in callouts {
            if half_span < 2.0 {
                continue;
            }
            let y = draw_rect.bottom() + dy;
            let xl = cx - half_span;
            let xr = cx + half_span;

            // Vertical dashed witness lines from board bottom down to dimension line
            for x in [xl, xr] {
                let mut wy = draw_rect.bottom() + 2.0;
                while wy < y {
                    let wy_end = (wy + 3.0).min(y);
                    p.line_segment([Pos2::new(x, wy), Pos2::new(x, wy_end)], dash_stroke);
                    wy += 5.5;
                }
            }

            // Horizontal dimension line + arrowheads
            p.line_segment([Pos2::new(xl, y), Pos2::new(xr, y)], dim_stroke);
            let ah = 3.5_f32;
            p.line_segment([Pos2::new(xl, y), Pos2::new(xl + ah, y - ah * 0.6)], dim_stroke);
            p.line_segment([Pos2::new(xl, y), Pos2::new(xl + ah, y + ah * 0.6)], dim_stroke);
            p.line_segment([Pos2::new(xr, y), Pos2::new(xr - ah, y - ah * 0.6)], dim_stroke);
            p.line_segment([Pos2::new(xr, y), Pos2::new(xr - ah, y + ah * 0.6)], dim_stroke);

            // Masked background behind text so the line doesn't strike through the label
            let galley = p.layout_no_wrap(label, font.clone(), dim_col);
            let text_w = galley.size().x + 6.0;
            let text_h = galley.size().y + 2.0;
            let bg_rect = Rect::from_center_size(Pos2::new(cx, y), Vec2::new(text_w, text_h));
            p.rect_filled(bg_rect, 2.0, pal.well);
            p.galley(
                Pos2::new(cx - 0.5 * galley.size().x, y - 0.5 * galley.size().y),
                galley,
                dim_col,
            );
        }
    }

    fn parameters_card_ui(
        &mut self,
        ui: &mut egui::Ui,
        pending_search_param: &mut Option<ViaSearchParam>,
    ) {
        let is_searching = self.active_search.is_some();
        let active_search_param = self
            .active_search
            .as_ref()
            .map(|a| a.spec.param)
            .or_else(|| self.search_spec_snapshot.as_ref().map(|s| s.param));

        let adv_dirty = self.results.is_none()
            || self.draft_config.inductance_model != self.active_config.inductance_model
            || self.field_dirty_f64(
                self.draft_config.resolution_m,
                self.active_config.resolution_m,
            )
            || self.field_dirty_f64(self.draft_config.max_cell_m, self.active_config.max_cell_m)
            || self.field_dirty_f64(self.draft_config.max_ratio, self.active_config.max_ratio)
            || self.field_dirty_f64(
                self.draft_config.board_radius_m,
                self.active_config.board_radius_m,
            )
            || self.field_dirty_f64(
                self.draft_config.air_vertical_m,
                self.active_config.air_vertical_m,
            )
            || self.field_dirty_f64(
                self.draft_config.air_radial_m,
                self.active_config.air_radial_m,
            );

        // Snapshot dirty flags before borrowing draft_config mutably inside ui.columns
        let db_dirty = self.field_dirty_f64(
            self.draft_config.barrel_diameter_m,
            self.active_config.barrel_diameter_m,
        );
        let tb_dirty = self.field_dirty_f64(
            self.draft_config.barrel_thickness_m,
            self.active_config.barrel_thickness_m,
        );
        let erb_dirty = self.field_dirty_f64(
            self.draft_config.barrel_fill_er,
            self.active_config.barrel_fill_er,
        );

        let diel_rows: Vec<(usize, usize, bool, bool, bool)> = self
            .draft_config
            .stackup
            .layers
            .iter()
            .enumerate()
            .filter_map(|(idx, l)| {
                let di = self.draft_config.stackup.dielectric_symbol_index(idx)?;
                let is_mask = matches!(
                    l.kind,
                    StackupLayerKind::Dielectric {
                        kind: DielectricKind::SolderMask,
                        ..
                    }
                );
                let h_dirty = self
                    .active_config
                    .stackup
                    .layers
                    .get(idx)
                    .is_none_or(|al| self.field_dirty_f64(l.thickness_m, al.thickness_m));
                let er_dirty = self
                    .active_config
                    .stackup
                    .layers
                    .get(idx)
                    .and_then(|al| al.epsilon_r())
                    .is_none_or(|aer| {
                        l.epsilon_r()
                            .is_none_or(|er| self.field_dirty_f64(f64::from(er), f64::from(aer)))
                    });
                Some((idx, di, is_mask, h_dirty, er_dirty))
            })
            .collect();

        let cu_rows: Vec<(usize, usize, bool, bool, bool, bool)> = self
            .draft_config
            .copper_layer_indices()
            .into_iter()
            .enumerate()
            .map(|(ord, idx)| {
                let l = &self.draft_config.stackup.layers[idx];
                let is_plane = l.is_plane();
                let t_dirty = self
                    .active_config
                    .stackup
                    .layers
                    .get(idx)
                    .is_none_or(|al| self.field_dirty_f64(l.thickness_m, al.thickness_m));
                let spec = self.draft_config.copper_specs.get(ord).copied();
                let act_spec = self.active_config.copper_specs.get(ord).copied();
                let pad_dirty = self.results.is_none()
                    || spec.map(|s| s.pad_diameter_m) != act_spec.map(|s| s.pad_diameter_m);
                let anti_dirty = self.results.is_none()
                    || spec.map(|s| s.antipad_diameter_m)
                        != act_spec.map(|s| s.antipad_diameter_m);
                (idx, ord, is_plane, t_dirty, pad_dirty, anti_dirty)
            })
            .collect();

        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Parameters");
                },
                |ui| {
                    with_dirty_outline(ui, adv_dirty, |ui| {
                        let gear_btn = ui
                            .selectable_label(
                                self.show_advanced_params,
                                ui::icon_text(icons::ICON_SETTINGS, ""),
                            )
                            .on_hover_text("Inductance model & mesh settings");
                        if gear_btn.clicked() {
                            self.show_advanced_params = !self.show_advanced_params;
                        }
                    });
                },
            );
            ui.add_space(6.0);

            egui::ScrollArea::vertical()
                .id_salt("via_side_2d:params_scroll")
                .show(ui, |ui| {
                    ui.columns(2, |cols| {
                        // --- LEFT SUB-COLUMN: Size Unit, Soldermask, Dielectrics, Copper T, ER ---
                        {
                            let ui = &mut cols[0];
                            ui.label(egui::RichText::new("Size Unit").strong());
                            egui::ComboBox::from_id_salt("via_side_2d:size_unit")
                                .width(ui.available_width())
                                .selected_text(self.unit.label())
                                .show_ui(ui, |ui| {
                                    for &u in &LengthUnit::ALL {
                                        ui.selectable_value(&mut self.unit, u, u.label());
                                    }
                                });
                            ui.add_space(8.0);

                            // Soldermask Height (only when surface soldermask layers exist)
                            if diel_rows.iter().any(|r| r.2) {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Soldermask Height ({})",
                                        self.unit.label()
                                    ))
                                    .strong(),
                                );
                                for &(layer_idx, di, is_mask, h_dirty, _) in &diel_rows {
                                    if !is_mask {
                                        continue;
                                    }
                                    let param = ViaSearchParam::LayerThickness(layer_idx);
                                    let (_, sc) = param_length_row(
                                        ui,
                                        &format!("H{di}"),
                                        &mut self.draft_config.stackup.layers[layer_idx]
                                            .thickness_m,
                                        self.unit,
                                        0.005e-3..=0.5e-3,
                                        active_search_param == Some(param),
                                        !is_searching,
                                        h_dirty,
                                    );
                                    if sc {
                                        *pending_search_param = Some(param);
                                    }
                                    ui.add_space(3.0);
                                }
                                ui.add_space(4.0);
                            }

                            // Dielectric Heights
                            if diel_rows.iter().any(|r| !r.2) {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Dielectric Height ({})",
                                        self.unit.label()
                                    ))
                                    .strong(),
                                );
                                for &(layer_idx, di, is_mask, h_dirty, _) in &diel_rows {
                                    if is_mask {
                                        continue;
                                    }
                                    let param = ViaSearchParam::LayerThickness(layer_idx);
                                    let (_, sc) = param_length_row(
                                        ui,
                                        &format!("H{di}"),
                                        &mut self.draft_config.stackup.layers[layer_idx]
                                            .thickness_m,
                                        self.unit,
                                        0.01e-3..=5.0e-3,
                                        active_search_param == Some(param),
                                        !is_searching,
                                        h_dirty,
                                    );
                                    if sc {
                                        *pending_search_param = Some(param);
                                    }
                                    ui.add_space(3.0);
                                }
                                ui.add_space(4.0);
                            }

                            // Copper Thickness
                            ui.label(
                                egui::RichText::new(format!(
                                    "Copper Thickness ({})",
                                    self.copper_unit.label()
                                ))
                                .strong(),
                            );
                            for &(layer_idx, ord, _, t_dirty, _, _) in &cu_rows {
                                copper_thickness_row(
                                    ui,
                                    &format!("T{ord}"),
                                    &mut self.draft_config.stackup.layers[layer_idx].thickness_m,
                                    self.copper_unit,
                                    t_dirty,
                                );
                                ui.add_space(3.0);
                            }
                            ui.add_space(4.0);

                            // Dielectric Constants
                            if !diel_rows.is_empty() {
                                ui.label(egui::RichText::new("Dielectric Constant").strong());
                                for &(layer_idx, di, _, _, er_dirty) in &diel_rows {
                                    let param = ViaSearchParam::LayerEpsilonR(layer_idx);
                                    let (mut er, mut mat_name) = match &self
                                        .draft_config
                                        .stackup
                                        .layers[layer_idx]
                                        .kind
                                    {
                                        StackupLayerKind::Dielectric {
                                            epsilon_r,
                                            material,
                                            ..
                                        } => (*epsilon_r, material.clone()),
                                        _ => continue,
                                    };
                                    let (ch, sc) = param_dielectric_er_row(
                                        ui,
                                        &format!("ER{di}"),
                                        &mut er,
                                        &mut mat_name,
                                        active_search_param == Some(param),
                                        !is_searching,
                                        er_dirty,
                                    );
                                    if ch
                                        && let StackupLayerKind::Dielectric {
                                            epsilon_r,
                                            material,
                                            ..
                                        } =
                                            &mut self.draft_config.stackup.layers[layer_idx].kind
                                    {
                                        *epsilon_r = er;
                                        *material = mat_name;
                                    }
                                    if sc {
                                        *pending_search_param = Some(param);
                                    }
                                    ui.add_space(3.0);
                                }
                            }
                        }

                        // --- RIGHT SUB-COLUMN: Copper Unit, DPn, DAn, DB, TB, ERB ---
                        {
                            let ui = &mut cols[1];
                            ui.label(egui::RichText::new("Copper Pour Unit").strong());
                            egui::ComboBox::from_id_salt("via_side_2d:copper_unit")
                                .width(ui.available_width())
                                .selected_text(self.copper_unit.label())
                                .show_ui(ui, |ui| {
                                    for &u in &CopperUnit::ALL {
                                        ui.selectable_value(&mut self.copper_unit, u, u.label());
                                    }
                                });
                            ui.add_space(8.0);

                            // Via Pad Diameters
                            ui.label(
                                egui::RichText::new(format!(
                                    "Via Pad Diameter ({})",
                                    self.unit.label()
                                ))
                                .strong(),
                            );
                            for &(layer_idx, ord, _, _, pad_dirty, _) in &cu_rows {
                                let Some(spec) = self.draft_config.copper_specs.get_mut(ord) else {
                                    continue;
                                };
                                if let Some(dp) = &mut spec.pad_diameter_m {
                                    let param = ViaSearchParam::PadDiameter(layer_idx);
                                    let (_, sc) = param_length_row(
                                        ui,
                                        &format!("DP{ord}"),
                                        dp,
                                        self.unit,
                                        0.05e-3..=3.0e-3,
                                        active_search_param == Some(param),
                                        !is_searching,
                                        pad_dirty,
                                    );
                                    if sc {
                                        *pending_search_param = Some(param);
                                    }
                                    ui.add_space(3.0);
                                }
                            }
                            ui.add_space(4.0);

                            // Plane Antipad Diameters
                            ui.label(
                                egui::RichText::new(format!(
                                    "Plane Antipad Diameter ({})",
                                    self.unit.label()
                                ))
                                .strong(),
                            );
                            for &(layer_idx, ord, is_plane, _, _, anti_dirty) in &cu_rows {
                                if !is_plane {
                                    continue;
                                }
                                let Some(spec) = self.draft_config.copper_specs.get_mut(ord) else {
                                    continue;
                                };
                                let param = ViaSearchParam::AntipadDiameter(layer_idx);
                                let (_, sc) = param_length_row(
                                    ui,
                                    &format!("DA{ord}"),
                                    &mut spec.antipad_diameter_m,
                                    self.unit,
                                    0.10e-3..=5.0e-3,
                                    active_search_param == Some(param),
                                    !is_searching,
                                    anti_dirty,
                                );
                                if sc {
                                    *pending_search_param = Some(param);
                                }
                                ui.add_space(3.0);
                            }
                            ui.add_space(4.0);

                            // Barrel Diameter (DB)
                            ui.label(
                                egui::RichText::new(format!(
                                    "Barrel Diameter ({})",
                                    self.unit.label()
                                ))
                                .strong(),
                            );
                            let (_, sc_db) = param_length_row(
                                ui,
                                "DB",
                                &mut self.draft_config.barrel_diameter_m,
                                self.unit,
                                0.05e-3..=2.0e-3,
                                active_search_param == Some(ViaSearchParam::BarrelDiameter),
                                !is_searching,
                                db_dirty,
                            );
                            if sc_db {
                                *pending_search_param = Some(ViaSearchParam::BarrelDiameter);
                            }
                            ui.add_space(6.0);

                            // Barrel Thickness (TB)
                            ui.label(
                                egui::RichText::new(format!(
                                    "Barrel Thickness ({})",
                                    self.copper_unit.label()
                                ))
                                .strong(),
                            );
                            copper_thickness_row(
                                ui,
                                "TB",
                                &mut self.draft_config.barrel_thickness_m,
                                self.copper_unit,
                                tb_dirty,
                            );
                            ui.add_space(6.0);

                            // Barrel Dielectric Constant (ERB)
                            ui.label(
                                egui::RichText::new("Barrel Dielectric Constant")
                                    .strong(),
                            );
                            let mut erb = self.draft_config.barrel_fill_er as f32;
                            let mut mat = "Barrel Fill".to_owned();
                            let (ch, sc) = param_dielectric_er_row(
                                ui,
                                "ERB",
                                &mut erb,
                                &mut mat,
                                active_search_param == Some(ViaSearchParam::BarrelFillEr),
                                !is_searching,
                                erb_dirty,
                            );
                            if ch {
                                self.draft_config.barrel_fill_er = f64::from(erb);
                            }
                            if sc {
                                *pending_search_param = Some(ViaSearchParam::BarrelFillEr);
                            }
                        }
                    });

                    // Collapsible Solver, Inductance & Mesh Options
                    if self.show_advanced_params {
                        ui.add_space(8.0);
                        ui.separator();
                        ui.strong("Inductance Model & Mesh Options");
                        ui.add_space(4.0);

                        let d_ind = self.results.is_none()
                            || self.draft_config.inductance_model
                                != self.active_config.inductance_model;
                        let d_res = self.field_dirty_f64(
                            self.draft_config.resolution_m,
                            self.active_config.resolution_m,
                        );
                        let d_max = self.field_dirty_f64(
                            self.draft_config.max_cell_m,
                            self.active_config.max_cell_m,
                        );
                        let d_rat = self.field_dirty_f64(
                            self.draft_config.max_ratio,
                            self.active_config.max_ratio,
                        );
                        let d_rad = self.field_dirty_f64(
                            self.draft_config.board_radius_m,
                            self.active_config.board_radius_m,
                        );
                        let d_air = self.field_dirty_f64(
                            self.draft_config.air_vertical_m,
                            self.active_config.air_vertical_m,
                        ) || self.field_dirty_f64(
                            self.draft_config.air_radial_m,
                            self.active_config.air_radial_m,
                        );

                        egui::Grid::new("via_side_2d:adv_grid")
                            .num_columns(2)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.label("Inductance model");
                                with_dirty_outline(ui, d_ind, |ui| {
                                    egui::ComboBox::from_id_salt("via_inductance_model")
                                        .selected_text(self.draft_config.inductance_model.label())
                                        .show_ui(ui, |ui| {
                                            for m in InductanceModel::ALL {
                                                ui.selectable_value(
                                                    &mut self.draft_config.inductance_model,
                                                    m,
                                                    m.label(),
                                                );
                                            }
                                        });
                                });
                                ui.end_row();

                                ui.label("Fine step");
                                let mut res = self.unit.from_m(self.draft_config.resolution_m);
                                if with_dirty_outline(ui, d_res, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut res)
                                            .speed(self.unit.drag_speed_in_unit() * 0.2)
                                            .range(
                                                self.unit.from_m(2.0e-6)
                                                    ..=self.unit.from_m(100.0e-6),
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
                                if with_dirty_outline(ui, d_max, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut max_c)
                                            .speed(self.unit.drag_speed_in_unit())
                                            .range(
                                                self.unit.from_m(self.draft_config.resolution_m)
                                                    ..=self.unit.from_m(2.0e-3),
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
                                with_dirty_outline(ui, d_rat, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut self.draft_config.max_ratio)
                                            .speed(0.01)
                                            .range(1.05..=1.6)
                                            .fixed_decimals(2),
                                    )
                                });
                                ui.end_row();

                                ui.label("Board radius");
                                let mut br = self.unit.from_m(self.draft_config.board_radius_m);
                                if with_dirty_outline(ui, d_rad, |ui| {
                                    ui.add(
                                        egui::DragValue::new(&mut br)
                                            .speed(self.unit.drag_speed_in_unit())
                                            .range(
                                                self.unit.from_m(0.4e-3)
                                                    ..=self.unit.from_m(10.0e-3),
                                            )
                                            .suffix(format!(" {}", self.unit.label())),
                                    )
                                })
                                .changed()
                                {
                                    self.draft_config.board_radius_m = self.unit.to_m(br);
                                }
                                ui.end_row();

                                ui.label("Air vert / radial");
                                ui.horizontal(|ui| {
                                    let mut av =
                                        self.unit.from_m(self.draft_config.air_vertical_m);
                                    let mut ar = self.unit.from_m(self.draft_config.air_radial_m);
                                    if with_dirty_outline(ui, d_air, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut av)
                                                .speed(self.unit.drag_speed_in_unit())
                                                .range(0.0..=self.unit.from_m(5.0e-3))
                                                .suffix(format!(" {}", self.unit.label())),
                                        )
                                    })
                                    .changed()
                                    {
                                        self.draft_config.air_vertical_m = self.unit.to_m(av);
                                    }
                                    ui.label("/");
                                    if with_dirty_outline(ui, d_air, |ui| {
                                        ui.add(
                                            egui::DragValue::new(&mut ar)
                                                .speed(self.unit.drag_speed_in_unit())
                                                .range(0.0..=self.unit.from_m(5.0e-3))
                                                .suffix(format!(" {}", self.unit.label())),
                                        )
                                    })
                                    .changed()
                                    {
                                        self.draft_config.air_radial_m = self.unit.to_m(ar);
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
                        ("2D Cylindrical", false)
                    } else {
                        ("Outdated — Solve Required", true)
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

            // Target value input (drives every inline 🔍 button)
            ui.horizontal(|ui| {
                let target_lbl = match self.search_form.target {
                    ViaSearchTarget::Z0 => "Z0 target",
                    other => other.label(),
                };
                ui.label(egui::RichText::new(target_lbl).weak());
                ui.add_sized(
                    [ui.available_width(), 24.0],
                    egui::DragValue::new(&mut self.search_form.target_value)
                        .speed(0.5)
                        .range(0.01..=5000.0)
                        .suffix(format!(" {}", self.search_form.target.unit())),
                );
            });
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);

            // Key-value readout table
            let rows = self.build_impedance_readout_rows();
            egui::ScrollArea::vertical()
                .id_salt("via_side_2d:impedance_rows")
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

            if let Some(active) = &self.active_search {
                ui.add_space(6.0);
                let done = self.search_points.len();
                let max_it = active.spec.max_iterations.max(1);
                let frac = (done as f32 / max_it as f32).clamp(0.05, 1.0);
                ui.add(egui::ProgressBar::new(frac).text(format!("Search #{}/{}", done + 1, max_it)));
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
        let Some(res) = &self.results else {
            return vec![
                ("Z0".to_owned(), "—".to_owned()),
                ("Capacitance".to_owned(), "—".to_owned()),
                ("Inductance".to_owned(), "—".to_owned()),
                ("Propagation Delay".to_owned(), "—".to_owned()),
                ("Resonant Frequency".to_owned(), "—".to_owned()),
                ("DC Resistance".to_owned(), "—".to_owned()),
                ("Effective Er".to_owned(), "—".to_owned()),
            ];
        };

        rows.push(("Z0".to_owned(), format!("{:.2} Ω", res.z0_ohms)));
        rows.push((
            "Capacitance".to_owned(),
            format!("{:.2} fF", res.capacitance_f * 1e15),
        ));
        rows.push((
            "Inductance".to_owned(),
            format!("{:.2} pH", res.inductance_h * 1e12),
        ));
        rows.push((
            "Propagation Delay".to_owned(),
            format!("{:.3} ps", res.propagation_delay_s * 1e12),
        ));
        rows.push((
            "Resonant Frequency".to_owned(),
            format!("{:.2} GHz", res.resonant_freq_hz * 1e-9),
        ));
        let r_dc = if res.dc_resistance_ohms < 1e-3 {
            format!("{:.1} µΩ", res.dc_resistance_ohms * 1e6)
        } else {
            format!("{:.3} mΩ", res.dc_resistance_ohms * 1e3)
        };
        rows.push(("DC Resistance".to_owned(), r_dc));
        rows.push(("Effective Er".to_owned(), format!("{:.3}", res.eps_eff)));
        rows.push((
            "Inductance Model".to_owned(),
            self.active_config.inductance_model.label().to_owned(),
        ));
        let total_ms: f64 = res.profiles.iter().map(|p| p.total_ns as f64 * 1e-6).sum();
        rows.push(("Worker Time".to_owned(), format!("{total_ms:.2} ms")));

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
            series.push(PlotSeries::solid("2D Cylindrical Search", pts));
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
            .id_salt("via_side_2d:search_scroll")
            .show(ui, |ui| {
                ui::card(ui, Some("Weighted Binary Parametric Search"), |ui| {
                    ui.add_enabled_ui(!is_searching, |ui| {
                        egui::Grid::new("via_side_2d:search_form")
                            .num_columns(4)
                            .spacing([12.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Target metric");
                                egui::ComboBox::from_id_salt("via_side_2d:search_target")
                                    .selected_text(self.search_form.target.label())
                                    .show_ui(ui, |ui| {
                                        for t in ViaSearchTarget::ALL {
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
                                                self.search_form.monotonicity =
                                                    self.search_form.param.default_monotonicity(t);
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
                                            .range(0.001..=50.0)
                                            .suffix(format!(" {}", self.search_form.target.unit())),
                                    );
                                });
                                ui.end_row();

                                ui.label("Search parameter");
                                let params = ViaSearchParam::available_for(&self.draft_config);
                                let cur_param_label =
                                    self.search_form.param.label(&self.draft_config);
                                egui::ComboBox::from_id_salt("via_side_2d:search_param")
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
                                egui::ComboBox::from_id_salt("via_side_2d:search_mono")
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
                                                    .range(0.001..=1000.0)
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
                                                    .range(0.001..=1000.0)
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
                                        "Search (2D Cylindrical)",
                                    )),
                                )
                                .clicked()
                            {
                                self.trigger_param_search(None, &ctx);
                            }
                        }
                    });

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
                            Vec2::new(ui.available_width(), 240.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui::cartesian_plot(ui, "via_side_2d_search_plot", &plot);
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
                        egui::Grid::new("via_side_2d:search_points_table")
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
                                    "Switch to the Workbench tab to inspect this point's 2D cylindrical V / E fields and graded mesh.",
                                );
                            },
                        );
                    }
                }
            });
    }
}

impl Page2d for SingleEndedVia2dDriver {
    fn page_title(&self) -> &'static str {
        "Single-Ended Via"
    }

    fn page_icon(&self) -> MaterialIcon {
        icons::ICON_TUNE
    }

    fn poll(&mut self, ctx: &egui::Context) {
        if let Some(runner) = self.runner.as_mut()
            && let Some(outcome) = runner.poll()
        {
            self.runner = None;
            match outcome {
                Ok(res) => {
                    for p in &res.profiles {
                        record_worker_profile(p);
                    }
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

fn copper_thickness_row(
    ui: &mut egui::Ui,
    symbol: &str,
    value_m: &mut f64,
    unit: CopperUnit,
    is_dirty: bool,
) {
    egui::Sides::new().shrink_left().show(
        ui,
        |ui| {
            ui.add_sized(
                [36.0, 22.0],
                egui::Label::new(egui::RichText::new(symbol).weak()),
            );
            let mut val = unit.from_m(*value_m);
            let input_w = ui.available_width().max(54.0);
            if with_dirty_outline(ui, is_dirty, |ui| {
                ui.add_sized(
                    [input_w, 22.0],
                    egui::DragValue::new(&mut val)
                        .speed(unit.drag_speed_in_unit())
                        .range(unit.from_m(0.005e-3)..=unit.from_m(0.5e-3)),
                )
            })
            .changed()
            {
                *value_m = unit.to_m(val).max(1e-6);
            }
        },
        |_ui| {},
    );
}

fn format_param_val(param: ViaSearchParam, value: f64, unit: LengthUnit) -> String {
    if param.is_length() {
        unit.format(value)
    } else {
        format!("{value:.3}")
    }
}

/// Interactive `egui` page for axisymmetric 2D single-ended via side cross-section design,
/// wrapped in [`Workbench2dUi`].
pub struct SingleEndedVia2dPage {
    shell: Workbench2dUi<SingleEndedVia2dDriver>,
}

impl Default for SingleEndedVia2dPage {
    fn default() -> Self {
        Self::new()
    }
}

impl SingleEndedVia2dPage {
    pub fn new() -> Self {
        Self {
            shell: Workbench2dUi::new(SingleEndedVia2dDriver::new()),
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

    fn harness(driver: SingleEndedVia2dDriver) -> Harness<'static, SingleEndedVia2dDriver> {
        Harness::builder()
            .with_size([1280.0, 800.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, drv: &mut SingleEndedVia2dDriver| {
                    drv.poll(ui.ctx());
                    egui::CentralPanel::default().show(ui, |ui| drv.page_ui(ui));
                },
                driver,
            )
    }

    #[test]
    fn mount_does_not_autostart_and_renders_all_tabs() {
        let mut h = harness(SingleEndedVia2dDriver::new());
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
    fn stackup_edits_keep_copper_specs_synced_and_scene_valid() {
        let mut h = harness(SingleEndedVia2dDriver::new());
        h.run();
        let initial_layers = h.state().draft_config.stackup.layers.len();

        // Remove the top soldermask layer (visible at top of stackup list) and verify
        // copper_specs stays synced and the cylindrical scene still validates & builds.
        h.get_all_by_label("×").next().unwrap().click();
        h.run();
        assert_eq!(
            h.state().draft_config.stackup.layers.len(),
            initial_layers - 1
        );
        h.state()
            .draft_config
            .validate()
            .expect("stackup edit keeps config valid");
        h.state()
            .draft_config
            .build()
            .expect("stackup edit builds valid cylindrical scene");
    }

    #[test]
    fn calculate_button_runs_solver_and_populates_impedance() {
        let mut h = harness(SingleEndedVia2dDriver::new());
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
            .expect("Calculate should complete 2D cylindrical solve");
        assert!(
            res.z0_ohms.is_finite() && (15.0..=150.0).contains(&res.z0_ohms),
            "default via Z0 out of range: {:.2}",
            res.z0_ohms
        );
        assert!(!h.state().is_dirty());
    }
}
