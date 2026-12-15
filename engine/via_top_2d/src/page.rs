//! Interactive 2D Cartesian Top Cross-Section Via Designer page (`ViaTop2dPage`),
//! hosted inside [`electrostatic_2d_ui::Workbench2dUi`] (`Via Top 2D | Workbench | Profiler`).

use egui::{Align2, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use egui_extras::{Size, StripBuilder};
use electrostatic_2d_ui::{
    CpuScope, Page2d, ProfileSession, Workbench2dData, Workbench2dUi, param_dielectric_er_row,
    param_length_row, profile_session, record_worker_profile, sub_tab_bar, with_dirty_outline,
};
use pcb_stackup::{LengthUnit, ui::PcbMaterialPalette};
use rf_math::C0_SI;
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    report::{PlotData, PlotSeries},
    ui::{self, MaterialIcon, Tone, icons},
};

use crate::{
    GroundReturn2d, Monotonicity, SearchStatus, StitchingCage2d, ViaTop2dConfig, ViaTop2dResults,
    ViaTop2dRunner, ViaTopAnalyticalSolve, ViaTopSearchParam, ViaTopSearchPoint,
    ViaTopSearchSpec, ViaTopSearchTarget, ViaTopTopology, WeightedBinarySearch,
    build_via_top_search, solve_analytical_via_top,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Calculator,
    Search,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GroundReturnKind {
    StitchingCage,
    AntipadPlane,
    None,
}

impl GroundReturnKind {
    fn from_return(r: GroundReturn2d) -> Self {
        match r {
            GroundReturn2d::StitchingCage(_) => Self::StitchingCage,
            GroundReturn2d::AntipadPlane { .. } => Self::AntipadPlane,
            GroundReturn2d::None => Self::None,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::StitchingCage => "Stitching via cage (core slice)",
            Self::AntipadPlane => "Ground plane antipad (plane slice)",
            Self::None => "None (unstitched differential)",
        }
    }
}

struct ViaTopSearchFormState {
    param: ViaTopSearchParam,
    target: ViaTopSearchTarget,
    target_value: f64,
    tolerance: f64,
    bound_min: f64,
    bound_max: f64,
    monotonicity: Monotonicity,
    max_iterations: usize,
}

impl ViaTopSearchFormState {
    fn from_config(config: &ViaTop2dConfig) -> Self {
        let target = if config.is_differential() {
            ViaTopSearchTarget::ZDiff
        } else {
            ViaTopSearchTarget::Z0
        };
        let avail = ViaTopSearchParam::available_for(config);
        let param = avail
            .iter()
            .copied()
            .find(|p| {
                matches!(
                    p,
                    ViaTopSearchParam::CageRadius
                        | ViaTopSearchParam::AntipadDiameter
                        | ViaTopSearchParam::ViaPitch
                )
            })
            .unwrap_or(ViaTopSearchParam::BarrelDiameter);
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

    fn sync_with_config(&mut self, config: &ViaTop2dConfig) {
        let avail_t = ViaTopSearchTarget::available_for(config);
        if !avail_t.contains(&self.target) {
            self.target = avail_t[0];
            self.target_value = self.target.default_target();
            self.tolerance = self.target.default_tolerance();
            self.monotonicity = self.param.default_monotonicity(self.target);
        }
        let avail_p = ViaTopSearchParam::available_for(config);
        if !avail_p.contains(&self.param) {
            self.param = avail_p[0];
            let (lo, hi) = self.param.default_bounds(config);
            self.bound_min = lo;
            self.bound_max = hi;
            self.monotonicity = self.param.default_monotonicity(self.target);
        }
    }

    fn select_param(&mut self, param: ViaTopSearchParam, config: &ViaTop2dConfig) {
        self.param = param;
        let (lo, hi) = param.default_bounds(config);
        self.bound_min = lo;
        self.bound_max = hi;
        self.monotonicity = param.default_monotonicity(self.target);
    }

    fn to_spec(&self) -> ViaTopSearchSpec {
        let min_step = if self.param.is_length() { 2e-6 } else { 1e-3 };
        ViaTopSearchSpec {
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

struct ActiveViaTopSearch {
    base_config: ViaTop2dConfig,
    spec: ViaTopSearchSpec,
    engine: WeightedBinarySearch,
    current_x: f64,
    current_config: ViaTop2dConfig,
}

struct ViaTop2dDriver {
    active_config: ViaTop2dConfig,
    draft_config: ViaTop2dConfig,
    runner: Option<ViaTop2dRunner>,
    results: Option<ViaTop2dResults>,
    last_error: Option<String>,
    profile_session: Option<ProfileSession>,

    sub_tab: PageSubTab,
    unit: LengthUnit,
    show_numeric_diagram: bool,
    show_advanced_params: bool,

    search_form: ViaTopSearchFormState,
    active_search: Option<ActiveViaTopSearch>,
    search_points: Vec<ViaTopSearchPoint>,
    search_status: Option<SearchStatus>,
    search_spec_snapshot: Option<ViaTopSearchSpec>,
    analytical_reference: Option<ViaTopAnalyticalSolve>,
    search_analytical_curve: Vec<[f64; 2]>,
    inspected_search_point: Option<usize>,
}

impl ViaTop2dDriver {
    fn new() -> Self {
        let config = ViaTop2dConfig::default();
        let search_form = ViaTopSearchFormState::from_config(&config);
        Self {
            active_config: config.clone(),
            draft_config: config,
            runner: None,
            results: None,
            last_error: None,
            profile_session: None,
            sub_tab: PageSubTab::Calculator,
            unit: LengthUnit::Mm,
            show_numeric_diagram: false,
            show_advanced_params: false,
            search_form,
            active_search: None,
            search_points: Vec::new(),
            search_status: None,
            search_spec_snapshot: None,
            analytical_reference: None,
            search_analytical_curve: Vec::new(),
            inspected_search_point: None,
        }
    }

    fn is_dirty(&self) -> bool {
        self.results.is_none() || self.draft_config != self.active_config
    }

    fn field_dirty_f64(&self, a: f64, b: f64) -> bool {
        self.results.is_none() || (a - b).abs() > 1e-12
    }

    fn spawn_solve(&mut self, cfg: &ViaTop2dConfig, ctx: &egui::Context) -> bool {
        let _mesh_scope = CpuScope::new("build_and_mesh_2d");
        let repaint_ctx = ctx.clone();
        match ViaTop2dRunner::start(cfg, move || {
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
        self.profile_session = Some(profile_session(format!("2D Via Top: {}", next.label)));
        if self.spawn_solve(&next, ctx) {
            self.active_config = next;
        } else {
            self.profile_session = None;
        }
    }

    fn trigger_param_search(&mut self, param: Option<ViaTopSearchParam>, ctx: &egui::Context) {
        if let Some(p) = param {
            self.search_form.select_param(p, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        let spec = self.search_form.to_spec();
        self.profile_session = Some(profile_session(format!(
            "2D Via Top Search: {} → {}",
            spec.param.label(),
            spec.target.label()
        )));

        {
            let _analytic_scope = CpuScope::new("analytical_warm_start");
            self.analytical_reference = solve_analytical_via_top(&self.draft_config, &spec);
            self.search_analytical_curve.clear();
            let mut probe = self.draft_config.clone();
            for i in 0..=24 {
                let t = i as f64 / 24.0;
                let x = spec.bounds.0 + t * (spec.bounds.1 - spec.bounds.0);
                spec.param.set(&mut probe, x);
                if let Some(y) = spec.target.extract_analytical(&probe)
                    && y.is_finite()
                {
                    self.search_analytical_curve.push([x, y]);
                }
            }
        }

        match build_via_top_search(&self.draft_config, &spec) {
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
                    self.active_search = Some(ActiveViaTopSearch {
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

    fn handle_search_result(&mut self, res: ViaTop2dResults, ctx: &egui::Context) {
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
        let point = ViaTopSearchPoint {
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
        let mut pending_search_param: Option<ViaTopSearchParam> = None;

        StripBuilder::new(ui)
            .size(Size::relative(0.36).at_least(230.0))
            .size(Size::exact(8.0))
            .size(Size::relative(0.35).at_least(230.0))
            .size(Size::exact(8.0))
            .size(Size::remainder().at_least(200.0))
            .clip(true)
            .horizontal(|mut strip| {
                strip.cell(|ui| {
                    self.geometry_card_ui(ui, &ctx);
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

    fn geometry_card_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let topo_dirty = self.results.is_none()
            || self.draft_config.is_differential() != self.active_config.is_differential();
        let gnd_dirty = self.results.is_none()
            || GroundReturnKind::from_return(self.draft_config.ground_return)
                != GroundReturnKind::from_return(self.active_config.ground_return);

        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Cross-Section");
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
                            "Showing numeric values (click for symbolic DB/P/Rc/Dr/DA)"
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
                ui.weak("Preset");
                egui::ComboBox::from_id_salt("via_top_2d:preset")
                    .width((ui.available_width() - 4.0).max(120.0))
                    .selected_text(&self.draft_config.label)
                    .show_ui(ui, |ui| {
                        for preset in ViaTop2dConfig::presets() {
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

            // Topology selector (single-ended vs differential)
            let is_diff = self.draft_config.is_differential();
            let mut want_diff = is_diff;
            with_dirty_outline(ui, topo_dirty, |ui| {
                egui::ComboBox::from_id_salt("via_top_2d:topology")
                    .width(ui.available_width())
                    .selected_text(if want_diff {
                        "differential pair"
                    } else {
                        "single-ended via"
                    })
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut want_diff, false, "single-ended via");
                        ui.selectable_value(&mut want_diff, true, "differential pair");
                    });
            });
            if want_diff != is_diff {
                if want_diff {
                    self.draft_config.topology = ViaTopTopology::Differential {
                        via_pitch_m: (2.5 * self.draft_config.barrel_diameter_m).max(1.0e-3),
                    };
                    if let GroundReturn2d::StitchingCage(c) = &mut self.draft_config.ground_return {
                        c.count = (c.count / 2).clamp(2, 8);
                    }
                } else {
                    self.draft_config.topology = ViaTopTopology::SingleEnded;
                    if matches!(self.draft_config.ground_return, GroundReturn2d::None) {
                        self.draft_config.ground_return =
                            GroundReturn2d::StitchingCage(StitchingCage2d::default());
                    } else if let GroundReturn2d::StitchingCage(c) =
                        &mut self.draft_config.ground_return
                    {
                        c.count = (c.count * 2).clamp(4, 16);
                    }
                }
                self.search_form.sync_with_config(&self.draft_config);
            }
            ui.add_space(4.0);

            // Ground return slice selector (core stitching cage vs plane antipad vs unstitched diff)
            let cur_kind = GroundReturnKind::from_return(self.draft_config.ground_return);
            let mut next_kind = cur_kind;
            with_dirty_outline(ui, gnd_dirty, |ui| {
                egui::ComboBox::from_id_salt("via_top_2d:ground_return")
                    .width(ui.available_width())
                    .selected_text(cur_kind.label())
                    .show_ui(ui, |ui| {
                        ui.selectable_value(
                            &mut next_kind,
                            GroundReturnKind::StitchingCage,
                            GroundReturnKind::StitchingCage.label(),
                        );
                        ui.selectable_value(
                            &mut next_kind,
                            GroundReturnKind::AntipadPlane,
                            GroundReturnKind::AntipadPlane.label(),
                        );
                        if self.draft_config.is_differential() {
                            ui.selectable_value(
                                &mut next_kind,
                                GroundReturnKind::None,
                                GroundReturnKind::None.label(),
                            );
                        }
                    });
            });
            if next_kind != cur_kind {
                self.draft_config.ground_return = match next_kind {
                    GroundReturnKind::StitchingCage => GroundReturn2d::StitchingCage(
                        StitchingCage2d {
                            count: if self.draft_config.is_differential() {
                                4
                            } else {
                                8
                            },
                            cage_radius_m: 1.05e-3,
                            rod_diameter_m: 0.30e-3,
                            angle_offset_rad: 0.0,
                        },
                    ),
                    GroundReturnKind::AntipadPlane => GroundReturn2d::AntipadPlane {
                        antipad_diameter_m: (self.draft_config.barrel_diameter_m * 4.0)
                            .max(1.4e-3),
                    },
                    GroundReturnKind::None => GroundReturn2d::None,
                };
                self.search_form.sync_with_config(&self.draft_config);
            }

            ui.add_space(8.0);
            self.draw_top_schematic(ui);
        });
    }

    fn draw_top_schematic(&self, ui: &mut egui::Ui) {
        let cfg = &self.draft_config;
        let pal = ui::Palette::of_ui(ui);
        let pcb = PcbMaterialPalette::of_ui(ui);

        let avail_w = ui.available_width().max(220.0);
        let avail_h = ui.available_height().clamp(240.0, 380.0);
        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, avail_h), Sense::hover());
        let p = ui.painter_at(rect);

        p.rect_filled(rect, 4.0, pal.well);
        p.rect_stroke(rect, 4.0, Stroke::new(1.0, pal.border), StrokeKind::Inside);

        // Header
        p.text(
            Pos2::new(rect.left() + 8.0, rect.top() + 6.0),
            Align2::LEFT_TOP,
            "Top Cross-Section (X–Y)",
            FontId::proportional(10.5),
            pal.text_muted,
        );
        let er_lbl = if self.show_numeric_diagram {
            format!("εr {:.2}", cfg.dielectric_er)
        } else {
            "ER".to_owned()
        };
        p.text(
            Pos2::new(rect.right() - 8.0, rect.top() + 6.0),
            Align2::RIGHT_TOP,
            er_lbl,
            FontId::proportional(10.5),
            pal.text_muted,
        );

        let board = Rect::from_min_max(
            Pos2::new(rect.left() + 14.0, rect.top() + 24.0),
            Pos2::new(rect.right() - 14.0, rect.bottom() - 42.0),
        );
        if board.width() < 60.0 || board.height() < 60.0 {
            return;
        }

        let (feat_hx, feat_hy) = cfg.feature_half_extents();
        let display_hx = (feat_hx * 1.45).max(0.8e-3);
        let display_hy = (feat_hy * 1.45).max(0.8e-3);
        let scale = ((0.5 * board.width()) as f64 / display_hx)
            .min((0.5 * board.height()) as f64 / display_hy);
        let c = board.center();
        let to_screen = |x: f64, y: f64| -> Pos2 {
            Pos2::new(c.x + (x * scale) as f32, c.y - (y * scale) as f32)
        };
        let to_px = |d: f64| -> f32 { (d * scale) as f32 };

        let cu_stroke = Stroke::new(1.1, pcb.copper_stroke);
        let barrels = cfg.barrel_centres();
        let rb_px = to_px(0.5 * cfg.barrel_diameter_m).clamp(4.0, 26.0);

        // 1. Background fill: solid ground plane copper (AntipadPlane) or core dielectric
        match cfg.ground_return {
            GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                p.rect_filled(board, 3.0, ui::with_alpha(pcb.copper_plane, 165));
                p.rect_stroke(board, 3.0, Stroke::new(1.0, pcb.copper_stroke), StrokeKind::Inside);
                let ra_px = to_px(0.5 * antipad_diameter_m).clamp(rb_px + 5.0, board.height() * 0.46);
                for &(bx, by) in &barrels {
                    let pos = to_screen(bx, by);
                    p.circle_filled(pos, ra_px, pcb.core);
                }
                for &(bx, by) in &barrels {
                    let pos = to_screen(bx, by);
                    p.circle_stroke(pos, ra_px, Stroke::new(1.1, pcb.copper_stroke));
                }
            }
            GroundReturn2d::StitchingCage(_) | GroundReturn2d::None => {
                p.rect_filled(board, 3.0, ui::with_alpha(pcb.core, 110));
                p.rect_stroke(board, 3.0, Stroke::new(1.0, pal.border), StrokeKind::Inside);
            }
        }

        // 2. Stitching cage ring / arcs and ground rods
        if let GroundReturn2d::StitchingCage(cage) = cfg.ground_return {
            let rc_px = to_px(cage.cage_radius_m);
            let rr_px = to_px(0.5 * cage.rod_diameter_m).clamp(3.0, 14.0);
            let ring_stroke = Stroke::new(0.8, ui::with_alpha(pal.text_muted, 150));
            for &(bx, by) in &barrels {
                p.circle_stroke(to_screen(bx, by), rc_px, ring_stroke);
            }
            for (rx, ry) in cfg.stitching_rod_positions() {
                let pos = to_screen(rx, ry);
                p.circle_filled(pos, rr_px, pcb.copper_plane);
                p.circle_stroke(pos, rr_px, cu_stroke);
            }
        }

        // 3. Signal barrel(s)
        for (i, &(bx, by)) in barrels.iter().enumerate() {
            let pos = to_screen(bx, by);
            p.circle_filled(pos, rb_px, pcb.copper_signal);
            p.circle_stroke(pos, rb_px, cu_stroke);
            let sym = if barrels.len() == 2 {
                if i == 0 { "+" } else { "−" }
            } else {
                "+"
            };
            p.text(
                pos,
                Align2::CENTER_CENTER,
                sym,
                FontId::proportional(11.0),
                pcb.on_dielectric_text,
            );
        }

        // 4. Dimension callouts along bottom margin
        let dim_col = pal.text;
        let dim_stroke = Stroke::new(1.0, dim_col);
        let dash_stroke = Stroke::new(0.8, ui::with_alpha(pal.text_muted, 150));
        let font = FontId::proportional(9.5);

        let mut callouts: Vec<(f32, f32, String, f32)> = Vec::new();
        if let Some(pitch) = cfg.via_pitch_m() {
            let x0 = to_screen(-0.5 * pitch, 0.0).x;
            let x1 = to_screen(0.5 * pitch, 0.0).x;
            let lbl = if self.show_numeric_diagram {
                self.unit.format(pitch)
            } else {
                "P".to_owned()
            };
            callouts.push((x0, x1, lbl, 14.0));
        } else {
            let lbl = if self.show_numeric_diagram {
                self.unit.format(cfg.barrel_diameter_m)
            } else {
                "DB".to_owned()
            };
            callouts.push((c.x - rb_px, c.x + rb_px, lbl, 14.0));
        }

        match cfg.ground_return {
            GroundReturn2d::StitchingCage(cage) => {
                let half_p = 0.5 * cfg.via_pitch_m().unwrap_or(0.0);
                let xl = to_screen(-half_p - cage.cage_radius_m, 0.0).x;
                let xr = to_screen(half_p + cage.cage_radius_m, 0.0).x;
                let lbl = if self.show_numeric_diagram {
                    format!("Rc {}", self.unit.format(cage.cage_radius_m))
                } else if cfg.is_differential() {
                    "P + 2Rc".to_owned()
                } else {
                    "2Rc".to_owned()
                };
                callouts.push((xl, xr, lbl, 30.0));
            }
            GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                let half_p = 0.5 * cfg.via_pitch_m().unwrap_or(0.0);
                let xl = to_screen(-half_p - 0.5 * antipad_diameter_m, 0.0).x;
                let xr = to_screen(half_p + 0.5 * antipad_diameter_m, 0.0).x;
                let lbl = if self.show_numeric_diagram {
                    self.unit.format(antipad_diameter_m)
                } else if cfg.is_differential() {
                    "P + DA".to_owned()
                } else {
                    "DA".to_owned()
                };
                callouts.push((xl, xr, lbl, 30.0));
            }
            GroundReturn2d::None => {}
        }

        for (xl, xr, label, dy) in callouts {
            if (xr - xl).abs() < 6.0 {
                continue;
            }
            let y = board.bottom() + dy;
            for x in [xl, xr] {
                let mut wy = board.bottom() + 2.0;
                while wy < y {
                    let wy_end = (wy + 3.0).min(y);
                    p.line_segment([Pos2::new(x, wy), Pos2::new(x, wy_end)], dash_stroke);
                    wy += 5.5;
                }
            }
            p.line_segment([Pos2::new(xl, y), Pos2::new(xr, y)], dim_stroke);
            let ah = 3.5_f32;
            p.line_segment([Pos2::new(xl, y), Pos2::new(xl + ah, y - ah * 0.6)], dim_stroke);
            p.line_segment([Pos2::new(xl, y), Pos2::new(xl + ah, y + ah * 0.6)], dim_stroke);
            p.line_segment([Pos2::new(xr, y), Pos2::new(xr - ah, y - ah * 0.6)], dim_stroke);
            p.line_segment([Pos2::new(xr, y), Pos2::new(xr - ah, y + ah * 0.6)], dim_stroke);

            let xm = 0.5 * (xl + xr);
            let galley = p.layout_no_wrap(label, font.clone(), dim_col);
            let bg = Rect::from_center_size(
                Pos2::new(xm, y),
                Vec2::new(galley.size().x + 6.0, galley.size().y + 2.0),
            );
            p.rect_filled(bg, 2.0, pal.well);
            p.galley(
                Pos2::new(xm - 0.5 * galley.size().x, y - 0.5 * galley.size().y),
                galley,
                dim_col,
            );
        }
    }

    fn parameters_card_ui(
        &mut self,
        ui: &mut egui::Ui,
        pending_search_param: &mut Option<ViaTopSearchParam>,
    ) {
        let is_searching = self.active_search.is_some();
        let active_search_param = self
            .active_search
            .as_ref()
            .map(|a| a.spec.param)
            .or_else(|| self.search_spec_snapshot.as_ref().map(|s| s.param));

        let db_dirty = self.field_dirty_f64(
            self.draft_config.barrel_diameter_m,
            self.active_config.barrel_diameter_m,
        );
        let pitch_dirty = self.results.is_none()
            || self.draft_config.via_pitch_m() != self.active_config.via_pitch_m();
        let er_dirty = self.field_dirty_f64(
            f64::from(self.draft_config.dielectric_er),
            f64::from(self.active_config.dielectric_er),
        );
        let gnd_param_dirty =
            self.results.is_none() || self.draft_config.ground_return != self.active_config.ground_return;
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
            self.draft_config.outer_margin_m,
            self.active_config.outer_margin_m,
        );

        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Parameters");
                },
                |ui| {
                    with_dirty_outline(ui, mesh_dirty, |ui| {
                        let btn = ui
                            .selectable_label(
                                self.show_advanced_params,
                                ui::icon_text(icons::ICON_SETTINGS, ""),
                            )
                            .on_hover_text("Mesh & domain margin settings");
                        if btn.clicked() {
                            self.show_advanced_params = !self.show_advanced_params;
                        }
                    });
                },
            );
            ui.add_space(6.0);

            egui::ScrollArea::vertical()
                .id_salt("via_top_2d:params_scroll")
                .show(ui, |ui| {
                    ui.label(egui::RichText::new("Size Unit").strong());
                    egui::ComboBox::from_id_salt("via_top_2d:size_unit")
                        .width(ui.available_width())
                        .selected_text(self.unit.label())
                        .show_ui(ui, |ui| {
                            for &u in &LengthUnit::ALL {
                                ui.selectable_value(&mut self.unit, u, u.label());
                            }
                        });
                    ui.add_space(8.0);

                    // Barrel Diameter (DB)
                    ui.label(
                        egui::RichText::new(format!("Barrel Diameter ({})", self.unit.label()))
                            .strong(),
                    );
                    let (_, sc_db) = param_length_row(
                        ui,
                        "DB",
                        &mut self.draft_config.barrel_diameter_m,
                        self.unit,
                        0.05e-3..=2.0e-3,
                        active_search_param == Some(ViaTopSearchParam::BarrelDiameter),
                        !is_searching,
                        db_dirty,
                    );
                    if sc_db {
                        *pending_search_param = Some(ViaTopSearchParam::BarrelDiameter);
                    }
                    ui.add_space(6.0);

                    // Differential Pitch (P)
                    if let ViaTopTopology::Differential { via_pitch_m } =
                        &mut self.draft_config.topology
                    {
                        ui.label(
                            egui::RichText::new(format!("Via Pitch ({})", self.unit.label()))
                                .strong(),
                        );
                        let (_, sc_p) = param_length_row(
                            ui,
                            "P",
                            via_pitch_m,
                            self.unit,
                            0.20e-3..=5.0e-3,
                            active_search_param == Some(ViaTopSearchParam::ViaPitch),
                            !is_searching,
                            pitch_dirty,
                        );
                        if sc_p {
                            *pending_search_param = Some(ViaTopSearchParam::ViaPitch);
                        }
                        ui.add_space(6.0);
                    }

                    // Ground return specific inputs
                    let is_diff = self.draft_config.is_differential();
                    match &mut self.draft_config.ground_return {
                        GroundReturn2d::StitchingCage(cage) => {
                            ui.label(
                                egui::RichText::new(format!("Cage Radius ({})", self.unit.label()))
                                    .strong(),
                            );
                            let (_, sc_rc) = param_length_row(
                                ui,
                                "Rc",
                                &mut cage.cage_radius_m,
                                self.unit,
                                0.25e-3..=5.0e-3,
                                active_search_param == Some(ViaTopSearchParam::CageRadius),
                                !is_searching,
                                gnd_param_dirty,
                            );
                            if sc_rc {
                                *pending_search_param = Some(ViaTopSearchParam::CageRadius);
                            }
                            ui.add_space(6.0);

                            ui.label(
                                egui::RichText::new(format!(
                                    "Stitching Rod Diameter ({})",
                                    self.unit.label()
                                ))
                                .strong(),
                            );
                            let (_, sc_dr) = param_length_row(
                                ui,
                                "Dr",
                                &mut cage.rod_diameter_m,
                                self.unit,
                                0.06e-3..=1.2e-3,
                                active_search_param == Some(ViaTopSearchParam::RodDiameter),
                                !is_searching,
                                gnd_param_dirty,
                            );
                            if sc_dr {
                                *pending_search_param = Some(ViaTopSearchParam::RodDiameter);
                            }
                            ui.add_space(6.0);

                            ui.label(
                                egui::RichText::new(if is_diff {
                                    "Stitching Vias per Arc"
                                } else {
                                    "Stitching Via Count"
                                })
                                .strong(),
                            );
                            with_dirty_outline(ui, gnd_param_dirty, |ui| {
                                ui.horizontal(|ui| {
                                    ui.add_sized([28.0, 20.0], egui::Label::new(egui::RichText::new("N").weak()));
                                    ui.add(egui::DragValue::new(&mut cage.count).range(1..=16));
                                });
                            });
                            ui.add_space(6.0);
                        }
                        GroundReturn2d::AntipadPlane { antipad_diameter_m } => {
                            ui.label(
                                egui::RichText::new(format!(
                                    "Antipad Diameter ({})",
                                    self.unit.label()
                                ))
                                .strong(),
                            );
                            let (_, sc_da) = param_length_row(
                                ui,
                                "DA",
                                antipad_diameter_m,
                                self.unit,
                                0.20e-3..=6.0e-3,
                                active_search_param == Some(ViaTopSearchParam::AntipadDiameter),
                                !is_searching,
                                gnd_param_dirty,
                            );
                            if sc_da {
                                *pending_search_param = Some(ViaTopSearchParam::AntipadDiameter);
                            }
                            ui.add_space(6.0);
                        }
                        GroundReturn2d::None => {}
                    }

                    // Core Dielectric Constant (ER)
                    ui.label(egui::RichText::new("Core Dielectric Constant").strong());
                    let (_, sc_er) = param_dielectric_er_row(
                        ui,
                        "ER",
                        &mut self.draft_config.dielectric_er,
                        &mut self.draft_config.dielectric_material,
                        active_search_param == Some(ViaTopSearchParam::DielectricEr),
                        !is_searching,
                        er_dirty,
                    );
                    if sc_er {
                        *pending_search_param = Some(ViaTopSearchParam::DielectricEr);
                    }

                    if self.show_advanced_params {
                        ui.add_space(8.0);
                        ui.separator();
                        ui.label(egui::RichText::new("Mesh & Domain").strong());
                        let mut res_um = self.draft_config.resolution_m * 1e6;
                        if ui
                            .horizontal(|ui| {
                                ui.label("Fine cell");
                                ui.add(
                                    egui::DragValue::new(&mut res_um)
                                        .speed(1.0)
                                        .range(5.0..=150.0)
                                        .suffix(" µm"),
                                )
                            })
                            .inner
                            .changed()
                        {
                            self.draft_config.resolution_m = res_um * 1e-6;
                        }
                        let mut max_um = self.draft_config.max_cell_m * 1e6;
                        if ui
                            .horizontal(|ui| {
                                ui.label("Max cell");
                                ui.add(
                                    egui::DragValue::new(&mut max_um)
                                        .speed(5.0)
                                        .range(20.0..=1000.0)
                                        .suffix(" µm"),
                                )
                            })
                            .inner
                            .changed()
                        {
                            self.draft_config.max_cell_m = max_um * 1e-6;
                        }
                        ui.horizontal(|ui| {
                            ui.label("Grading ratio");
                            ui.add(
                                egui::DragValue::new(&mut self.draft_config.max_ratio)
                                    .speed(0.02)
                                    .range(1.05..=2.0),
                            );
                        });
                        let mut margin_mm = self.draft_config.outer_margin_m * 1e3;
                        if ui
                            .horizontal(|ui| {
                                ui.label("Outer margin");
                                ui.add(
                                    egui::DragValue::new(&mut margin_mm)
                                        .speed(0.1)
                                        .range(0.3..=10.0)
                                        .suffix(" mm"),
                                )
                            })
                            .inner
                            .changed()
                        {
                            self.draft_config.outer_margin_m = margin_mm * 1e-3;
                        }
                    }
                });
        });
    }

    fn build_impedance_readout_rows(&self) -> Vec<(String, String)> {
        let is_diff = self.draft_config.is_differential();
        let dash = || "—".to_owned();
        let fmt_opt = |v: Option<f64>, f: fn(f64) -> String| v.map_or_else(dash, f);

        let res = self.results.as_ref().filter(|r| r.is_differential() == is_diff);

        let mut rows = Vec::new();
        if is_diff {
            rows.push((
                "Zdiff".to_owned(),
                fmt_opt(res.and_then(|r| r.z_diff_ohms()), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Zcomm".to_owned(),
                fmt_opt(res.and_then(|r| r.z_comm_ohms()), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Zodd".to_owned(),
                fmt_opt(res.and_then(|r| r.z_odd_ohms()), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Zeven".to_owned(),
                fmt_opt(res.and_then(|r| r.z_even_ohms()), |v| format!("{v:.2} Ω")),
            ));
            rows.push((
                "Coupling k".to_owned(),
                fmt_opt(res.and_then(|r| r.coupling_k()), |v| format!("{v:.4}")),
            ));
        } else {
            rows.push((
                "Z0".to_owned(),
                fmt_opt(res.and_then(|r| r.z0_ohms()), |v| format!("{v:.2} Ω")),
            ));
        }

        rows.push((
            "Capacitance".to_owned(),
            fmt_opt(res.and_then(|r| r.c_per_m()), |v| {
                format!("{:.2} pF/m", v * 1e12)
            }),
        ));
        rows.push((
            "Inductance".to_owned(),
            fmt_opt(res.and_then(|r| r.l_per_m()), |v| {
                format!("{:.2} nH/m", v * 1e9)
            }),
        ));
        let eps = res.and_then(|r| r.eps_eff().or_else(|| r.eps_eff_odd()));
        rows.push((
            "Propagation Delay".to_owned(),
            fmt_opt(eps, |e| format!("{:.3} ns/m", e.sqrt() / C0_SI * 1e9)),
        ));
        rows.push((
            "Effective Er".to_owned(),
            fmt_opt(eps, |e| format!("{e:.3}")),
        ));
        rows
    }

    fn impedance_card_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let dirty = self.is_dirty();
        let is_running = self.runner.is_some();
        let is_searching = self.active_search.is_some();
        let validation = self.draft_config.validate();

        ui::card(ui, None, |ui| {
            ui::section_header(ui, "Impedance");
            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.weak(format!("{} target", self.search_form.target.label()));
                ui.add(
                    egui::DragValue::new(&mut self.search_form.target_value)
                        .speed(0.5)
                        .range(5.0..=300.0)
                        .suffix(" Ω"),
                );
            });
            ui.add_space(8.0);
            ui.separator();
            ui.add_space(4.0);

            let rows = self.build_impedance_readout_rows();
            egui::ScrollArea::vertical()
                .id_salt("via_top_2d:impedance_rows")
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
                ui.colored_label(Tone::Fail.in_ui(ui), err);
            } else if let Err(msg) = &validation {
                ui.add_space(4.0);
                ui.colored_label(Tone::Fail.in_ui(ui), msg);
            } else if dirty && !is_running && !is_searching {
                ui.add_space(4.0);
                ui.colored_label(
                    Tone::Warn.in_ui(ui),
                    "Parameters modified — click Calculate to re-solve 2D.",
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

    // =========================================================================
    // PARAMETER SEARCH TAB
    // =========================================================================

    fn build_search_plot(&self) -> Option<PlotData> {
        let spec = self.search_spec_snapshot.as_ref()?;
        if self.search_points.is_empty() {
            return None;
        }
        let to_x = |v: f64| {
            if spec.param.is_length() {
                self.unit.from_m(v)
            } else {
                v
            }
        };
        let x_unit = if spec.param.is_length() {
            self.unit.label()
        } else {
            ""
        };

        let mut pts: Vec<[f64; 2]> = self
            .search_points
            .iter()
            .map(|p| [to_x(p.param_value), p.measured_value])
            .collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));

        let x_lo = to_x(spec.bounds.0);
        let x_hi = to_x(spec.bounds.1);
        let mut series = vec![
            PlotSeries::solid(format!("2D FVM {}", spec.target.label()), pts),
            PlotSeries::dashed(
                format!("Target ({:.2} Ω)", spec.target_value),
                vec![[x_lo, spec.target_value], [x_hi, spec.target_value]],
            ),
        ];

        // Cached analytical curve across bounds (computed once when search starts)
        if self.search_analytical_curve.len() >= 2 {
            let analytic: Vec<[f64; 2]> = self
                .search_analytical_curve
                .iter()
                .map(|&[x, y]| [to_x(x), y])
                .collect();
            series.push(PlotSeries::dashed("Approx. (2D BEM)", analytic));
        }

        let x_label = if x_unit.is_empty() {
            spec.param.label().to_owned()
        } else {
            format!("{} ({x_unit})", spec.param.label())
        };

        Some(PlotData {
            title: format!("Parametric Search: {}", spec.target.label()),
            x_label,
            y_label: format!("{} (Ω)", spec.target.label()),
            series,
        })
    }

    fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        self.search_form.sync_with_config(&self.draft_config);
        let ctx = ui.ctx().clone();
        let is_searching = self.active_search.is_some();

        egui::ScrollArea::vertical()
            .id_salt("via_top_2d:search_scroll")
            .show(ui, |ui| {
                ui::card(ui, Some("Parametric Search"), |ui| {
                    egui::Grid::new("via_top_2d:search_form")
                        .num_columns(4)
                        .spacing([12.0, 6.0])
                        .show(ui, |ui| {
                            ui.label("Target");
                            let targets = ViaTopSearchTarget::available_for(&self.draft_config);
                            egui::ComboBox::from_id_salt("via_top_2d:search_target")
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
                                        }
                                    }
                                });

                            ui.label("Target value");
                            ui.add(
                                egui::DragValue::new(&mut self.search_form.target_value)
                                    .speed(0.5)
                                    .range(5.0..=300.0)
                                    .suffix(" Ω"),
                            );
                            ui.end_row();

                            ui.label("Parameter");
                            let params = ViaTopSearchParam::available_for(&self.draft_config);
                            egui::ComboBox::from_id_salt("via_top_2d:search_param")
                                .selected_text(self.search_form.param.label())
                                .show_ui(ui, |ui| {
                                    for p in params {
                                        if ui
                                            .selectable_value(
                                                &mut self.search_form.param,
                                                p,
                                                p.label(),
                                            )
                                            .changed()
                                        {
                                            self.search_form.select_param(p, &self.draft_config);
                                        }
                                    }
                                });

                            ui.label("Tolerance");
                            ui.add(
                                egui::DragValue::new(&mut self.search_form.tolerance)
                                    .speed(0.05)
                                    .range(0.05..=10.0)
                                    .suffix(" Ω"),
                            );
                            ui.end_row();

                            ui.label("Min bound");
                            if self.search_form.param.is_length() {
                                let mut v = self.unit.from_m(self.search_form.bound_min);
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut v)
                                            .speed(0.02)
                                            .suffix(format!(" {}", self.unit.label())),
                                    )
                                    .changed()
                                {
                                    self.search_form.bound_min = self.unit.to_m(v).max(1e-6);
                                }
                            } else {
                                ui.add(
                                    egui::DragValue::new(&mut self.search_form.bound_min)
                                        .speed(0.1)
                                        .range(1.0..=20.0),
                                );
                            }

                            ui.label("Max bound");
                            if self.search_form.param.is_length() {
                                let mut v = self.unit.from_m(self.search_form.bound_max);
                                if ui
                                    .add(
                                        egui::DragValue::new(&mut v)
                                            .speed(0.02)
                                            .suffix(format!(" {}", self.unit.label())),
                                    )
                                    .changed()
                                {
                                    self.search_form.bound_max =
                                        self.unit.to_m(v).max(self.search_form.bound_min + 1e-6);
                                }
                            } else {
                                ui.add(
                                    egui::DragValue::new(&mut self.search_form.bound_max)
                                        .speed(0.1)
                                        .range(1.0..=20.0),
                                );
                            }
                            ui.end_row();
                        });

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if is_searching {
                            if ui.button("Stop Search").clicked() {
                                self.stop_search();
                            }
                        } else if ui.button("Run Search").clicked() {
                            self.trigger_param_search(None, &ctx);
                        }
                        if let Some(a) = self.analytical_reference
                            && let Some(spec) = &self.search_spec_snapshot
                        {
                            ui.weak(format!(
                                "Approx. warm-start: {} = {} → {:.2} Ω",
                                spec.param.label(),
                                format_param_val(spec.param, a.param_value, self.unit),
                                a.target_value,
                            ));
                        }
                    });
                });

                ui.add_space(6.0);
                if let Some(plot) = self.build_search_plot() {
                    ui::card(ui, Some("Convergence"), |ui| {
                        ui.allocate_ui_with_layout(
                            Vec2::new(ui.available_width(), 220.0),
                            egui::Layout::top_down(egui::Align::LEFT),
                            |ui| {
                                ui::cartesian_plot(ui, "via_top_2d:search_plot", &plot);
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
                    ui::card(ui, Some("Evaluated Search Points"), |ui| {
                        egui::Grid::new("via_top_2d:search_table")
                            .striped(true)
                            .num_columns(5)
                            .spacing([10.0, 4.0])
                            .show(ui, |ui| {
                                ui.strong("#");
                                ui.strong(spec.param.label());
                                ui.strong(spec.target.label());
                                ui.strong("Δ Target");
                                ui.strong("Actions");
                                ui.end_row();

                                for (i, pt) in self.search_points.iter().enumerate() {
                                    let is_insp = self.inspected_search_point == Some(i);
                                    if ui
                                        .selectable_label(is_insp, format!("#{}", pt.iteration))
                                        .clicked()
                                    {
                                        inspect_idx = Some(i);
                                    }
                                    ui.label(format_param_val(
                                        spec.param,
                                        pt.param_value,
                                        self.unit,
                                    ));
                                    ui.label(format!("{:.2} Ω", pt.measured_value));
                                    ui.label(format!("{:+.2} Ω", pt.target_error));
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
                        self.active_config = pt.config.clone();
                        if let Some(r) = &pt.results {
                            self.results = Some(r.clone());
                        }
                        self.sub_tab = PageSubTab::Calculator;
                    }
                }
            });
    }
}

impl Page2d for ViaTop2dDriver {
    fn page_title(&self) -> &'static str {
        "Via Top 2D"
    }

    fn page_icon(&self) -> MaterialIcon {
        icons::ICON_ADJUST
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

fn format_param_val(param: ViaTopSearchParam, value: f64, unit: LengthUnit) -> String {
    if param.is_length() {
        unit.format(value)
    } else {
        format!("{value:.3}")
    }
}

/// Interactive `egui` page for 2D Cartesian top cross-section via design, wrapped in [`Workbench2dUi`].
pub struct ViaTop2dPage {
    shell: Workbench2dUi<ViaTop2dDriver>,
}

impl Default for ViaTop2dPage {
    fn default() -> Self {
        Self::new()
    }
}

impl ViaTop2dPage {
    pub fn new() -> Self {
        Self {
            shell: Workbench2dUi::new(ViaTop2dDriver::new()),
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

    fn harness(driver: ViaTop2dDriver) -> Harness<'static, ViaTop2dDriver> {
        Harness::builder()
            .with_size([1280.0, 800.0])
            .with_pixels_per_point(1.0)
            .with_accessibility_check(false)
            .with_context_setup(theme::install)
            .build_ui_state(
                |ui, drv: &mut ViaTop2dDriver| {
                    drv.poll(ui.ctx());
                    egui::CentralPanel::default().show(ui, |ui| drv.page_ui(ui));
                },
                driver,
            )
    }

    #[test]
    fn mount_does_not_autostart_and_renders_all_tabs() {
        let mut h = harness(ViaTop2dDriver::new());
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
    fn calculate_button_runs_solver_and_populates_impedance() {
        let mut driver = ViaTop2dDriver::new();
        // Use a coarser mesh so unoptimized debug faer solve finishes quickly in UI binding tests.
        driver.draft_config.resolution_m = 0.08e-3;
        let mut h = harness(driver);
        h.run();

        h.get_by(|n| {
            n.role() == egui::accesskit::Role::Button
                && n.label().is_some_and(|l| l.contains("Calculate"))
        })
        .click();
        h.run();
        assert!(h.state().runner.is_some() || h.state().results.is_some());

        let deadline = Instant::now() + Duration::from_secs(20);
        while h.state().results.is_none()
            && h.state().last_error.is_none()
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(15));
            h.step();
        }
        assert_eq!(h.state().last_error, None);

        let res = h
            .state()
            .results
            .as_ref()
            .expect("Calculate should complete 2D top via solve");
        let z = if res.is_differential() {
            res.z_diff_ohms().expect("differential Z_diff present")
        } else {
            res.z0_ohms().expect("single-ended Z0 present")
        };
        assert!(
            z.is_finite() && (20.0..=150.0).contains(&z),
            "default via top impedance out of range: {z:.2}"
        );
        assert!(!h.state().is_dirty());
    }
}
