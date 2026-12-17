//! Interactive 2D Cartesian Top Cross-Section Via Designer page (`ViaTop2dPage`),
//! hosted inside [`electrostatic_2d_ui::Workbench2dUi`] (`Via Top 2D | Workbench | Profiler`).

use egui::{Align2, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use egui_extras::{Size, StripBuilder};
use electrostatic_2d::{RunningSolve2d, TemResults2d};
use electrostatic_2d_ui::{
    CpuScope, Page2d, ProfileSession, Workbench2dData, Workbench2dUi, param_dielectric_er_row,
    param_length_row, profile_session, record_worker_profile, sub_tab_bar, with_dirty_outline,
};
use pcb_stackup::{LengthUnit, ui::PcbMaterialPalette};
use rf_math::LineMode;
use search_ui::{SearchAction, SearchPage as _, SearchPanel, SearchView};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, MaterialIcon, Tone, icons},
};

use crate::{GroundReturn2d, StitchingCage2d, ViaTop2dConfig, ViaTopSearchParam, ViaTopTopology};

mod search;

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

struct ViaTop2dDriver {
    active_config: ViaTop2dConfig,
    draft_config: ViaTop2dConfig,
    runner: Option<RunningSolve2d<TemResults2d>>,
    results: Option<TemResults2d>,
    last_error: Option<String>,
    profile_session: Option<ProfileSession>,

    sub_tab: PageSubTab,
    unit: LengthUnit,
    show_numeric_diagram: bool,
    show_advanced_params: bool,

    search: SearchPanel<ViaTop2dConfig>,
}

impl ViaTop2dDriver {
    fn new() -> Self {
        let config = ViaTop2dConfig::default();
        let search = SearchPanel::new(&config);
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
            search,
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
        self.profile_session = Some(profile_session(format!("2D Via Top: {}", next.label)));
        if self.spawn_solve(&next, ctx) {
            self.active_config = next;
        } else {
            self.profile_session = None;
        }
    }

    fn trigger_param_search(&mut self, param: Option<ViaTopSearchParam>, ctx: &egui::Context) {
        if let Some(param) = param {
            self.search.select_param(param, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        let title = self.search.title(&self.draft_config);
        self.profile_session = Some(profile_session(format!("2D Via Top Search: {title}")));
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

    fn run_search_config(&mut self, config: ViaTop2dConfig, ctx: &egui::Context) {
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
    // CALCULATOR TAB (3-Column StripBuilder + Cards)
    // =========================================================================

    fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.search.sync_with_config(&self.draft_config);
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
                                self.search.sync_with_config(&self.draft_config);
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
                self.search.sync_with_config(&self.draft_config);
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
                self.search.sync_with_config(&self.draft_config);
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
        let is_searching = self.search.is_running();
        let active_search_param = self.search.searched_param();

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

        let res = self.results.as_ref().filter(|r| r.modes().odd.is_some() == is_diff);

        let modes = res.map(|r| r.modes()).unwrap_or_default();
        let ohms = |mode: Option<LineMode>| fmt_opt(mode.map(|m| m.z0_ohms), |v| format!("{v:.2} Ω"));

        let mut rows = Vec::new();
        let mut row = |label: &str, value: String| rows.push((label.to_owned(), value));
        if is_diff {
            row("Zdiff", ohms(modes.differential()));
            row("Zcomm", ohms(modes.common()));
            row("Zodd", ohms(modes.odd));
            row("Zeven", ohms(modes.even));
            row("Coupling k", fmt_opt(modes.coupling_k(), |v| format!("{v:.4}")));
        } else {
            row("Z0", ohms(modes.single));
        }

        let driven = modes.single.or(modes.differential());
        row(
            "Capacitance",
            fmt_opt(driven.map(|m| m.capacitance_f_per_m()), |v| format!("{:.2} pF/m", v * 1e12)),
        );
        row(
            "Inductance",
            fmt_opt(driven.map(|m| m.inductance_h_per_m()), |v| format!("{:.2} nH/m", v * 1e9)),
        );
        row(
            "Propagation Delay",
            fmt_opt(driven.map(|m| m.delay_s_per_m()), |v| format!("{:.3} ns/m", v * 1e9)),
        );
        row("Effective Er", fmt_opt(driven.map(|m| m.eps_eff), |v| format!("{v:.3}")));
        rows
    }

    fn impedance_card_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let dirty = self.is_dirty();
        let is_running = self.runner.is_some();
        let is_searching = self.search.is_running();
        let validation = self.draft_config.validate();

        ui::card(ui, None, |ui| {
            ui::section_header(ui, "Impedance");
            ui.add_space(6.0);

            ui.horizontal(|ui| {
                ui.weak(format!("{} target", self.draft_config.target_label(self.search.form.target)));
                ui.add(
                    egui::DragValue::new(&mut self.search.form.target_value)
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
                self.sub_tab = PageSubTab::Calculator;
            }
            None => {}
        }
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
        assert!(!h.state().search.is_running());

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
        // Not `run`: the solve can finish, and ask for a repaint, at any moment
        h.run_steps(4);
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
        let z = if res.modes().odd.is_some() {
            res.modes().differential().expect("differential mode present").z0_ohms
        } else {
            res.modes().single.expect("single-ended mode present").z0_ohms
        };
        assert!(
            z.is_finite() && (20.0..=150.0).contains(&z),
            "default via top impedance out of range: {z:.2}"
        );
        assert!(!h.state().is_dirty());
    }
}
