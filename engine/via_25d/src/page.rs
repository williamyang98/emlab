//! Interactive 2.5D Via Designer page (`Via25dPage`), sharing `via_design`'s 3D pre-visualiser,
//! presets, and calculator cards while offering:
//! - Fast multi-slice 2D electrostatic + ABCD cascade solving (~50–150 ms)
//! - Fast Joint TDR Optimiser (~1–2 s)
//! - 1D Parametric Search
//! - Measurements (Port voltages, annotated TDR, Core Z0(f), S-parameters)
//! - Multi-slice 2D `Workbench` field inspector (Side R–Z, Core Top X–Y, Antipad Top X–Y)
//! - One-click **"Open in Via 3D"** handoff

use egui_extras::{Size, StripBuilder};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints};
use electrostatic_2d::RunningSolve2d;
use electrostatic_2d_ui::{
    CpuScope, Mesher2dFields, ProfileSession, Viewport2d, Workbench2dData, mesher_2d_card,
    profile_session, record_worker_profile, sub_tab_bar,
};
use pcb_stackup::{LengthUnit, ui::compact_stackup_list_ui};
use search_ui::{SearchAction, SearchPanel, SearchView};
use via_design::{
    FeedEnd, FeedSizing, TraceWidth, ViaConfig, ViaPreset, ViaSearchParam,
    preview3d::{self, Editing, Via3dPreview},
    s11_limit_ghz,
    ui::{
        cards, readout_rows_ui,
        tdr_view::{TdrCompare, TdrLine, TdrView, TdrViewState, mini_tdr_plot_ui, tdr_view_ui},
    },
};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, CalculateAction, PresetPicker, StyleGallery, Tone, icon_text, icons, theme},
};

use crate::{
    Via25dConfig, Via25dOptimiseSpec, Via25dOptimiseStatus, Via25dOptimiser, Via25dResults,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TopView {
    Designer,
    Workbench,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Calculator,
    Optimiser,
    Search,
    Measurements,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlotKind {
    PortVoltages,
    Tdr,
    CoreZ0,
    SParams,
}

impl PlotKind {
    const ALL: [Self; 4] = [Self::PortVoltages, Self::Tdr, Self::CoreZ0, Self::SParams];
    fn label(self) -> &'static str {
        match self {
            Self::PortVoltages => "Port voltages",
            Self::Tdr => "Reflectometer (TDR)",
            Self::CoreZ0 => "Via impedance Z0(f)",
            Self::SParams => "S-parameters",
        }
    }
}

/// Interactive 2.5D Via Designer page hosted by `WorkbenchApp`.
pub struct Via25dPage {
    view: TopView,
    sub_tab: PageSubTab,
    draft_config: Via25dConfig,
    active_config: Via25dConfig,
    runner: Option<RunningSolve2d<Via25dResults>>,
    results: Option<Via25dResults>,
    last_error: Option<String>,
    profile_session: Option<ProfileSession>,

    // Calculator & 3D preview state
    unit: LengthUnit,
    selected_layer: Option<usize>,
    show_numeric_dimensions: bool,
    preview3d: Via3dPreview,
    editing: Option<Editing>,
    preset_picker: PresetPicker,
    preset_tiles: Vec<Via3dPreview>,
    feed_sizing: Option<FeedSizing>,
    feed_wanted: Option<(String, f64)>,

    // Search & Optimiser state
    search: SearchPanel<Via25dConfig>,
    opt_enabled_params: Vec<(ViaSearchParam, bool)>,
    opt_max_runs: usize,
    opt_runner: Option<Via25dOptimiser>,
    opt_tdr_view: TdrViewState,

    // Measurements & 2D Workbench state
    plot_kind: PlotKind,
    tdr_view: TdrViewState,
    selected_slice: usize,
    viewport: Viewport2d,
    profiler: SharedProfiler,

    /// Set when the user clicks "Open in Via 3D"; consumed by `WorkbenchApp`.
    pending_open_in_3d: Option<ViaConfig>,
}

const FEED_SOLVE_DEBOUNCE_S: f64 = 0.35;

fn mesher_fields(config: &mut Via25dConfig) -> Mesher2dFields<'_> {
    Mesher2dFields {
        resolution_m: &mut config.resolution_2d_m,
        resolution_range_m: 5.0e-6..=100.0e-6,
        max_cell_m: &mut config.max_cell_2d_m,
        largest_max_cell_m: 1.0e-3,
        max_ratio: &mut config.max_ratio_2d,
        domain: Vec::new(),
    }
}

impl Via25dPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        preview3d::install(render_state);
        let config = Via25dConfig::from_preset(ViaPreset::FourLayer);
        let search = SearchPanel::new(&config);
        let opt_enabled_params = Via25dOptimiseSpec::body_params(&config.via);
        Self {
            view: TopView::Designer,
            sub_tab: PageSubTab::Calculator,
            active_config: config.clone(),
            draft_config: config,
            runner: None,
            results: None,
            last_error: None,
            profile_session: None,
            unit: LengthUnit::Mm,
            selected_layer: Some(0),
            show_numeric_dimensions: false,
            preview3d: Via3dPreview::new(),
            editing: None,
            preset_picker: PresetPicker::default(),
            preset_tiles: Vec::new(),
            feed_sizing: None,
            feed_wanted: None,
            search,
            opt_enabled_params,
            opt_max_runs: 10,
            opt_runner: None,
            opt_tdr_view: TdrViewState::default(),
            plot_kind: PlotKind::Tdr,
            tdr_view: TdrViewState::default(),
            selected_slice: 0,
            viewport: Viewport2d::default(),
            profiler: SharedProfiler::default(),
            pending_open_in_3d: None,
        }
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = profiler;
    }

    /// Takes a pending "Open in Via 3D" handoff request, if the user clicked the button.
    pub fn take_open_in_3d(&mut self) -> Option<ViaConfig> {
        self.pending_open_in_3d.take()
    }

    fn is_running(&self) -> bool {
        self.runner.is_some()
            || self.search.is_running()
            || self.opt_runner.as_ref().is_some_and(Via25dOptimiser::is_running)
    }

    fn set_target_ohms(&mut self, target: f64) {
        self.search.form.target_value = target;
        self.draft_config.via.port_ohms = target;
        let cfg = &mut self.draft_config.via;
        for width in [Some(&mut cfg.trace_width), cfg.exit_trace_width.as_mut()] {
            if let Some(TraceWidth::AutoTargetOhms(z)) = width {
                *z = target;
            }
        }
    }

    fn sync_opt_params(&mut self) {
        let wanted = Via25dOptimiseSpec::body_params(&self.draft_config.via);
        let same = wanted.len() == self.opt_enabled_params.len()
            && wanted
                .iter()
                .zip(&self.opt_enabled_params)
                .all(|((a, _), (b, _))| a == b);
        if !same {
            self.opt_enabled_params = wanted;
        }
    }

    fn spawn_solve(&mut self, cfg: &Via25dConfig, ctx: &egui::Context) -> bool {
        let _scope = CpuScope::new("via_25d::prepare");
        let repaint = ctx.clone();
        match cfg.prepare() {
            Ok(solve) => {
                self.runner = Some(solve.start(move || repaint.request_repaint()));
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
        if let Some(opt) = &mut self.opt_runner {
            opt.stop();
        }
        let next = self.draft_config.clone();
        self.profile_session = Some(profile_session(format!("Via 2.5D: {}", next.via.label())));
        if self.spawn_solve(&next, ctx) {
            self.active_config = next;
        } else {
            self.profile_session = None;
        }
    }

    fn trigger_param_search(&mut self, param: Option<ViaSearchParam>, ctx: &egui::Context) {
        if let Some(param) = param {
            self.search.select_param(param, &self.draft_config);
        }
        if let Err(err) = self.draft_config.validate() {
            self.last_error = Some(err);
            return;
        }
        if let Some(opt) = &mut self.opt_runner {
            opt.stop();
        }
        let title = self.search.title(&self.draft_config);
        self.profile_session = Some(profile_session(format!("Via 2.5D Search: {title}")));
        match self.search.start(&self.draft_config) {
            Ok(cfg) => {
                if self.spawn_solve(&cfg, ctx) {
                    self.active_config = cfg;
                } else {
                    self.search.fail(self.last_error.clone().unwrap_or_default());
                }
            }
            Err(err) => {
                self.last_error = Some(err);
                self.profile_session = None;
            }
        }
    }

    fn start_optimiser(&mut self, ctx: &egui::Context) {
        self.search.stop();
        self.sync_opt_params();
        let body: Vec<_> = self
            .opt_enabled_params
            .iter()
            .filter_map(|&(p, on)| on.then_some(p))
            .collect();
        let mut spec =
            Via25dOptimiseSpec::new(&self.draft_config.via, self.draft_config.via.port_ohms, &body);
        spec.max_runs = self.opt_max_runs;
        match Via25dOptimiser::new(&self.draft_config, spec) {
            Ok(opt) => {
                if let Some(cand) = opt.next_candidate().cloned() {
                    self.opt_runner = Some(opt);
                    if self.spawn_solve(&cand, ctx) {
                        self.active_config = cand;
                    } else if let Some(opt) = &mut self.opt_runner {
                        opt.fail(self.last_error.clone().unwrap_or_default());
                    }
                }
            }
            Err(err) => self.last_error = Some(err),
        }
    }

    fn drive_feed_sizing(&mut self, ctx: &egui::Context) {
        let cfg = &self.draft_config.via;
        let wanted = FeedEnd::ALL
            .into_iter()
            .find(|&end| cfg.has_auto_width(end) && cfg.solved_feed(end).is_none())
            .filter(|_| cfg.validate().is_ok())
            .and_then(|end| Some((end, via_design::feed_key(cfg, end)?)));
        if self
            .feed_sizing
            .as_ref()
            .is_some_and(|s| wanted.as_ref().is_none_or(|(_, k)| k != s.key()))
        {
            self.feed_sizing = None;
        }
        let now = ctx.input(|i| i.time);
        match (&wanted, &self.feed_sizing) {
            (None, _) => self.feed_wanted = None,
            (Some((end, key)), None) => {
                let since = match &self.feed_wanted {
                    Some((k, t)) if k == key || k.is_empty() => *t,
                    _ => {
                        self.feed_wanted = Some((key.clone(), now));
                        now
                    }
                };
                if now - since >= FEED_SOLVE_DEBOUNCE_S {
                    self.feed_sizing = FeedSizing::new(cfg, *end).ok();
                } else {
                    ctx.request_repaint_after(std::time::Duration::from_secs_f64(
                        FEED_SOLVE_DEBOUNCE_S - (now - since),
                    ));
                }
            }
            (Some(_), Some(_)) => {}
        }
        if let Some(sizing) = &mut self.feed_sizing {
            let repaint = ctx.clone();
            if sizing.poll(move || repaint.request_repaint()).is_some() {
                self.feed_sizing = None;
                self.feed_wanted = Some((String::new(), f64::NEG_INFINITY));
                self.search.sync_with_config(&self.draft_config);
                ctx.request_repaint();
            }
        }
    }

    fn poll(&mut self, ctx: &egui::Context) {
        self.drive_feed_sizing(ctx);
        let Some(runner) = &mut self.runner else {
            return;
        };
        let Some(outcome) = runner.poll() else {
            return;
        };
        self.runner = None;
        match outcome {
            Ok(res) => {
                for p in &res.profiles {
                    record_worker_profile(p);
                }
                self.last_error = None;
                if self.search.is_running() {
                    self.results = Some(res.clone());
                    match self.search.record(res) {
                        Ok(Some(next)) => {
                            if self.spawn_solve(&next, ctx) {
                                self.active_config = next;
                            } else {
                                self.search.fail(self.last_error.clone().unwrap_or_default());
                            }
                        }
                        Ok(None) => {
                            if let Some(best) = self.search.best() {
                                self.draft_config = best.config.clone();
                                self.active_config = best.config.clone();
                                self.results = Some(best.results.clone());
                            }
                            self.profile_session = None;
                        }
                        Err(err) => {
                            self.last_error = Some(err);
                            self.profile_session = None;
                        }
                    }
                } else if self
                    .opt_runner
                    .as_ref()
                    .is_some_and(Via25dOptimiser::is_running)
                {
                    self.results = Some(res.clone());
                    let next = {
                        let opt = self.opt_runner.as_mut().unwrap();
                        if let Err(err) = opt.record(res) {
                            opt.fail(err);
                            None
                        } else {
                            opt.next_candidate().cloned()
                        }
                    };
                    if let Some(cand) = next {
                        if self.spawn_solve(&cand, ctx) {
                            self.active_config = cand;
                        } else if let Some(opt) = &mut self.opt_runner {
                            opt.fail(self.last_error.clone().unwrap_or_default());
                        }
                    } else if let Some(best) =
                        self.opt_runner.as_ref().and_then(Via25dOptimiser::best)
                    {
                        self.results = Some(best.results.clone());
                    }
                } else {
                    self.results = Some(res);
                    self.profile_session = None;
                }
            }
            Err(err) => {
                self.last_error = Some(err.clone());
                if self.search.is_running() {
                    self.search.fail(err.clone());
                }
                if let Some(opt) = &mut self.opt_runner
                    && opt.is_running()
                {
                    opt.fail(err);
                }
                self.profile_session = None;
            }
        }
    }

    fn displayed_results(&self) -> Option<&Via25dResults> {
        if let Some((_, pt)) = self.search.inspected() {
            return Some(&pt.results);
        }
        self.results.as_ref()
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, _render_state: Option<&egui_wgpu::RenderState>) {
        self.poll(ui.ctx());
        let is_running = self.is_running();
        let showing_profiler = self.profiler.showing();

        // Top view bar matching Workbench2dUi / VisualiserUi
        let frame =
            egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(8, 0));
        egui::Panel::top("via_25d_view_bar")
            .frame(frame)
            .show(ui, |ui| {
                egui::Sides::new().shrink_left().show(
                    ui,
                    |ui| {
                        ui.spacing_mut().item_spacing.x = 2.0;
                        let on_page = !showing_profiler && self.view == TopView::Designer;
                        if ui::tab(ui, on_page, icon_text(icons::ICON_LAYERS, "Via 2.5D"))
                            .clicked()
                        {
                            self.view = TopView::Designer;
                            self.profiler.show(false);
                        }
                        let on_wb = !showing_profiler && self.view == TopView::Workbench;
                        if ui::tab(ui, on_wb, icon_text(icons::ICON_LAYERS, "Workbench")).clicked()
                        {
                            self.view = TopView::Workbench;
                            self.profiler.show(false);
                        }
                        if ui::tab(
                            ui,
                            showing_profiler,
                            icon_text(icons::ICON_SPEED, "Profiler"),
                        )
                        .clicked()
                        {
                            self.profiler.show(true);
                        }
                        if is_running {
                            ui.add_space(10.0);
                            ui.spinner();
                            ui.label("Solving 2.5D via...");
                        }
                    },
                    |ui| {
                        StyleGallery::button(ui);
                    },
                );
            });

        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| {
                self.profiler.ui(ui);
            });
            return;
        }

        match self.view {
            TopView::Designer => self.designer_ui(ui),
            TopView::Workbench => self.workbench_ui(ui, is_running),
        }
    }

    fn designer_ui(&mut self, ui: &mut egui::Ui) {
        let search_title = self.search.tab_title();
        let opt_title = match &self.opt_runner {
            Some(opt) if !opt.points().is_empty() => format!("Optimiser ({})", opt.points().len()),
            _ => "Optimiser".to_owned(),
        };
        egui::CentralPanel::default().show(ui, |ui| {
            sub_tab_bar(
                ui,
                &mut self.sub_tab,
                &[
                    (PageSubTab::Calculator, "Calculator"),
                    (PageSubTab::Optimiser, opt_title.as_str()),
                    (PageSubTab::Search, search_title.as_str()),
                    (PageSubTab::Measurements, "Measurements"),
                ],
            );

            match self.sub_tab {
                PageSubTab::Calculator => self.calculator_ui(ui),
                PageSubTab::Optimiser => self.optimiser_ui(ui),
                PageSubTab::Search => self.search_tab_ui(ui),
                PageSubTab::Measurements => self.measurements_ui(ui),
            }
        });
    }

    fn calculator_ui(&mut self, ui: &mut egui::Ui) {
        self.search.sync_with_config(&self.draft_config);
        let ctx = ui.ctx().clone();
        let mut pending_search_param: Option<ViaSearchParam> = None;
        let was_editing = self.editing.take();
        self.preview3d.set_editing(was_editing);

        StripBuilder::new(ui)
            .size(Size::relative(0.35).at_least(220.0))
            .size(Size::relative(0.37).at_least(240.0))
            .size(Size::remainder().at_least(200.0))
            .clip(true)
            .horizontal(|mut strip| {
                strip.cell(|ui| self.stackup_card_ui(ui));
                strip.cell(|ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("via_25d:params_scroll")
                        .show(ui, |ui| {
                            let searched = self.search.searched_param();
                            let can_search = !self.is_running();
                            let p_resp = cards::parameters_card_ui(
                                ui,
                                &mut self.draft_config.via,
                                &mut self.unit,
                                searched,
                                can_search,
                                &mut self.editing,
                            );
                            let v_resp = cards::via_card_ui(
                                ui,
                                &mut self.draft_config.via,
                                self.unit,
                                searched,
                                can_search,
                                &mut self.editing,
                            );
                            if p_resp.changed || v_resp.changed {
                                self.search.sync_with_config(&self.draft_config);
                            }
                            pending_search_param = p_resp.search_param.or(v_resp.search_param);

                            // f_max + 2D mesher card
                            ui::foldable_card(ui, "via_25d:solver", "2.5D Solver & Mesh", false, |ui| {
                                let mut f_ghz = self.draft_config.via.f_max_hz * 1e-9;
                                ui::setting_row(
                                    ui,
                                    "Max frequency",
                                    "Upper frequency of the S-parameter sweep and Gaussian TDR pulse",
                                    |ui| {
                                        let r = ui.add(
                                            egui::DragValue::new(&mut f_ghz)
                                                .speed(0.5)
                                                .range(5.0..=100.0)
                                                .suffix(" GHz"),
                                        );
                                        if r.changed() {
                                            self.draft_config.via.f_max_hz = f_ghz * 1e9;
                                        }
                                        r
                                    },
                                );
                            });

                            let mut solved =
                                self.results.is_some().then(|| self.active_config.clone());
                            mesher_2d_card(
                                ui,
                                "via_25d:mesher",
                                self.unit,
                                mesher_fields(&mut self.draft_config),
                                solved.as_mut().map(mesher_fields),
                            );
                        });
                });
                strip.cell(|ui| self.impedance_card_ui(ui, &ctx));
            });

        if let Some(param) = pending_search_param {
            self.trigger_param_search(Some(param), &ctx);
        }
    }

    fn stackup_card_ui(&mut self, ui: &mut egui::Ui) {
        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Stackup");
                },
                |ui| {
                    let eye = if self.show_numeric_dimensions {
                        icons::ICON_VISIBILITY
                    } else {
                        icons::ICON_VISIBILITY_OFF
                    };
                    if ui
                        .add(ui::icon_button(eye))
                        .on_hover_text(if self.show_numeric_dimensions {
                            "Showing numeric values (click for symbolic labels)"
                        } else {
                            "Showing symbolic labels (click for numeric values)"
                        })
                        .clicked()
                    {
                        self.show_numeric_dimensions = !self.show_numeric_dimensions;
                    }
                },
            );
            ui.add_space(4.0);

            // Reuse Via 3D's exact 3D preset picker with rendered thumbnails!
            let presets = ViaConfig::presets();
            let res = self.draft_config.via.resolution_m;
            let current = presets.iter().position(|(_, p)| {
                ViaConfig {
                    resolution_m: res,
                    ..p.clone()
                } == self.draft_config.via
            });
            let label = current.map_or("Custom design", |i| presets[i].0);
            let unit = self.unit;
            let tiles = std::cell::RefCell::new(&mut self.preset_tiles);
            let picked = self.preset_picker.show(
                ui,
                "via_25d",
                label,
                || ViaConfig::presets().into_iter().enumerate().collect::<Vec<_>>(),
                |(_, (name, _))| name,
                |ui, rect, (i, (_, config))| {
                    let mut tiles = tiles.borrow_mut();
                    if tiles.len() <= *i {
                        tiles.resize_with(*i + 1, Via3dPreview::thumbnail);
                    }
                    tiles[*i].set_config(config);
                    tiles[*i].paint(ui, rect, unit);
                },
            );
            if let Some((i, _)) = picked
                && let Some(next) = ViaConfig::preset_at_resolution(i, res)
            {
                self.draft_config.via = next;
                self.set_target_ohms(self.draft_config.via.port_ohms);
                self.selected_layer = Some(0);
                self.search.sync_with_config(&self.draft_config);
                self.sync_opt_params();
            }

            ui.add_space(6.0);
            egui::ScrollArea::vertical()
                .id_salt("via_25d:layers_scroll")
                .max_height(185.0)
                .show(ui, |ui| {
                    let resp = compact_stackup_list_ui(
                        ui,
                        &mut self.draft_config.via.stackup,
                        &mut self.selected_layer,
                        None,
                    );
                    if resp.changed {
                        self.draft_config.via.fit_layers_to_stackup();
                        self.search.sync_with_config(&self.draft_config);
                    }
                });

            ui.add_space(6.0);
            self.preview3d.settings.numeric = self.show_numeric_dimensions;
            let size = egui::vec2(ui.available_width().max(180.0), ui.available_height().max(220.0));
            let (_, dragged) = self
                .preview3d
                .edit(ui, &mut self.draft_config.via, size, self.unit);
            if dragged {
                self.search.sync_with_config(&self.draft_config);
            }
        });
    }

    fn impedance_card_ui(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let validation = self.draft_config.validate();
        let running = self.is_running();
        let is_searching = self.search.is_running();
        let is_optimising = self
            .opt_runner
            .as_ref()
            .is_some_and(Via25dOptimiser::is_running);
        let is_fresh = self.results.is_some() && self.draft_config == self.active_config;
        let outdated = !is_fresh && !running && self.results.is_some();

        ui::card(ui, None, |ui| {
            egui::Sides::new().show(
                ui,
                |ui| {
                    ui::section_header(ui, "Impedance");
                },
                |ui| {
                    let badge = if is_optimising {
                        "Optimising (2.5D)"
                    } else if is_searching {
                        "Searching (2.5D)"
                    } else if running {
                        "Solving..."
                    } else if is_fresh {
                        "Simulated (2.5D)"
                    } else if outdated {
                        "Design changed"
                    } else {
                        "Not simulated"
                    };
                    ui::chip(ui, badge);
                },
            );
            ui.add_space(6.0);

            let is_diff = self.draft_config.via.is_differential();
            let mut target = self.draft_config.via.port_ohms;
            let target_lbl = if is_diff { "Zdiff target" } else { "Z0 target" };
            ui::setting_row(ui, target_lbl, "Reference port impedance and auto-trace target", |ui| {
                let r = ui.add(
                    egui::DragValue::new(&mut target)
                        .speed(0.5)
                        .range(10.0..=300.0)
                        .suffix(" Ω"),
                );
                if r.changed() {
                    self.set_target_ohms(target);
                }
                r
            });

            ui.add_space(6.0);
            ui.separator();
            ui.add_space(4.0);

            let fresh = self
                .results
                .as_ref()
                .filter(|_| self.draft_config == self.active_config);
            let dash = || "—".to_owned();
            let fmt_db = |v: Option<f64>| v.map_or_else(dash, |d| format!("{d:.1} dB"));
            let fmt_db2 = |v: Option<f64>| v.map_or_else(dash, |d| format!("{d:.2} dB"));

            let lim = s11_limit_ghz(&self.draft_config.via);
            let (s11_name, s21_name) = if is_diff {
                ("Sdd11", "Sdd21")
            } else {
                ("S11", "S21")
            };
            let sim_rows = vec![
                (
                    via_design::ui::TDR_RANGE_ROW.to_owned(),
                    match fresh.and_then(|r| r.tdr.z_min_ohms.zip(r.tdr.z_max_ohms)) {
                        Some((lo, hi)) => format!("{lo:.1} / {hi:.1} Ω"),
                        None => dash(),
                    },
                ),
                (
                    "Entry / Exit TDR".to_owned(),
                    match fresh.and_then(|r| r.tdr.entry_trace_ohms.zip(r.tdr.exit_trace_ohms)) {
                        Some((a, b)) => format!("{a:.1} / {b:.1} Ω"),
                        None => dash(),
                    },
                ),
                (
                    format!("Worst |{s11_name}| (≤ {lim:.0} GHz)"),
                    fmt_db(fresh.and_then(|r| r.sparams.worst_s11_db_below(lim))),
                ),
                (
                    format!("Worst |{s21_name}| (≤ {lim:.0} GHz)"),
                    fmt_db2(fresh.and_then(|r| r.sparams.worst_s21_db_below(lim))),
                ),
            ];
            ui::section_header(ui, "2.5D simulation");
            ui.add_space(2.0);
            readout_rows_ui(ui, &sim_rows, false);
            if outdated {
                ui.colored_label(
                    Tone::Warn.in_ui(ui),
                    "Design changed. Click Calculate to update.",
                );
            }

            // Live 2D estimates
            ui.add_space(4.0);
            ui.separator();
            ui.add_space(4.0);
            ui::section_header(ui, "Quick estimates (not simulated)").on_hover_text(
                "Core barrel: infinite-length 2D BEM solve of the barrel and return vias. \
                 Feed: 2D cross-section or formula. Neither includes pads, antipads, or stubs.",
            );
            ui.add_space(2.0);
            let core_lbl = if is_diff {
                "Core Barrel Zdiff (2D BEM)"
            } else {
                "Core Barrel Z0 (2D BEM)"
            };
            let est_rows = vec![
                (
                    "Feed Z (2D)".to_owned(),
                    self.draft_config
                        .via
                        .feed_impedance_ohms()
                        .map_or_else(|_| dash(), |z| format!("≈ {z:.1} Ω")),
                ),
                (
                    core_lbl.to_owned(),
                    self.draft_config
                        .via
                        .coax_z0_2d()
                        .and_then(Result::ok)
                        .map_or_else(dash, |z| format!("≈ {z:.1} Ω")),
                ),
            ];
            readout_rows_ui(ui, &est_rows, true);

            // Caveats & validation error
            if let Some(err) = &self.last_error {
                ui.add_space(6.0);
                ui.colored_label(Tone::Fail.in_ui(ui), err);
            } else if let Err(err) = &validation {
                ui.add_space(6.0);
                ui.colored_label(ui.visuals().error_fg_color, err);
            }
            if let Some(res) = fresh
                && !res.caveats.is_empty()
            {
                ui.add_space(6.0);
                for c in &res.caveats {
                    ui.colored_label(Tone::Warn.in_ui(ui), format!("⚠ {c}"));
                }
            }

            ui.add_space(8.0);
            let valid = validation.is_ok();
            let mut cancel_requested = false;
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                match ui::calculate_button(ui, running, &validation) {
                    Some(CalculateAction::Calculate) => self.trigger_solve(ctx),
                    Some(CalculateAction::Cancel) => cancel_requested = true,
                    None => {}
                }
                if ui
                    .add_enabled(valid, egui::Button::new("Open in Via 3D →"))
                    .on_hover_text("Verify this exact design in the full 3D FDTD Via Designer")
                    .clicked()
                {
                    self.pending_open_in_3d = Some(self.draft_config.via.clone());
                }
            });
            if cancel_requested {
                self.runner = None;
                self.search.stop();
                if let Some(opt) = &mut self.opt_runner {
                    opt.stop();
                }
                self.profile_session = None;
            }
            ui.add_space(4.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                if ui
                    .add_enabled(
                        valid && !running,
                        egui::Button::new(icon_text(icons::ICON_TUNE, "Go to Optimiser")),
                    )
                    .on_hover_text(
                        "Opens the Optimiser tab to tune the traces and via body together.",
                    )
                    .clicked()
                {
                    self.sub_tab = PageSubTab::Optimiser;
                }
            });

            if let Some(tdr) = self.results.as_ref().map(|r| &r.tdr).cloned() {
                ui.add_space(6.0);
                ui.separator();
                ui.add_space(4.0);
                egui::Sides::new().show(
                    ui,
                    |ui| {
                        ui::section_header(ui, "TDR preview");
                    },
                    |ui| {
                        if ui.small_button("Full plots →").clicked() {
                            self.sub_tab = PageSubTab::Measurements;
                        }
                    },
                );
                ui.add_space(2.0);
                mini_tdr_plot_ui(ui, "via_25d:card", &tdr, self.draft_config.via.port_ohms, 175.0);
            }
        });
    }

    fn optimiser_ui(&mut self, ui: &mut egui::Ui) {
        self.sync_opt_params();
        let ctx = ui.ctx().clone();
        let running = self.is_running();
        StripBuilder::new(ui)
            .size(Size::exact(310.0))
            .size(Size::remainder().at_least(320.0))
            .clip(true)
            .horizontal(|mut strip| {
                strip.cell(|ui| {
                    ui::card(ui, Some("Fast Joint TDR Optimiser"), |ui| {
                        ui.label("Parameters to tune:");
                        ui.add_space(4.0);
                        for (param, on) in &mut self.opt_enabled_params {
                            ui::checkbox(ui, on, param.label(&self.draft_config.via));
                        }
                        ui.add_space(6.0);
                        ui::setting_row(ui, "Max runs", "Maximum 2.5D evaluations", |ui| {
                            ui.add(egui::DragValue::new(&mut self.opt_max_runs).range(2..=30))
                        });
                        ui.add_space(8.0);
                        ui.horizontal(|ui| {
                            if running {
                                if ui.button("Stop").clicked()
                                    && let Some(opt) = &mut self.opt_runner
                                {
                                    opt.stop();
                                    self.runner = None;
                                }
                            } else if ui.button("Start Optimiser").clicked() {
                                self.start_optimiser(&ctx);
                            }
                            if let Some(best) = self
                                .opt_runner
                                .as_ref()
                                .and_then(Via25dOptimiser::best)
                                .cloned()
                                && !running
                                && ui.button("Apply Best").clicked()
                            {
                                self.draft_config = best.config.clone();
                                self.active_config = best.config;
                                self.results = Some(best.results);
                            }
                        });

                        if let Some(opt) = &self.opt_runner {
                            ui.add_space(8.0);
                            ui.separator();
                            let status = match opt.status() {
                                Via25dOptimiseStatus::Running => "Running...",
                                Via25dOptimiseStatus::Converged => "Converged",
                                Via25dOptimiseStatus::RunLimit => "Run limit reached",
                                Via25dOptimiseStatus::Stopped => "Stopped",
                                Via25dOptimiseStatus::Failed(e) => e.as_str(),
                            };
                            ui.strong(format!("Status: {status}"));
                            ui.add_space(4.0);
                            egui::ScrollArea::vertical()
                                .id_salt("via_25d:opt_runs")
                                .show(ui, |ui| {
                                    for (i, pt) in opt.points().iter().enumerate() {
                                        let is_best = opt.best_index() == Some(i);
                                        let tag = if is_best { " ★" } else { "" };
                                        ui.label(format!(
                                            "{}. {} — RMS {:.2} Ω (S11 {}){tag}",
                                            i + 1,
                                            pt.stage.label(),
                                            pt.metrics.score_ohms,
                                            pt.metrics
                                                .worst_s11_db
                                                .map_or_else(|| "—".to_owned(), |d| format!("{d:.1} dB")),
                                        ));
                                    }
                                });
                        }
                    });
                });
                strip.cell(|ui| {
                    let dark = ui.visuals().dark_mode;
                    let view = self.opt_runner.as_ref().and_then(|opt| {
                        let first = opt.points().first()?;
                        let best = opt.best()?;
                        let mut lines = vec![TdrLine {
                            name: "Original".to_owned(),
                            tdr: &first.results.tdr,
                            color: theme::series(1, dark),
                            width: 1.5,
                        }];
                        if opt.best_index() != Some(0) {
                            lines.push(TdrLine {
                                name: "Best".to_owned(),
                                tdr: &best.results.tdr,
                                color: theme::series(0, dark),
                                width: 2.2,
                            });
                        }
                        Some(TdrView {
                            id: "via_25d:opt_tdr",
                            lines,
                            shaded: &best.results.tdr,
                            compare: (opt.best_index() != Some(0)).then(|| TdrCompare {
                                reference_name: "Original".to_owned(),
                                reference: &first.results.tdr,
                                shaded_name: "Best".to_owned(),
                            }),
                            target_ohms: Some(opt.spec().target_ohms),
                        })
                    });
                    tdr_view_ui(ui, &mut self.opt_tdr_view, view);
                });
            });
    }

    fn search_tab_ui(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let action = self.search.ui(
            ui,
            &self.draft_config,
            SearchView {
                unit: self.unit,
                can_run: self.draft_config.validate().is_ok(),
                is_busy: self.is_running() && !self.search.is_running(),
                progress: self.runner.is_some().then_some("Solving 2.5D..."),
            },
        );
        match action {
            None => {}
            Some(SearchAction::Run) => self.trigger_param_search(None, &ctx),
            Some(SearchAction::Cancel) => {
                self.search.stop();
                self.runner = None;
            }
            Some(SearchAction::Apply(idx)) => {
                if let Some(pt) = self.search.points().get(idx).cloned() {
                    self.draft_config = pt.config.clone();
                    self.active_config = pt.config;
                    self.results = Some(pt.results);
                    self.sub_tab = PageSubTab::Calculator;
                }
            }
        }
    }

    fn measurements_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            for kind in PlotKind::ALL {
                ui.selectable_value(&mut self.plot_kind, kind, kind.label());
            }
        });
        ui.separator();

        let dark = ui.visuals().dark_mode;
        match self.plot_kind {
            PlotKind::Tdr => {
                let res = self
                    .search
                    .inspected()
                    .map(|(_, pt)| &pt.results)
                    .or(self.results.as_ref());
                let view = res.map(|res| TdrView {
                    id: "via_25d:meas_tdr",
                    lines: vec![TdrLine {
                        name: "2.5D Z".to_owned(),
                        tdr: &res.tdr,
                        color: theme::series(0, dark),
                        width: 2.0,
                    }],
                    shaded: &res.tdr,
                    compare: None,
                    target_ohms: Some(res.config.via.port_ohms),
                });
                tdr_view_ui(ui, &mut self.tdr_view, view);
            }
            PlotKind::PortVoltages => {
                let Some(res) = self.displayed_results() else {
                    ui.centered_and_justified(|ui| {
                        ui.weak("Click Calculate in the Calculator tab to populate measurements.");
                    });
                    return;
                };
                Plot::new("via_25d:port_voltages")
                    .legend(Legend::default())
                    .x_axis_label("Time (ps)")
                    .y_axis_label("V")
                    .show(ui, |p| {
                        p.line(Line::new("V1(t)", PlotPoints::from(res.port_voltages.v1_trace())));
                        p.line(Line::new("V2(t)", PlotPoints::from(res.port_voltages.v2_trace())));
                    });
            }
            PlotKind::CoreZ0 => {
                let Some(res) = self.displayed_results() else {
                    ui.centered_and_justified(|ui| {
                        ui.weak("Click Calculate in the Calculator tab to populate measurements.");
                    });
                    return;
                };
                Plot::new("via_25d:core_z0")
                    .legend(Legend::default())
                    .x_axis_label("Frequency (GHz)")
                    .y_axis_label("Z0 (Ω)")
                    .show(ui, |p| {
                        if let Some(vz) = &res.via_impedance {
                            p.line(Line::new(
                                "2.5D Core Z",
                                PlotPoints::from(vz.curve_ghz_ohms.clone()),
                            ));
                            if let Some(z2d) = vz.theory_2d_ohms {
                                let flat: Vec<[f64; 2]> =
                                    vz.curve_ghz_ohms.iter().map(|pt| [pt[0], z2d]).collect();
                                p.line(
                                    Line::new("Approx. (2D BEM)", PlotPoints::from(flat))
                                        .style(LineStyle::dashed_dense()),
                                );
                            }
                        }
                    });
            }
            PlotKind::SParams => {
                let Some(res) = self.displayed_results() else {
                    ui.centered_and_justified(|ui| {
                        ui.weak("Click Calculate in the Calculator tab to populate measurements.");
                    });
                    return;
                };
                Plot::new("via_25d:sparams")
                    .legend(Legend::default())
                    .x_axis_label("Frequency (GHz)")
                    .y_axis_label("dB")
                    .show(ui, |p| {
                        p.line(Line::new("|S11|", PlotPoints::from(res.sparams.s11_db())));
                        p.line(Line::new("|S21|", PlotPoints::from(res.sparams.s21_db())));
                        let cutoff_ghz = res.config.via.core_cutoff_hz() * 1e-9;
                        if cutoff_ghz.is_finite() {
                            p.line(
                                Line::new(
                                    "Core parallel-plate cutoff",
                                    PlotPoints::from(vec![[cutoff_ghz, -40.0], [cutoff_ghz, 0.0]]),
                                )
                                .style(LineStyle::dashed_dense()),
                            );
                        }
                        for stub in res.config.via.stubs() {
                            let f_ghz = stub.quarter_wave_hz * 1e-9;
                            if f_ghz <= 1e-9 * res.config.via.f_max_hz {
                                p.line(
                                    Line::new(
                                        format!("{} stub λ/4", stub.side.label()),
                                        PlotPoints::from(vec![[f_ghz, -40.0], [f_ghz, 0.0]]),
                                    )
                                    .style(LineStyle::dashed_dense()),
                                );
                            }
                        }
                    });
            }
        }
    }

    fn workbench_ui(&mut self, ui: &mut egui::Ui, is_running: bool) {
        let slice_names: Vec<String> = self
            .displayed_results()
            .map(|r| r.slices.iter().map(|s| s.name.clone()).collect())
            .unwrap_or_default();
        if !slice_names.is_empty() {
            if self.selected_slice >= slice_names.len() {
                self.selected_slice = 0;
            }
            egui::Panel::top("via_25d_slice_bar").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.weak("2D Slice:");
                    for (i, name) in slice_names.iter().enumerate() {
                        ui.selectable_value(&mut self.selected_slice, i, name);
                    }
                });
            });
        }
        let res = self
            .search
            .inspected()
            .map(|(_, pt)| &pt.results)
            .or(self.results.as_ref());
        let data = res.and_then(|r| {
            let s = r.slices.get(self.selected_slice)?;
            Some(Workbench2dData {
                scene: Some(&s.scene),
                discrete: &s.discrete,
                report: &s.mesh,
                solutions: &s.solutions,
            })
        });
        self.viewport.ui(ui, data, is_running);
    }
}
