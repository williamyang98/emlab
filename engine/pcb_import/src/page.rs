//! Interactive `PCB Import` workbench page (`PcbImportPage`):
//! - **Board Inspector** (primary): standalone fabrication-file visualiser for verifying imported
//!   copper layers (filled concave pours, traces, arcs, pads, cutouts), drills/vias, board outline,
//!   netlist connectivity, and dielectric stackup.
//! - **Impedance (2D/2.5D)** & **2D Cross-Section**: optional fast CPU solver tabs attached to the
//!   imported [`PcbBoard`].

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use ec_fdtd_3d::Mesher;
use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, Polygon, VLine};
use electrostatic_2d_ui::{Viewport2d, Workbench2dData, sub_tab_bar};
use gpu_common::{GpuContext, PollMode};
use pcb_stackup::{StackupLayerKind, ui::compact_stackup_list_ui};
use visualiser_ui::{
    geometry_inspector::{GeometryInspector, GeometryViews, SceneGeometry},
    layers::SceneLayer,
    profiler_panel::SharedProfiler,
    scene_viewport::SceneViewport,
    ui::{self, CalculateAction, Toast, Tone, ViewBar, ViewTab, icons},
};

use crate::{
    BadFiles, BoardCrop3d, CopperShape, CrossSectionConfig, DrillHole, FeatureRole, ImportProblem, MissingPart, PcbBoard, PickedFile, Polarity, SignalNets, SliceResult,
    SectionPart, SolvedSliceInspector, TraceAnalysis, TraceProfileResults, TraceSection,
    board::is_ground_like_net,
    build_fdtd_scene, extract_trace_path,
    geometry::{hypot2, sample_arc_points},
    load_board_files,
    preview3d::{self, BoardPreview3d, CachedPolygon, Mesh3dOptions, Preview3dFrame},
    solve_slice_for_inspector,
    triangulate::{polygon_signed_area, triangulate_ring},
};

#[cfg(not(target_arch = "wasm32"))]
use crate::load_gerber_dir;

/// What the 3D view and a board view need to be usable.
const FDTD_VIEW_MIN_WIDTH: f32 = 300.0;
const BOARD_MIN_WIDTH: f32 = 420.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Inspector,
    Fdtd3d,
    Impedance,
    Slice2d,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InspectorLeftTab {
    Layers,
    Netlist,
    Stackup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TraceMode {
    SingleEnded,
    Differential,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewMode {
    View2d,
    View3d,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlotTab {
    Impedance,
    SParams,
}

/// What a trace profile is calculated from, besides the board.
#[derive(Clone, Debug, PartialEq)]
struct ProfileInputs {
    /// One net, or the two of a pair.
    nets: Vec<String>,
    config: CrossSectionConfig,
}

impl ProfileInputs {
    fn signal_nets(&self) -> SignalNets<'_> {
        match self.nets.as_slice() {
            [pos, neg] => SignalNets::Differential { pos, neg },
            nets => SignalNets::Single(nets.first().map_or("", String::as_str)),
        }
    }
}

struct RunningProfile {
    inputs: ProfileInputs,
    board: Arc<PcbBoard>,
    analysis: TraceAnalysis,
}

struct SolvedProfile {
    inputs: ProfileInputs,
    /// The board as it was then: its stackup can be edited since.
    board: Arc<PcbBoard>,
    results: TraceProfileResults,
    sections: Vec<TraceSection>,
}

/// Netlist summary row computed once on board load.
#[derive(Clone, Debug, Default)]
struct NetStats {
    traces: usize,
    pads: usize,
    pours: usize,
    vias: usize,
}

/// What the cursor is hovering over or has pinned on the 2D/3D board canvas.
#[derive(Clone, Debug, PartialEq, Eq)]
enum HoveredItem {
    Drill(usize),
    Feature { layer_idx: usize, feat_idx: usize },
}

/// Interactive PCB Board Inspector & Trace Impedance page hosted by `WorkbenchApp`.
pub struct PcbImportPage {
    board: PcbBoard,
    /// Per-layer, per-feature cached polygon triangulation (`Some` for `CopperShape::Polygon`).
    poly_cache: Vec<Vec<Option<CachedPolygon>>>,
    /// Per-net counts computed once on board load.
    net_stats: BTreeMap<String, NetStats>,

    sub_tab: PageSubTab,
    left_tab: InspectorLeftTab,
    plot_tab: PlotTab,
    view_mode: ViewMode,
    preview3d: BoardPreview3d,

    // Visibility & view toggles
    layer_visible: Vec<bool>,
    show_pth_drills: bool,
    show_npth_drills: bool,
    show_outline: bool,
    show_pad_labels: bool,
    fill_pours: bool,
    flip_bottom: bool,

    // Interactive inspector selection
    highlighted_net: Option<String>,
    net_filter: String,
    hovered_item: Option<HoveredItem>,
    selected_item: Option<HoveredItem>,
    cursor_board_m: Option<[f64; 2]>,

    // 2D point-to-point ruler tool
    measure_mode: bool,
    measure_start: Option<[f64; 2]>,
    measure_end: Option<[f64; 2]>,

    // 2D Crop -> 3D FDTD state
    crop_mode: bool,
    crop_drag_start: Option<[f64; 2]>,
    crop_rect_m: Option<([f64; 2], [f64; 2])>,
    fdtd_copper_as_sheets: bool,
    fdtd_include_dielectrics: bool,
    fdtd_include_solder_mask: bool,
    fdtd_f_max_ghz: f64,
    fdtd_min_cell_mm: f64,
    fdtd_max_ratio: f64,
    fdtd_padding_mm: f64,
    fdtd_pml: usize,
    fdtd_viewport: SceneViewport,
    fdtd_inspector: GeometryInspector,
    fdtd_viewport_inited: bool,
    fdtd_summary: Option<String>,
    fdtd_error: Option<String>,
    pending_send_to_fdtd: bool,

    // Board loading state
    #[cfg(not(target_arch = "wasm32"))]
    folder_path: String,
    pending_async_load: Arc<Mutex<Option<Result<PcbBoard, String>>>>,
    status_msg: Option<(String, Tone)>,

    // Stackup editor state
    selected_stackup_layer: Option<usize>,

    // Solver controls (Impedance tab)
    mode: TraceMode,
    net_primary: String,
    net_secondary: String,
    config: CrossSectionConfig,
    target_z0_ohms: f64,
    /// How far from the target an impedance may be, in percent.
    tolerance_pct: f64,
    running: Option<RunningProfile>,
    solved: Option<SolvedProfile>,
    /// Why the last profile couldn't be calculated.
    profile_error: Option<String>,
    selected_slice_idx: usize,
    inspected_slice: Option<(usize, SolvedSliceInspector)>,
    viewport: Viewport2d,

    // 2D board pan/zoom state (board coords in metres)
    view_center: [f64; 2],
    view_scale: f64,
    needs_fit: bool,

    profiler: SharedProfiler,
}

/// The toast that says why a board couldn't be opened.
const LOAD_TOAST: &str = "pcb_import:load";

fn file_name(path: &std::path::Path) -> String {
    path.file_name().map_or_else(|| "file".into(), |name| name.to_string_lossy().into_owned())
}

/// The board in the files that someone picked, or the message to show. It is kept if only some of the
/// files can be read.
fn load_files(files: &[PickedFile]) -> Result<PcbBoard, String> {
    load_board_files(files, None, BadFiles::LeaveOut).map_err(|e| e.to_string())
}

fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

impl PcbImportPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        preview3d::install(render_state);
        // On native, prefer loading the real KiCad 2L fixture if present; else built-in demo.
        #[cfg(not(target_arch = "wasm32"))]
        let initial = {
            let fixture = std::path::PathBuf::from(
                "engine/pcb_import/tests/fixtures/via_2_layer_differential/output",
            );
            if fixture.is_dir() {
                load_gerber_dir(&fixture, None, BadFiles::Reject).unwrap_or_else(|_| PcbBoard::demo_4layer_differential())
            } else {
                PcbBoard::demo_4layer_differential()
            }
        };
        #[cfg(target_arch = "wasm32")]
        let initial = PcbBoard::demo_4layer_differential();

        let mut page = Self {
            layer_visible: Vec::new(),
            poly_cache: Vec::new(),
            net_stats: BTreeMap::new(),
            board: initial.clone(),
            sub_tab: PageSubTab::Inspector,
            left_tab: InspectorLeftTab::Layers,
            plot_tab: PlotTab::Impedance,
            view_mode: ViewMode::View2d,
            preview3d: BoardPreview3d::new(),
            show_pth_drills: true,
            show_npth_drills: true,
            show_outline: true,
            show_pad_labels: true,
            fill_pours: true,
            flip_bottom: false,
            highlighted_net: None,
            net_filter: String::new(),
            hovered_item: None,
            selected_item: None,
            cursor_board_m: None,
            measure_mode: false,
            measure_start: None,
            measure_end: None,
            crop_mode: false,
            crop_drag_start: None,
            crop_rect_m: None,
            fdtd_copper_as_sheets: true,
            fdtd_include_dielectrics: true,
            fdtd_include_solder_mask: false,
            fdtd_f_max_ghz: 10.0,
            fdtd_min_cell_mm: 0.15,
            fdtd_max_ratio: 1.5,
            fdtd_padding_mm: 0.5,
            fdtd_pml: 4,
            fdtd_viewport: SceneViewport::new(render_state.device.clone()),
            fdtd_inspector: GeometryInspector::default(),
            fdtd_viewport_inited: false,
            fdtd_summary: None,
            fdtd_error: None,
            pending_send_to_fdtd: false,
            #[cfg(not(target_arch = "wasm32"))]
            folder_path: String::from(
                "engine/pcb_import/tests/fixtures/via_2_layer_differential/output",
            ),
            pending_async_load: Arc::new(Mutex::new(None)),
            status_msg: None,
            selected_stackup_layer: None,
            mode: TraceMode::Differential,
            net_primary: String::new(),
            net_secondary: String::new(),
            config: CrossSectionConfig::default(),
            target_z0_ohms: 100.0,
            tolerance_pct: 10.0,
            running: None,
            solved: None,
            profile_error: None,
            selected_slice_idx: 0,
            inspected_slice: None,
            viewport: Viewport2d::default(),
            view_center: [0.0, 0.0],
            view_scale: 40_000.0,
            needs_fit: true,
            profiler: SharedProfiler::default(),
        };
        page.set_board(initial, "startup");
        page
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = profiler;
    }

    fn set_board(&mut self, board: PcbBoard, source_label: &str) {
        self.layer_visible = vec![true; board.layers.len()];
        self.poly_cache = build_poly_cache(&board);
        self.net_stats = build_net_stats(&board);
        let n_problems = board.import_problems.len();
        self.status_msg = Some((
            format!(
                "Loaded '{}' ({} layers, {} drills, {} nets) from {source_label}{}",
                board.name,
                board.layers.len(),
                board.drills.len(),
                self.net_stats.len(),
                match n_problems {
                    0 => String::new(),
                    n => format!(", with {}", count(n, "problem")),
                }
            ),
            if n_problems == 0 { Tone::Pass } else { Tone::Warn },
        ));
        self.board = board;
        self.highlighted_net = None;
        self.hovered_item = None;
        self.selected_item = None;
        self.measure_start = None;
        self.measure_end = None;
        self.crop_drag_start = None;
        self.crop_rect_m = self.board.bounds_m();
        self.fdtd_summary = None;
        self.fdtd_error = None;
        self.running = None;
        self.solved = None;
        self.profile_error = None;
        self.inspected_slice = None;
        self.selected_slice_idx = 0;
        self.selected_stackup_layer = None;
        self.needs_fit = true;
        self.preview3d.invalidate();
        self.auto_select_nets();
    }

    fn auto_select_nets(&mut self) {
        let nets = self.signal_nets();
        for net in &nets {
            if let Some((partner, true)) = pair_partner(&nets, net) {
                self.mode = TraceMode::Differential;
                self.net_primary = net.clone();
                self.net_secondary = partner;
                self.target_z0_ohms = 100.0;
                return;
            }
        }
        self.mode = TraceMode::SingleEnded;
        self.net_primary = nets.first().cloned().unwrap_or_default();
        self.net_secondary = nets.get(1).cloned().unwrap_or_default();
        self.target_z0_ohms = 50.0;
    }

    /// The nets that a trace can be of.
    fn signal_nets(&self) -> Vec<String> {
        let mut nets = self.board.net_names();
        nets.retain(|n| {
            !is_ground_like_net(Some(n), FeatureRole::Unknown) && !n.starts_with("PLANE_")
        });
        nets
    }

    fn profile_inputs(&self) -> ProfileInputs {
        let mut config = self.config.clone();
        config.target_z0_ohms = Some(self.target_z0_ohms);
        let mut nets = vec![self.net_primary.clone()];
        if self.mode == TraceMode::Differential {
            nets.push(self.net_secondary.clone());
        }
        ProfileInputs { nets, config }
    }

    /// Whether the nets, settings or stackup have changed since the profile was calculated.
    fn is_outdated(&self) -> bool {
        self.solved.as_ref().is_some_and(|solved| {
            solved.inputs != self.profile_inputs() || solved.board.stackup != self.board.stackup
        })
    }

    fn start_analysis(&mut self) {
        let inputs = self.profile_inputs();
        let board = Arc::new(self.board.clone());
        let started = match inputs.signal_nets() {
            SignalNets::Single(net) => {
                TraceAnalysis::single_ended(board.clone(), net, &inputs.config)
            }
            SignalNets::Differential { pos, neg } => {
                TraceAnalysis::differential(board.clone(), pos, neg, &inputs.config)
            }
        };
        self.profile_error = None;
        match started {
            Ok(analysis) => self.running = Some(RunningProfile { inputs, board, analysis }),
            Err(e) => self.profile_error = Some(e.to_string()),
        }
    }

    /// Solves a little more of the running profile in each frame.
    fn poll_analysis(&mut self, ctx: &egui::Context) {
        let Some(running) = &mut self.running else {
            return;
        };
        let ctx = ctx.clone();
        let is_done = match running.analysis.poll(move || ctx.request_repaint()) {
            Ok(false) => return,
            Ok(true) => Ok(()),
            Err(e) => Err(e),
        };
        let Some(running) = self.running.take() else {
            return;
        };
        match is_done.and_then(|()| running.analysis.finish()) {
            Ok(results) => {
                let sections = results.sections();
                let RunningProfile { inputs, board, .. } = running;
                self.solved = Some(SolvedProfile { inputs, board, results, sections });
                self.selected_slice_idx = 0;
                self.inspected_slice = None;
            }
            Err(e) => self.profile_error = Some(e.to_string()),
        }
    }

    fn select_slice(&mut self, index: usize) {
        if index != self.selected_slice_idx {
            self.selected_slice_idx = index;
            self.inspected_slice = None;
        }
    }

    fn ensure_inspected_slice(&mut self) {
        let Some(solved) = &self.solved else {
            return;
        };
        let idx = self.selected_slice_idx;
        if self.inspected_slice.as_ref().is_some_and(|(i, _)| *i == idx) {
            return;
        }
        let Some(s) = solved.results.samples.get(idx) else {
            return;
        };
        if let Ok(insp) = solve_slice_for_inspector(
            &solved.board,
            s.pos,
            s.cut_dir,
            s.layer,
            solved.inputs.signal_nets(),
            &solved.inputs.config,
        ) {
            self.inspected_slice = Some((idx, insp));
        }
    }

    /// Opens the board that was loaded, or says why there is none and keeps the one that is open.
    fn finish_load(&mut self, ctx: &egui::Context, loaded: Result<PcbBoard, String>, source_label: &str) {
        match loaded {
            Ok(board) => {
                match board.import_problems.len() {
                    0 => Toast::close(ctx, egui::Id::unique(LOAD_TOAST)),
                    n => {
                        const MAX_LINES: usize = 3;
                        let problems = board.import_problems.iter().take(MAX_LINES);
                        let mut lines: Vec<String> = problems.map(|p| p.to_string()).collect();
                        if n > MAX_LINES {
                            lines.push(format!("and {} more", n - MAX_LINES));
                        }
                        let title = format!("Board opened with {}", count(n, "problem"));
                        Toast::new(Tone::Warn, title, lines.join("\n"))
                            .show(ctx, egui::Id::unique(LOAD_TOAST));
                    }
                }
                self.set_board(board, source_label);
            }
            Err(e) => {
                let text = format!("{e}\n'{}' is still open.", self.board.name);
                Toast::new(Tone::Fail, "Board not opened", text).show(ctx, egui::Id::unique(LOAD_TOAST));
                self.status_msg = Some((e, Tone::Fail));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_folder(&mut self, ctx: &egui::Context, dir: &std::path::Path) {
        self.folder_path = dir.display().to_string();
        let loaded = load_gerber_dir(dir, None, BadFiles::LeaveOut).map_err(|e| e.to_string());
        self.finish_load(ctx, loaded, &dir.display().to_string());
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if dropped.is_empty() {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let [folder] = dropped.as_slice()
                && folder.path().is_dir()
            {
                self.load_folder(ctx, folder.path());
                return;
            }
            let files: Vec<PickedFile> = dropped
                .iter()
                .map(|f| (file_name(f.path()), f.bytes().map_err(|e| e.to_string())))
                .collect();
            let label = count(dropped.len(), "dropped file");
            self.finish_load(ctx, load_files(&files), &label);
        }

        #[cfg(target_arch = "wasm32")]
        {
            let slot = self.pending_async_load.clone();
            let ctx_clone = ctx.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let mut files: Vec<PickedFile> = Vec::with_capacity(dropped.len());
                for f in dropped {
                    let bytes = f.bytes_async().await.map_err(|e| e.to_string());
                    files.push((file_name(f.path()), bytes));
                }
                if let Ok(mut g) = slot.lock() {
                    *g = Some(load_files(&files));
                }
                ctx_clone.request_repaint();
            });
        }
    }

    fn poll_async_load(&mut self, ctx: &egui::Context) {
        let taken = self
            .pending_async_load
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        if let Some(loaded) = taken {
            self.finish_load(ctx, loaded, "selected files");
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        self.handle_dropped_files(ui.ctx());
        self.poll_async_load(ui.ctx());
        self.poll_analysis(ui.ctx());

        if self.pending_send_to_fdtd {
            self.pending_send_to_fdtd = false;
            self.sub_tab = PageSubTab::Fdtd3d;
            self.build_and_mesh_fdtd(render_state);
        }

        let tabs = [
            ViewTab::new(PageSubTab::Inspector, "Board Inspector"),
            ViewTab::new(PageSubTab::Fdtd3d, "3D FDTD"),
            ViewTab::new(PageSubTab::Impedance, "Impedance (2D/2.5D)"),
            ViewTab::new(PageSubTab::Slice2d, "2D Cross-Section"),
        ];
        let picked = ViewBar::new("pcb_import:view_bar", &tabs)
            .pcb_palette(true)
            .show(ui, self.sub_tab, &self.profiler, |_, _| ());
        self.sub_tab = picked.unwrap_or(self.sub_tab);

        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| self.profiler.ui(ui));
            return;
        }

        ui::main_area(ui, |ui| {
            match self.sub_tab {
                PageSubTab::Inspector => self.standalone_inspector_ui(ui),
                PageSubTab::Fdtd3d => self.fdtd3d_tab_ui(ui, render_state),
                PageSubTab::Impedance => self.impedance_tab_ui(ui),
                PageSubTab::Slice2d => self.slice_inspector_ui(ui),
            }
        });
    }

    // -------------------------------------------------------------------------
    // Tab 2: Cropped 3D FDTD Preview & Mesher Workbench
    // -------------------------------------------------------------------------

    fn build_and_mesh_fdtd(&mut self, render_state: Option<&egui_wgpu::RenderState>) {
        let Some((lo, hi)) = self.crop_rect_m.or_else(|| self.board.bounds_m()) else {
            self.fdtd_error = Some("No board geometry available to crop.".to_owned());
            return;
        };
        let crop = BoardCrop3d {
            x_range_m: (lo[0], hi[0]),
            y_range_m: (lo[1], hi[1]),
            copper_as_sheets: self.fdtd_copper_as_sheets,
            include_dielectrics: self.fdtd_include_dielectrics,
            include_solder_mask: self.fdtd_include_solder_mask,
            ports: Vec::new(),
        };
        let built = match build_fdtd_scene(&self.board, &crop) {
            Ok(b) => b,
            Err(e) => {
                self.fdtd_error = Some(e.to_string());
                return;
            }
        };
        let (discrete, report) = match Mesher::new(self.fdtd_f_max_ghz * 1e9)
            .cells_per_wavelength(10.0)
            .min_cell(self.fdtd_min_cell_mm * 1e-3)
            .max_ratio(self.fdtd_max_ratio)
            .padding(self.fdtd_padding_mm * 1e-3)
            .pml(self.fdtd_pml)
            .mesh(&built.scene)
        {
            Ok(m) => m,
            Err(e) => {
                self.fdtd_error = Some(e.to_string());
                return;
            }
        };

        let dim = discrete.epsilon_r.dim();
        let summary = format!(
            "Crop {:.2} × {:.2} mm · Grid {}×{}×{} ({} cells) · {} PEC sheets · {} solid PEC blocks · {} vias",
            built.size_m[0] * 1e3,
            built.size_m[1] * 1e3,
            dim.0,
            dim.1,
            dim.2,
            dim.0 * dim.1 * dim.2,
            discrete.pec_sheets.len(),
            discrete.lumped_elements.len(),
            built.via_count,
        );

        let Some(rs) = render_state else {
            self.fdtd_summary = Some(summary);
            self.fdtd_error = Some("WebGPU render state unavailable for 3D FDTD viewport.".to_owned());
            return;
        };

        let ctx = GpuContext::from_device_queue(rs.device.clone(), rs.queue.clone(), PollMode::Manual);
        let stream = ctx.stream(Some("pcb_import_fdtd_bake"));
        let sim = match discrete.bake_simulation(stream) {
            Ok(s) => s,
            Err(e) => {
                self.fdtd_error = Some(e.to_string());
                return;
            }
        };

        self.fdtd_viewport.set_field_data(sim.field_data());
        let geom = Arc::new(SceneGeometry {
            scene: built.scene,
            discrete,
            report,
        });
        self.fdtd_inspector.set_geometry(Some(geom.clone()));
        {
            let mut composer = self.fdtd_viewport.composer();
            composer.set_geometry(Some((&geom.scene, &geom.discrete, &geom.report)));
            // Show the exact meshed Yee grid by default so copper pours, traces, and vias are
            // immediately inspectable in 3D.
            for layer in &mut composer.layers {
                let show = matches!(layer, SceneLayer::Mesh(_) | SceneLayer::Gizmos(_));
                layer.set_visible(show);
            }
            self.fdtd_inspector.sync_composer(&mut composer);
        }
        {
            let mut r = rs.renderer.write();
            if !self.fdtd_viewport_inited {
                self.fdtd_viewport.on_egui_init(&mut r, rs.target_format);
                self.fdtd_viewport_inited = true;
            } else {
                self.fdtd_viewport.sync_renderer(&mut r);
            }
        }
        self.fdtd_summary = Some(summary);
        self.fdtd_error = None;
    }

    fn fdtd3d_tab_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        let is_meshed = self.fdtd_summary.is_some();
        let inspector_width = if is_meshed { 260.0 } else { 0.0 };
        ui::Split::left("pcb_fdtd3d:setup")
            .min_size(260.0)
            .leave(FDTD_VIEW_MIN_WIDTH + inspector_width)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_fdtd3d:setup_scroll", |ui| {
                    self.fdtd_setup_ui(ui, render_state);
                    self.incomplete_board_ui(ui);
                    if is_meshed {
                        ui::title_bar(ui, "Layers", |_| ());
                        self.fdtd_viewport.layers_ui(ui);
                    }
                });
            });
        if is_meshed {
            ui::Split::right("pcb_fdtd3d:inspector")
                .min_size(inspector_width)
                .leave(FDTD_VIEW_MIN_WIDTH)
                .show(ui, |ui| {
                    ui::panel_stack(ui, "pcb_fdtd3d:inspector_scroll", |ui| {
                        ui::title_bar(ui, "Mesh", |_| ());
                        self.fdtd_inspector.ui(ui, &mut self.fdtd_viewport.composer());
                    });
                });
        }
        ui::main_area(ui, |ui| {
            if !is_meshed {
                ui.centered_and_justified(|ui| {
                    ui.weak(
                        "Set the crop at the left, or with \"Crop 3D\" in the Board Inspector. Then \
                         click \"Build & Mesh\".",
                    );
                });
            } else if let Some(canvas) = self.fdtd_viewport.render(ui) {
                let views = {
                    let mut c = self.fdtd_viewport.composer();
                    self.fdtd_inspector.sync_composer(&mut c);
                    let analytical = c
                        .layers
                        .iter()
                        .any(|l| matches!(l, SceneLayer::Geometry(g) if g.visible));
                    let mesh = c
                        .layers
                        .iter()
                        .any(|l| matches!(l, SceneLayer::Mesh(m) if m.visible));
                    GeometryViews {
                        analytical,
                        mesh,
                        frame_origin: c.frame.origin().into(),
                    }
                };
                self.fdtd_inspector.on_canvas(ui, &canvas, views);
            }
        });
    }

    /// The part of the board to simulate, and how to mesh it.
    fn fdtd_setup_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        ui::panel(ui, "Crop", |ui| {
            if let Some((lo, hi)) = &mut self.crop_rect_m {
                let mut x0_mm = lo[0] * 1e3;
                let mut x1_mm = hi[0] * 1e3;
                let mut y0_mm = lo[1] * 1e3;
                let mut y1_mm = hi[1] * 1e3;
                egui::Grid::new("pcb_fdtd_crop_grid")
                    .num_columns(3)
                    .spacing([6.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("X (mm)");
                        ui.add(egui::DragValue::new(&mut x0_mm).speed(0.1).fixed_decimals(2));
                        ui.add(egui::DragValue::new(&mut x1_mm).speed(0.1).fixed_decimals(2));
                        ui.end_row();
                        ui.label("Y (mm)");
                        ui.add(egui::DragValue::new(&mut y0_mm).speed(0.1).fixed_decimals(2));
                        ui.add(egui::DragValue::new(&mut y1_mm).speed(0.1).fixed_decimals(2));
                        ui.end_row();
                    });
                if x1_mm > x0_mm {
                    lo[0] = x0_mm * 1e-3;
                    hi[0] = x1_mm * 1e-3;
                }
                if y1_mm > y0_mm {
                    lo[1] = y0_mm * 1e-3;
                    hi[1] = y1_mm * 1e-3;
                }
            }
            ui.horizontal(|ui| {
                if ui.button("Full board").clicked() {
                    self.crop_rect_m = self.board.bounds_m();
                }
                if ui.button("Edit in 2D").clicked() {
                    self.crop_mode = true;
                    self.view_mode = ViewMode::View2d;
                    self.sub_tab = PageSubTab::Inspector;
                }
            });
        });
        ui::panel(ui, "Mesher", |ui| {
            ui::checkbox(ui, &mut self.fdtd_copper_as_sheets, "Sheet Cu (zero-thickness PEC)")
                .on_hover_text("Fast coarse meshing; uncheck for true-thickness Extruded2d copper");
            ui::checkbox(ui, &mut self.fdtd_include_dielectrics, "Include dielectrics");
            ui::checkbox(ui, &mut self.fdtd_include_solder_mask, "Include solder mask");
            egui::Grid::new("pcb_fdtd_mesh_grid")
                .num_columns(2)
                .spacing([6.0, 4.0])
                .show(ui, |ui| {
                    ui.label("f_max (GHz)");
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_f_max_ghz)
                            .speed(0.5)
                            .range(1.0..=60.0),
                    );
                    ui.end_row();
                    ui.label("min_cell (mm)");
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_min_cell_mm)
                            .speed(0.01)
                            .range(0.02..=2.0)
                            .fixed_decimals(3),
                    );
                    ui.end_row();
                    ui.label("max_ratio");
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_max_ratio)
                            .speed(0.05)
                            .range(1.1..=2.5)
                            .fixed_decimals(2),
                    );
                    ui.end_row();
                    ui.label("Padding (mm)");
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_padding_mm)
                            .speed(0.1)
                            .range(0.0..=10.0)
                            .fixed_decimals(2),
                    );
                    ui.end_row();
                    ui.label("PML cells");
                    ui.add(egui::DragValue::new(&mut self.fdtd_pml).range(0..=12));
                    ui.end_row();
                });
            ui.add_space(8.0);
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Min), |ui| {
                if ui.add(ui::filled_button("Build & Mesh")).clicked() {
                    self.build_and_mesh_fdtd(render_state);
                }
            });
            if let Some(err) = &self.fdtd_error {
                ui.colored_label(Tone::Fail.in_ui(ui), err);
            }
            if let Some(summary) = &self.fdtd_summary {
                ui.weak(summary);
            }
        });
    }

    // -------------------------------------------------------------------------
    // Tab 1: Standalone Board Inspector (dedicated fabrication viewer)
    // -------------------------------------------------------------------------

    fn standalone_inspector_ui(&mut self, ui: &mut egui::Ui) {
        ui::Split::left("pcb_inspector:source")
            .min_size(260.0)
            .leave(BOARD_MIN_WIDTH + 220.0)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_inspector:source_scroll", |ui| {
                    self.loader_ui(ui);
                    self.inspector_sidebar_ui(ui);
                });
            });
        ui::Split::right("pcb_inspector:entity")
            .default_size(270.0)
            .min_size(220.0)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_inspector:entity_scroll", |ui| self.entity_ui(ui));
            });
        ui::main_area(ui, |ui| {
            // Its height is fixed, so that the board stays in place when the pointer moves over it
            egui::Panel::bottom("pcb_inspector:status")
                .exact_size(32.0)
                .show(ui, |ui| self.hover_audit_strip_ui(ui));
            ui::main_area(ui, |ui| self.board_canvas_ui(ui, false));
        });
    }

    fn entity_ui(&mut self, ui: &mut egui::Ui) {
        let (is_hover, item) = match (&self.hovered_item, &self.selected_item) {
            (Some(h), _) => (true, Some(h.clone())),
            (None, Some(s)) => (false, Some(s.clone())),
            (None, None) => (false, None),
        };
        let title = match (&item, is_hover) {
            (Some(_), true) => "Hovered Entity",
            (Some(_), false) => "Selected Entity",
            (None, _) => "Entity",
        };
        ui::title_bar(ui, title, |ui| {
            if self.selected_item.is_some()
                && ui.add(ui::icon_button(icons::ICON_CLOSE)).on_hover_text("Clear").clicked()
            {
                self.selected_item = None;
                self.highlighted_net = None;
                self.preview3d.invalidate();
            }
        });
        ui::panel_body(ui, |ui| {
            let Some(item) = item else {
                ui.weak("Hover any trace, pad, pour, or via in 2D or 3D to inspect its geometry. Click to pin & highlight its net.");
                ui.add_space(8.0);
                ui.strong("Board Summary");
                egui::Grid::new("pcb_board_summary_grid")
                    .num_columns(2)
                    .spacing([8.0, 3.0])
                    .show(ui, |ui| {
                        ui.weak("Name");
                        ui.label(&self.board.name);
                        ui.end_row();
                        if let Some((bmin, bmax)) = self.board.bounds_m() {
                            ui.weak("Size");
                            ui.label(format!(
                                "{:.2} × {:.2} mm",
                                (bmax[0] - bmin[0]) * 1e3,
                                (bmax[1] - bmin[1]) * 1e3
                            ));
                            ui.end_row();
                        }
                        ui.weak("Thickness");
                        ui.label(format!(
                            "{:.3} mm",
                            self.board.stackup.total_thickness_m() * 1e3
                        ));
                        ui.end_row();
                        ui.weak("Copper layers");
                        ui.label(self.board.layers.len().to_string());
                        ui.end_row();
                        ui.weak("Drills / Vias");
                        ui.label(self.board.drills.len().to_string());
                        ui.end_row();
                        ui.weak("Nets");
                        ui.label(self.net_stats.len().to_string());
                        ui.end_row();
                    });
                return;
            };

            let z_spans = self.board.stackup.z_spans_from_bottom();
            let mut highlight_request: Option<String> = None;

            match item {
                HoveredItem::Drill(d_idx) => {
                    if let Some(d) = self.board.drills.get(d_idx) {
                        let lo = d.start_layer.min(d.end_layer);
                        let hi = d.start_layer.max(d.end_layer);
                        let barrel_len_m = (z_spans[lo].1 - z_spans[hi].0).abs();
                        let start_name = self
                            .board
                            .layer_by_row(lo)
                            .map_or_else(|| format!("row {lo}"), |l| l.name.clone());
                        let end_name = self
                            .board
                            .layer_by_row(hi)
                            .map_or_else(|| format!("row {hi}"), |l| l.name.clone());
                        let pad_d = d.pad_diameter_m.or_else(|| {
                            self.board
                                .measure_pad_diameter_m(d.center, lo, d.net.as_deref())
                        });

                        egui::Grid::new("pcb_entity_drill_grid")
                            .num_columns(2)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                ui.weak("Type");
                                ui.strong(if d.plated { "PTH Via" } else { "NPTH Hole" });
                                ui.end_row();

                                ui.weak("Net");
                                ui.label(d.net.as_deref().unwrap_or("—"));
                                ui.end_row();

                                ui.weak("Drill Ø");
                                ui.label(format!("{:.3} mm", d.drill_diameter_m * 1e3));
                                ui.end_row();

                                if let Some(pd) = pad_d {
                                    ui.weak("Pad Ø");
                                    ui.label(format!("{:.3} mm", pd * 1e3));
                                    ui.end_row();
                                }

                                ui.weak("Barrel len");
                                ui.label(format!("{:.3} mm", barrel_len_m * 1e3));
                                ui.end_row();

                                ui.weak("Span");
                                ui.label(format!("{start_name} ↔ {end_name}"));
                                ui.end_row();

                                ui.weak("Centre");
                                ui.label(format!(
                                    "({:.3}, {:.3}) mm",
                                    d.center[0] * 1e3,
                                    d.center[1] * 1e3
                                ));
                                ui.end_row();
                            });

                        if let Some(net) = &d.net {
                            ui.add_space(6.0);
                            if ui.small_button(format!("Highlight {net}")).clicked() {
                                highlight_request = Some(net.clone());
                            }
                        }
                    }
                }
                HoveredItem::Feature {
                    layer_idx,
                    feat_idx,
                } => {
                    if let Some(layer) = self.board.layers.get(layer_idx)
                        && let Some(f) = layer.features.get(feat_idx)
                    {
                        let cu_row = layer.stackup_row;
                        let cu_t_um = self.board.stackup.layers[cu_row].thickness_m * 1e6;

                        egui::Grid::new("pcb_entity_feat_grid")
                            .num_columns(2)
                            .spacing([8.0, 4.0])
                            .show(ui, |ui| {
                                ui.weak("Type");
                                ui.strong(format!("{:?}", f.role));
                                ui.end_row();

                                ui.weak("Layer");
                                ui.label(format!("{} (row {cu_row})", layer.name));
                                ui.end_row();

                                ui.weak("Net");
                                ui.label(f.net.as_deref().unwrap_or("—"));
                                ui.end_row();

                                if let Some(r) = &f.refdes {
                                    ui.weak("Component");
                                    let pin_str = f
                                        .pin
                                        .as_deref()
                                        .map_or_else(|| r.clone(), |p| format!("{r}:{p}"));
                                    ui.label(pin_str);
                                    ui.end_row();
                                }

                                ui.weak("Cu thickness");
                                ui.label(format!("{cu_t_um:.1} µm ({:.2} oz)", cu_t_um / 35.0));
                                ui.end_row();

                                match &f.shape {
                                    CopperShape::Segment { a, b, width_m } => {
                                        let len = hypot2(b[0] - a[0], b[1] - a[1]);
                                        ui.weak("Trace width");
                                        ui.label(format!("{:.3} mm", width_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Seg length");
                                        ui.label(format!("{:.3} mm", len * 1e3));
                                        ui.end_row();
                                    }
                                    CopperShape::Arc {
                                        radius_m,
                                        sweep_rad,
                                        width_m,
                                        ..
                                    } => {
                                        ui.weak("Trace width");
                                        ui.label(format!("{:.3} mm", width_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Arc R / len");
                                        ui.label(format!(
                                            "{:.3} / {:.3} mm",
                                            radius_m * 1e3,
                                            (radius_m * sweep_rad.abs()) * 1e3
                                        ));
                                        ui.end_row();
                                    }
                                    CopperShape::Circle { center, radius_m } => {
                                        ui.weak("Diameter");
                                        ui.label(format!("Ø{:.3} mm", 2.0 * radius_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Centre");
                                        ui.label(format!(
                                            "({:.3}, {:.3}) mm",
                                            center[0] * 1e3,
                                            center[1] * 1e3
                                        ));
                                        ui.end_row();
                                    }
                                    CopperShape::RoundedRect {
                                        center,
                                        width_m,
                                        height_m,
                                        corner_radius_m,
                                        ..
                                    } => {
                                        ui.weak("Size");
                                        ui.label(format!(
                                            "{:.3} × {:.3} mm",
                                            width_m * 1e3,
                                            height_m * 1e3
                                        ));
                                        ui.end_row();
                                        ui.weak("Corner R");
                                        ui.label(format!("{:.3} mm", corner_radius_m * 1e3));
                                        ui.end_row();
                                        ui.weak("Centre");
                                        ui.label(format!(
                                            "({:.3}, {:.3}) mm",
                                            center[0] * 1e3,
                                            center[1] * 1e3
                                        ));
                                        ui.end_row();
                                    }
                                    CopperShape::Polygon { outer, .. } => {
                                        let area_mm2 = polygon_signed_area(outer).abs() * 1e6;
                                        let (a, b) = f.shape.aabb();
                                        ui.weak("Area");
                                        ui.label(format!("{area_mm2:.2} mm²"));
                                        ui.end_row();
                                        ui.weak("Bounds");
                                        ui.label(format!(
                                            "{:.2} × {:.2} mm",
                                            (b[0] - a[0]) * 1e3,
                                            (b[1] - a[1]) * 1e3
                                        ));
                                        ui.end_row();
                                        ui.weak("Vertices");
                                        ui.label(outer.len().to_string());
                                        ui.end_row();
                                    }
                                }
                            });

                        // Adjacent dielectrics from stackup (above & below this copper row)
                        let adj_above = cu_row.checked_sub(1).and_then(|r| {
                            self.board.stackup.layers.get(r).and_then(|l| match &l.kind {
                                StackupLayerKind::Dielectric {
                                    material,
                                    epsilon_r,
                                    ..
                                } => Some((material.as_str(), l.thickness_m, *epsilon_r)),
                                _ => None,
                            })
                        });
                        let adj_below =
                            self.board.stackup.layers.get(cu_row + 1).and_then(|l| match &l.kind {
                                StackupLayerKind::Dielectric {
                                    material,
                                    epsilon_r,
                                    ..
                                } => Some((material.as_str(), l.thickness_m, *epsilon_r)),
                                _ => None,
                            });
                        if adj_above.is_some() || adj_below.is_some() {
                            ui.add_space(6.0);
                            ui.strong("Adjacent Dielectrics");
                            if let Some((mat, h, er)) = adj_above {
                                ui.label(format!("Above: {mat} · {:.3} mm · εr={er:.2}", h * 1e3));
                            }
                            if let Some((mat, h, er)) = adj_below {
                                ui.label(format!("Below: {mat} · {:.3} mm · εr={er:.2}", h * 1e3));
                            }
                        }

                        if let Some(net) = &f.net {
                            ui.add_space(6.0);
                            if ui.small_button(format!("Highlight {net}")).clicked() {
                                highlight_request = Some(net.clone());
                            }
                        }
                    }
                }
            }

            if let Some(net) = highlight_request {
                self.highlighted_net = Some(net);
                self.preview3d.invalidate();
            }
        });
    }

    fn inspector_sidebar_ui(&mut self, ui: &mut egui::Ui) {
        sub_tab_bar(
            ui,
            &mut self.left_tab,
            &[
                (InspectorLeftTab::Layers, "Layers"),
                (InspectorLeftTab::Netlist, &format!("Netlist ({})", self.net_stats.len())),
                (InspectorLeftTab::Stackup, "Stackup"),
            ],
        );
        ui::panel_body(ui, |ui| match self.left_tab {
            InspectorLeftTab::Layers => self.layers_panel_ui(ui),
            InspectorLeftTab::Netlist => self.netlist_panel_ui(ui),
            InspectorLeftTab::Stackup => self.stackup_panel_ui(ui),
        });
    }

    fn layers_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Copper Layers");
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("All").clicked() {
                    self.layer_visible.fill(true);
                    self.preview3d.invalidate();
                }
                if ui.small_button("None").clicked() {
                    self.layer_visible.fill(false);
                    self.preview3d.invalidate();
                }
            });
        });
        ui.add_space(2.0);

        let mut solo_idx: Option<usize> = None;
        for (idx, layer) in self.board.layers.iter().enumerate() {
            let n_traces = layer
                .features
                .iter()
                .filter(|f| f.polarity == Polarity::Dark && f.role == FeatureRole::Trace)
                .count();
            let n_pads = layer
                .features
                .iter()
                .filter(|f| f.polarity == Polarity::Dark && f.role == FeatureRole::Pad)
                .count();
            let n_pours = layer
                .features
                .iter()
                .filter(|f| f.polarity == Polarity::Dark && f.role == FeatureRole::Pour)
                .count();

            if let Some(v) = self.layer_visible.get_mut(idx) {
                ui.horizontal(|ui| {
                    if ui::checkbox(ui, v, "").changed() {
                        self.preview3d.invalidate();
                    }
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    let theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());
                    ui.painter().rect_filled(rect, 2.0, layer_color(theme, idx));
                    ui.strong(&layer.name);
                    let missing = MissingPart::CopperLayer { stackup_row: layer.stackup_row };
                    let problem = self.board.import_problems.iter().find(|p| p.missing == missing);
                    if let Some(problem) = problem {
                        ui::tone_label(ui, Tone::Warn, "missing").on_hover_text(problem.to_string());
                    } else {
                        ui.weak(format!("{n_traces}t · {n_pads}p · {n_pours}z"));
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui
                            .small_button("S")
                            .on_hover_text("Solo this copper layer")
                            .clicked()
                        {
                            solo_idx = Some(idx);
                        }
                    });
                });
            }
        }
        if let Some(s) = solo_idx {
            for (i, v) in self.layer_visible.iter_mut().enumerate() {
                *v = i == s;
            }
            self.preview3d.invalidate();
        }

        ui.add_space(12.0);
        ui.strong("Objects & Display");
        ui.add_space(2.0);

        let pth_count = self.board.drills.iter().filter(|d| d.plated).count();
        let npth_count = self.board.drills.len() - pth_count;
        if ui::checkbox(ui, &mut self.show_pth_drills, format!("PTH Drills / Vias ({pth_count})"))
            .changed()
        {
            self.preview3d.invalidate();
        }
        if ui::checkbox(ui, &mut self.show_npth_drills, format!("NPTH Holes ({npth_count})"))
            .changed()
        {
            self.preview3d.invalidate();
        }
        ui::checkbox(ui, &mut self.show_outline, "Board Outline (Edge.Cuts)");
        if ui::checkbox(ui, &mut self.fill_pours, "Fill Copper Pours").changed() {
            self.preview3d.invalidate();
        }
        ui::checkbox(ui, &mut self.show_pad_labels, "Component Pad Labels (J1:2)");
        ui::checkbox(ui, &mut self.flip_bottom, "Flip View (Bottom Side)");

        if let Some((bmin, bmax)) = self.board.bounds_m() {
            ui.add_space(6.0);
            ui.separator();
            ui.weak(format!(
                "Board size: {:.2} × {:.2} mm",
                (bmax[0] - bmin[0]) * 1e3,
                (bmax[1] - bmin[1]) * 1e3
            ));
        }
    }

    fn netlist_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.net_filter)
                    .desired_width(ui.available_width() - 64.0)
                    .hint_text("Filter nets…"),
            );
            if ui
                .add_enabled(self.highlighted_net.is_some(), egui::Button::new("Clear"))
                .clicked()
            {
                self.highlighted_net = None;
                self.preview3d.invalidate();
            }
        });
        ui.add_space(4.0);

        let filter = self.net_filter.trim().to_ascii_lowercase();
        let mut clicked: Option<String> = None;
        for (net, st) in &self.net_stats {
            if !filter.is_empty() && !net.to_ascii_lowercase().contains(&filter) {
                continue;
            }
            let selected = self.highlighted_net.as_deref() == Some(net.as_str());
            let label = format!(
                "{net}   ({}t · {}p · {}z · {}v)",
                st.traces, st.pads, st.pours, st.vias
            );
            if ui.selectable_label(selected, label).clicked() {
                clicked = Some(net.clone());
            }
        }
        if let Some(net) = clicked {
            if self.highlighted_net.as_deref() == Some(net.as_str()) {
                self.highlighted_net = None;
            } else {
                self.highlighted_net = Some(net);
            }
            self.preview3d.invalidate();
        }
    }

    fn stackup_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.strong("Total thickness:");
            ui.label(format!("{:.3} mm", self.board.stackup.total_thickness_m() * 1e3));
        });
        ui.add_space(4.0);
        let stack_resp = compact_stackup_list_ui(
            ui,
            &mut self.board.stackup,
            &mut self.selected_stackup_layer,
            None,
        );
        if stack_resp.changed {
            self.preview3d.invalidate();
        }
        let is_guess = |p: &ImportProblem| p.missing == MissingPart::Stackup;
        if self.board.import_problems.iter().any(is_guess) {
            ui.add_space(4.0);
            ui::tone_label(ui, Tone::Warn, "This stackup is a guess.");
            if ui
                .button("Values Are Right")
                .on_hover_text("Removes the warnings about the stackup, once you have set its values")
                .clicked()
            {
                self.board.import_problems.retain(|p| !is_guess(p));
            }
        }
        ui.add_space(12.0);
        ui.strong("Layer Properties");
        let mut is_edited = false;
        egui::Grid::new("pcb_stackup_audit_grid")
            .num_columns(3)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.weak("Layer");
                ui.weak("Thickness");
                ui.weak("Material / Role");
                ui.end_row();
                for (i, layer) in self.board.stackup.layers.iter_mut().enumerate() {
                    ui.label(format!("L{i} {}", layer.name));
                    let mut thickness_mm = layer.thickness_m * 1e3;
                    let field = egui::DragValue::new(&mut thickness_mm)
                        .range(0.001..=10.0)
                        .clamp_existing_to_range(false)
                        .speed(0.005)
                        .fixed_decimals(3)
                        .suffix(" mm");
                    if ui.add(field).changed() {
                        layer.thickness_m = thickness_mm * 1e-3;
                        is_edited = true;
                    }
                    match &mut layer.kind {
                        StackupLayerKind::Copper { content, .. } => {
                            ui.label(content.label());
                        }
                        StackupLayerKind::Dielectric {
                            material,
                            epsilon_r,
                            ..
                        } => {
                            ui.horizontal(|ui| {
                                let field = egui::DragValue::new(epsilon_r)
                                    .range(1.0..=100.0)
                                    .clamp_existing_to_range(false)
                                    .speed(0.01)
                                    .fixed_decimals(2)
                                    .prefix("εr ");
                                is_edited |= ui.add(field).changed();
                                ui.label(material.as_str());
                            });
                        }
                    }
                    ui.end_row();
                }
            });
        if is_edited {
            // What was meshed is for the old values. A trace profile says itself that it is outdated.
            self.preview3d.invalidate();
            self.fdtd_summary = None;
        }
    }

    fn hover_audit_strip_ui(&self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if let Some(p) = self.cursor_board_m {
                ui.monospace(format!("X: {:8.3} mm   Y: {:8.3} mm", p[0] * 1e3, p[1] * 1e3));
                if let Some((bmin, _)) = self.board.bounds_m() {
                    ui.weak(format!(
                        "(rel {:.2}, {:.2} mm)",
                        (p[0] - bmin[0]) * 1e3,
                        (p[1] - bmin[1]) * 1e3
                    ));
                }
            } else {
                ui.weak("Hover over board to inspect features, click to highlight net");
            }
            if self.hovered_item.is_some() || self.highlighted_net.is_some() {
                ui.separator();
            }
            match &self.hovered_item {
                Some(HoveredItem::Drill(d_idx)) => {
                    if let Some(d) = self.board.drills.get(*d_idx) {
                        let kind = if d.plated { "PTH Via" } else { "NPTH Drill" };
                        let net = d.net.as_deref().unwrap_or("—");
                        ui.strong(format!(
                            "{kind} | Net: {net} | Ø{:.3} mm | Span: row {}↔{}",
                            d.drill_diameter_m * 1e3,
                            d.start_layer,
                            d.end_layer
                        ));
                    }
                }
                Some(HoveredItem::Feature {
                    layer_idx,
                    feat_idx,
                }) => {
                    if let Some(layer) = self.board.layers.get(*layer_idx)
                        && let Some(f) = layer.features.get(*feat_idx)
                    {
                        let net = f.net.as_deref().unwrap_or("—");
                        let pad_id = match (&f.refdes, &f.pin) {
                            (Some(r), Some(p)) => format!(" | Pin: {r}:{p}"),
                            (Some(r), None) => format!(" | Ref: {r}"),
                            _ => String::new(),
                        };
                        let dim = describe_shape_dims(&f.shape);
                        ui.strong(format!(
                            "{:?} on {} | Net: {net}{pad_id} | {dim}",
                            f.role, layer.name
                        ));
                    }
                }
                None => {
                    if let Some(net) = &self.highlighted_net {
                        ui.weak(format!("Highlighted net: {net} (click empty space or Clear to reset)"));
                    }
                }
            }
        });
    }

    // -------------------------------------------------------------------------
    // Tab 2: Impedance (2D/2.5D) — optional solver tab
    // -------------------------------------------------------------------------

    fn impedance_tab_ui(&mut self, ui: &mut egui::Ui) {
        ui::Split::left("pcb_impedance:setup")
            .min_size(280.0)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_impedance:setup_scroll", |ui| {
                    self.trace_controls_ui(ui);
                    self.incomplete_board_ui(ui);
                    self.profile_ui(ui);
                });
            });
        ui::main_area(ui, |ui| {
            ui::Split::bottom("pcb_impedance:plots")
                .default_size(0.45 * ui.available_height())
                .min_size(180.0)
                .leave(220.0)
                .show(ui, |ui| self.plots_and_summary_ui(ui));
            ui::main_area(ui, |ui| self.board_canvas_ui(ui, true));
        });
    }

    // -------------------------------------------------------------------------
    // Shared Panels & 2D Board Canvas
    // -------------------------------------------------------------------------

    fn loader_ui(&mut self, ui: &mut egui::Ui) {
        ui::title_bar(ui, "Board Source", |ui| ui.weak("or drag & drop"));
        ui::panel_body(ui, |ui| {
            #[cfg(not(target_arch = "wasm32"))]
            {
                ui.horizontal(|ui| {
                    if ui.button("Open Folder…").clicked()
                        && let Some(dir) = rfd::FileDialog::new().pick_folder()
                    {
                        self.load_folder(ui.ctx(), &dir);
                    }
                    if ui.button("Open Files…").clicked()
                        && let Some(files) = rfd::FileDialog::new()
                            .add_filter(
                                "Gerber / Drill / Manifest",
                                &["gbr", "gbrjob", "drl", "xln", "gtl", "gbl", "gko", "json"],
                            )
                            .pick_files()
                    {
                        self.load_native_file_list(ui.ctx(), &files);
                    }
                });
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.folder_path)
                            .desired_width(ui.available_width() - 60.0)
                            .hint_text("Path to Gerber folder…"),
                    );
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if ui.button("Load").clicked() || enter {
                        let p = std::path::PathBuf::from(self.folder_path.trim());
                        self.load_folder(ui.ctx(), &p);
                    }
                });
            }

            #[cfg(target_arch = "wasm32")]
            {
                if ui.button("Open Gerber Files…").clicked() {
                    let slot = self.pending_async_load.clone();
                    let ctx = ui.ctx().clone();
                    wasm_bindgen_futures::spawn_local(async move {
                        if let Some(handles) = rfd::AsyncFileDialog::new().pick_files().await {
                            let mut files = Vec::with_capacity(handles.len());
                            for h in handles {
                                files.push((h.file_name(), Ok(h.read().await)));
                            }
                            let res = load_files(&files);
                            if let Ok(mut g) = slot.lock() {
                                *g = Some(res);
                            }
                            ctx.request_repaint();
                        }
                    });
                }
            }

            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.weak("Samples:");
                if ui.small_button("4L Single").clicked() {
                    self.set_board(PcbBoard::demo_4layer_single_ended(), "built-in demo");
                }
                if ui.small_button("4L Diff").clicked() {
                    self.set_board(PcbBoard::demo_4layer_differential(), "built-in demo");
                }
                #[cfg(not(target_arch = "wasm32"))]
                {
                    let fixture = std::path::PathBuf::from(
                        "engine/pcb_import/tests/fixtures/via_2_layer_differential/output",
                    );
                    if fixture.is_dir() && ui.small_button("KiCad 2L Diff").clicked() {
                        self.load_folder(ui.ctx(), &fixture);
                    }
                }
            });

            if let Some((msg, tone)) = &self.status_msg {
                ui.add_space(4.0);
                ui::tone_label(ui, *tone, msg);
            }
        });

        self.problems_ui(ui, "Import Problems", |_| true);
        let (files, warnings) = (&self.board.source_files, &self.board.import_warnings);
        if !files.is_empty() || !warnings.is_empty() {
            let title = format!("Import Audit ({} files, {} warnings)", files.len(), warnings.len());
            ui::folded_panel(ui, "pcb_import:audit", &title, |ui| {
                for sf in files {
                    ui.horizontal(|ui| {
                        ui.strong(&sf.filename);
                        ui.weak(format!("— {} ({})", sf.role, sf.item_count));
                    });
                }
                for w in warnings {
                    ui.colored_label(Tone::Warn.in_ui(ui), w);
                }
            });
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_native_file_list(&mut self, ctx: &egui::Context, paths: &[std::path::PathBuf]) {
        let files: Vec<PickedFile> = paths
            .iter()
            .map(|path| (file_name(path), std::fs::read(path).map_err(|e| e.to_string())))
            .collect();
        let label = match paths {
            [path] => path.display().to_string(),
            _ => format!("{} files", paths.len()),
        };
        self.finish_load(ctx, load_files(&files), &label);
    }

    /// A panel with what is missing from the board, for the problems that `is_shown` picks.
    fn problems_ui(&self, ui: &mut egui::Ui, title: &str, is_shown: impl Fn(&ImportProblem) -> bool) {
        let problems: Vec<_> = self.board.import_problems.iter().filter(|p| is_shown(p)).collect();
        if problems.is_empty() {
            return;
        }
        ui::panel(ui, title, |ui| {
            for problem in problems {
                let text = ui::icon_text(icons::ICON_WARNING, problem.to_string());
                ui::tone_label(ui, Tone::Warn, text);
                ui.weak(problem.effect());
            }
        });
    }

    /// Warns where results are shown that they may be wrong.
    fn incomplete_board_ui(&self, ui: &mut egui::Ui) {
        self.problems_ui(ui, "Incomplete Board", ImportProblem::affects_results);
    }

    fn trace_controls_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel(ui, "Trace", |ui| {
            ui.horizontal(|ui| {
                if ui
                    .selectable_value(&mut self.mode, TraceMode::SingleEnded, "Single-Ended")
                    .clicked()
                {
                    self.target_z0_ohms = 50.0;
                }
                if ui
                    .selectable_value(&mut self.mode, TraceMode::Differential, "Differential")
                    .clicked()
                {
                    self.target_z0_ohms = 100.0;
                }
            });
            let is_pair = self.mode == TraceMode::Differential;

            let nets = self.signal_nets();
            let net_before = self.net_primary.clone();
            let (label, help) = if is_pair {
                ("Net +", "The positive net of the pair. Its partner is picked if the names match.")
            } else {
                ("Net", "The net whose trace is followed from end to end, through its vias")
            };
            net_row(ui, label, help, &nets, &mut self.net_primary);
            if is_pair {
                if self.net_primary != net_before
                    && let Some((partner, _)) = pair_partner(&nets, &self.net_primary)
                {
                    self.net_secondary = partner;
                }
                let help = "The negative net of the pair. It has to run beside the positive one.";
                net_row(ui, "Net −", help, &nets, &mut self.net_secondary);
            }
            ui::setting_row(
                ui,
                "Target",
                "The impedance the trace should have. It is also that of the ports.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.target_z0_ohms)
                            .speed(0.5)
                            .range(10.0..=200.0)
                            .suffix(" Ω"),
                    )
                },
            );
            ui::setting_row(
                ui,
                "Tolerance",
                "How far from the target the impedance may be. Most board makers promise 10 %.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut self.tolerance_pct)
                            .speed(0.1)
                            .range(1.0..=50.0)
                            .prefix("± ")
                            .suffix(" %"),
                    )
                },
            );
            let mut step_mm = self.config.sample_step_m * 1e3;
            let step = ui::setting_row(
                ui,
                "Sample step",
                "Distance between cross-sections. Anything shorter along the trace can be missed. \
                 Where the cross-section changes is found to 1/16 of it.",
                |ui| {
                    ui.add(
                        egui::DragValue::new(&mut step_mm)
                            .speed(0.05)
                            .range(0.1..=5.0)
                            .suffix(" mm"),
                    )
                },
            );
            if step.changed() {
                self.config.sample_step_m = step_mm * 1e-3;
            }

            ui.add_space(6.0);
            let valid = if self.net_primary.is_empty() {
                Err("Select a signal net".to_owned())
            } else if is_pair && self.net_secondary.is_empty() {
                Err("Select both + and − nets".to_owned())
            } else if is_pair && self.net_primary == self.net_secondary {
                Err("Select two different nets".to_owned())
            } else {
                Ok(())
            };
            let right_to_left = egui::Layout::right_to_left(egui::Align::Center);
            ui.allocate_ui_with_layout(egui::vec2(ui.available_width(), 28.0), right_to_left, |ui| {
                match ui::calculate_button(ui, self.running.is_some(), &valid) {
                    Some(CalculateAction::Calculate) => self.start_analysis(),
                    Some(CalculateAction::Cancel) => self.running = None,
                    None => {}
                }
                if let Some(running) = &self.running {
                    ui.add(ui::progress_bar(running.analysis.progress()));
                }
            });
            if let Some(error) = &self.profile_error {
                ui::tone_label(ui, Tone::Fail, error);
            }
        });
    }

    /// What was found along the trace, from port 1 to port 2.
    fn profile_ui(&mut self, ui: &mut egui::Ui) {
        let is_outdated = self.is_outdated();
        let Some(solved) = &self.solved else {
            return;
        };
        let (res, tolerance) = (&solved.results, 0.01 * self.tolerance_pct);
        let target = res.target_z0_ohms;
        let colors = BoardColors::of_ui(ui);
        let layers = &solved.board.stackup.layers;
        let layer_name = |row: usize| layers.get(row).map_or("?", |layer| layer.name.as_str());
        let mut picked = None;

        ui::title_bar(ui, "Along the Trace", |ui| {
            if is_outdated {
                ui::tone_chip(ui, Tone::Warn, "Outdated")
                    .on_hover_text("The nets, settings or stackup have changed. Calculate again.");
            }
        });
        ui::panel_body(ui, |ui| {
            ui.label(format!(
                "{} · {:.2} mm · {}",
                res.net_names.join(" / "),
                res.total_length_m * 1e3,
                count(res.via_jumps.len(), "via")
            ));
            let share = res.share_within(tolerance);
            let tone = if share >= 1.0 { Tone::Pass } else { Tone::Warn };
            // Rounded down, so that 100 % is all of it
            let percent = (share * 100.0 + 1e-6).floor();
            let summary = format!("{percent:.0} % within ±{} % of {target:.0} Ω", self.tolerance_pct);
            ui::tone_label(ui, tone, summary)
                .on_hover_text("Share of the trace's length, without its vias");
            ui.add_space(4.0);

            for section in &solved.sections {
                let z = section.worst_ohms(target);
                let (from, to) = (section.start_m * 1e3, section.end_m() * 1e3);
                let (is_selected, what, help) = match &section.part {
                    SectionPart::Trace(range) => {
                        let s = &res.samples[range.start];
                        let mut help = format!(
                            "{:.1} to {:.1} Ω, {:.3} mm wide",
                            section.z_min_ohms,
                            section.z_max_ohms,
                            s.trace_width_m * 1e3
                        );
                        if let Some(gap_m) = s.pair_gap_m {
                            help += &format!(", {:.3} mm apart", gap_m * 1e3);
                        }
                        help += &format!(", ε_eff {:.2}\nClick to select its cross-section", s.eps_eff);
                        let what = format!("{from:.2} – {to:.2} mm  {}", layer_name(s.layer));
                        (range.contains(&self.selected_slice_idx), what, help)
                    }
                    SectionPart::Via(i) => {
                        let via = &res.via_jumps[*i];
                        let mut help = format!(
                            "Its barrel, without the capacitance of its pads. At {from:.2} mm, drill Ø {:.2} mm, pad Ø {:.2} mm, antipad Ø {:.2} mm, {}",
                            via.drill_diameter_m * 1e3,
                            via.pad_diameter_m * 1e3,
                            via.antipad_radius_m * 2e3,
                            count(via.return_via_count, "return via")
                        );
                        if let Some(pitch_m) = via.via_pitch_m {
                            help += &format!(", {:.2} mm pitch", pitch_m * 1e3);
                        }
                        let [entry, exit] = [via.entry_layer, via.exit_layer].map(layer_name);
                        (false, format!("Via  {entry} → {exit}"), help)
                    }
                };
                let row = ui::list_row(ui, is_selected).show(ui, |ui| {
                    egui::Sides::new().shrink_left().truncate().show(
                        ui,
                        |ui| ui.label(what),
                        |ui| {
                            let color = colors.impedance(z, target, tolerance);
                            ui.label(egui::RichText::new(format!("{z:.1} Ω")).color(color).strong())
                        },
                    );
                });
                let row = row.response.on_hover_text(help);
                if let SectionPart::Trace(range) = &section.part
                    && row.interact(Sense::click()).clicked()
                {
                    picked = Some((range.start + range.end) / 2);
                }
            }

            if !res.caveats.is_empty() {
                ui.add_space(6.0);
            }
            for caveat in &res.caveats {
                ui.horizontal_wrapped(|ui| {
                    ui::tone_label(ui, Tone::Warn, icons::ICON_WARNING.codepoint);
                    ui.weak(caveat);
                });
            }
        });
        if let Some(index) = picked {
            self.select_slice(index);
        }
    }

    /// The board under a bar with its tools. It fills the area.
    fn board_canvas_ui(&mut self, ui: &mut egui::Ui, show_solver_overlay: bool) {
        let side = if !show_solver_overlay && self.view_mode == ViewMode::View3d {
            "3D View"
        } else if self.flip_bottom {
            "Bottom View"
        } else {
            "Top View"
        };
        let title = format!("{} — {side}", self.board.name);
        ui::title_bar(ui, &title, |ui| {
            // From the right
            if !show_solver_overlay {
                ui.selectable_value(&mut self.view_mode, ViewMode::View3d, "3D");
                ui.selectable_value(&mut self.view_mode, ViewMode::View2d, "2D");
                ui.separator();
            }
            if !show_solver_overlay && self.view_mode == ViewMode::View3d {
                if ui.button("Side").clicked() {
                    self.preview3d.set_side();
                }
                if ui.button("Front").clicked() {
                    self.preview3d.set_front();
                }
                if ui.button("Top").clicked() {
                    self.preview3d.set_top();
                }
                if ui.button("Iso").clicked() {
                    self.preview3d.set_iso();
                }
                ui.separator();
                let mut diel_pct = (self.preview3d.dielectric_alpha * 100.0).round();
                if ui
                    .add(
                        egui::DragValue::new(&mut diel_pct)
                            .prefix("Diel ")
                            .suffix("%")
                            .speed(2.0)
                            .range(0.0..=100.0),
                    )
                    .on_hover_text("Dielectric & solder-mask opacity (0% = copper & vias only)")
                    .changed()
                {
                    self.preview3d.dielectric_alpha = diel_pct / 100.0;
                    self.preview3d.invalidate();
                }
                let mut z_scale = self.preview3d.z_scale;
                if ui
                    .add(
                        egui::DragValue::new(&mut z_scale)
                            .prefix("Z×")
                            .speed(0.1)
                            .range(1.0..=20.0),
                    )
                    .changed()
                {
                    self.preview3d.z_scale = z_scale;
                    self.preview3d.invalidate();
                }
            } else {
                if ui.button("Fit").clicked() {
                    self.needs_fit = true;
                }
                if ui
                    .button(if self.flip_bottom { "Top" } else { "Flip" })
                    .on_hover_text("Flip board between Top and Bottom view")
                    .clicked()
                {
                    self.flip_bottom = !self.flip_bottom;
                }
                if !show_solver_overlay {
                    let btn = ui
                        .selectable_label(self.measure_mode, "Ruler")
                        .on_hover_text("Click two points on the 2D board to measure distance");
                    if btn.clicked() {
                        self.measure_mode = !self.measure_mode;
                        if self.measure_mode {
                            self.crop_mode = false;
                        } else {
                            self.measure_start = None;
                            self.measure_end = None;
                        }
                    }
                    let crop_btn = ui
                        .selectable_label(self.crop_mode, "Crop 3D")
                        .on_hover_text(
                            "Drag a rectangle on the 2D board to crop a subsection for 3D FDTD",
                        );
                    if crop_btn.clicked() {
                        self.crop_mode = !self.crop_mode;
                        if self.crop_mode {
                            self.measure_mode = false;
                        }
                    }
                    if self.crop_mode {
                        if let Some(net) = self.highlighted_net.clone()
                            && ui
                                .button("Net")
                                .on_hover_text(format!("Crop tightly around net '{net}'"))
                                .clicked()
                            && let Ok(path) = extract_trace_path(&self.board, &net, None, None)
                            && let Ok(c) = BoardCrop3d::around_path(&path, 1.5e-3)
                        {
                            self.crop_rect_m = Some((
                                [c.x_range_m.0, c.y_range_m.0],
                                [c.x_range_m.1, c.y_range_m.1],
                            ));
                        }
                        if ui
                            .button("Full")
                            .on_hover_text("Set crop box to full board bounds")
                            .clicked()
                        {
                            self.crop_rect_m = self.board.bounds_m();
                        }
                        if self.crop_rect_m.is_some()
                            && ui
                                .add(
                                    ui::filled_button("Send to 3D FDTD"),
                                )
                                .on_hover_text(
                                    "Lower this crop window into a 3D FDTD scene and open the 3D FDTD tab",
                                )
                                .clicked()
                        {
                            self.pending_send_to_fdtd = true;
                        }
                    }
                }
                if show_solver_overlay
                    && let Some(solved) = &self.solved
                    && let Some(s) = solved.results.samples.get(self.selected_slice_idx)
                {
                    if ui.button("Inspect 2D Slice →").clicked() {
                        self.sub_tab = PageSubTab::Slice2d;
                    }
                    ui.weak(format!(
                        "Slice #{}: s={:.2} mm, Z={:.1} Ω",
                        self.selected_slice_idx + 1,
                        s.distance_m * 1e3,
                        s.primary_z_ohms()
                    ));
                }
            }
        });
        let size = ui.available_size().max(Vec2::new(200.0, 160.0));

        if !show_solver_overlay && self.view_mode == ViewMode::View3d {
            let opts = Mesh3dOptions {
                layer_visible: &self.layer_visible,
                show_pth_drills: self.show_pth_drills,
                show_npth_drills: self.show_npth_drills,
                fill_pours: self.fill_pours,
                highlighted_net: self.highlighted_net.as_deref(),
                z_scale: self.preview3d.z_scale,
                dielectric_alpha: self.preview3d.dielectric_alpha,
                theme: pcb_stackup::ui::active_pcb_theme(ui.ctx()),
            };
            let frame = self.preview3d.ui(
                ui,
                size,
                &self.board,
                &self.poly_cache,
                &opts,
            );

            // 3D hover ray picking + click-to-highlight (suppressed while over the axis triad)
            if !frame.triad_hovered
                && let Some(hpos) = frame.response.hover_pos()
            {
                let (hit, hit_xy) = self.hit_test_3d(&frame, hpos);
                self.hovered_item = hit;
                self.cursor_board_m = hit_xy;
            } else {
                self.hovered_item = None;
                self.cursor_board_m = None;
            }
            if !frame.triad_hovered && frame.response.clicked() {
                self.apply_inspector_click();
            }

            // Projected 3D pad labels (`J1:2`, `J2:3`, ...) & floating hover tag
            let colors = BoardColors::of_ui(ui);
            let painter = ui.painter_at(frame.rect);
            let z_spans = self.board.stackup.z_spans_from_bottom();
            if self.show_pad_labels {
                for (l_idx, layer) in self.board.layers.iter().enumerate() {
                    if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                        continue;
                    }
                    let z_top = z_spans[layer.stackup_row].1;
                    for f in &layer.features {
                        if f.polarity != Polarity::Dark {
                            continue;
                        }
                        if let (Some(r), Some(p)) = (&f.refdes, &f.pin) {
                            let (a, b) = f.shape.aabb();
                            let cx = 0.5 * (a[0] + b[0]);
                            let cy = 0.5 * (a[1] + b[1]);
                            if let Some(sp) = frame.project_board_point(cx, cy, z_top) {
                                draw_label_pill(
                                    &painter,
                                    sp,
                                    &format!("{r}:{p}"),
                                    colors.plate,
                                    colors.text,
                                );
                            }
                        }
                    }
                }
            }
            if let Some(hpos) = frame.response.hover_pos()
                && let Some(tag) = self.short_hover_tag()
            {
                draw_label_pill(
                    &painter,
                    Pos2::new(hpos.x + 12.0, hpos.y - 14.0),
                    &tag,
                    colors.plate,
                    colors.hover,
                );
            }
            return;
        }

        let (rect, resp) = ui.allocate_exact_size(
            size,
            Sense::click_and_drag(),
        );
        if self.needs_fit {
            self.fit_board_to_rect(rect);
            self.needs_fit = false;
        }

        let x_sign = if self.flip_bottom { -1.0 } else { 1.0 };

        // Pan & zoom (in Crop 3D mode, primary drag draws the crop rectangle; secondary/middle pans)
        let primary_crop_drag =
            !show_solver_overlay && self.crop_mode && resp.dragged_by(egui::PointerButton::Primary);
        if resp.dragged() && !primary_crop_drag {
            let d = resp.drag_delta();
            self.view_center[0] -= (d.x as f64 / self.view_scale) * x_sign;
            self.view_center[1] += d.y as f64 / self.view_scale;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                let factor = (1.0 + f64::from(scroll) * 0.002).clamp(0.5, 2.0);
                self.view_scale = (self.view_scale * factor).clamp(500.0, 2_000_000.0);
            }
        }

        let to_screen = |p: [f64; 2]| -> Pos2 {
            Pos2::new(
                rect.center().x + ((p[0] - self.view_center[0]) * x_sign * self.view_scale) as f32,
                rect.center().y - ((p[1] - self.view_center[1]) * self.view_scale) as f32,
            )
        };
        let to_board = |sp: Pos2| -> [f64; 2] {
            [
                self.view_center[0] + ((sp.x - rect.center().x) as f64 / self.view_scale) * x_sign,
                self.view_center[1] - (sp.y - rect.center().y) as f64 / self.view_scale,
            ]
        };

        // Update hover cursor & hit test
        self.cursor_board_m = resp.hover_pos().map(to_board);
        self.hovered_item = self
            .cursor_board_m
            .and_then(|bp| self.hit_test(bp, 8.0 / self.view_scale));

        let painter = ui.painter_at(rect);
        let colors = BoardColors::of_ui(ui);
        painter.rect_filled(rect, 0.0, colors.canvas);

        // 1. Board outline (`Edge.Cuts`) + dimension labels
        if self.show_outline && self.board.outline.len() >= 3 {
            let pts: Vec<Pos2> = self.board.outline.iter().map(|&p| to_screen(p)).collect();
            painter.add(egui::Shape::convex_polygon(pts.clone(), colors.substrate, Stroke::NONE));
            painter.add(egui::Shape::closed_line(
                pts,
                Stroke::new(1.5, colors.edge),
            ));
            // The size of the crop goes in the same place
            let has_crop_label = self.crop_mode && !show_solver_overlay;
            if !has_crop_label && let Some((bmin, bmax)) = self.board.bounds_m() {
                let top_mid = to_screen([0.5 * (bmin[0] + bmax[0]), bmax[1]]);
                painter.text(
                    Pos2::new(top_mid.x, top_mid.y - 10.0),
                    egui::Align2::CENTER_BOTTOM,
                    format!("{:.2} mm", (bmax[0] - bmin[0]) * 1e3),
                    egui::FontId::proportional(11.0),
                    colors.edge,
                );
            }
        }

        // 2. Copper layers (ordered back-to-front relative to Top or Bottom flip view)
        let n_layers = self.board.layers.len();
        let layer_order: Vec<usize> = if self.flip_bottom {
            (0..n_layers).collect()
        } else {
            (0..n_layers).rev().collect()
        };

        let dim_non_highlighted = self.highlighted_net.is_some();
        let pcb_theme = pcb_stackup::ui::active_pcb_theme(ui.ctx());

        for idx in layer_order {
            if !self.layer_visible.get(idx).copied().unwrap_or(true) {
                continue;
            }
            let base = layer_color(pcb_theme, idx);
            for (f_idx, feat) in self.board.layers[idx].features.iter().enumerate() {
                let is_highlighted = self
                    .highlighted_net
                    .as_deref()
                    .is_some_and(|hn| feat.net.as_deref() == Some(hn));
                let is_hovered = matches!(
                    self.hovered_item,
                    Some(HoveredItem::Feature { layer_idx, feat_idx })
                        if layer_idx == idx && feat_idx == f_idx
                );
                let alpha = if feat.polarity == Polarity::Clear {
                    255
                } else if is_highlighted || is_hovered {
                    if feat.role == FeatureRole::Pour { 145 } else { 245 }
                } else if dim_non_highlighted {
                    if feat.role == FeatureRole::Pour { 28 } else { 65 }
                } else if feat.role == FeatureRole::Pour {
                    82
                } else {
                    220
                };
                let col = match feat.polarity {
                    Polarity::Clear => colors.canvas,
                    Polarity::Dark if is_hovered => ui::with_alpha(colors.hover, alpha),
                    Polarity::Dark if is_highlighted => ui::with_alpha(colors.highlight, alpha),
                    Polarity::Dark => ui::with_alpha(base, alpha),
                };
                let cached_poly = self
                    .poly_cache
                    .get(idx)
                    .and_then(|l| l.get(f_idx))
                    .and_then(|p| p.as_ref());
                draw_copper_shape(
                    &painter,
                    &feat.shape,
                    feat.role,
                    cached_poly,
                    self.fill_pours,
                    col,
                    self.view_scale,
                    &to_screen,
                );

                // Optional component pad labels (`J1:2`)
                if self.show_pad_labels
                    && feat.polarity == Polarity::Dark
                    && let (Some(r), Some(p)) = (&feat.refdes, &feat.pin)
                    && self.view_scale >= 12_000.0
                {
                    let (a, b) = feat.shape.aabb();
                    let c = to_screen([0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])]);
                    painter.text(
                        c,
                        egui::Align2::CENTER_CENTER,
                        format!("{r}:{p}"),
                        egui::FontId::proportional(9.5),
                        Color32::WHITE,
                    );
                }
            }
        }

        // 3. Drills (PTH / NPTH)
        for (d_idx, d) in self.board.drills.iter().enumerate() {
            if d.plated && !self.show_pth_drills {
                continue;
            }
            if !d.plated && !self.show_npth_drills {
                continue;
            }
            let c = to_screen(d.center);
            let r_px = (0.5 * d.drill_diameter_m * self.view_scale).max(2.0) as f32;
            let is_hl = self
                .highlighted_net
                .as_deref()
                .is_some_and(|hn| d.net.as_deref() == Some(hn));
            let is_hov = matches!(self.hovered_item, Some(HoveredItem::Drill(i)) if i == d_idx);
            let ring_col = if is_hov {
                colors.hover
            } else if is_hl {
                colors.via_highlight
            } else if d.plated {
                colors.via
            } else {
                colors.text_muted
            };
            painter.circle_filled(c, r_px + 1.4, ring_col);
            painter.circle_filled(c, (r_px * 0.65).max(1.0), colors.canvas);
        }

        // 4. Optional solver overlay (only on Impedance tab)
        if show_solver_overlay && let Some(solved) = &self.solved {
            let res = &solved.results;
            let target = res.target_z0_ohms;
            for (i, s) in res.samples.iter().enumerate() {
                let c = to_screen(s.pos);
                let z_col = colors.impedance(s.primary_z_ohms(), target, 0.01 * self.tolerance_pct);
                let radius = if i == self.selected_slice_idx { 5.0 } else { 3.0 };
                painter.circle_filled(c, radius, z_col);
                if i == self.selected_slice_idx {
                    painter.circle_stroke(c, 7.0, Stroke::new(1.5, colors.text));
                    let hw = solved.inputs.config.half_width_m;
                    let a = to_screen([
                        s.pos[0] - hw * s.cut_dir[0],
                        s.pos[1] - hw * s.cut_dir[1],
                    ]);
                    let b = to_screen([
                        s.pos[0] + hw * s.cut_dir[0],
                        s.pos[1] + hw * s.cut_dir[1],
                    ]);
                    painter.line_segment([a, b], Stroke::new(1.5, colors.measure));
                }
            }
            for vj in &res.via_jumps {
                // Everything in here is in the via's own model, up to its antipads
                let zone: Vec<Pos2> = around(&vj.barrels, vj.zone_radius_m)
                    .into_iter()
                    .map(to_screen)
                    .collect();
                painter.add(egui::Shape::convex_polygon(
                    zone,
                    colors.via_jump.gamma_multiply(0.18),
                    Stroke::new(1.5, colors.via_jump),
                ));
                for &return_via in &vj.return_vias {
                    let is_same = |d: &&DrillHole| {
                        hypot2(d.center[0] - return_via[0], d.center[1] - return_via[1]) < 1e-6
                    };
                    let drill_d = self.board.drills.iter().find(is_same).map_or(0.3e-3, |d| d.drill_diameter_m);
                    let radius = (0.5 * drill_d * self.view_scale) as f32 + 6.0;
                    let ring = Stroke::new(1.5, colors.via_jump);
                    painter.circle_stroke(to_screen(return_via), radius, ring);
                }
            }
        }

        // 5. Auto-scaling metric scale bar in bottom-left corner
        draw_scale_bar(&painter, rect, self.view_scale, colors.text);

        // 5b. 2D Ruler measurement overlay
        if self.measure_mode
            && let Some(p0) = self.measure_start
            && let Some(p1) = self.measure_end.or(self.cursor_board_m)
        {
            let s0 = to_screen(p0);
            let s1 = to_screen(p1);
            let col = colors.measure;
            painter.line_segment([s0, s1], Stroke::new(1.8, col));
            painter.circle_filled(s0, 3.5, col);
            painter.circle_filled(s1, 3.5, col);
            let dx = (p1[0] - p0[0]) * 1e3;
            let dy = (p1[1] - p0[1]) * 1e3;
            let dist = dx.hypot(dy);
            let ang = dy.atan2(dx).to_degrees();
            let mid = Pos2::new(0.5 * (s0.x + s1.x), 0.5 * (s0.y + s1.y) - 12.0);
            draw_label_pill(
                &painter,
                mid,
                &format!("{dist:.3} mm (Δx={dx:+.3}, Δy={dy:+.3}, {ang:.1}°)"),
                colors.plate,
                col,
            );
        }

        // 2D Crop 3D drag interaction & overlay
        if !show_solver_overlay && self.crop_mode {
            if resp.drag_started_by(egui::PointerButton::Primary)
                && let Some(pos) = resp.interact_pointer_pos()
            {
                let bp = to_board(pos);
                self.crop_drag_start = Some(bp);
                self.crop_rect_m = Some((bp, bp));
            }
            if primary_crop_drag
                && let (Some(start), Some(pos)) = (self.crop_drag_start, resp.interact_pointer_pos())
            {
                let cur = to_board(pos);
                self.crop_rect_m = Some((
                    [start[0].min(cur[0]), start[1].min(cur[1])],
                    [start[0].max(cur[0]), start[1].max(cur[1])],
                ));
            }
            if resp.drag_stopped_by(egui::PointerButton::Primary) {
                self.crop_drag_start = None;
            }
        }

        if !show_solver_overlay
            && self.crop_mode
            && let Some((c_lo, c_hi)) = self.crop_rect_m
            && (c_hi[0] - c_lo[0]) > 1e-6
            && (c_hi[1] - c_lo[1]) > 1e-6
        {
            let p0 = to_screen(c_lo);
            let p1 = to_screen(c_hi);
            let crop_screen = Rect::from_two_pos(p0, p1);
            painter.rect_filled(
                crop_screen,
                0.0,
                ui::with_alpha(colors.crop, 36),
            );
            painter.rect_stroke(
                crop_screen,
                0.0,
                Stroke::new(2.0, colors.crop),
                egui::StrokeKind::Middle,
            );
            draw_label_pill(
                &painter,
                Pos2::new(crop_screen.center().x, crop_screen.top() - 12.0),
                &format!(
                    "3D Crop: {:.2} × {:.2} mm",
                    (c_hi[0] - c_lo[0]) * 1e3,
                    (c_hi[1] - c_lo[1]) * 1e3
                ),
                colors.plate,
                colors.crop,
            );
        }

        // 6. Click interaction
        if resp.clicked() {
            if self.measure_mode && !show_solver_overlay {
                if let Some(bp) = self.cursor_board_m {
                    if self.measure_start.is_none() || self.measure_end.is_some() {
                        self.measure_start = Some(bp);
                        self.measure_end = None;
                    } else {
                        self.measure_end = Some(bp);
                    }
                }
            } else if show_solver_overlay
                && let Some(solved) = &self.solved
                && let Some(click_pos) = resp.interact_pointer_pos()
            {
                let mut best = None;
                for (i, s) in solved.results.samples.iter().enumerate() {
                    let d = to_screen(s.pos).distance(click_pos);
                    if d < 24.0 && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((i, d));
                    }
                }
                if let Some((i, _)) = best {
                    self.select_slice(i);
                }
            } else {
                self.apply_inspector_click();
            }
        }
    }

    fn apply_inspector_click(&mut self) {
        let clicked_net = match &self.hovered_item {
            Some(HoveredItem::Drill(i)) => self.board.drills.get(*i).and_then(|d| d.net.clone()),
            Some(HoveredItem::Feature {
                layer_idx,
                feat_idx,
            }) => self
                .board
                .layers
                .get(*layer_idx)
                .and_then(|l| l.features.get(*feat_idx))
                .and_then(|f| f.net.clone()),
            None => None,
        };
        if self.hovered_item.is_some() && self.selected_item == self.hovered_item {
            self.selected_item = None;
            self.highlighted_net = None;
        } else {
            self.selected_item = self.hovered_item.clone();
            self.highlighted_net = clicked_net;
        }
        self.preview3d.invalidate();
    }

    fn short_hover_tag(&self) -> Option<String> {
        match self.hovered_item.as_ref()? {
            HoveredItem::Drill(i) => {
                let d = self.board.drills.get(*i)?;
                let net = d.net.as_deref().unwrap_or("—");
                Some(format!(
                    "{} Ø{:.2} mm ({net})",
                    if d.plated { "Via" } else { "Hole" },
                    d.drill_diameter_m * 1e3
                ))
            }
            HoveredItem::Feature {
                layer_idx,
                feat_idx,
            } => {
                let layer = self.board.layers.get(*layer_idx)?;
                let f = layer.features.get(*feat_idx)?;
                let net = f.net.as_deref().unwrap_or("—");
                Some(format!("{} · {:?} · {net}", layer.name, f.role))
            }
        }
    }

    fn hit_test_3d(
        &self,
        frame: &Preview3dFrame,
        screen_pos: Pos2,
    ) -> (Option<HoveredItem>, Option<[f64; 2]>) {
        let Some((orig, dir)) = frame.unproject_ray(screen_pos) else {
            return (None, None);
        };
        let z_spans = self.board.stackup.z_spans_from_bottom();
        let tol_m = (8.0 * frame.meters_per_pixel).clamp(0.04e-3, 0.5e-3);

        // Track `(t_ray, priority, item, board_xy)` where lower priority wins ties on same plane.
        let mut best: Option<(f64, u8, HoveredItem, [f64; 2])> = None;
        let mut consider = |t: f64, prio: u8, item: HoveredItem, xy: [f64; 2]| {
            if t <= 0.0 || !t.is_finite() {
                return;
            }
            let better = match &best {
                None => true,
                Some((bt, bp, _, _)) => t < *bt - 1e-4 || ((t - *bt).abs() <= 1e-4 && prio < *bp),
            };
            if better {
                best = Some((t, prio, item, xy));
            }
        };

        // 1. Ray vs vertical PTH/NPTH drill cylinders in 3D
        for (d_idx, d) in self.board.drills.iter().enumerate() {
            if (d.plated && !self.show_pth_drills) || (!d.plated && !self.show_npth_drills) {
                continue;
            }
            let lo = d.start_layer.min(d.end_layer);
            let hi = d.start_layer.max(d.end_layer);
            let z_top = z_spans[lo].1 * frame.z_scale - frame.center[2];
            let z_bot = z_spans[hi].0 * frame.z_scale - frame.center[2];
            let cx = d.center[0] - frame.center[0];
            let cy = d.center[1] - frame.center[1];
            let r = 0.5 * d.drill_diameter_m + 0.5 * tol_m;
            if let Some(t) = ray_hit_z_cylinder(orig, dir, cx, cy, r, z_bot, z_top) {
                consider(t, 0, HoveredItem::Drill(d_idx), d.center);
            }
        }

        // 2. Ray vs each visible copper layer Z-plane
        let mut fallback_xy: Option<(f64, [f64; 2])> = None;
        if dir[2].abs() > 1e-7 {
            for (l_idx, layer) in self.board.layers.iter().enumerate() {
                if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                    continue;
                }
                let (z0, z1) = z_spans[layer.stackup_row];
                let z_plane = 0.5 * (z0 + z1) * frame.z_scale - frame.center[2];
                let t = (z_plane - orig[2]) / dir[2];
                if t <= 0.0 || !t.is_finite() {
                    continue;
                }
                let bx = orig[0] + t * dir[0] + frame.center[0];
                let by = orig[1] + t * dir[1] + frame.center[1];
                let bp = [bx, by];
                if fallback_xy.is_none_or(|(ft, _)| t < ft) {
                    fallback_xy = Some((t, bp));
                }

                // Traces & pads on this layer
                let mut hit_tp = false;
                for (f_idx, f) in layer.features.iter().enumerate().rev() {
                    if f.polarity != Polarity::Dark || f.role == FeatureRole::Pour {
                        continue;
                    }
                    if f.shape.distance_to_point(bp) <= tol_m {
                        consider(
                            t,
                            1,
                            HoveredItem::Feature {
                                layer_idx: l_idx,
                                feat_idx: f_idx,
                            },
                            bp,
                        );
                        hit_tp = true;
                        break;
                    }
                }
                if !hit_tp && self.fill_pours {
                    let mut pour_hit: Option<usize> = None;
                    for (f_idx, f) in layer.features.iter().enumerate() {
                        if f.shape.contains_point(bp) {
                            match f.polarity {
                                Polarity::Dark if f.role == FeatureRole::Pour => {
                                    pour_hit = Some(f_idx)
                                }
                                Polarity::Clear => pour_hit = None,
                                _ => {}
                            }
                        }
                    }
                    if let Some(f_idx) = pour_hit {
                        consider(
                            t,
                            2,
                            HoveredItem::Feature {
                                layer_idx: l_idx,
                                feat_idx: f_idx,
                            },
                            bp,
                        );
                    }
                }
            }
        }

        match best {
            Some((_, _, item, xy)) => (Some(item), Some(xy)),
            None => (None, fallback_xy.map(|(_, xy)| xy)),
        }
    }

    fn hit_test(&self, bp: [f64; 2], tol_m: f64) -> Option<HoveredItem> {
        // 1. Drills first (small targets, highest priority)
        for (i, d) in self.board.drills.iter().enumerate() {
            if (d.plated && !self.show_pth_drills) || (!d.plated && !self.show_npth_drills) {
                continue;
            }
            if hypot2(bp[0] - d.center[0], bp[1] - d.center[1]) <= 0.5 * d.drill_diameter_m + tol_m
            {
                return Some(HoveredItem::Drill(i));
            }
        }

        // 2. Traces & Pads on front-to-back visible layers
        let n = self.board.layers.len();
        let front_to_back: Vec<usize> = if self.flip_bottom {
            (0..n).rev().collect()
        } else {
            (0..n).collect()
        };
        for &l_idx in &front_to_back {
            if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                continue;
            }
            for (f_idx, f) in self.board.layers[l_idx].features.iter().enumerate().rev() {
                if f.polarity != Polarity::Dark || f.role == FeatureRole::Pour {
                    continue;
                }
                if f.shape.distance_to_point(bp) <= tol_m {
                    return Some(HoveredItem::Feature {
                        layer_idx: l_idx,
                        feat_idx: f_idx,
                    });
                }
            }
        }

        // 3. Pours last (only if not cleared by a subsequent Clear cutout)
        for &l_idx in &front_to_back {
            if !self.layer_visible.get(l_idx).copied().unwrap_or(true) {
                continue;
            }
            let feats = &self.board.layers[l_idx].features;
            let mut hit: Option<usize> = None;
            for (f_idx, f) in feats.iter().enumerate() {
                if f.shape.contains_point(bp) {
                    match f.polarity {
                        Polarity::Dark if f.role == FeatureRole::Pour => hit = Some(f_idx),
                        Polarity::Clear => hit = None,
                        _ => {}
                    }
                }
            }
            if let Some(f_idx) = hit {
                return Some(HoveredItem::Feature {
                    layer_idx: l_idx,
                    feat_idx: f_idx,
                });
            }
        }
        None
    }

    fn fit_board_to_rect(&mut self, rect: Rect) {
        let Some((min, max)) = self.board.bounds_m() else {
            self.view_center = [0.0, 0.0];
            self.view_scale = 30_000.0;
            return;
        };
        self.view_center = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])];
        let w = (max[0] - min[0]).max(1e-3);
        let h = (max[1] - min[1]).max(1e-3);
        let sx = (rect.width() as f64 * 0.86) / w;
        let sy = (rect.height() as f64 * 0.86) / h;
        self.view_scale = sx.min(sy).clamp(500.0, 2_000_000.0);
    }

    fn plots_and_summary_ui(&mut self, ui: &mut egui::Ui) {
        ui::page_tabs_sides(
            ui,
            |ui| {
                for (tab, title) in
                    [(PlotTab::Impedance, "Impedance & TDR"), (PlotTab::SParams, "S-Parameters")]
                {
                    if ui::tab(ui, self.plot_tab == tab, title).clicked() {
                        self.plot_tab = tab;
                    }
                }
            },
            |ui| {
                if let Some(solved) = &self.solved {
                    let zs = || solved.results.samples.iter().map(|s| s.primary_z_ohms());
                    let z_min = zs().fold(f64::INFINITY, f64::min);
                    let z_max = zs().fold(f64::NEG_INFINITY, f64::max);
                    ui.weak(format!("Traces: {z_min:.1} to {z_max:.1} Ω"));
                }
            },
        );

        let mut picked = None;
        let Some(solved) = &self.solved else {
            ui.centered_and_justified(|ui| {
                ui.weak("Click Calculate to profile trace impedance & via jumps.");
            });
            return;
        };
        let res = &solved.results;

        ui::padded(ui, |ui| match self.plot_tab {
            PlotTab::Impedance => {
                // Flat over the stretch that each cross-section stands for, and open at the vias
                let mut lines: Vec<Vec<[f64; 2]>> = Vec::new();
                for (s, [from, to]) in res.samples.iter().zip(res.sample_ranges_m()) {
                    let (from, to, z) = (from * 1e3, to * 1e3, s.primary_z_ohms());
                    let line = lines.last_mut().filter(|line| {
                        line.last().is_some_and(|end| (from - end[0]).abs() < 1e-6)
                    });
                    match line {
                        Some(line) => match line.last_mut() {
                            Some(end) if end[1] == z => end[0] = to,
                            _ => line.extend([[from, z], [to, z]]),
                        },
                        None => lines.push(vec![[from, z], [to, z]]),
                    }
                }
                let target = res.target_z0_ohms;
                let max_d = res.total_length_m * 1e3;
                let [low, high] =
                    [-1.0, 1.0].map(|side| target * (1.0 + side * 0.01 * self.tolerance_pct));
                let [pass, text] = [Tone::Pass.in_ui(ui), ui.visuals().text_color()];
                let [line_color, tdr_color] =
                    [0, 1].map(|i| ui::ViewportPalette::of_ui(ui).probe(i));

                let plot = Plot::new("pcb_import_impedance_plot")
                    .legend(Legend::default())
                    .x_axis_label("Distance along trace (mm)")
                    .y_axis_label("Impedance (Ω)")
                    .show(ui, |p| {
                        let band = vec![[0.0, low], [max_d, low], [max_d, high], [0.0, high]];
                        p.polygon(
                            Polygon::new(
                                format!("Target ±{} %", self.tolerance_pct),
                                PlotPoints::from(band),
                            )
                            .fill_color(pass.gamma_multiply(0.15))
                            .stroke(Stroke::new(1.0, pass.gamma_multiply(0.5)))
                            .allow_hover(false),
                        );
                        p.line(
                            Line::new("TDR", PlotPoints::from(res.tdr_by_distance_mm.clone()))
                                .color(tdr_color),
                        );
                        for line in lines {
                            p.line(
                                Line::new("2D cross-sections", PlotPoints::from(line))
                                    // Would fill the area between the steps
                                    .allow_band(false)
                                    .color(line_color)
                                    .width(2.0),
                            );
                        }
                        for vj in &res.via_jumps {
                            p.vline(
                                VLine::new("Vias", (vj.distance_m + 0.5 * vj.length_m) * 1e3)
                                    .color(text.gamma_multiply(0.6))
                                    .style(LineStyle::dashed_loose()),
                            );
                        }
                        if let Some(s) = res.samples.get(self.selected_slice_idx) {
                            p.vline(
                                VLine::new("Selected cross-section", s.distance_m * 1e3).color(text),
                            );
                        }
                    });
                if plot.response.clicked()
                    && let Some(pos) = plot.response.interact_pointer_pos()
                {
                    let clicked_m = plot.transform.value_from_position(pos).x * 1e-3;
                    let away = |s: &SliceResult| (s.distance_m - clicked_m).abs();
                    let samples = res.samples.iter().enumerate();
                    picked = samples.min_by(|a, b| away(a.1).total_cmp(&away(b.1))).map(|(i, _)| i);
                }
            }
            PlotTab::SParams => {
                let s11_db: Vec<[f64; 2]> = res
                    .freqs_hz
                    .iter()
                    .zip(&res.s11)
                    .map(|(&f, &s)| [f * 1e-9, 20.0 * s.norm().max(1e-4).log10()])
                    .collect();
                let s21_db: Vec<[f64; 2]> = res
                    .freqs_hz
                    .iter()
                    .zip(&res.s21)
                    .map(|(&f, &s)| [f * 1e-9, 20.0 * s.norm().max(1e-4).log10()])
                    .collect();
                Plot::new("pcb_import_sparams_plot")
                    .legend(Legend::default())
                    .x_axis_label("Frequency (GHz)")
                    .y_axis_label("Magnitude (dB)")
                    .show(ui, |p| {
                        p.line(Line::new("|S11|", PlotPoints::from(s11_db)));
                        p.line(Line::new("|S21|", PlotPoints::from(s21_db)));
                    });
            }
        });
        if let Some(index) = picked {
            self.select_slice(index);
        }
    }

    fn slice_inspector_ui(&mut self, ui: &mut egui::Ui) {
        let n_slices = self.solved.as_ref().map_or(0, |solved| solved.results.samples.len());
        if n_slices == 0 {
            ui.centered_and_justified(|ui| {
                ui.weak("Run Calculate in Impedance (2D/2.5D) first, then select any slice to view its 2D electrostatic fields.");
            });
            return;
        }
        self.selected_slice_idx = self.selected_slice_idx.min(n_slices - 1);
        self.ensure_inspected_slice();
        let is_outdated = self.is_outdated();
        let data = self.inspected_slice.as_ref().map(|(_, insp)| Workbench2dData {
            scene: Some(&insp.scene),
            discrete: &insp.discrete,
            report: &insp.report,
            solutions: &insp.solutions,
        });
        let solved = self.solved.as_ref();
        let sample = solved.and_then(|solved| {
            let s = solved.results.samples.get(self.selected_slice_idx)?;
            Some((s, solved.board.stackup.layers.get(s.layer).map_or("?", |l| l.name.as_str())))
        });
        let readout = sample.map_or_else(String::new, |(s, layer)| {
            format!(
                "s = {:.2} mm  |  {}  |  Z = {:.2} Ω  |  ε_eff = {:.2}",
                s.distance_m * 1e3,
                layer,
                s.primary_z_ohms(),
                s.eps_eff
            )
        });
        let mut one_based = self.selected_slice_idx + 1;
        let title = format!("Slice {one_based} of {n_slices}");
        let problems: Vec<String> = self
            .board
            .import_problems
            .iter()
            .filter(|p| p.affects_results())
            .map(|p| format!("{p}. {}", p.effect()))
            .collect();
        self.viewport.ui_with_header(ui, data, false, |ui| {
            ui::title_bar(ui, &title, |ui| {
                if is_outdated {
                    ui::tone_chip(ui, Tone::Warn, "Outdated").on_hover_text(
                        "The nets, settings or stackup have changed. Calculate the trace again.",
                    );
                }
                if !problems.is_empty() {
                    ui::tone_chip(ui, Tone::Warn, "Incomplete board")
                        .on_hover_text(problems.join("\n"));
                }
                // The bar goes from right to left, which would put the number before the slider
                let left_to_right = egui::Layout::left_to_right(egui::Align::Center);
                ui.allocate_ui_with_layout(egui::vec2(150.0, 24.0), left_to_right, |ui| {
                    ui.add(ui::slider(&mut one_based, 1..=n_slices)).on_hover_text(&readout);
                });
                // Too narrow for both: the title stays, and the readout is in the slider's help
                if ui.available_width() > 420.0 {
                    ui.weak(&readout);
                }
            });
        });
        if one_based != self.selected_slice_idx + 1 {
            self.select_slice(one_based - 1);
        }
    }
}

/// The other net of a pair by the usual names, and whether `net` is the positive one.
fn pair_partner(nets: &[String], net: &str) -> Option<(String, bool)> {
    [("+", "-"), ("_DP", "_DN"), ("_P", "_N")].iter().find_map(|(pos, neg)| {
        let as_negative = || net.strip_suffix(neg).map(|name| (format!("{name}{pos}"), false));
        let as_positive = net.strip_suffix(pos).map(|name| (format!("{name}{neg}"), true));
        as_positive.or_else(as_negative).filter(|(partner, _)| nets.contains(partner))
    })
}

fn net_row(ui: &mut egui::Ui, label: &str, help: &str, nets: &[String], net: &mut String) {
    ui::setting_row(ui, label, help, |ui| {
        egui::ComboBox::from_id_salt(label)
            .selected_text(net.as_str())
            .show_ui(ui, |ui| {
                for n in nets {
                    ui.selectable_value(net, n.clone(), n);
                }
            })
            .response
    });
}

fn build_poly_cache(board: &PcbBoard) -> Vec<Vec<Option<CachedPolygon>>> {
    board
        .layers
        .iter()
        .map(|layer| {
            layer
                .features
                .iter()
                .map(|f| match &f.shape {
                    CopperShape::Polygon { outer, .. } => {
                        let (verts, tris) = triangulate_ring(outer);
                        Some(CachedPolygon { verts, tris })
                    }
                    _ => None,
                })
                .collect()
        })
        .collect()
}

fn build_net_stats(board: &PcbBoard) -> BTreeMap<String, NetStats> {
    let mut map: BTreeMap<String, NetStats> = BTreeMap::new();
    for layer in &board.layers {
        for f in &layer.features {
            if f.polarity != Polarity::Dark {
                continue;
            }
            let Some(net) = &f.net else { continue };
            if net.is_empty() {
                continue;
            }
            let entry = map.entry(net.clone()).or_default();
            match f.role {
                FeatureRole::Trace => entry.traces += 1,
                FeatureRole::Pad => entry.pads += 1,
                FeatureRole::Pour => entry.pours += 1,
                FeatureRole::Unknown => {}
            }
        }
    }
    for d in &board.drills {
        if let Some(net) = &d.net
            && !net.is_empty()
        {
            map.entry(net.clone()).or_default().vias += 1;
        }
    }
    map
}

fn describe_shape_dims(shape: &CopperShape) -> String {
    match shape {
        CopperShape::Segment { a, b, width_m } => {
            let len = hypot2(b[0] - a[0], b[1] - a[1]);
            format!("W={:.3} mm, L={:.3} mm", width_m * 1e3, len * 1e3)
        }
        CopperShape::Arc {
            radius_m,
            sweep_rad,
            width_m,
            ..
        } => format!(
            "Arc W={:.3} mm, R={:.3} mm, {:.1}°",
            width_m * 1e3,
            radius_m * 1e3,
            sweep_rad.to_degrees()
        ),
        CopperShape::Circle { radius_m, .. } => format!("Ø{:.3} mm", 2.0 * radius_m * 1e3),
        CopperShape::RoundedRect {
            width_m,
            height_m,
            corner_radius_m,
            ..
        } => format!(
            "{:.3} × {:.3} mm (r={:.3})",
            width_m * 1e3,
            height_m * 1e3,
            corner_radius_m * 1e3
        ),
        CopperShape::Polygon { outer, .. } => format!("Polygon ({} verts)", outer.len()),
    }
}

fn layer_color(theme: pcb_stackup::PcbTheme, idx: usize) -> Color32 {
    pcb_stackup::ui::rgb_to_color32(theme.palette().copper_layer_rgb(idx))
}

/// The colours of the board view, from the shared palettes so that they follow the light or dark theme
/// and the chosen PCB colours.
struct BoardColors {
    canvas: Color32,
    /// Behind labels.
    plate: Color32,
    text: Color32,
    text_muted: Color32,
    substrate: Color32,
    /// The board's outline and its size.
    edge: Color32,
    /// The feature under the pointer.
    hover: Color32,
    /// The highlighted net.
    highlight: Color32,
    via: Color32,
    via_highlight: Color32,
    /// The ruler, and where the selected cross-section cuts.
    measure: Color32,
    /// Vias on the way of an analysed trace.
    via_jump: Color32,
    crop: Color32,
    /// Impedances on, below and above the target.
    on_target: Color32,
    below_target: Color32,
    above_target: Color32,
}

impl BoardColors {
    fn of_ui(ui: &egui::Ui) -> Self {
        let vp = ui::ViewportPalette::of_ui(ui);
        let pcb = pcb_stackup::ui::active_pcb_theme(ui.ctx()).palette();
        let rgb = pcb_stackup::ui::rgb_to_color32;
        let canvas = vp.canvas();
        let [r, g, b, _] = pcb.dielectric_core;
        let [er, eg, eb, _] = vp.ink(pcb.via_rgba());
        Self {
            canvas,
            plate: vp.plate,
            text: vp.text,
            text_muted: vp.text_muted,
            substrate: canvas.lerp_to_gamma(rgb([r, g, b]), 0.15),
            edge: rgb([er, eg, eb]),
            hover: vp.highlight,
            highlight: rgb(pcb.highlight),
            via: rgb(pcb.via_gold),
            via_highlight: rgb(pcb.via_highlight),
            measure: vp.probe(0),
            via_jump: vp.probe(6),
            crop: Tone::Warn.in_ui(ui),
            on_target: Tone::Pass.in_ui(ui),
            below_target: vp.axis_z,
            above_target: Tone::Fail.in_ui(ui),
        }
    }

    /// `tolerance` is a fraction.
    fn impedance(&self, z: f64, target: f64, tolerance: f64) -> Color32 {
        let rel = (z - target) / target.max(1.0);
        if rel.abs() <= tolerance {
            self.on_target
        } else if rel < 0.0 {
            self.below_target
        } else {
            self.above_target
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_copper_shape(
    painter: &egui::Painter,
    shape: &CopperShape,
    role: FeatureRole,
    cached_poly: Option<&CachedPolygon>,
    fill_pours: bool,
    color: Color32,
    scale: f64,
    to_screen: &impl Fn([f64; 2]) -> Pos2,
) {
    match shape {
        CopperShape::Segment { a, b, width_m } => {
            let w_px = (width_m * scale).max(1.5) as f32;
            let pa = to_screen(*a);
            let pb = to_screen(*b);
            painter.line_segment([pa, pb], Stroke::new(w_px, color));
            if w_px >= 2.5 {
                painter.circle_filled(pa, 0.5 * w_px, color);
                painter.circle_filled(pb, 0.5 * w_px, color);
            }
        }
        CopperShape::Arc {
            center,
            radius_m,
            start_rad,
            sweep_rad,
            width_m,
        } => {
            let w_px = (width_m * scale).max(1.5) as f32;
            let pts: Vec<Pos2> = sample_arc_points(*center, *radius_m, *start_rad, *sweep_rad)
                .into_iter()
                .map(to_screen)
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(w_px, color)));
        }
        CopperShape::Circle { center, radius_m } => {
            let r_px = (radius_m * scale).max(1.5) as f32;
            painter.circle_filled(to_screen(*center), r_px, color);
        }
        CopperShape::RoundedRect {
            center,
            width_m,
            height_m,
            corner_radius_m,
            rotation_rad,
        } => {
            if rotation_rad.abs() <= 1e-4 {
                let min = to_screen([center[0] - 0.5 * width_m, center[1] + 0.5 * height_m]);
                let max = to_screen([center[0] + 0.5 * width_m, center[1] - 0.5 * height_m]);
                let r_px = (corner_radius_m * scale) as f32;
                painter.rect_filled(Rect::from_two_pos(min, max), r_px, color);
            } else {
                let (s, c) = rotation_rad.sin_cos();
                let hx = 0.5 * width_m;
                let hy = 0.5 * height_m;
                let corners = [[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]]
                    .into_iter()
                    .map(|[lx, ly]| {
                        to_screen([center[0] + lx * c - ly * s, center[1] + lx * s + ly * c])
                    })
                    .collect();
                painter.add(egui::Shape::convex_polygon(corners, color, Stroke::NONE));
            }
        }
        CopperShape::Polygon { outer, .. } => {
            let should_fill = fill_pours || role != FeatureRole::Pour;
            if should_fill
                && let Some(poly) = cached_poly
                && !poly.tris.is_empty()
            {
                let mut mesh = egui::Mesh::default();
                mesh.vertices.reserve(poly.verts.len());
                for &v in &poly.verts {
                    mesh.colored_vertex(to_screen(v), color);
                }
                mesh.indices.reserve(poly.tris.len() * 3);
                for &[a, b, c] in &poly.tris {
                    mesh.add_triangle(a as u32, b as u32, c as u32);
                }
                painter.add(egui::Shape::mesh(mesh));
            }
            if role == FeatureRole::Pour && !fill_pours && outer.len() >= 3 {
                let mut pts: Vec<Pos2> = Vec::with_capacity(outer.len());
                for &p in outer {
                    let sp = to_screen(p);
                    if pts.last().is_none_or(|last| {
                        hypot2((sp.x - last.x) as f64, (sp.y - last.y) as f64) >= 0.75
                    }) {
                        pts.push(sp);
                    }
                }
                if pts.len() >= 3 {
                    painter.add(egui::Shape::closed_line(pts, Stroke::new(1.0, color)));
                }
            }
        }
    }
}

/// The convex outline around circles of `radius` at one point, or at two.
fn around(centers: &[[f64; 2]], radius: f64) -> Vec<[f64; 2]> {
    const STEPS: usize = 48;
    let (Some(&a), Some(&b)) = (centers.first(), centers.last()) else {
        return Vec::new();
    };
    let apart = [b[0] - a[0], b[1] - a[1]];
    (0..STEPS)
        .map(|k| {
            let (sin, cos) = (std::f64::consts::TAU * k as f64 / STEPS as f64).sin_cos();
            // The half that faces away from `a` is around `b`
            let c = if cos * apart[0] + sin * apart[1] > 0.0 { b } else { a };
            [c[0] + radius * cos, c[1] + radius * sin]
        })
        .collect()
}

fn draw_scale_bar(painter: &egui::Painter, rect: Rect, scale_px_per_m: f64, col: Color32) {
    const STEPS_MM: [f64; 9] = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0];
    let target_px = 90.0;
    let best_mm = STEPS_MM
        .iter()
        .copied()
        .min_by(|&a, &b| {
            ((a * 1e-3 * scale_px_per_m) - target_px)
                .abs()
                .total_cmp(&((b * 1e-3 * scale_px_per_m) - target_px).abs())
        })
        .unwrap_or(1.0);
    let bar_px = (best_mm * 1e-3 * scale_px_per_m) as f32;
    if bar_px < 15.0 || bar_px > rect.width() * 0.4 {
        return;
    }
    let x0 = rect.left() + 14.0;
    let y0 = rect.bottom() - 16.0;
    painter.line_segment([Pos2::new(x0, y0), Pos2::new(x0 + bar_px, y0)], Stroke::new(2.0, col));
    painter.line_segment(
        [Pos2::new(x0, y0 - 4.0), Pos2::new(x0, y0 + 4.0)],
        Stroke::new(1.5, col),
    );
    painter.line_segment(
        [Pos2::new(x0 + bar_px, y0 - 4.0), Pos2::new(x0 + bar_px, y0 + 4.0)],
        Stroke::new(1.5, col),
    );
    let lbl = if best_mm < 1.0 {
        format!("{best_mm:.1} mm")
    } else {
        format!("{best_mm:.0} mm")
    };
    painter.text(
        Pos2::new(x0 + 0.5 * bar_px, y0 - 6.0),
        egui::Align2::CENTER_BOTTOM,
        lbl,
        egui::FontId::proportional(11.0),
        col,
    );
}

fn draw_label_pill(
    painter: &egui::Painter,
    pos: Pos2,
    text: &str,
    bg: Color32,
    fg: Color32,
) {
    let galley = painter.layout_no_wrap(text.to_owned(), egui::FontId::proportional(10.0), fg);
    let pad = Vec2::new(4.0, 1.5);
    let r = Rect::from_center_size(pos, galley.size() + 2.0 * pad);
    painter.rect_filled(r, 3.0, bg);
    painter.galley(r.min + pad, galley, fg);
}

/// Ray intersection against a finite vertical Z-aligned cylinder `(cx, cy, r, z_bot..z_top)`.
fn ray_hit_z_cylinder(
    orig: [f64; 3],
    dir: [f64; 3],
    cx: f64,
    cy: f64,
    r: f64,
    z_bot: f64,
    z_top: f64,
) -> Option<f64> {
    let ox = orig[0] - cx;
    let oy = orig[1] - cy;
    let a = dir[0] * dir[0] + dir[1] * dir[1];
    let mut best: Option<f64> = None;

    if a > 1e-12 {
        let b = 2.0 * (ox * dir[0] + oy * dir[1]);
        let c = ox * ox + oy * oy - r * r;
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let s = disc.sqrt();
            for t in [(-b - s) / (2.0 * a), (-b + s) / (2.0 * a)] {
                if t > 0.0 {
                    let z = orig[2] + t * dir[2];
                    if z >= z_bot && z <= z_top {
                        best = Some(best.map_or(t, |bt| bt.min(t)));
                    }
                }
            }
        }
    }
    if dir[2].abs() > 1e-9 {
        for z_cap in [z_bot, z_top] {
            let t = (z_cap - orig[2]) / dir[2];
            if t > 0.0 {
                let dx = ox + t * dir[0];
                let dy = oy + t * dir[1];
                if dx * dx + dy * dy <= r * r {
                    best = Some(best.map_or(t, |bt| bt.min(t)));
                }
            }
        }
    }
    best
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partner_nets_are_found_by_name() {
        let nets = ["/D+", "/D-", "CLK_P", "RX_N", "RX_P", "USB_DN", "USB_DP"].map(String::from);
        let partner = |net| pair_partner(&nets, net);
        assert_eq!(partner("/D+"), Some(("/D-".into(), true)));
        assert_eq!(partner("USB_DN"), Some(("USB_DP".into(), false)));
        assert_eq!(partner("RX_P"), Some(("RX_N".into(), true)));
        assert_eq!(partner("CLK_P"), None, "it has no partner on the board");
    }
}
