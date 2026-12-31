//! The PCB Import page of the workbench ([`PcbImportPage`]).
//!
//! - The board as it was imported: its copper, holes, outline and stackup, in 2D and 3D, to check the files with.
//! - What `pcb_features` found on it, level by level, to check that with.
//! - The impedance along a trace, from `pcb_impedance`, and the field at each cut and via.
//! - A piece of the board for the 3D solver.
//!
//! What it shows can all be calculated without it: nothing here finds or solves anything.

mod canvas;
mod details;
#[cfg(all(test, feature = "screenshots", not(target_arch = "wasm32")))]
mod docs_screenshot;
mod draw;
mod elements;
mod fdtd;
mod field_view;
mod highlight;
mod impedance;
mod inspector;
mod labels;
mod layers;
#[cfg(all(test, feature = "screenshots", not(target_arch = "wasm32")))]
mod level_tests;
mod levels;
mod load;
mod overlay;
mod patterns;
mod plots;
mod ports;
pub mod preview3d;
mod results;
mod route;
mod search;
mod structures;
mod timeline;
#[cfg(all(test, feature = "screenshots", not(target_arch = "wasm32")))]
mod view_tests;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use electrostatic_2d_ui::Viewport2d;
use visualiser_ui::{
    geometry_inspector::GeometryInspector, profiler_panel::SharedProfiler,
    scene_viewport::SceneViewport, solver_report::report_solver, ui::{self, Tone, ViewBar, ViewTab},
};

use pcb_features::{Elements, Patterns};
use pcb_impedance::ProfileConfig;
use pcb_import::{CopperShape, FeatureRole, PcbBoard, Polarity};
use canvas::HoveredItem;
use elements::LevelView;
use field_view::CutFields;
use highlight::Highlight;
use impedance::{RunningProfile, TraceMode};
use plots::PlotTab;
use ports::Ports;
use preview3d::{BoardPreview3d, CachedPolygon};
use results::Profiles;
use search::{BoardSearch, Bounds};

#[cfg(not(target_arch = "wasm32"))]
use pcb_import::{BadFiles, load_gerber_dir};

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
    /// What was found on the board.
    Levels,
    Search,
    Stackup,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ViewMode {
    View2d,
    View3d,
}

/// Netlist summary row computed once on board load.
#[derive(Clone, Debug, Default)]
struct NetStats {
    traces: usize,
    pads: usize,
    pours: usize,
    vias: usize,
}

impl NetStats {
    /// What the letters of the short text stand for.
    fn in_words(&self) -> String {
        [(self.traces, "trace"), (self.pads, "pad"), (self.pours, "copper pour"), (self.vias, "via")]
            .map(|(n, what)| count(n, what))
            .join(", ")
    }
}

impl std::fmt::Display for NetStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}t · {}p · {}z · {}v", self.traces, self.pads, self.pours, self.vias)
    }
}

/// Lets Web Workers run the jobs of this page, apart from those of `pcb_impedance`.
pub fn register_jobs() {
    job_pool::register::<elements::FindElements>();
    job_pool::register::<route::FindRoute>();
    job_pool::register::<structures::FindStructures>();
}

/// Interactive PCB Board Inspector & Trace Impedance page hosted by `WorkbenchApp`.
pub struct PcbImportPage {
    board: PcbBoard,
    /// Per-layer, per-feature cached polygon triangulation (`Some` for `CopperShape::Polygon`).
    poly_cache: Vec<Vec<Option<CachedPolygon>>>,
    /// The board's outline, to fill it.
    outline_poly: CachedPolygon,
    cutout_polys: Vec<CachedPolygon>,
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
    show_impedance_labels: bool,
    fill_pours: bool,
    flip_bottom: bool,

    // Interactive inspector selection
    highlight: Highlight,
    /// Highlights the trace that is chosen on the Impedance tab.
    highlight_trace: bool,
    search: BoardSearch,
    levels: LevelView,
    /// Which nets are pairs.
    patterns: Patterns,
    /// Moves the view to this part of the board in the next frame.
    focus: Option<Bounds>,
    /// The same for the 2D view, until it is open.
    focus_2d: Option<Bounds>,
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
    ports: Ports,
    config: ProfileConfig,
    target_z0_ohms: f64,
    /// How far from the target an impedance may be, in percent.
    tolerance_pct: f64,
    running: Option<RunningProfile>,
    profiles: Profiles,
    /// Why the last profile couldn't be calculated.
    profile_error: Option<String>,
    selected_slice_idx: usize,
    /// A via that is selected instead of the cross-section.
    selected_via: Option<usize>,
    /// One of the parts of that via.
    selected_part: Option<usize>,
    /// Whether that place was picked, so that only it has a label. Something is always selected.
    is_focused: bool,
    cut_fields: CutFields,
    /// Which of the fields of a via to show.
    via_view: usize,
    /// Which of them is in the viewport, or `None` for that of a cut.
    field_kind: Option<usize>,
    /// From the edges of the plots' panel to the ends of the trace in the plot, so that the timeline lines up.
    timeline_margins: [f32; 2],
    viewport: Viewport2d,

    // 2D board pan/zoom state (board coords in metres)
    view_center: [f64; 2],
    view_scale: f64,
    needs_fit: bool,
    /// The size that the board was fitted to, until it is moved or zoomed.
    fitted_size: Option<egui::Vec2>,

    profiler: SharedProfiler,
}

impl PcbImportPage {
    pub fn new(render_state: &egui_wgpu::RenderState) -> Self {
        preview3d::install(render_state);
        // On native, prefer loading the real KiCad 2L fixture if present; else built-in demo.
        #[cfg(not(target_arch = "wasm32"))]
        let initial = {
            let fixture = std::path::PathBuf::from(
                "data/boards/via_2_layer_differential/output",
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
            outline_poly: CachedPolygon::default(),
            cutout_polys: Vec::new(),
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
            show_impedance_labels: true,
            fill_pours: true,
            flip_bottom: false,
            highlight: Highlight::None,
            highlight_trace: true,
            search: BoardSearch::default(),
            levels: LevelView::default(),
            patterns: Patterns::default(),
            focus: None,
            focus_2d: None,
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
                "data/boards/via_2_layer_differential/output",
            ),
            pending_async_load: Arc::new(Mutex::new(None)),
            status_msg: None,
            selected_stackup_layer: None,
            mode: TraceMode::Differential,
            net_primary: String::new(),
            net_secondary: String::new(),
            ports: Ports::default(),
            config: ProfileConfig::default(),
            target_z0_ohms: 100.0,
            tolerance_pct: 10.0,
            running: None,
            profiles: Profiles::default(),
            profile_error: None,
            selected_slice_idx: 0,
            selected_via: None,
            selected_part: None,
            is_focused: false,
            cut_fields: CutFields::default(),
            via_view: 0,
            field_kind: None,
            timeline_margins: timeline::DEFAULT_MARGINS,
            viewport: Viewport2d::default(),
            view_center: [0.0, 0.0],
            view_scale: 40_000.0,
            needs_fit: true,
            fitted_size: None,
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
        self.outline_poly = CachedPolygon::of_polygon(&board.outline, &[]);
        self.cutout_polys = board.cutouts.iter().map(|ring| CachedPolygon::of_polygon(ring, &[])).collect();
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
        self.config.trace.reference_nets = None;
        self.search = BoardSearch::of_board(&self.board);
        self.clear_highlight();
        self.levels.reset();
        self.patterns = Patterns::find(&self.board, &Elements::copper_of(&self.board));
        self.focus = None;
        self.focus_2d = None;
        self.preview3d.set_iso();
        self.hovered_item = None;
        self.measure_start = None;
        self.measure_end = None;
        self.crop_drag_start = None;
        self.crop_rect_m = self.board.bounds_m();
        self.fdtd_summary = None;
        self.fdtd_error = None;
        self.running = None;
        self.profiles = Profiles::default();
        self.profile_error = None;
        self.clear_selection();
        self.selected_stackup_layer = None;
        self.needs_fit = true;
        self.preview3d.invalidate();
        self.auto_select_nets();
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
        if let Some(tab) = picked.filter(|tab| *tab != self.sub_tab) {
            self.sub_tab = tab;
            if tab == PageSubTab::Impedance {
                // Its own trace stands out there
                self.clear_highlight();
            }
        }

        if self.profiler.showing() {
            egui::CentralPanel::default().show(ui, |ui| self.profiler.ui(ui));
            return;
        }

        ui::main_area(ui, |ui| {
            match self.sub_tab {
                PageSubTab::Inspector => self.standalone_inspector_ui(ui),
                PageSubTab::Fdtd3d => self.fdtd3d_tab_ui(ui, render_state),
                PageSubTab::Impedance => self.impedance_tab_ui(ui),
                PageSubTab::Slice2d => self.field_view_ui(ui),
            }
        });
        report_solver(ui.ctx(), || self.report());
    }
}

fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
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
                    CopperShape::Polygon { outer, holes } => Some(CachedPolygon::of_polygon(outer, holes)),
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
