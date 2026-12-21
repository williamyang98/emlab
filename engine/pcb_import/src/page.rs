//! Interactive `PCB Import` workbench page (`PcbImportPage`):
//! - **Board Inspector** (primary): standalone fabrication-file visualiser for verifying imported
//!   copper layers (filled concave pours, traces, arcs, pads, cutouts), drills/vias, board outline,
//!   netlist connectivity, and dielectric stackup.
//! - **Impedance (2D/2.5D)** & **2D Cross-Section**: optional fast CPU solver tabs attached to the
//!   imported [`PcbBoard`].

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, VLine};
use electrostatic_2d_ui::{Viewport2d, Workbench2dData, sub_tab_bar};
use pcb_stackup::{StackupLayerKind, ui::compact_stackup_list_ui};
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, CalculateAction, icon_text, icons},
};

use crate::{
    CopperShape, CrossSectionConfig, FeatureRole, PcbBoard, Polarity, SignalNets,
    SolvedSliceInspector, TraceProfileResults, analyze_trace_differential,
    analyze_trace_single_ended,
    geometry::{hypot2, sample_arc_points},
    load_gerber_bundle,
    preview3d::{self, BoardPreview3d, CachedPolygon, Mesh3dOptions, Preview3dFrame},
    solve_slice_for_inspector,
    triangulate::{polygon_signed_area, triangulate_ring},
};

#[cfg(not(target_arch = "wasm32"))]
use crate::load_gerber_dir;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Inspector,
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

    // Board loading state
    #[cfg(not(target_arch = "wasm32"))]
    folder_path: String,
    pending_async_load: Arc<Mutex<Option<Result<PcbBoard, String>>>>,
    status_msg: Option<(String, bool)>,

    // Stackup editor state
    selected_stackup_layer: Option<usize>,

    // Solver controls (Impedance tab)
    mode: TraceMode,
    net_primary: String,
    net_secondary: String,
    config: CrossSectionConfig,
    target_z0_ohms: f64,
    results: Option<TraceProfileResults>,
    selected_slice_idx: usize,
    inspected_slice: Option<(usize, SolvedSliceInspector)>,
    viewport: Viewport2d,

    // 2D board pan/zoom state (board coords in metres)
    view_center: [f64; 2],
    view_scale: f64,
    needs_fit: bool,

    profiler: SharedProfiler,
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
                load_gerber_dir(&fixture, None).unwrap_or_else(|_| PcbBoard::demo_4layer_differential())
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
            results: None,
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
        self.status_msg = Some((
            format!(
                "Loaded '{}' ({} layers, {} drills, {} nets) from {source_label}",
                board.name,
                board.layers.len(),
                board.drills.len(),
                self.net_stats.len()
            ),
            false,
        ));
        self.board = board;
        self.highlighted_net = None;
        self.hovered_item = None;
        self.selected_item = None;
        self.measure_start = None;
        self.measure_end = None;
        self.results = None;
        self.inspected_slice = None;
        self.selected_slice_idx = 0;
        self.selected_stackup_layer = None;
        self.needs_fit = true;
        self.preview3d.invalidate();
        self.auto_select_nets();
    }

    fn auto_select_nets(&mut self) {
        let nets: Vec<String> = self
            .board
            .net_names()
            .into_iter()
            .filter(|n| !n.eq_ignore_ascii_case("GND") && !n.starts_with("PLANE_"))
            .collect();
        for a in &nets {
            let candidates = [
                a.strip_suffix('+').map(|p| format!("{p}-")),
                a.strip_suffix("_DP").map(|p| format!("{p}_DN")),
                a.strip_suffix("_P").map(|p| format!("{p}_N")),
            ];
            for partner in candidates.into_iter().flatten() {
                if nets.iter().any(|b| b == &partner) {
                    self.mode = TraceMode::Differential;
                    self.net_primary = a.clone();
                    self.net_secondary = partner;
                    self.target_z0_ohms = 100.0;
                    return;
                }
            }
        }
        self.mode = TraceMode::SingleEnded;
        self.net_primary = nets.first().cloned().unwrap_or_default();
        self.net_secondary = nets.get(1).cloned().unwrap_or_default();
        self.target_z0_ohms = 50.0;
    }

    fn run_analysis(&mut self) {
        let mut cfg = self.config.clone();
        cfg.target_z0_ohms = Some(self.target_z0_ohms);
        let res = match self.mode {
            TraceMode::SingleEnded => analyze_trace_single_ended(&self.board, &self.net_primary, &cfg),
            TraceMode::Differential => {
                analyze_trace_differential(&self.board, &self.net_primary, &self.net_secondary, &cfg)
            }
        };
        match res {
            Ok(r) => {
                let msg = format!(
                    "Solved {} slices + {} via jump(s) ({:.2} mm)",
                    r.samples.len(),
                    r.via_jumps.len(),
                    r.total_length_m * 1e3
                );
                self.results = Some(r);
                self.selected_slice_idx = 0;
                self.inspected_slice = None;
                self.status_msg = Some((msg, false));
            }
            Err(e) => {
                self.status_msg = Some((e.to_string(), true));
            }
        }
    }

    fn ensure_inspected_slice(&mut self) {
        let Some(res) = &self.results else {
            return;
        };
        if res.samples.is_empty() {
            return;
        }
        let idx = self.selected_slice_idx.min(res.samples.len() - 1);
        if self.inspected_slice.as_ref().is_some_and(|(i, _)| *i == idx) {
            return;
        }
        let s = &res.samples[idx];
        let nets = if res.is_differential {
            SignalNets::Differential {
                pos: &self.net_primary,
                neg: &self.net_secondary,
            }
        } else {
            SignalNets::Single(&self.net_primary)
        };
        if let Ok(insp) = solve_slice_for_inspector(
            &self.board,
            s.pos,
            s.cut_dir,
            s.layer,
            nets,
            &self.config,
        ) {
            self.inspected_slice = Some((idx, insp));
        }
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input(|i| i.raw.dropped_files.clone());
        if dropped.is_empty() {
            return;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if dropped.len() == 1 {
                let path = dropped[0].path();
                if path.is_dir() {
                    self.folder_path = path.display().to_string();
                    match load_gerber_dir(path, None) {
                        Ok(b) => self.set_board(b, &path.display().to_string()),
                        Err(e) => self.status_msg = Some((e.to_string(), true)),
                    }
                    return;
                }
            }

            let mut owned: Vec<(String, String)> = Vec::new();
            for f in &dropped {
                let name = f
                    .path()
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("file")
                    .to_owned();
                let text_opt = f
                    .bytes()
                    .ok()
                    .and_then(|bytes| String::from_utf8(bytes).ok());
                if let Some(text) = text_opt {
                    owned.push((name, text));
                }
            }
            if owned.len() == 1 && owned[0].0.to_ascii_lowercase().ends_with(".json") {
                match PcbBoard::from_json(&owned[0].1) {
                    Ok(b) => self.set_board(b, &owned[0].0),
                    Err(e) => self.status_msg = Some((e.to_string(), true)),
                }
                return;
            }
            if !owned.is_empty() {
                let refs: Vec<(&str, &str)> =
                    owned.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
                match load_gerber_bundle(&refs, None) {
                    Ok(b) => self.set_board(b, &format!("{} dropped files", owned.len())),
                    Err(e) => self.status_msg = Some((e.to_string(), true)),
                }
            }
        }

        #[cfg(target_arch = "wasm32")]
        {
            let slot = self.pending_async_load.clone();
            let ctx_clone = ctx.clone();
            wasm_bindgen_futures::spawn_local(async move {
                let mut owned: Vec<(String, String)> = Vec::new();
                for f in dropped {
                    let name = f
                        .path()
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("file")
                        .to_owned();
                    if let Ok(bytes) = f.bytes_async().await
                        && let Ok(text) = String::from_utf8(bytes)
                    {
                        owned.push((name, text));
                    }
                }
                if !owned.is_empty() {
                    let res = if owned.len() == 1
                        && owned[0].0.to_ascii_lowercase().ends_with(".json")
                    {
                        PcbBoard::from_json(&owned[0].1).map_err(|e| e.to_string())
                    } else {
                        let refs: Vec<(&str, &str)> = owned
                            .iter()
                            .map(|(k, v)| (k.as_str(), v.as_str()))
                            .collect();
                        load_gerber_bundle(&refs, None).map_err(|e| e.to_string())
                    };
                    if let Ok(mut g) = slot.lock() {
                        *g = Some(res);
                    }
                    ctx_clone.request_repaint();
                }
            });
        }
    }

    fn poll_async_load(&mut self) {
        let taken = self
            .pending_async_load
            .lock()
            .ok()
            .and_then(|mut g| g.take());
        if let Some(res) = taken {
            match res {
                Ok(b) => self.set_board(b, "selected files"),
                Err(e) => self.status_msg = Some((e, true)),
            }
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.handle_dropped_files(ui.ctx());
        self.poll_async_load();

        egui::CentralPanel::default().show(ui, |ui| {
            sub_tab_bar(
                ui,
                &mut self.sub_tab,
                &[
                    (PageSubTab::Inspector, "Board Inspector"),
                    (PageSubTab::Impedance, "Impedance (2D/2.5D)"),
                    (PageSubTab::Slice2d, "2D Cross-Section"),
                ],
            );
            ui.add_space(4.0);

            match self.sub_tab {
                PageSubTab::Inspector => self.standalone_inspector_ui(ui),
                PageSubTab::Impedance => self.impedance_tab_ui(ui),
                PageSubTab::Slice2d => self.slice_inspector_ui(ui),
            }
        });
    }

    // -------------------------------------------------------------------------
    // Tab 1: Standalone Board Inspector (dedicated fabrication viewer)
    // -------------------------------------------------------------------------

    fn standalone_inspector_ui(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let left_w = (avail.x * 0.24).clamp(250.0, 330.0);
        let right_w = (avail.x * 0.21).clamp(220.0, 275.0);
        let center_w = (avail.x - left_w - right_w - 16.0).max(280.0);

        ui.horizontal_top(|ui| {
            // Left panel: Board Source + [Layers | Netlist | Stackup]
            ui.allocate_ui_with_layout(
                Vec2::new(left_w, avail.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("pcb_inspector_left_scroll")
                        .show(ui, |ui| {
                            self.loader_card_ui(ui);
                            ui.add_space(8.0);
                            self.inspector_sidebar_card_ui(ui);
                        });
                },
            );

            ui.add_space(8.0);

            // Center: Full-height 2D / 3D Board Canvas + Bottom Cursor Strip
            let strip_h = 28.0;
            ui.allocate_ui_with_layout(
                Vec2::new(center_w, avail.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui::card(ui, None, |ui| {
                        self.board_canvas_ui(
                            ui,
                            Vec2::new(ui.available_width(), (avail.y - strip_h - 32.0).max(240.0)),
                            false,
                        );
                    });
                    ui.add_space(4.0);
                    self.hover_audit_strip_ui(ui);
                },
            );

            ui.add_space(8.0);

            // Right panel: Dedicated Entity Inspector (Hovered / Selected PCB feature details)
            ui.allocate_ui_with_layout(
                Vec2::new(right_w, avail.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("pcb_inspector_right_scroll")
                        .show(ui, |ui| {
                            self.entity_inspector_card_ui(ui);
                        });
                },
            );
        });
    }

    fn entity_inspector_card_ui(&mut self, ui: &mut egui::Ui) {
        ui::card(ui, None, |ui| {
            let (is_hover, item) = match (&self.hovered_item, &self.selected_item) {
                (Some(h), _) => (true, Some(h.clone())),
                (None, Some(s)) => (false, Some(s.clone())),
                (None, None) => (false, None),
            };

            ui.horizontal(|ui| {
                let heading = match (&item, is_hover) {
                    (Some(_), true) => "Hovered Entity",
                    (Some(_), false) => "Selected Entity",
                    (None, _) => "Entity Inspector",
                };
                ui.strong(heading);
                if self.selected_item.is_some() {
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Clear").clicked() {
                            self.selected_item = None;
                            self.highlighted_net = None;
                            self.preview3d.invalidate();
                        }
                    });
                }
            });
            ui.separator();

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
                            ui.separator();
                            ui.weak("Adjacent Dielectrics");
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

    fn inspector_sidebar_card_ui(&mut self, ui: &mut egui::Ui) {
        ui::card(ui, None, |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.left_tab, InspectorLeftTab::Layers, "Layers");
                ui.selectable_value(
                    &mut self.left_tab,
                    InspectorLeftTab::Netlist,
                    format!("Netlist ({})", self.net_stats.len()),
                );
                ui.selectable_value(&mut self.left_tab, InspectorLeftTab::Stackup, "Stackup");
            });
            ui.separator();

            match self.left_tab {
                InspectorLeftTab::Layers => self.layers_panel_ui(ui),
                InspectorLeftTab::Netlist => self.netlist_panel_ui(ui),
                InspectorLeftTab::Stackup => self.stackup_panel_ui(ui),
            }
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
                    if ui.checkbox(v, "").changed() {
                        self.preview3d.invalidate();
                    }
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter().rect_filled(rect, 2.0, layer_color(idx));
                    ui.strong(&layer.name);
                    ui.weak(format!("{n_traces}t · {n_pads}p · {n_pours}z"));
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

        ui.add_space(6.0);
        ui.separator();
        ui.strong("Objects & Display");
        ui.add_space(2.0);

        let pth_count = self.board.drills.iter().filter(|d| d.plated).count();
        let npth_count = self.board.drills.len() - pth_count;
        if ui
            .checkbox(&mut self.show_pth_drills, format!("PTH Drills / Vias ({pth_count})"))
            .changed()
        {
            self.preview3d.invalidate();
        }
        if ui
            .checkbox(&mut self.show_npth_drills, format!("NPTH Holes ({npth_count})"))
            .changed()
        {
            self.preview3d.invalidate();
        }
        ui.checkbox(&mut self.show_outline, "Board Outline (Edge.Cuts)");
        if ui.checkbox(&mut self.fill_pours, "Fill Copper Pours").changed() {
            self.preview3d.invalidate();
        }
        ui.checkbox(&mut self.show_pad_labels, "Component Pad Labels (J1:2)");
        ui.checkbox(&mut self.flip_bottom, "Flip View (Bottom Side)");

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
                    .desired_width(ui.available_width() - 56.0)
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
        ui.add_space(6.0);
        ui.separator();
        ui.strong("Layer Properties");
        egui::Grid::new("pcb_stackup_audit_grid")
            .num_columns(3)
            .spacing([8.0, 2.0])
            .show(ui, |ui| {
                ui.weak("Layer");
                ui.weak("Thickness");
                ui.weak("Material / Role");
                ui.end_row();
                for (i, layer) in self.board.stackup.layers.iter().enumerate() {
                    ui.label(format!("L{i} {}", layer.name));
                    ui.label(format!("{:.3} mm", layer.thickness_m * 1e3));
                    match &layer.kind {
                        StackupLayerKind::Copper { content, .. } => {
                            ui.label(content.label());
                        }
                        StackupLayerKind::Dielectric {
                            material,
                            epsilon_r,
                            ..
                        } => {
                            ui.label(format!("{material} (εr={epsilon_r:.2})"));
                        }
                    }
                    ui.end_row();
                }
            });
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
            ui.separator();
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
        let avail = ui.available_size();
        let left_w = (avail.x * 0.27).clamp(280.0, 380.0);

        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                Vec2::new(left_w, avail.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("pcb_impedance_left_scroll")
                        .show(ui, |ui| {
                            self.trace_controls_card_ui(ui);
                            ui.add_space(8.0);
                            if let Some(res) = &self.results {
                                ui::card(ui, None, |ui| {
                                    ui.strong("Detected Via Jumps");
                                    ui.add_space(4.0);
                                    if res.via_jumps.is_empty() {
                                        ui.weak("No via jumps along this trace.");
                                    }
                                    for (i, vj) in res.via_jumps.iter().enumerate() {
                                        ui.label(format!(
                                            "Via #{} @ {:.2} mm (L{}→L{})",
                                            i + 1,
                                            vj.distance_m * 1e3,
                                            vj.entry_layer,
                                            vj.exit_layer
                                        ));
                                        let pitch = vj.via_pitch_m.map_or(String::new(), |p| {
                                            format!(", pitch {:.2} mm", p * 1e3)
                                        });
                                        ui.weak(format!(
                                            "  core {:.1} Ω, drill Ø{:.2} mm, antipad {:.2} mm, {} ret vias{pitch}",
                                            vj.core_z_ohms,
                                            vj.drill_diameter_m * 1e3,
                                            vj.antipad_radius_m * 1e3,
                                            vj.return_via_count
                                        ));
                                    }
                                });
                            }
                        });
                },
            );

            ui.add_space(8.0);

            let right_w = ui.available_width().max(320.0);
            let canvas_h = (avail.y * 0.50).max(220.0);
            let plot_h = (avail.y - canvas_h - 12.0).max(180.0);

            ui.allocate_ui_with_layout(
                Vec2::new(right_w, avail.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui::card(ui, None, |ui| {
                        self.board_canvas_ui(
                            ui,
                            Vec2::new(ui.available_width(), canvas_h - 24.0),
                            true,
                        );
                    });
                    ui.add_space(8.0);
                    ui::card(ui, None, |ui| {
                        self.plots_and_summary_ui(
                            ui,
                            Vec2::new(ui.available_width(), plot_h - 24.0),
                        );
                    });
                },
            );
        });
    }

    // -------------------------------------------------------------------------
    // Shared Cards & 2D Board Canvas
    // -------------------------------------------------------------------------

    fn loader_card_ui(&mut self, ui: &mut egui::Ui) {
        ui::card(ui, None, |ui| {
            ui.horizontal(|ui| {
                ui.strong(icon_text(icons::ICON_LAYERS, "Board Source"));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak("or drag & drop");
                });
            });
            ui.add_space(4.0);

            #[cfg(not(target_arch = "wasm32"))]
            {
                ui.horizontal(|ui| {
                    if ui.button("Open Folder…").clicked()
                        && let Some(dir) = rfd::FileDialog::new().pick_folder()
                    {
                        self.folder_path = dir.display().to_string();
                        match load_gerber_dir(&dir, None) {
                            Ok(b) => self.set_board(b, &dir.display().to_string()),
                            Err(e) => self.status_msg = Some((e.to_string(), true)),
                        }
                    }
                    if ui.button("Open Files…").clicked()
                        && let Some(files) = rfd::FileDialog::new()
                            .add_filter(
                                "Gerber / Drill / Manifest",
                                &["gbr", "gbrjob", "drl", "xln", "gtl", "gbl", "gko", "json"],
                            )
                            .pick_files()
                    {
                        self.load_native_file_list(&files);
                    }
                });
                ui.horizontal(|ui| {
                    let resp = ui.add(
                        egui::TextEdit::singleline(&mut self.folder_path)
                            .desired_width(ui.available_width() - 52.0)
                            .hint_text("Path to Gerber folder…"),
                    );
                    let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                    if ui.button("Load").clicked() || enter {
                        let p = std::path::PathBuf::from(self.folder_path.trim());
                        match load_gerber_dir(&p, None) {
                            Ok(b) => self.set_board(b, &p.display().to_string()),
                            Err(e) => self.status_msg = Some((e.to_string(), true)),
                        }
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
                            let mut owned = Vec::with_capacity(handles.len());
                            for h in handles {
                                let name = h.file_name();
                                let bytes = h.read().await;
                                if let Ok(text) = String::from_utf8(bytes) {
                                    owned.push((name, text));
                                }
                            }
                            let res = if owned.len() == 1
                                && owned[0].0.to_ascii_lowercase().ends_with(".json")
                            {
                                PcbBoard::from_json(&owned[0].1).map_err(|e| e.to_string())
                            } else {
                                let refs: Vec<(&str, &str)> = owned
                                    .iter()
                                    .map(|(k, v)| (k.as_str(), v.as_str()))
                                    .collect();
                                load_gerber_bundle(&refs, None).map_err(|e| e.to_string())
                            };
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
                        self.folder_path = fixture.display().to_string();
                        match load_gerber_dir(&fixture, None) {
                            Ok(b) => self.set_board(b, "KiCad 2L fixture"),
                            Err(e) => self.status_msg = Some((e.to_string(), true)),
                        }
                    }
                }
            });

            if let Some((msg, is_err)) = &self.status_msg {
                ui.add_space(4.0);
                let color = if *is_err {
                    ui.visuals().error_fg_color
                } else {
                    Color32::from_rgb(55, 175, 100)
                };
                ui.colored_label(color, msg);
            }

            if !self.board.source_files.is_empty() || !self.board.import_warnings.is_empty() {
                ui.add_space(4.0);
                let title = format!(
                    "Import Audit ({} files, {} warnings)",
                    self.board.source_files.len(),
                    self.board.import_warnings.len()
                );
                egui::CollapsingHeader::new(title).show(ui, |ui| {
                    for sf in &self.board.source_files {
                        ui.horizontal(|ui| {
                            ui.strong(&sf.filename);
                            ui.weak(format!("— {} ({})", sf.role, sf.item_count));
                        });
                    }
                    for w in &self.board.import_warnings {
                        ui.colored_label(Color32::from_rgb(230, 165, 50), w);
                    }
                });
            }
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn load_native_file_list(&mut self, files: &[std::path::PathBuf]) {
        if files.len() == 1
            && files[0]
                .extension()
                .and_then(|s| s.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        {
            match std::fs::read_to_string(&files[0])
                .map_err(|e| e.to_string())
                .and_then(|t| PcbBoard::from_json(&t).map_err(|e| e.to_string()))
            {
                Ok(b) => self.set_board(b, &files[0].display().to_string()),
                Err(e) => self.status_msg = Some((e, true)),
            }
            return;
        }
        let mut owned = Vec::new();
        for p in files {
            if let (Some(name), Ok(text)) = (
                p.file_name().and_then(|s| s.to_str()),
                std::fs::read_to_string(p),
            ) {
                owned.push((name.to_owned(), text));
            }
        }
        let refs: Vec<(&str, &str)> =
            owned.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        match load_gerber_bundle(&refs, None) {
            Ok(b) => self.set_board(b, &format!("{} files", owned.len())),
            Err(e) => self.status_msg = Some((e.to_string(), true)),
        }
    }

    fn trace_controls_card_ui(&mut self, ui: &mut egui::Ui) {
        ui::card(ui, None, |ui| {
            ui.strong("Trace Impedance Analysis");
            ui.add_space(4.0);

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

            let nets = self.board.net_names();
            egui::Grid::new("pcb_import_net_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    let lbl1 = if self.mode == TraceMode::Differential {
                        "Net +"
                    } else {
                        "Net"
                    };
                    ui.label(lbl1);
                    egui::ComboBox::from_id_salt("pcb_net_p")
                        .selected_text(&self.net_primary)
                        .show_ui(ui, |ui| {
                            for n in &nets {
                                ui.selectable_value(&mut self.net_primary, n.clone(), n);
                            }
                        });
                    ui.end_row();

                    if self.mode == TraceMode::Differential {
                        ui.label("Net −");
                        egui::ComboBox::from_id_salt("pcb_net_n")
                            .selected_text(&self.net_secondary)
                            .show_ui(ui, |ui| {
                                for n in &nets {
                                    ui.selectable_value(&mut self.net_secondary, n.clone(), n);
                                }
                            });
                        ui.end_row();
                    }

                    ui.label("Target Z0 (Ω)");
                    ui.add(
                        egui::DragValue::new(&mut self.target_z0_ohms)
                            .speed(0.5)
                            .range(10.0..=200.0),
                    );
                    ui.end_row();

                    ui.label("Sample step (mm)");
                    let mut step_mm = self.config.sample_step_m * 1e3;
                    if ui
                        .add(
                            egui::DragValue::new(&mut step_mm)
                                .speed(0.05)
                                .range(0.1..=5.0),
                        )
                        .changed()
                    {
                        self.config.sample_step_m = step_mm * 1e-3;
                    }
                    ui.end_row();
                });

            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let valid = if self.net_primary.is_empty() {
                        Err("Select a signal net".to_owned())
                    } else if self.mode == TraceMode::Differential && self.net_secondary.is_empty() {
                        Err("Select both + and − nets".to_owned())
                    } else {
                        Ok(())
                    };
                    if ui::calculate_button(ui, false, &valid) == Some(CalculateAction::Calculate) {
                        self.run_analysis();
                    }
                });
            });
        });
    }

    fn board_canvas_ui(&mut self, ui: &mut egui::Ui, size: Vec2, show_solver_overlay: bool) {
        ui.horizontal(|ui| {
            if !show_solver_overlay {
                ui.selectable_value(&mut self.view_mode, ViewMode::View2d, "2D");
                ui.selectable_value(&mut self.view_mode, ViewMode::View3d, "3D");
                ui.separator();
            }
            let side = if !show_solver_overlay && self.view_mode == ViewMode::View3d {
                "3D View"
            } else if self.flip_bottom {
                "Bottom View"
            } else {
                "Top View"
            };
            ui.strong(format!("{} — {side}", self.board.name));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if !show_solver_overlay && self.view_mode == ViewMode::View3d {
                    if ui.small_button("Side").clicked() {
                        self.preview3d.set_side();
                    }
                    if ui.small_button("Front").clicked() {
                        self.preview3d.set_front();
                    }
                    if ui.small_button("Top").clicked() {
                        self.preview3d.set_top();
                    }
                    if ui.small_button("Iso").clicked() {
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
                    if ui.small_button("Fit").clicked() {
                        self.needs_fit = true;
                    }
                    if ui
                        .small_button(if self.flip_bottom { "Top" } else { "Flip" })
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
                            if !self.measure_mode {
                                self.measure_start = None;
                                self.measure_end = None;
                            }
                        }
                    }
                    if show_solver_overlay
                        && let Some(res) = &self.results
                        && let Some(s) = res.samples.get(self.selected_slice_idx)
                    {
                        if ui.small_button("Inspect 2D Slice →").clicked() {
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
        });

        if !show_solver_overlay && self.view_mode == ViewMode::View3d {
            let opts = Mesh3dOptions {
                layer_visible: &self.layer_visible,
                show_pth_drills: self.show_pth_drills,
                show_npth_drills: self.show_npth_drills,
                fill_pours: self.fill_pours,
                highlighted_net: self.highlighted_net.as_deref(),
                z_scale: self.preview3d.z_scale,
                dielectric_alpha: self.preview3d.dielectric_alpha,
            };
            let frame = self.preview3d.ui(
                ui,
                Vec2::new(size.x.max(200.0), (size.y - 24.0).max(160.0)),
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
                                    Color32::from_rgba_unmultiplied(15, 20, 26, 185),
                                    Color32::WHITE,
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
                    Color32::from_rgba_unmultiplied(24, 30, 38, 225),
                    Color32::from_rgb(255, 230, 110),
                );
            }
            return;
        }

        let (rect, resp) = ui.allocate_exact_size(
            Vec2::new(size.x.max(200.0), (size.y - 24.0).max(160.0)),
            Sense::click_and_drag(),
        );
        if self.needs_fit {
            self.fit_board_to_rect(rect);
            self.needs_fit = false;
        }

        let x_sign = if self.flip_bottom { -1.0 } else { 1.0 };

        // Pan & zoom (cursor-centred zoom!)
        if resp.dragged() {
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
        let bg = if ui.visuals().dark_mode {
            Color32::from_rgb(18, 22, 26)
        } else {
            Color32::from_rgb(242, 244, 247)
        };
        painter.rect_filled(rect, 4.0, bg);

        // 1. Board outline (`Edge.Cuts`) + dimension labels
        if self.show_outline && self.board.outline.len() >= 3 {
            let pts: Vec<Pos2> = self.board.outline.iter().map(|&p| to_screen(p)).collect();
            let fill = if ui.visuals().dark_mode {
                Color32::from_rgb(26, 39, 30)
            } else {
                Color32::from_rgb(228, 238, 229)
            };
            painter.add(egui::Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
            painter.add(egui::Shape::closed_line(
                pts,
                Stroke::new(1.5, Color32::from_rgb(215, 188, 62)),
            ));
            if let Some((bmin, bmax)) = self.board.bounds_m() {
                let top_mid = to_screen([0.5 * (bmin[0] + bmax[0]), bmax[1]]);
                painter.text(
                    Pos2::new(top_mid.x, top_mid.y - 10.0),
                    egui::Align2::CENTER_BOTTOM,
                    format!("{:.2} mm", (bmax[0] - bmin[0]) * 1e3),
                    egui::FontId::proportional(11.0),
                    Color32::from_rgb(215, 188, 62),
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

        for idx in layer_order {
            if !self.layer_visible.get(idx).copied().unwrap_or(true) {
                continue;
            }
            let base = layer_color(idx);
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
                    Polarity::Clear => bg,
                    Polarity::Dark if is_hovered => Color32::from_rgb(255, 255, 120),
                    Polarity::Dark if is_highlighted => Color32::from_rgba_unmultiplied(255, 215, 65, alpha),
                    Polarity::Dark => Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha),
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
                Color32::WHITE
            } else if is_hl {
                Color32::from_rgb(255, 225, 80)
            } else if d.plated {
                Color32::from_rgb(235, 195, 75)
            } else {
                Color32::from_rgb(165, 165, 175)
            };
            painter.circle_filled(c, r_px + 1.4, ring_col);
            painter.circle_filled(c, (r_px * 0.65).max(1.0), bg);
        }

        // 4. Optional solver overlay (only on Impedance tab)
        if show_solver_overlay && let Some(res) = &self.results {
            let target = res.target_z0_ohms;
            for (i, s) in res.samples.iter().enumerate() {
                let c = to_screen(s.pos);
                let z_col = impedance_color(s.primary_z_ohms(), target);
                let radius = if i == self.selected_slice_idx { 5.0 } else { 3.0 };
                painter.circle_filled(c, radius, z_col);
                if i == self.selected_slice_idx {
                    painter.circle_stroke(c, 7.0, Stroke::new(1.5, Color32::WHITE));
                    let hw = self.config.half_width_m;
                    let a = to_screen([
                        s.pos[0] - hw * s.cut_dir[0],
                        s.pos[1] - hw * s.cut_dir[1],
                    ]);
                    let b = to_screen([
                        s.pos[0] + hw * s.cut_dir[0],
                        s.pos[1] + hw * s.cut_dir[1],
                    ]);
                    painter.line_segment([a, b], Stroke::new(1.5, Color32::from_rgb(80, 220, 255)));
                }
            }
            for vj in &res.via_jumps {
                let c = to_screen(vj.center);
                let r_ap = (vj.antipad_radius_m * self.view_scale).max(6.0) as f32;
                painter.circle_stroke(c, r_ap, Stroke::new(1.5, Color32::from_rgb(255, 110, 180)));
            }
        }

        // 5. Auto-scaling metric scale bar in bottom-left corner
        draw_scale_bar(&painter, rect, self.view_scale, ui.visuals().dark_mode);

        // 5b. 2D Ruler measurement overlay
        if self.measure_mode
            && let Some(p0) = self.measure_start
            && let Some(p1) = self.measure_end.or(self.cursor_board_m)
        {
            let s0 = to_screen(p0);
            let s1 = to_screen(p1);
            let col = Color32::from_rgb(80, 225, 255);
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
                Color32::from_rgba_unmultiplied(15, 24, 34, 225),
                col,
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
                && let Some(res) = &self.results
                && let Some(click_pos) = resp.interact_pointer_pos()
            {
                let mut best = None;
                for (i, s) in res.samples.iter().enumerate() {
                    let d = to_screen(s.pos).distance(click_pos);
                    if d < 24.0 && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((i, d));
                    }
                }
                if let Some((i, _)) = best {
                    self.selected_slice_idx = i;
                    self.inspected_slice = None;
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

    fn plots_and_summary_ui(&mut self, ui: &mut egui::Ui, size: Vec2) {
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.plot_tab, PlotTab::Impedance, "Impedance & TDR");
            ui.selectable_value(&mut self.plot_tab, PlotTab::SParams, "S-Parameters");
            if let Some(res) = &self.results {
                ui.separator();
                let zs: Vec<f64> = res.samples.iter().map(|s| s.primary_z_ohms()).collect();
                let z_min = zs.iter().copied().fold(f64::INFINITY, f64::min);
                let z_max = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                ui.weak(format!(
                    "2D Z: {:.1}..{:.1} Ω  |  Vias: {}",
                    z_min,
                    z_max,
                    res.via_jumps.len()
                ));
            }
        });

        let Some(res) = &self.results else {
            ui.allocate_ui_with_layout(
                Vec2::new(size.x, (size.y - 24.0).max(100.0)),
                egui::Layout::centered_and_justified(egui::Direction::TopDown),
                |ui| {
                    ui.weak("Click Calculate to profile trace impedance & via jumps.");
                },
            );
            return;
        };

        let plot_h = (size.y - 28.0).max(120.0);
        match self.plot_tab {
            PlotTab::Impedance => {
                let slice_pts: Vec<[f64; 2]> = res
                    .samples
                    .iter()
                    .map(|s| [s.distance_m * 1e3, s.primary_z_ohms()])
                    .collect();
                let tdr_pts = res.tdr_by_distance_mm.clone();
                let target = res.target_z0_ohms;
                let max_d = res.total_length_m * 1e3;

                Plot::new("pcb_import_impedance_plot")
                    .height(plot_h)
                    .legend(Legend::default())
                    .x_axis_label("Distance along trace (mm)")
                    .y_axis_label("Impedance (Ω)")
                    .show(ui, |p| {
                        p.line(
                            Line::new(
                                "Target Z0",
                                PlotPoints::from(vec![[0.0, target], [max_d, target]]),
                            )
                            .style(LineStyle::dashed_dense()),
                        );
                        p.line(Line::new(
                            "2D Cross-Section Z(s)",
                            PlotPoints::from(slice_pts),
                        ));
                        p.line(Line::new("Cascaded TDR Z(d)", PlotPoints::from(tdr_pts)));
                        for (idx, vj) in res.via_jumps.iter().enumerate() {
                            p.vline(
                                VLine::new(format!("Via #{}", idx + 1), vj.distance_m * 1e3)
                                    .style(LineStyle::dashed_loose()),
                            );
                        }
                    });
            }
            PlotTab::SParams => {
                let s11_db: Vec<[f64; 2]> = res
                    .freqs_hz
                    .iter()
                    .zip(&res.s11)
                    .map(|(&f, &s)| [f * 1e-9, 20.0 * s.norm().max(1e-6).log10()])
                    .collect();
                let s21_db: Vec<[f64; 2]> = res
                    .freqs_hz
                    .iter()
                    .zip(&res.s21)
                    .map(|(&f, &s)| [f * 1e-9, 20.0 * s.norm().max(1e-6).log10()])
                    .collect();
                Plot::new("pcb_import_sparams_plot")
                    .height(plot_h)
                    .legend(Legend::default())
                    .x_axis_label("Frequency (GHz)")
                    .y_axis_label("Magnitude (dB)")
                    .show(ui, |p| {
                        p.line(Line::new("|S11|", PlotPoints::from(s11_db)));
                        p.line(Line::new("|S21|", PlotPoints::from(s21_db)));
                    });
            }
        }
    }

    fn slice_inspector_ui(&mut self, ui: &mut egui::Ui) {
        let n_slices = self.results.as_ref().map_or(0, |r| r.samples.len());
        if n_slices == 0 {
            ui.centered_and_justified(|ui| {
                ui.weak("Run Calculate in Impedance (2D/2.5D) first, then select any slice to view its 2D electrostatic fields.");
            });
            return;
        }
        self.selected_slice_idx = self.selected_slice_idx.min(n_slices - 1);
        ui.horizontal(|ui| {
            ui.weak("Slice:");
            let mut one_based = self.selected_slice_idx + 1;
            if ui
                .add(egui::Slider::new(&mut one_based, 1..=n_slices))
                .changed()
            {
                self.selected_slice_idx = one_based - 1;
                self.inspected_slice = None;
            }
            if let Some(res) = &self.results
                && let Some(s) = res.samples.get(self.selected_slice_idx)
            {
                ui.label(format!(
                    "s = {:.2} mm  |  row {}  |  Z = {:.2} Ω  |  ε_eff = {:.2}",
                    s.distance_m * 1e3,
                    s.layer,
                    s.primary_z_ohms(),
                    s.eps_eff
                ));
            }
        });
        ui.add_space(4.0);
        self.ensure_inspected_slice();
        let data = self.inspected_slice.as_ref().map(|(_, insp)| Workbench2dData {
            scene: Some(&insp.scene),
            discrete: &insp.discrete,
            report: &insp.report,
            solutions: &insp.solutions,
        });
        self.viewport.ui(ui, data, false);
    }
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

fn layer_color(idx: usize) -> Color32 {
    const PALETTE: [Color32; 6] = [
        Color32::from_rgb(220, 75, 70),  // F.Cu (red)
        Color32::from_rgb(70, 150, 230), // In1 / B.Cu (blue)
        Color32::from_rgb(75, 185, 115), // In2 (green)
        Color32::from_rgb(215, 155, 55), // In3 / B.Cu (amber)
        Color32::from_rgb(170, 105, 220),
        Color32::from_rgb(70, 190, 195),
    ];
    PALETTE[idx % PALETTE.len()]
}

fn impedance_color(z: f64, target: f64) -> Color32 {
    let rel = (z - target) / target.max(1.0);
    if rel.abs() <= 0.05 {
        Color32::from_rgb(65, 200, 110)
    } else if rel < 0.0 {
        Color32::from_rgb(70, 165, 250)
    } else {
        Color32::from_rgb(245, 95, 75)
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

fn draw_scale_bar(painter: &egui::Painter, rect: Rect, scale_px_per_m: f64, dark: bool) {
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
    let col = if dark {
        Color32::from_rgb(200, 205, 212)
    } else {
        Color32::from_rgb(50, 56, 66)
    };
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
