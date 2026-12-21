//! Interactive `PCB Import` workbench page (`PcbImportPage`) for loading Gerber/Excellon/`.gbrjob`
//! folders or JSON manifests, visually inspecting all copper layers and drills, selecting
//! single-ended or differential traces, and plotting 2D cross-section impedance + cascaded TDR /
//! S-parameters alongside a live 2D electrostatic slice field viewer.

use std::sync::{Arc, Mutex};

use egui::{Color32, Pos2, Rect, Sense, Stroke, Vec2};
use egui_plot::{Legend, Line, LineStyle, Plot, PlotPoints, VLine};
use electrostatic_2d_ui::{Viewport2d, Workbench2dData, sub_tab_bar};
use pcb_stackup::ui::compact_stackup_list_ui;
use visualiser_ui::{
    profiler_panel::SharedProfiler,
    ui::{self, CalculateAction, icon_text, icons},
};

use crate::{
    CopperShape, CrossSectionConfig, PcbBoard, Polarity, SignalNets, SolvedSliceInspector,
    TraceProfileResults, analyze_trace_differential, analyze_trace_single_ended,
    geometry::{hypot2, sample_arc_points},
    load_gerber_bundle, solve_slice_for_inspector,
};

#[cfg(not(target_arch = "wasm32"))]
use crate::load_gerber_dir;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageSubTab {
    Board,
    Slice2d,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TraceMode {
    SingleEnded,
    Differential,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlotTab {
    Impedance,
    SParams,
}

/// Interactive PCB Import & Trace Impedance Inspector page hosted by `WorkbenchApp`.
pub struct PcbImportPage {
    board: PcbBoard,
    layer_visible: Vec<bool>,
    sub_tab: PageSubTab,
    plot_tab: PlotTab,

    // Board loading state
    #[cfg(not(target_arch = "wasm32"))]
    folder_path: String,
    pending_async_load: Arc<Mutex<Option<Result<PcbBoard, String>>>>,
    status_msg: Option<(String, bool)>, // (message, is_error)

    // Stackup editor state
    selected_stackup_layer: Option<usize>,

    // Trace selection & solver config
    mode: TraceMode,
    net_primary: String,
    net_secondary: String,
    config: CrossSectionConfig,
    target_z0_ohms: f64,

    // Results & slice inspector
    results: Option<TraceProfileResults>,
    selected_slice_idx: usize,
    inspected_slice: Option<(usize, SolvedSliceInspector)>,
    viewport: Viewport2d,

    // 2D board pan/zoom state (board coords in metres)
    view_center: [f64; 2],
    view_scale: f64, // pixels per metre
    needs_fit: bool,

    profiler: SharedProfiler,
}

impl Default for PcbImportPage {
    fn default() -> Self {
        Self::new()
    }
}

impl PcbImportPage {
    pub fn new() -> Self {
        let board = PcbBoard::demo_4layer_differential();
        let mut page = Self {
            layer_visible: vec![true; board.layers.len()],
            board,
            sub_tab: PageSubTab::Board,
            plot_tab: PlotTab::Impedance,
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
        page.auto_select_nets();
        page
    }

    pub fn set_profiler(&mut self, profiler: SharedProfiler) {
        self.profiler = profiler;
    }

    fn set_board(&mut self, board: PcbBoard, source_label: &str) {
        self.layer_visible = vec![true; board.layers.len()];
        self.status_msg = Some((
            format!(
                "Loaded '{}' ({} layers, {} drills, {} nets) from {source_label}",
                board.name,
                board.layers.len(),
                board.drills.len(),
                board.net_names().len()
            ),
            false,
        ));
        self.board = board;
        self.results = None;
        self.inspected_slice = None;
        self.selected_slice_idx = 0;
        self.selected_stackup_layer = None;
        self.needs_fit = true;
        self.auto_select_nets();
    }

    fn auto_select_nets(&mut self) {
        let nets: Vec<String> = self
            .board
            .net_names()
            .into_iter()
            .filter(|n| !n.eq_ignore_ascii_case("GND") && !n.starts_with("PLANE_"))
            .collect();
        // Detect common differential pair suffixes (`+`/`-`, `_DP`/`_DN`, `_P`/`_N`).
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
            // Native: if a single directory was dropped, load it directly.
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
            // Sub-tab bar inside CentralPanel so Light/Dark backgrounds render cleanly.
            sub_tab_bar(
                ui,
                &mut self.sub_tab,
                &[
                    (PageSubTab::Board, "Board Inspector"),
                    (PageSubTab::Slice2d, "2D Cross-Section"),
                ],
            );
            ui.add_space(4.0);

            match self.sub_tab {
                PageSubTab::Board => self.board_inspector_ui(ui),
                PageSubTab::Slice2d => self.slice_inspector_ui(ui),
            }
        });
    }

    fn board_inspector_ui(&mut self, ui: &mut egui::Ui) {
        let avail = ui.available_size();
        let left_w = (avail.x * 0.28).clamp(280.0, 380.0);

        ui.horizontal_top(|ui| {
            // Left column: Loader + Layers + Stackup + Trace Controls
            ui.allocate_ui_with_layout(
                Vec2::new(left_w, avail.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    egui::ScrollArea::vertical()
                        .id_salt("pcb_import_left_scroll")
                        .show(ui, |ui| {
                            self.loader_card_ui(ui);
                            ui.add_space(8.0);
                            self.trace_controls_card_ui(ui);
                            ui.add_space(8.0);
                            self.layers_and_stackup_card_ui(ui);
                        });
                },
            );

            ui.add_space(8.0);

            // Right column: Interactive 2D Board Canvas (top) + Plots & Readouts (bottom)
            let right_w = ui.available_width().max(320.0);
            let canvas_h = (avail.y * 0.56).max(240.0);
            let plot_h = (avail.y - canvas_h - 12.0).max(180.0);

            ui.allocate_ui_with_layout(
                Vec2::new(right_w, avail.y),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui::card(ui, None, |ui| {
                        self.board_canvas_ui(ui, Vec2::new(ui.available_width(), canvas_h - 24.0));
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

    fn layers_and_stackup_card_ui(&mut self, ui: &mut egui::Ui) {
        ui::card(ui, None, |ui| {
            ui.strong("Copper Layers");
            ui.add_space(4.0);
            for (idx, layer) in self.board.layers.iter().enumerate() {
                let vis = self.layer_visible.get_mut(idx);
                if let Some(v) = vis {
                    let color = layer_color(idx);
                    ui.horizontal(|ui| {
                        ui.checkbox(v, "");
                        let (rect, _) =
                            ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().rect_filled(rect, 2.0, color);
                        ui.label(format!(
                            "{} (row {}, {} features)",
                            layer.name,
                            layer.stackup_row,
                            layer.features.len()
                        ));
                    });
                }
            }
            ui.add_space(8.0);
            ui.strong("Stackup");
            ui.add_space(4.0);
            compact_stackup_list_ui(
                ui,
                &mut self.board.stackup,
                &mut self.selected_stackup_layer,
                None,
            );
        });
    }

    fn board_canvas_ui(&mut self, ui: &mut egui::Ui, size: Vec2) {
        ui.horizontal(|ui| {
            ui.strong(format!("2D Board View — {}", self.board.name));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui.small_button("Fit").clicked() {
                    self.needs_fit = true;
                }
                if let Some(res) = &self.results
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
            });
        });

        let (rect, resp) = ui.allocate_exact_size(
            Vec2::new(size.x.max(200.0), (size.y - 24.0).max(160.0)),
            Sense::click_and_drag(),
        );
        if self.needs_fit {
            self.fit_board_to_rect(rect);
            self.needs_fit = false;
        }

        // Pan & zoom
        if resp.dragged() {
            let d = resp.drag_delta();
            self.view_center[0] -= d.x as f64 / self.view_scale;
            self.view_center[1] += d.y as f64 / self.view_scale;
        }
        if resp.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.0 {
                let factor = (1.0 + f64::from(scroll) * 0.002).clamp(0.5, 2.0);
                self.view_scale = (self.view_scale * factor).clamp(500.0, 2_000_000.0);
            }
        }

        let painter = ui.painter_at(rect);
        let bg = if ui.visuals().dark_mode {
            Color32::from_rgb(20, 24, 28)
        } else {
            Color32::from_rgb(242, 244, 247)
        };
        painter.rect_filled(rect, 4.0, bg);

        let to_screen = |p: [f64; 2]| -> Pos2 {
            Pos2::new(
                rect.center().x + ((p[0] - self.view_center[0]) * self.view_scale) as f32,
                rect.center().y - ((p[1] - self.view_center[1]) * self.view_scale) as f32,
            )
        };

        // 1. Draw board outline (`Edge.Cuts`)
        if self.board.outline.len() >= 3 {
            let pts: Vec<Pos2> = self.board.outline.iter().map(|&p| to_screen(p)).collect();
            let fill = if ui.visuals().dark_mode {
                Color32::from_rgb(28, 42, 32)
            } else {
                Color32::from_rgb(225, 236, 226)
            };
            painter.add(egui::Shape::convex_polygon(pts.clone(), fill, Stroke::NONE));
            painter.add(egui::Shape::closed_line(
                pts,
                Stroke::new(1.5, Color32::from_rgb(210, 185, 60)),
            ));
        }

        // 2. Draw visible copper layers (back to front so top layer F.Cu sits on top)
        for idx in (0..self.board.layers.len()).rev() {
            if !self.layer_visible.get(idx).copied().unwrap_or(true) {
                continue;
            }
            let base_col = layer_color(idx);
            let pour_col = Color32::from_rgba_unmultiplied(
                base_col.r(),
                base_col.g(),
                base_col.b(),
                75,
            );
            let trace_col = Color32::from_rgba_unmultiplied(
                base_col.r(),
                base_col.g(),
                base_col.b(),
                215,
            );

            for feat in &self.board.layers[idx].features {
                let is_selected = feat.net.as_deref().is_some_and(|n| {
                    n == self.net_primary
                        || (self.mode == TraceMode::Differential && n == self.net_secondary)
                });
                let col = match feat.polarity {
                    Polarity::Clear => bg,
                    Polarity::Dark if is_selected => Color32::from_rgb(255, 220, 60),
                    Polarity::Dark if feat.role == crate::FeatureRole::Pour => pour_col,
                    Polarity::Dark => trace_col,
                };
                draw_copper_shape(&painter, &feat.shape, col, self.view_scale, &to_screen);
            }
        }

        // 3. Draw drills / vias
        for d in &self.board.drills {
            let c = to_screen(d.center);
            let r_px = (0.5 * d.drill_diameter_m * self.view_scale).max(2.0) as f32;
            let ring_col = if d.plated {
                Color32::from_rgb(235, 195, 75)
            } else {
                Color32::from_rgb(160, 160, 160)
            };
            painter.circle_filled(c, r_px + 1.2, ring_col);
            painter.circle_filled(c, (r_px * 0.65).max(1.0), bg);
        }

        // 4. Overlay solved impedance samples, via jumps, and active slice cut line
        if let Some(res) = &self.results {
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

            // Click on canvas to pick nearest slice
            if resp.clicked()
                && let Some(click_pos) = resp.interact_pointer_pos()
            {
                let mut best = None;
                for (i, s) in res.samples.iter().enumerate() {
                    let sp = to_screen(s.pos);
                    let d = sp.distance(click_pos);
                    if d < 24.0 && best.is_none_or(|(_, bd)| d < bd) {
                        best = Some((i, d));
                    }
                }
                if let Some((i, _)) = best {
                    self.selected_slice_idx = i;
                    self.inspected_slice = None;
                }
            }
        }
    }

    fn fit_board_to_rect(&mut self, rect: Rect) {
        let mut min = [f64::INFINITY, f64::INFINITY];
        let mut max = [f64::NEG_INFINITY, f64::NEG_INFINITY];
        for p in &self.board.outline {
            min[0] = min[0].min(p[0]);
            min[1] = min[1].min(p[1]);
            max[0] = max[0].max(p[0]);
            max[1] = max[1].max(p[1]);
        }
        if !min[0].is_finite() {
            for layer in &self.board.layers {
                for f in &layer.features {
                    let (a, b) = f.shape.aabb();
                    min[0] = min[0].min(a[0]);
                    min[1] = min[1].min(a[1]);
                    max[0] = max[0].max(b[0]);
                    max[1] = max[1].max(b[1]);
                }
            }
        }
        if !min[0].is_finite() {
            self.view_center = [0.0, 0.0];
            self.view_scale = 30_000.0;
            return;
        }
        self.view_center = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1])];
        let w = (max[0] - min[0]).max(1e-3);
        let h = (max[1] - min[1]).max(1e-3);
        let sx = (rect.width() as f64 * 0.88) / w;
        let sy = (rect.height() as f64 * 0.88) / h;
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
                if let Some(vj) = res.via_jumps.first() {
                    ui.weak(format!(
                        " (core {:.1} Ω, antipad {:.2} mm, {} ret vias)",
                        vj.core_z_ohms,
                        vj.antipad_radius_m * 1e3,
                        vj.return_via_count
                    ));
                }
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
                            Line::new("Target Z0", PlotPoints::from(vec![[0.0, target], [max_d, target]]))
                                .style(LineStyle::dashed_dense()),
                        );
                        p.line(Line::new("2D Cross-Section Z(s)", PlotPoints::from(slice_pts)));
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
                ui.weak("Run Calculate in Board Inspector first, then select any slice to view its 2D electrostatic fields.");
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
        Color32::from_rgb(65, 200, 110) // on target
    } else if rel < 0.0 {
        Color32::from_rgb(70, 165, 250) // low-Z capacitive dip
    } else {
        Color32::from_rgb(245, 95, 75) // high-Z inductive spike
    }
}

fn draw_copper_shape(
    painter: &egui::Painter,
    shape: &CopperShape,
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
            if outer.len() >= 3 {
                // Draw as a closed outline (handles arbitrary concave KiCad pour polygons cleanly
                // without triangulation artifacts, while showing exact cutouts & clearances!).
                let mut pts: Vec<Pos2> = Vec::with_capacity(outer.len());
                for &p in outer {
                    let sp = to_screen(p);
                    if pts
                        .last()
                        .is_none_or(|last| hypot2((sp.x - last.x) as f64, (sp.y - last.y) as f64) >= 0.75)
                    {
                        pts.push(sp);
                    }
                }
                if pts.len() >= 3 {
                    painter.add(egui::Shape::closed_line(pts, Stroke::new(1.2, color)));
                }
            }
        }
    }
}
