//! 3D Sim: a crop of the board as a scene for the 3D solver.

use std::sync::Arc;

use ec_fdtd_3d::Mesher;
use gpu_common::{GpuContext, PollMode};
use visualiser_ui::{
    geometry_inspector::{GeometryViews, SceneGeometry}, layers::SceneLayer, ui::{self, Tone},
};

use super::{
    BOARD_MIN_WIDTH, BoardTab, InspectorLeftTab, PcbImportPage, Tool, ToolTab, board_canvas::ViewMode, highlight::Highlight,
};
use pcb_import::{BoardCrop3d, build_fdtd_scene, extract_trace_path};

/// How much of the board is kept beside a net that is cropped to (metres).
const AROUND_NET_M: f64 = 1.5e-3;

/// What the 3D view and a board view need to be usable.
const FDTD_VIEW_MIN_WIDTH: f32 = 300.0;

impl PcbImportPage {
    pub(super) fn build_and_mesh_fdtd(&mut self, render_state: Option<&egui_wgpu::RenderState>) {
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
        self.open_tab(Tool::Sim3d, ToolTab::Workbench);
    }

    /// The board with the part that is simulated, and how it is meshed.
    pub(super) fn fdtd_setup_tab_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        const SETUP_MIN_WIDTH: f32 = 290.0;
        ui::Split::left("pcb_fdtd3d:layers")
            .default_size(250.0)
            .min_size(220.0)
            .leave(BOARD_MIN_WIDTH + SETUP_MIN_WIDTH)
            .show(ui, |ui| {
                self.board_tabs_ui(ui, &[InspectorLeftTab::Layers, InspectorLeftTab::Search]);
            });
        ui::Split::right("pcb_fdtd3d:setup")
            .default_size(330.0)
            .min_size(SETUP_MIN_WIDTH)
            .leave(BOARD_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "pcb_fdtd3d:setup_scroll", |ui| {
                    self.crop_panel_ui(ui);
                    self.mesher_panel_ui(ui, render_state);
                    self.incomplete_board_ui(ui);
                });
            });
        ui::main_area(ui, |ui| self.board_canvas_ui(ui, BoardTab::Crop));
    }

    /// The scene that was made of the crop, with its mesh.
    pub(super) fn fdtd_workbench_ui(&mut self, ui: &mut egui::Ui) {
        if let Some(summary) = self.fdtd_summary.clone() {
            ui::Split::left("pcb_fdtd3d:scene").min_size(260.0).leave(2.0 * FDTD_VIEW_MIN_WIDTH).show(ui, |ui| {
                ui::panel_stack(ui, "pcb_fdtd3d:scene_scroll", |ui| {
                    ui::panel(ui, "Scene", |ui| ui.weak(summary));
                    self.incomplete_board_ui(ui);
                    ui::title_bar(ui, "Layers", |_| ());
                    self.fdtd_viewport.layers_ui(ui);
                });
            });
            ui::Split::right("pcb_fdtd3d:inspector").min_size(260.0).leave(FDTD_VIEW_MIN_WIDTH).show(ui, |ui| {
                ui::panel_stack(ui, "pcb_fdtd3d:inspector_scroll", |ui| {
                    ui::title_bar(ui, "Mesh", |_| ());
                    self.fdtd_inspector.mesh_panel_ui(ui, &mut self.fdtd_viewport.composer(), None, 0);
                });
            });
        }
        ui::main_area(ui, |ui| {
            if self.fdtd_summary.is_none() {
                ui.centered_and_justified(|ui| {
                    ui.weak("Choose a part of the board on the Setup tab, then click \"Build & Mesh\" there.");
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

    /// The part of the board to simulate.
    fn crop_panel_ui(&mut self, ui: &mut egui::Ui) {
        ui::panel(ui, "Crop", |ui| {
            if self.canvas.view_mode == ViewMode::View3d {
                ui.weak("In 2D, it can be drawn on the board.");
            }
            if let Some((lo, hi)) = &mut self.crop_rect_m {
                let mut x0_mm = lo[0] * 1e3;
                let mut x1_mm = hi[0] * 1e3;
                let mut y0_mm = lo[1] * 1e3;
                let mut y1_mm = hi[1] * 1e3;
                let edge = |ui: &mut egui::Ui, value_mm: &mut f64, name: &str| {
                    let field = egui::DragValue::new(value_mm).speed(0.1).fixed_decimals(2);
                    ui.add(field).accessible_name(name).on_hover_text("Only the board between these edges is simulated");
                };
                egui::Grid::new("pcb_fdtd_crop_grid")
                    .num_columns(3)
                    .spacing([6.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("X (mm)");
                        edge(ui, &mut x0_mm, "X from");
                        edge(ui, &mut x1_mm, "X to");
                        ui.end_row();
                        ui.label("Y (mm)");
                        edge(ui, &mut y0_mm, "Y from");
                        edge(ui, &mut y1_mm, "Y to");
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
                let net = match &self.highlight {
                    Highlight::Nets(nets) if nets.len() == 1 => nets.first().cloned(),
                    _ => None,
                };
                let button = ui.add_enabled(net.is_some(), egui::Button::new("Around net"));
                let button = button.on_disabled_hover_text("Click a net on the board first");
                if let Some(net) = net
                    && button.on_hover_text(format!("Tightly around the trace of {net}")).clicked()
                    && let Ok(path) = extract_trace_path(&self.board, &net, None, None)
                    && let Ok(crop) = BoardCrop3d::around_path(&path, AROUND_NET_M)
                {
                    let (x, y) = (crop.x_range_m, crop.y_range_m);
                    self.crop_rect_m = Some(([x.0, y.0], [x.1, y.1]));
                }
            });
        });
    }

    /// How that is meshed, and the button that does it.
    fn mesher_panel_ui(&mut self, ui: &mut egui::Ui, render_state: Option<&egui_wgpu::RenderState>) {
        ui::panel(ui, "Mesher", |ui| {
            ui::checkbox(ui, &mut self.fdtd_copper_as_sheets, "Sheet Cu (zero-thickness PEC)")
                .on_hover_text("Fast coarse meshing; uncheck for true-thickness Extruded2d copper");
            ui::checkbox(ui, &mut self.fdtd_include_dielectrics, "Include dielectrics");
            ui::checkbox(ui, &mut self.fdtd_include_solder_mask, "Include solder mask");
            egui::Grid::new("pcb_fdtd_mesh_grid")
                .num_columns(2)
                .spacing([6.0, 4.0])
                .show(ui, |ui| {
                    let label = ui.label("f_max (GHz)").id;
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_f_max_ghz)
                            .speed(0.5)
                            .range(1.0..=60.0),
                    )
                    .labelled_by(label)
                    .on_hover_text("The highest frequency to simulate. A higher one needs smaller cells");
                    ui.end_row();
                    let label = ui.label("min_cell (mm)").id;
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_min_cell_mm)
                            .speed(0.01)
                            .range(0.02..=2.0)
                            .fixed_decimals(3),
                    )
                    .labelled_by(label)
                    .on_hover_text(
                        "No cell is smaller than this. Smaller cells follow the copper closer, and run longer",
                    );
                    ui.end_row();
                    let label = ui.label("max_ratio").id;
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_max_ratio)
                            .speed(0.05)
                            .range(1.1..=2.5)
                            .fixed_decimals(2),
                    )
                    .labelled_by(label)
                    .on_hover_text(
                        "How much larger a cell may be than the one beside it. Lower is smoother, with more cells",
                    );
                    ui.end_row();
                    let label = ui.label("Padding (mm)").id;
                    ui.add(
                        egui::DragValue::new(&mut self.fdtd_padding_mm)
                            .speed(0.1)
                            .range(0.0..=10.0)
                            .fixed_decimals(2),
                    )
                    .labelled_by(label)
                    .on_hover_text("Room around the part of the board, before the edge of the simulation");
                    ui.end_row();
                    let label = ui.label("PML cells").id;
                    ui.add(egui::DragValue::new(&mut self.fdtd_pml).range(0..=12))
                        .labelled_by(label)
                        .on_hover_text("Cells at the edges that absorb the waves. More of them reflect less");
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
        });
    }
}
