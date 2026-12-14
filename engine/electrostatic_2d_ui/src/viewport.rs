//! Layered, pan/zoom 2D electrostatic viewport & inspector for the `Workbench` tab.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, StrokeKind, Vec2};
use electrostatic_2d::{CoordSystem2d, DiscreteScene2d, Solution2d};

use crate::Workbench2dData;

/// Field quantity plotted in the 2D Field layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldComponent2d {
    Voltage,
    EMag,
    Log10EMag,
    Ex,
    Ey,
}

impl FieldComponent2d {
    pub const ALL: [Self; 5] = [
        Self::Voltage,
        Self::EMag,
        Self::Log10EMag,
        Self::Ex,
        Self::Ey,
    ];

    pub const fn label(self, coord: CoordSystem2d) -> &'static str {
        match (self, coord) {
            (Self::Voltage, _) => "Voltage V (V)",
            (Self::EMag, _) => "|E| (V/m)",
            (Self::Log10EMag, _) => "log10(|E|)",
            (Self::Ex, CoordSystem2d::Cartesian) => "Ex (V/m)",
            (Self::Ey, CoordSystem2d::Cartesian) => "Ey (V/m)",
            (Self::Ex, CoordSystem2d::Cylindrical) => "Er (V/m)",
            (Self::Ey, CoordSystem2d::Cylindrical) => "Ez (V/m)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Colormap2d {
    Coolwarm,
    Inferno,
}

/// Interactive 2D Workbench viewport with pan/zoom camera, toggleable layers, and Inspector dock.
pub struct Viewport2d {
    // Camera state (pan in normalised viewport units, zoom multiplier)
    zoom: f32,
    pan: Vec2,
    mirror_cylindrical: bool,

    // Layer toggles & settings
    show_field: bool,
    field_opacity: f32,
    field_component: FieldComponent2d,
    colormap: Colormap2d,
    selected_solution: usize,

    show_vectors: bool,
    show_dielectrics: bool,
    dielectric_opacity: f32,
    show_conductors: bool,
    show_mesh: bool,
    mesh_opacity: f32,

    // Last hovered sample for right-dock Inspector
    hover_probe: Option<ProbeSample>,
}

#[derive(Clone, Copy, Debug)]
struct ProbeSample {
    x_m: f64,
    y_m: f64,
    i: usize,
    j: usize,
    dx_m: f64,
    dy_m: f64,
    eps_r: f64,
    net_idx: Option<usize>,
    v: f64,
    ex: f64,
    ey: f64,
}

impl Default for Viewport2d {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan: Vec2::ZERO,
            mirror_cylindrical: true,
            show_field: true,
            field_opacity: 0.90,
            field_component: FieldComponent2d::Voltage,
            colormap: Colormap2d::Coolwarm,
            selected_solution: 0,
            show_vectors: false,
            show_dielectrics: true,
            dielectric_opacity: 0.25,
            show_conductors: true,
            show_mesh: false,
            mesh_opacity: 0.22,
            hover_probe: None,
        }
    }
}

impl Viewport2d {
    pub fn reset_camera(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, data: Option<Workbench2dData<'_>>, is_running: bool) {
        let Some(data) = data else {
            egui::CentralPanel::default().show(ui, |ui| {
                ui.centered_and_justified(|ui| {
                    ui.label(if is_running {
                        "Solving 2D electrostatic scene..."
                    } else {
                        "Run a solve to inspect the 2D scene, mesh, and fields."
                    });
                });
            });
            return;
        };

        if self.selected_solution >= data.solutions.len() {
            self.selected_solution = 0;
        }
        let coord = data.discrete.coord_system();

        // Left dock: Layers & Display Controls
        egui::Panel::left("workbench_2d_layers")
            .resizable(true)
            .default_size(250.0)
            .min_size(200.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.layers_dock_ui(ui, &data, coord);
                });
            });

        // Right dock: Probe & Scene Inspector
        egui::Panel::right("workbench_2d_inspector")
            .resizable(true)
            .default_size(260.0)
            .min_size(210.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    self.inspector_dock_ui(ui, &data, coord);
                });
            });

        // Central interactive 2D canvas
        egui::CentralPanel::default().show(ui, |ui| {
            self.canvas_ui(ui, &data, coord);
        });
    }

    fn layers_dock_ui(
        &mut self,
        ui: &mut egui::Ui,
        data: &Workbench2dData<'_>,
        coord: CoordSystem2d,
    ) {
        ui.heading("Layers");
        ui.separator();

        // Camera controls
        ui.horizontal(|ui| {
            if ui.button("Fit View").clicked() {
                self.reset_camera();
            }
            ui.label(format!("{:.0}%", self.zoom * 100.0));
        });
        if coord == CoordSystem2d::Cylindrical {
            ui.checkbox(&mut self.mirror_cylindrical, "Mirror axisymmetric (r = 0)");
        }
        ui.separator();

        // 1. Field layer
        ui.checkbox(&mut self.show_field, "Field");
        if self.show_field {
            ui.indent("field_opts", |ui| {
                if data.solutions.len() > 1 {
                    egui::ComboBox::from_id_salt("wb2d_exc")
                        .selected_text(&data.solutions[self.selected_solution].0)
                        .show_ui(ui, |ui| {
                            for (idx, (label, _)) in data.solutions.iter().enumerate() {
                                ui.selectable_value(&mut self.selected_solution, idx, label);
                            }
                        });
                }
                egui::ComboBox::from_id_salt("wb2d_comp")
                    .selected_text(self.field_component.label(coord))
                    .show_ui(ui, |ui| {
                        for comp in FieldComponent2d::ALL {
                            ui.selectable_value(&mut self.field_component, comp, comp.label(coord));
                        }
                    });
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.colormap, Colormap2d::Coolwarm, "Coolwarm");
                    ui.selectable_value(&mut self.colormap, Colormap2d::Inferno, "Inferno");
                });
                ui.add(egui::Slider::new(&mut self.field_opacity, 0.1..=1.0).text("Opacity"));
            });
        }

        ui.separator();
        // 2. E-field vectors
        ui.checkbox(&mut self.show_vectors, "E-Field Vectors");

        // 3. Dielectrics
        ui.checkbox(&mut self.show_dielectrics, "Dielectrics (ε_r)");
        if self.show_dielectrics {
            ui.indent("diel_opts", |ui| {
                ui.add(egui::Slider::new(&mut self.dielectric_opacity, 0.05..=0.8).text("Opacity"));
            });
        }

        // 4. Conductors / Nets
        ui.checkbox(&mut self.show_conductors, "Conductors / Nets");

        // 5. Graded Mesh
        ui.checkbox(&mut self.show_mesh, "Graded Mesh");
        if self.show_mesh {
            ui.indent("mesh_opts", |ui| {
                ui.add(egui::Slider::new(&mut self.mesh_opacity, 0.05..=0.8).text("Opacity"));
            });
        }
    }

    fn inspector_dock_ui(
        &self,
        ui: &mut egui::Ui,
        data: &Workbench2dData<'_>,
        coord: CoordSystem2d,
    ) {
        ui.heading("Inspector");
        ui.separator();

        // Cursor probe
        ui.strong("Cursor Probe");
        if let Some(p) = self.hover_probe {
            let (ax, ay) = match coord {
                CoordSystem2d::Cartesian => ("x", "y"),
                CoordSystem2d::Cylindrical => ("r", "z"),
            };
            egui::Grid::new("wb2d_probe")
                .num_columns(2)
                .striped(true)
                .show(ui, |ui| {
                    ui.label(format!("({ax}, {ay})"));
                    ui.label(format!("{:.3}, {:.3} mm", p.x_m * 1e3, p.y_m * 1e3));
                    ui.end_row();
                    ui.label("Cell (i, j)");
                    ui.label(format!("({}, {})", p.i, p.j));
                    ui.end_row();
                    ui.label("Cell size");
                    ui.label(format!("{:.1} × {:.1} µm", p.dx_m * 1e6, p.dy_m * 1e6));
                    ui.end_row();
                    ui.label("ε_r");
                    ui.label(format!("{:.2}", p.eps_r));
                    ui.end_row();
                    ui.label("Net");
                    let net_name = p
                        .net_idx
                        .and_then(|idx| data.discrete.net_names().get(idx))
                        .map(String::as_str)
                        .unwrap_or("— (free)");
                    ui.label(net_name);
                    ui.end_row();
                    ui.label("Voltage V");
                    ui.strong(format!("{:.4} V", p.v));
                    ui.end_row();
                    ui.label("|E|");
                    ui.label(format!("{:.2} kV/m", p.ex.hypot(p.ey) * 1e-3));
                    ui.end_row();
                    ui.label(format!("E_{ax} / E_{ay}"));
                    ui.label(format!("{:.1} / {:.1} kV/m", p.ex * 1e-3, p.ey * 1e-3));
                    ui.end_row();
                });
        } else {
            ui.label("Hover over the 2D canvas to sample fields.");
        }

        ui.add_space(10.0);
        ui.strong("Conductor Nets");
        let sol = data.solutions.get(self.selected_solution).map(|(_, s)| s);
        let q_unit = match coord {
            CoordSystem2d::Cartesian => "pC/m",
            CoordSystem2d::Cylindrical => "fC",
        };
        let q_scale = match coord {
            CoordSystem2d::Cartesian => 1e12,
            CoordSystem2d::Cylindrical => 1e15,
        };
        egui::Grid::new("wb2d_nets")
            .num_columns(3)
            .striped(true)
            .show(ui, |ui| {
                ui.strong("Net");
                ui.strong("Nodes");
                ui.strong(format!("Q ({q_unit})"));
                ui.end_row();
                for (id, name, count) in &data.report.net_node_counts {
                    ui.horizontal(|ui| {
                        let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                        ui.painter().rect_filled(r, 2.0, net_color(id.index()));
                        ui.label(name);
                    });
                    ui.label(format!("{count}"));
                    if let Some(s) = sol {
                        let q = s.conductor_charge(data.discrete.net_nodes(*id).iter().copied());
                        ui.label(format!("{:.2}", q * q_scale));
                    } else {
                        ui.label("—");
                    }
                    ui.end_row();
                }
            });

        ui.add_space(10.0);
        ui.strong("Mesh");
        egui::Grid::new("wb2d_mesh_info")
            .num_columns(2)
            .striped(true)
            .show(ui, |ui| {
                ui.label("Coords");
                ui.label(match coord {
                    CoordSystem2d::Cartesian => "Cartesian (x, y)",
                    CoordSystem2d::Cylindrical => "Cylindrical (r, z)",
                });
                ui.end_row();
                ui.label("Cells");
                ui.label(format!(
                    "{} × {} ({})",
                    data.report.nx, data.report.ny, data.report.num_cells
                ));
                ui.end_row();
                ui.label("Nodes");
                ui.label(format!("{}", data.report.num_nodes));
                ui.end_row();
                ui.label("dx / dr");
                ui.label(format!(
                    "{:.1} – {:.1} µm",
                    data.report.min_dx * 1e6,
                    data.report.max_dx * 1e6
                ));
                ui.end_row();
                ui.label("dy / dz");
                ui.label(format!(
                    "{:.1} – {:.1} µm",
                    data.report.min_dy * 1e6,
                    data.report.max_dy * 1e6
                ));
                ui.end_row();
                ui.label("Max aspect");
                ui.label(format!("{:.1}×", data.report.max_aspect_ratio));
                ui.end_row();
            });
    }

    fn canvas_ui(
        &mut self,
        ui: &mut egui::Ui,
        data: &Workbench2dData<'_>,
        coord: CoordSystem2d,
    ) {
        let avail = ui.available_size();
        let (rect, response) = ui.allocate_exact_size(
            Vec2::new(avail.x.max(200.0), avail.y.max(200.0)),
            Sense::click_and_drag(),
        );

        // Pan & zoom interactions
        if response.dragged() {
            self.pan += response.drag_delta();
        }
        if response.hovered() {
            let scroll = ui.input(|i| i.smooth_scroll_delta.y);
            if scroll.abs() > 0.1 {
                let factor = (1.0 + scroll * 0.0025).clamp(0.5, 2.0);
                let new_zoom = (self.zoom * factor).clamp(0.5, 40.0);
                if let Some(pointer) = response.hover_pos() {
                    let center = rect.center() + self.pan;
                    let rel = pointer - center;
                    self.pan -= rel * (new_zoom / self.zoom - 1.0);
                }
                self.zoom = new_zoom;
            }
        }
        if response.double_clicked() {
            self.reset_camera();
        }

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, Color32::from_rgb(15, 23, 42));

        let grid = data.discrete.grid();
        let nx = grid.nx();
        let ny = grid.ny();
        let mirror = coord == CoordSystem2d::Cylindrical && self.mirror_cylindrical;

        let x_lo = if mirror {
            -grid.node_x(nx)
        } else {
            grid.node_x(0)
        };
        let x_hi = grid.node_x(nx);
        let y_lo = grid.node_y(0);
        let y_hi = grid.node_y(ny);
        let world_w = (x_hi - x_lo).max(1e-12);
        let world_h = (y_hi - y_lo).max(1e-12);

        let inner = rect.shrink(20.0);
        let base_scale = (inner.width() as f64 / world_w).min(inner.height() as f64 / world_h);
        let scale = base_scale * self.zoom as f64;
        let world_cx = 0.5 * (x_lo + x_hi);
        let world_cy = 0.5 * (y_lo + y_hi);
        let screen_center = rect.center() + self.pan;

        let to_screen = |wx: f64, wy: f64| -> Pos2 {
            Pos2::new(
                screen_center.x + ((wx - world_cx) * scale) as f32,
                screen_center.y - ((wy - world_cy) * scale) as f32,
            )
        };

        let sol = data.solutions.get(self.selected_solution).map(|(_, s)| s);

        // Compute dynamic range for active field component
        let (v_min, v_max) = if let (true, Some(s)) = (self.show_field, sol) {
            field_range(s, self.field_component)
        } else {
            (0.0, 1.0)
        };

        // 1. Field & Dielectric cell layers
        if self.show_field || self.show_dielectrics {
            let field_a = (self.field_opacity * 255.0).round() as u8;
            let diel_a = (self.dielectric_opacity * 255.0).round() as u8;
            for j in 0..ny {
                let sy0 = to_screen(0.0, grid.node_y(j + 1)).y;
                let sy1 = to_screen(0.0, grid.node_y(j)).y;
                if sy1 < rect.top() || sy0 > rect.bottom() {
                    continue;
                }
                for i in 0..nx {
                    let x0 = grid.node_x(i);
                    let x1 = grid.node_x(i + 1);
                    let rects_to_draw: [Option<Rect>; 2] = if mirror {
                        [
                            Some(Rect::from_min_max(
                                Pos2::new(to_screen(x0, 0.0).x, sy0),
                                Pos2::new(to_screen(x1, 0.0).x, sy1),
                            )),
                            Some(Rect::from_min_max(
                                Pos2::new(to_screen(-x1, 0.0).x, sy0),
                                Pos2::new(to_screen(-x0, 0.0).x, sy1),
                            )),
                        ]
                    } else {
                        [
                            Some(Rect::from_min_max(
                                Pos2::new(to_screen(x0, 0.0).x, sy0),
                                Pos2::new(to_screen(x1, 0.0).x, sy1),
                            )),
                            None,
                        ]
                    };

                    if self.show_field
                        && let Some(s) = sol
                    {
                        let val = sample_cell_field(s, i, j, self.field_component);
                        let t = ((val - v_min) / (v_max - v_min).max(1e-18)).clamp(0.0, 1.0);
                        let c = colormap(t, self.colormap, field_a);
                        for cr in rects_to_draw.into_iter().flatten() {
                            if cr.right() >= rect.left() && cr.left() <= rect.right() {
                                painter.rect_filled(cr, 0.0, c);
                            }
                        }
                    }

                    if self.show_dielectrics {
                        let er = data.discrete.cell_eps_r(i, j);
                        if er > 1.05 {
                            let c = dielectric_tint(er, diel_a);
                            for cr in rects_to_draw.into_iter().flatten() {
                                if cr.right() >= rect.left() && cr.left() <= rect.right() {
                                    painter.rect_filled(cr, 0.0, c);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Graded mesh lines
        if self.show_mesh {
            let a = (self.mesh_opacity * 255.0).round() as u8;
            let stroke = Stroke::new(0.75, Color32::from_rgba_unmultiplied(226, 232, 240, a));
            let top_y = to_screen(0.0, y_hi).y;
            let bot_y = to_screen(0.0, y_lo).y;
            let left_x = to_screen(x_lo, 0.0).x;
            let right_x = to_screen(x_hi, 0.0).x;

            for &x in grid.x_lines() {
                let sx = to_screen(x, 0.0).x;
                if sx >= rect.left() && sx <= rect.right() {
                    painter.line_segment([Pos2::new(sx, top_y), Pos2::new(sx, bot_y)], stroke);
                }
                if mirror && x > 0.0 {
                    let sx_m = to_screen(-x, 0.0).x;
                    if sx_m >= rect.left() && sx_m <= rect.right() {
                        painter
                            .line_segment([Pos2::new(sx_m, top_y), Pos2::new(sx_m, bot_y)], stroke);
                    }
                }
            }
            for &y in grid.y_lines() {
                let sy = to_screen(0.0, y).y;
                if sy >= rect.top() && sy <= rect.bottom() {
                    painter.line_segment([Pos2::new(left_x, sy), Pos2::new(right_x, sy)], stroke);
                }
            }
        }

        // 3. Conductors / Nets overlay
        if self.show_conductors {
            draw_conductors(&painter, rect, data.discrete, mirror, &to_screen);
        }

        // 4. E-Field quiver arrows
        if self.show_vectors
            && let Some(s) = sol
        {
            draw_e_vectors(&painter, rect, s, mirror, &to_screen);
        }

        // Axisymmetric symmetry line r = 0
        if mirror {
            let sx0 = to_screen(0.0, 0.0).x;
            painter.line_segment(
                [
                    Pos2::new(sx0, to_screen(0.0, y_hi).y),
                    Pos2::new(sx0, to_screen(0.0, y_lo).y),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(255, 255, 255, 110)),
            );
        }

        // Colorbar legend (top-right)
        if self.show_field && sol.is_some() {
            draw_colorbar(&painter, rect, v_min, v_max, self.colormap, self.field_component, coord);
        }

        // Hover probe sampling
        self.hover_probe = None;
        if let Some(pos) = response.hover_pos()
            && rect.contains(pos)
        {
            let raw_wx = world_cx + (pos.x - screen_center.x) as f64 / scale;
            let wy = world_cy + (screen_center.y - pos.y) as f64 / scale;
            let wx = if mirror { raw_wx.abs() } else { raw_wx };
            if wx >= grid.node_x(0) && wx <= grid.node_x(nx) && wy >= y_lo && wy <= y_hi {
                let i = grid
                    .x_lines()
                    .partition_point(|&x| x < wx)
                    .saturating_sub(1)
                    .min(nx - 1);
                let j = grid
                    .y_lines()
                    .partition_point(|&y| y < wy)
                    .saturating_sub(1)
                    .min(ny - 1);
                let (v, ex, ey) = if let Some(s) = sol {
                    (
                        s.voltage(i, j),
                        0.5 * (s.ex(i, j) + s.ex(i, j + 1)),
                        0.5 * (s.ey(i, j) + s.ey(i + 1, j)),
                    )
                } else {
                    (0.0, 0.0, 0.0)
                };
                self.hover_probe = Some(ProbeSample {
                    x_m: wx,
                    y_m: wy,
                    i,
                    j,
                    dx_m: grid.dx()[i],
                    dy_m: grid.dy()[j],
                    eps_r: data.discrete.cell_eps_r(i, j),
                    net_idx: data.discrete.node_net(i, j).map(|n| n.index()),
                    v,
                    ex,
                    ey,
                });
            }
        }
    }
}

fn draw_conductors(
    painter: &egui::Painter,
    clip: Rect,
    discrete: &DiscreteScene2d,
    mirror: bool,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let grid = discrete.grid();
    let nx = grid.nx();
    let ny = grid.ny();
    for j in 0..ny {
        let sy0 = to_screen(0.0, grid.node_y(j + 1)).y;
        let sy1 = to_screen(0.0, grid.node_y(j)).y;
        if sy1 < clip.top() || sy0 > clip.bottom() {
            continue;
        }
        for i in 0..nx {
            let n00 = discrete.node_net(i, j);
            let n10 = discrete.node_net(i + 1, j);
            let n01 = discrete.node_net(i, j + 1);
            let n11 = discrete.node_net(i + 1, j + 1);
            // Highlight cells where all 4 corners belong to the same conductor net
            if let Some(net) = n00
                && n10 == Some(net)
                && n01 == Some(net)
                && n11 == Some(net)
            {
                let c = net_color(net.index());
                let x0 = grid.node_x(i);
                let x1 = grid.node_x(i + 1);
                let r1 = Rect::from_min_max(
                    Pos2::new(to_screen(x0, 0.0).x, sy0),
                    Pos2::new(to_screen(x1, 0.0).x, sy1),
                );
                painter.rect_filled(r1, 0.0, c);
                if mirror {
                    let r2 = Rect::from_min_max(
                        Pos2::new(to_screen(-x1, 0.0).x, sy0),
                        Pos2::new(to_screen(-x0, 0.0).x, sy1),
                    );
                    painter.rect_filled(r2, 0.0, c);
                }
            }
        }
    }

    // Also draw thin segment conductors (where a horizontal or vertical edge shares a net)
    for net_idx in 0..discrete.num_nets() {
        let net_id = electrostatic_2d::NetId(net_idx as u32);
        let stroke = Stroke::new(2.0, net_color(net_idx));
        for &(i, j) in discrete.net_nodes(net_id) {
            if i < nx && discrete.node_net(i + 1, j) == Some(net_id) {
                let p0 = to_screen(grid.node_x(i), grid.node_y(j));
                let p1 = to_screen(grid.node_x(i + 1), grid.node_y(j));
                painter.line_segment([p0, p1], stroke);
                if mirror {
                    let m0 = to_screen(-grid.node_x(i), grid.node_y(j));
                    let m1 = to_screen(-grid.node_x(i + 1), grid.node_y(j));
                    painter.line_segment([m0, m1], stroke);
                }
            }
        }
    }
}

fn draw_e_vectors(
    painter: &egui::Painter,
    clip: Rect,
    sol: &Solution2d,
    mirror: bool,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let grid = sol.grid();
    let nx = grid.nx();
    let ny = grid.ny();
    let step_x = (nx / 18).max(1);
    let step_y = (ny / 18).max(1);

    let mut max_e = 0.0_f64;
    for j in (0..ny).step_by(step_y) {
        for i in (0..nx).step_by(step_x) {
            let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
            let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
            max_e = max_e.max(ex.hypot(ey));
        }
    }
    if max_e <= 1e-12 {
        return;
    }

    let stroke = Stroke::new(1.1, Color32::from_rgba_unmultiplied(255, 255, 255, 190));
    for j in (0..ny).step_by(step_y) {
        for i in (0..nx).step_by(step_x) {
            let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
            let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
            let mag = ex.hypot(ey);
            if mag < 1e-3 * max_e {
                continue;
            }
            let len = (14.0 * (mag / max_e).sqrt() as f32).clamp(4.0, 16.0);
            let ux = (ex / mag) as f32;
            let uy = -(ey / mag) as f32; // screen y is flipped
            let [cx, cy] = grid.cell_center(i, j);

            for (sx_sign, x_val) in if mirror {
                vec![(1.0_f32, cx), (-1.0_f32, -cx)]
            } else {
                vec![(1.0_f32, cx)]
            } {
                let p0 = to_screen(x_val, cy);
                if !clip.contains(p0) {
                    continue;
                }
                let dir = Vec2::new(ux * sx_sign, uy);
                let p1 = p0 + dir * len;
                painter.line_segment([p0, p1], stroke);
            }
        }
    }
}

fn draw_colorbar(
    painter: &egui::Painter,
    rect: Rect,
    v_min: f64,
    v_max: f64,
    cmap: Colormap2d,
    comp: FieldComponent2d,
    coord: CoordSystem2d,
) {
    let bar_w = 14.0;
    let bar_h = 120.0;
    let bar_rect = Rect::from_min_size(
        Pos2::new(rect.right() - bar_w - 68.0, rect.top() + 26.0),
        Vec2::new(bar_w, bar_h),
    );
    let steps = 24;
    for s in 0..steps {
        let t0 = s as f64 / steps as f64;
        let t1 = (s + 1) as f64 / steps as f64;
        let y0 = bar_rect.bottom() - (t1 as f32) * bar_h;
        let y1 = bar_rect.bottom() - (t0 as f32) * bar_h;
        let r = Rect::from_min_max(Pos2::new(bar_rect.left(), y0), Pos2::new(bar_rect.right(), y1));
        painter.rect_filled(r, 0.0, colormap(0.5 * (t0 + t1), cmap, 255));
    }
    painter.rect_stroke(
        bar_rect,
        0.0,
        Stroke::new(1.0, Color32::from_gray(200)),
        StrokeKind::Outside,
    );
    let font = FontId::monospace(10.0);
    painter.text(
        Pos2::new(bar_rect.left(), bar_rect.top() - 4.0),
        Align2::LEFT_BOTTOM,
        comp.label(coord),
        font.clone(),
        Color32::WHITE,
    );
    let fmt_val = |v: f64| {
        if v.abs() >= 1e4 || (v != 0.0 && v.abs() < 1e-2) {
            format!("{v:.2e}")
        } else {
            format!("{v:.3}")
        }
    };
    painter.text(
        Pos2::new(bar_rect.right() + 5.0, bar_rect.top()),
        Align2::LEFT_TOP,
        fmt_val(v_max),
        font.clone(),
        Color32::WHITE,
    );
    painter.text(
        Pos2::new(bar_rect.right() + 5.0, bar_rect.bottom()),
        Align2::LEFT_BOTTOM,
        fmt_val(v_min),
        font,
        Color32::WHITE,
    );
}

fn sample_cell_field(sol: &Solution2d, i: usize, j: usize, comp: FieldComponent2d) -> f64 {
    match comp {
        FieldComponent2d::Voltage => {
            0.25 * (sol.voltage(i, j)
                + sol.voltage(i + 1, j)
                + sol.voltage(i, j + 1)
                + sol.voltage(i + 1, j + 1))
        }
        FieldComponent2d::EMag => {
            let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
            let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
            ex.hypot(ey)
        }
        FieldComponent2d::Log10EMag => {
            let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
            let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
            ex.hypot(ey).max(1.0).log10()
        }
        FieldComponent2d::Ex => 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1)),
        FieldComponent2d::Ey => 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j)),
    }
}

fn field_range(sol: &Solution2d, comp: FieldComponent2d) -> (f64, f64) {
    let grid = sol.grid();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for j in 0..grid.ny() {
        for i in 0..grid.nx() {
            let v = sample_cell_field(sol, i, j, comp);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() < 1e-12 {
        (0.0, 1.0)
    } else {
        (lo, hi)
    }
}

fn net_color(idx: usize) -> Color32 {
    const PALETTE: [Color32; 6] = [
        Color32::from_rgb(148, 163, 184), // net 0 (typically gnd): slate
        Color32::from_rgb(245, 158, 11),  // net 1 (sig / via / sig_p): amber/copper
        Color32::from_rgb(56, 189, 248),  // net 2 (sig_n): sky blue
        Color32::from_rgb(168, 85, 247),  // net 3: purple
        Color32::from_rgb(34, 197, 94),   // net 4: green
        Color32::from_rgb(244, 63, 94),   // net 5: rose
    ];
    PALETTE[idx % PALETTE.len()]
}

fn dielectric_tint(er: f64, alpha: u8) -> Color32 {
    let t = ((er - 1.0) / 8.0).clamp(0.0, 1.0) as f32;
    let r = (40.0 + 30.0 * (1.0 - t)) as u8;
    let g = (140.0 + 70.0 * t) as u8;
    let b = (70.0 + 50.0 * (1.0 - t)) as u8;
    Color32::from_rgba_unmultiplied(r, g, b, alpha)
}

fn colormap(t: f64, cmap: Colormap2d, alpha: u8) -> Color32 {
    let t = t.clamp(0.0, 1.0) as f32;
    let (r, g, b) = match cmap {
        Colormap2d::Coolwarm => (
            (255.0 * (1.5 * t - 0.25).clamp(0.0, 1.0)) as u8,
            (255.0 * (1.0 - (2.0 * t - 1.0).abs()).clamp(0.0, 1.0)) as u8,
            (255.0 * (1.25 - 1.5 * t).clamp(0.0, 1.0)) as u8,
        ),
        Colormap2d::Inferno => (
            (255.0 * t.powf(0.55)) as u8,
            (255.0 * (t * t)) as u8,
            (255.0 * (0.65 * (1.0 - t) * t * 4.0).clamp(0.0, 1.0)) as u8,
        ),
    };
    Color32::from_rgba_unmultiplied(r, g, b, alpha)
}
