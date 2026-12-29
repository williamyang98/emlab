//! Layered, theme-aware pan/zoom 2D electrostatic viewport & inspector for the `Workbench` tab,
//! mirroring `visualiser_ui::SceneViewport`'s Photoshop-style layer stack and `ViewportPalette`.

use egui::{Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use electrostatic_2d::{
    ContinuousScene2d, CoordSystem2d, CsgOp2d, DiscreteScene2d, Shape2d, Solution2d,
};
use visualiser_ui::ui::{self, Palette, ViewportPalette, icon_text, icons};

use crate::Workbench2dData;

/// Field quantity plotted in the `Voltage / Electric Scalar` layer.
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

    /// Whether this quantity is signed around `0` (used for symmetric zero-transparency).
    const fn is_signed(self) -> bool {
        matches!(self, Self::Voltage | Self::Ex | Self::Ey)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Colormap2d {
    Coolwarm,
    Inferno,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DielectricColorMode {
    Material,
    Permittivity,
}

/// One composable layer in the 2D Workbench viewport (rendered bottom-to-top in painter's order,
/// listed top-to-bottom in the left `Layers` dock).
enum Layer2d {
    AnalyticalGeometry {
        visible: bool,
        opacity: f32,
        show_dielectrics: bool,
        show_conductors: bool,
        show_outlines: bool,
        show_labels: bool,
    },
    MeshedGeometry {
        visible: bool,
        opacity: f32,
        show_dielectric_cells: bool,
        dielectric_color_mode: DielectricColorMode,
        show_conductor_cells: bool,
    },
    Mesh {
        visible: bool,
        opacity: f32,
        line_width: f32,
    },
    ScalarField {
        visible: bool,
        opacity: f32,
        component: FieldComponent2d,
        colormap: Colormap2d,
        xray_transparent_zero: bool,
    },
    VectorField {
        visible: bool,
        opacity: f32,
        density: usize,
        arrow_scale: f32,
        color_by_magnitude: bool,
    },
}

impl Layer2d {
    const fn name(&self) -> &'static str {
        match self {
            Self::AnalyticalGeometry { .. } => "Analytical Geometry",
            Self::MeshedGeometry { .. } => "Meshed Geometry",
            Self::Mesh { .. } => "Mesh",
            Self::ScalarField { .. } => "Voltage / Electric Scalar",
            Self::VectorField { .. } => "Electric Field Vectors",
        }
    }

    const fn visible(&self) -> bool {
        match *self {
            Self::AnalyticalGeometry { visible, .. }
            | Self::MeshedGeometry { visible, .. }
            | Self::Mesh { visible, .. }
            | Self::ScalarField { visible, .. }
            | Self::VectorField { visible, .. } => visible,
        }
    }

    fn set_visible(&mut self, v: bool) {
        match self {
            Self::AnalyticalGeometry { visible, .. }
            | Self::MeshedGeometry { visible, .. }
            | Self::Mesh { visible, .. }
            | Self::ScalarField { visible, .. }
            | Self::VectorField { visible, .. } => *visible = v,
        }
    }

    const fn opacity(&self) -> f32 {
        match *self {
            Self::AnalyticalGeometry { opacity, .. }
            | Self::MeshedGeometry { opacity, .. }
            | Self::Mesh { opacity, .. }
            | Self::ScalarField { opacity, .. }
            | Self::VectorField { opacity, .. } => opacity,
        }
    }

    fn set_opacity(&mut self, a: f32) {
        let a = a.clamp(0.0, 1.0);
        match self {
            Self::AnalyticalGeometry { opacity, .. }
            | Self::MeshedGeometry { opacity, .. }
            | Self::Mesh { opacity, .. }
            | Self::ScalarField { opacity, .. }
            | Self::VectorField { opacity, .. } => *opacity = a,
        }
    }
}

const DOCK_MIN_WIDTH: f32 = 220.0;
const CANVAS_MIN_WIDTH: f32 = 240.0;

/// Interactive 2D Workbench viewport with pan/zoom camera, theme-aware rendering, reorderable
/// Photoshop-style 5-layer stack, and Inspector dock.
pub struct Viewport2d {
    // Camera state
    zoom: f32,
    pan: Vec2,
    mirror_cylindrical: bool,
    show_axis_indicator: bool,

    // Shared excitation selection (e.g. Differential vs Common)
    selected_solution: usize,

    // Ordered bottom-to-top render layers
    layers: Vec<Layer2d>,
    selected_layer_idx: usize,

    // Last hovered sample for right-dock Inspector
    hover_probe: Option<ProbeSample>,
    /// See [`Self::mark_heights`].
    marked_y_m: Option<[f64; 2]>,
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
        // Default stack (bottom -> top), matching 3D visualiser conventions:
        // 0. Analytical Geometry (ON)
        // 1. Meshed Geometry (OFF by default; rasterised dielectric + copper cells)
        // 2. Mesh (ON; graded mesh gridlines)
        // 3. Voltage / Electric Scalar (ON; Transparent zero enabled)
        // 4. Electric Field Vectors (ON)
        let layers = vec![
            Layer2d::AnalyticalGeometry {
                visible: true,
                opacity: 0.85,
                show_dielectrics: true,
                show_conductors: true,
                show_outlines: true,
                show_labels: false,
            },
            Layer2d::MeshedGeometry {
                visible: false,
                opacity: 0.85,
                show_dielectric_cells: true,
                dielectric_color_mode: DielectricColorMode::Material,
                show_conductor_cells: true,
            },
            Layer2d::Mesh {
                visible: true,
                opacity: 0.65,
                line_width: 0.75,
            },
            Layer2d::ScalarField {
                visible: true,
                opacity: 0.80,
                component: FieldComponent2d::Voltage,
                colormap: Colormap2d::Coolwarm,
                xray_transparent_zero: true,
            },
            Layer2d::VectorField {
                visible: true,
                opacity: 0.80,
                density: 18,
                arrow_scale: 1.0,
                color_by_magnitude: false,
            },
        ];
        Self {
            zoom: 1.0,
            pan: Vec2::ZERO,
            mirror_cylindrical: true,
            show_axis_indicator: true,
            selected_solution: 0,
            selected_layer_idx: 3, // Scalar field selected initially
            layers,
            hover_probe: None,
            marked_y_m: None,
        }
    }
}

impl Viewport2d {
    pub fn reset_camera(&mut self) {
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
    }

    /// Marks everything between two heights of the scene (metres), which can be infinite.
    pub fn mark_heights(&mut self, y_m: Option<[f64; 2]>) {
        self.marked_y_m = y_m;
    }

    /// What [`Self::mark_heights`] has marked.
    pub fn marked_heights(&self) -> Option<[f64; 2]> {
        self.marked_y_m
    }

    /// The layers, canvas and inspector of `data`, side by side.
    pub fn ui(&mut self, ui: &mut egui::Ui, data: Option<Workbench2dData<'_>>, is_running: bool) {
        self.ui_with_header(ui, data, is_running, |_| ());
    }

    /// [`Self::ui`] with `add_header` right above the canvas, for what chooses the scene in it. Use
    /// [`ui::page_tabs`] or [`ui::title_bar`], as the column has no padding. It also shows without `data`.
    pub fn ui_with_header(
        &mut self,
        ui: &mut egui::Ui,
        data: Option<Workbench2dData<'_>>,
        is_running: bool,
        add_header: impl FnOnce(&mut egui::Ui),
    ) {
        self.ui_with_panels(ui, data, is_running, add_header, |_| ());
    }

    /// [`Self::ui_with_header`] with the panels of `add_details` at the top of the right column, for what is selected
    /// in the header. They only show with `data`.
    pub fn ui_with_panels(
        &mut self,
        ui: &mut egui::Ui,
        data: Option<Workbench2dData<'_>>,
        is_running: bool,
        add_header: impl FnOnce(&mut egui::Ui),
        add_details: impl FnOnce(&mut egui::Ui),
    ) {
        let Some(data) = data else {
            ui::main_area(ui, |ui| {
                add_header(ui);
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

        // Left dock: Photoshop-style Layers & Camera
        ui::Split::left("workbench_2d_layers")
            .default_size(280.0)
            .min_size(DOCK_MIN_WIDTH)
            .leave(CANVAS_MIN_WIDTH + DOCK_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "workbench_2d_layers", |ui| {
                    self.layers_dock_ui(ui, &data, coord);
                });
            });

        // Right dock: Probe & Scene Inspector
        ui::Split::right("workbench_2d_inspector")
            .default_size(280.0)
            .min_size(DOCK_MIN_WIDTH)
            .leave(CANVAS_MIN_WIDTH)
            .show(ui, |ui| {
                ui::panel_stack(ui, "workbench_2d_inspector", |ui| {
                    add_details(ui);
                    self.inspector_dock_ui(ui, &data, coord);
                });
            });

        // Central interactive 2D canvas
        ui::main_area(ui, |ui| {
            add_header(ui);
            self.canvas_ui(ui, &data, coord);
        });
    }

    fn layers_dock_ui(
        &mut self,
        ui: &mut egui::Ui,
        data: &Workbench2dData<'_>,
        coord: CoordSystem2d,
    ) {
        ui::panel(ui, "Layers", |ui| {
            ui.weak("Top to bottom");
            let n_layers = self.layers.len();
            if self.selected_layer_idx >= n_layers {
                self.selected_layer_idx = n_layers.saturating_sub(1);
            }

            let mut move_up: Option<usize> = None;
            let mut move_down: Option<usize> = None;

            // Photoshop convention: top-most composited layer (last index) shown at the top.
            for idx in (0..n_layers).rev() {
                let is_selected = self.selected_layer_idx == idx;
                let name = self.layers[idx].name();
                ui::list_row(ui, is_selected)
                    .show(ui, |ui| {
                        egui::Sides::new().shrink_left().truncate().show(
                            ui,
                            |ui| {
                                let mut vis = self.layers[idx].visible();
                                if ui::checkbox(ui, &mut vis, "").accessible_name(format!("Show {name}")).changed() {
                                    self.layers[idx].set_visible(vis);
                                }
                                if ui
                                    .add(egui::Button::selectable(is_selected, name).truncate())
                                    .clicked()
                                {
                                    self.selected_layer_idx = idx;
                                }
                            },
                            |ui| {
                                if ui
                                    .add_enabled(
                                        idx > 0,
                                        ui::icon_button(icons::ICON_ARROW_DOWNWARD),
                                    )
                                    .accessible_name(format!("Move {name} down"))
                                    .on_hover_text("Move layer down")
                                    .clicked()
                                {
                                    move_down = Some(idx);
                                }
                                if ui
                                    .add_enabled(
                                        idx + 1 < n_layers,
                                        ui::icon_button(icons::ICON_ARROW_UPWARD),
                                    )
                                    .accessible_name(format!("Move {name} up"))
                                    .on_hover_text("Move layer up")
                                    .clicked()
                                {
                                    move_up = Some(idx);
                                }
                            },
                        );

                        // Compact per-layer opacity slider (AccentSlider stays visible on selection)
                        let mut op = self.layers[idx].opacity();
                        ui.horizontal(|ui| {
                            ui.weak("α");
                            if ui
                                .add(
                                    ui::slider(&mut op, 0.0..=1.0)
                                        .show_value(false)
                                        .clamping(egui::SliderClamping::Always),
                                )
                                .accessible_name(format!("Opacity of {name}"))
                                .changed()
                            {
                                self.layers[idx].set_opacity(op);
                            }
                            ui.label(format!("{:.0}%", op * 100.0));
                        });
                    });
                ui.add_space(2.0);
            }

            if let Some(idx) = move_up
                && idx + 1 < n_layers
            {
                self.layers.swap(idx, idx + 1);
                if self.selected_layer_idx == idx {
                    self.selected_layer_idx = idx + 1;
                } else if self.selected_layer_idx == idx + 1 {
                    self.selected_layer_idx = idx;
                }
            }
            if let Some(idx) = move_down
                && idx > 0
            {
                self.layers.swap(idx, idx - 1);
                if self.selected_layer_idx == idx {
                    self.selected_layer_idx = idx - 1;
                } else if self.selected_layer_idx == idx - 1 {
                    self.selected_layer_idx = idx;
                }
            }
        });

        // Selected Layer Controls (matching SceneViewport::layers_ui)
        if let Some(layer) = self.layers.get_mut(self.selected_layer_idx) {
            let title = format!("{} Controls", layer.name());
            ui::panel(ui, &title, |ui| match layer {
                Layer2d::AnalyticalGeometry {
                    show_dielectrics,
                    show_conductors,
                    show_outlines,
                    show_labels,
                    ..
                } => {
                    if data.scene.is_none() {
                        ui.weak("No analytical ContinuousScene2d attached.");
                    } else {
                        ui.weak("Exact declared shapes in metres before meshing.");
                    }
                    ui::checkbox(ui, show_dielectrics, "Dielectrics");
                    ui::checkbox(ui, show_conductors, "Conductors / Nets");
                    ui::checkbox(ui, show_outlines, "Shape outlines");
                    ui::checkbox(ui, show_labels, "Shape labels");
                }
                Layer2d::MeshedGeometry {
                    show_dielectric_cells,
                    dielectric_color_mode,
                    show_conductor_cells,
                    ..
                } => {
                    ui.weak("Rasterised dielectric and copper cells on the graded grid.");
                    ui::checkbox(ui, show_dielectric_cells, "Dielectrics");
                    if *show_dielectric_cells {
                        ui.horizontal(|ui| {
                            ui.label("Color");
                            ui.selectable_value(
                                dielectric_color_mode,
                                DielectricColorMode::Material,
                                "Material",
                            );
                            ui.selectable_value(
                                dielectric_color_mode,
                                DielectricColorMode::Permittivity,
                                "ε_r tint",
                            );
                        });
                    }
                    ui::checkbox(ui, show_conductor_cells, "Copper / Conductors");
                }
                Layer2d::Mesh { line_width, .. } => {
                    ui.weak("Graded finite-volume mesh gridlines.");
                    ui.add(
                        ui::slider(line_width, 0.4..=2.0)
                            .text("Line width")
                            .fixed_decimals(2),
                    );
                }
                Layer2d::ScalarField {
                    component,
                    colormap,
                    xray_transparent_zero,
                    ..
                } => {
                    egui::Grid::new("wb2d:scalar_ctrl")
                        .num_columns(2)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            if data.solutions.len() > 1 {
                                let label = ui.label("Excitation").id;
                                egui::ComboBox::from_id_salt("wb2d:exc")
                                    .selected_text(&data.solutions[self.selected_solution].0)
                                    .show_ui(ui, |ui| {
                                        for (idx, (label, _)) in data.solutions.iter().enumerate() {
                                            ui.selectable_value(
                                                &mut self.selected_solution,
                                                idx,
                                                label,
                                            );
                                        }
                                    })
                                    .response
                                    .labelled_by(label);
                                ui.end_row();
                            }

                            let label = ui.label("Quantity").id;
                            egui::ComboBox::from_id_salt("wb2d:comp")
                                .selected_text(component.label(coord))
                                .show_ui(ui, |ui| {
                                    for c in FieldComponent2d::ALL {
                                        ui.selectable_value(component, c, c.label(coord));
                                    }
                                })
                                .response
                                .labelled_by(label);
                            ui.end_row();

                            ui.label("Colormap");
                            ui.horizontal(|ui| {
                                ui.selectable_value(colormap, Colormap2d::Coolwarm, "Coolwarm");
                                ui.selectable_value(colormap, Colormap2d::Inferno, "Inferno");
                            });
                            ui.end_row();

                            ui.label("X-Ray");
                            ui::checkbox(ui, xray_transparent_zero, "Transparent zero")
                                .on_hover_text(
                                    "Fade near-zero field regions to transparent so underlying geometry & mesh stay visible",
                                );
                            ui.end_row();
                        });
                }
                Layer2d::VectorField {
                    density,
                    arrow_scale,
                    color_by_magnitude,
                    ..
                } => {
                    egui::Grid::new("wb2d:vec_ctrl")
                        .num_columns(2)
                        .spacing([6.0, 4.0])
                        .show(ui, |ui| {
                            if data.solutions.len() > 1 {
                                let label = ui.label("Excitation").id;
                                egui::ComboBox::from_id_salt("wb2d:vec_exc")
                                    .selected_text(&data.solutions[self.selected_solution].0)
                                    .show_ui(ui, |ui| {
                                        for (idx, (label, _)) in data.solutions.iter().enumerate() {
                                            ui.selectable_value(
                                                &mut self.selected_solution,
                                                idx,
                                                label,
                                            );
                                        }
                                    })
                                    .response
                                    .labelled_by(label);
                                ui.end_row();
                            }

                            let label = ui.label("Density").id;
                            ui.add(ui::slider(density, 8..=36)).labelled_by(label);
                            ui.end_row();

                            let label = ui.label("Scale").id;
                            ui.add(ui::slider(arrow_scale, 0.4..=2.2).fixed_decimals(2)).labelled_by(label);
                            ui.end_row();

                            ui.label("Color");
                            ui::checkbox(ui, color_by_magnitude, "Color by |E|");
                            ui.end_row();
                        });
                }
            });
        }

        ui::panel(ui, "Camera", |ui| {
            ui.horizontal(|ui| {
                if ui
                    .small_button(icon_text(icons::ICON_FIT_SCREEN, "Fit"))
                    .on_hover_text("Frame the whole 2D cross-section")
                    .clicked()
                {
                    self.reset_camera();
                }
                ui.label(format!("{:.0}%", self.zoom * 100.0));
            });
            ui::checkbox(ui, &mut self.show_axis_indicator, "Axis indicator");
            if coord == CoordSystem2d::Cylindrical {
                ui::checkbox(ui, &mut self.mirror_cylindrical, "Mirror axisymmetric (r = 0)");
            }
            ui.weak("Drag: pan  ·  Scroll: zoom  ·  Double-click: fit");
        });
    }

    fn inspector_dock_ui(
        &self,
        ui: &mut egui::Ui,
        data: &Workbench2dData<'_>,
        coord: CoordSystem2d,
    ) {
        ui::panel(ui, "Cursor Probe", |ui| {
            if let Some(p) = self.hover_probe {
                let (ax, ay) = match coord {
                    CoordSystem2d::Cartesian => ("x", "y"),
                    CoordSystem2d::Cylindrical => ("r", "z"),
                };
                egui::Grid::new("wb2d_probe")
                    .num_columns(2)
                    .striped(true)
                    .spacing([10.0, 3.0])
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
                        ui.label(egui::RichText::new(format!("{:.4} V", p.v)).strong());
                        ui.end_row();
                        ui.label("|E|");
                        ui.label(format!("{:.2} kV/m", p.ex.hypot(p.ey) * 1e-3));
                        ui.end_row();
                        ui.label(format!("E_{ax} / E_{ay}"));
                        ui.label(format!("{:.1} / {:.1} kV/m", p.ex * 1e-3, p.ey * 1e-3));
                        ui.end_row();
                    });
            } else {
                ui.weak("Hover over the 2D canvas to sample fields.");
            }
        });

        ui::panel(ui, "Conductor Nets", |ui| {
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
                .spacing([8.0, 3.0])
                .show(ui, |ui| {
                    ui.strong("Net");
                    ui.strong("Nodes");
                    ui.strong(format!("Q ({q_unit})"));
                    ui.end_row();
                    for (id, name, count) in &data.report.net_node_counts {
                        ui.horizontal(|ui| {
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                            ui.painter()
                                .rect_filled(r, 2.0, ui::legible(ui, net_color(id.index())));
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
        });

        ui::panel(ui, "Mesh", |ui| {
            egui::Grid::new("wb2d_mesh_info")
                .num_columns(2)
                .striped(true)
                .spacing([10.0, 3.0])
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

        let pal = Palette::of_ui(ui);
        let vp = ViewportPalette::of_ui(ui);
        let dark_mode = ui.visuals().dark_mode;

        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, vp.canvas());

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

        ui::describe_view(ui, &response, "Cross-section", || {
            let size = format!("{:.3} × {:.3} mm, with {nx} × {ny} cells", world_w * 1e3, world_h * 1e3);
            let solved = match data.solutions.get(self.selected_solution) {
                Some((name, _)) => format!("Solved for {name}"),
                None => "Not solved yet".to_owned(),
            };
            let layers = self.layers.iter().rev().filter(|layer| layer.visible() && layer.opacity() > 1e-3);
            let layers = layers.map(|layer| match (layer, sol) {
                (Layer2d::ScalarField { component, .. }, Some(solution)) => {
                    let (low, high) = field_range(solution, *component);
                    format!("{} from {low:.4} to {high:.4}", component.label(coord))
                }
                _ => layer.name().to_owned(),
            });
            format!("{size}. {solved}. Layers: {}", layers.collect::<Vec<_>>().join(", "))
        });

        // Track active scalar field info for the colorbar HUD
        let mut colorbar_info: Option<(f64, f64, Colormap2d, FieldComponent2d)> = None;

        // Render visible layers in painter's order (bottom -> top)
        for layer in &self.layers {
            if !layer.visible() || layer.opacity() <= 1e-3 {
                continue;
            }
            match *layer {
                Layer2d::AnalyticalGeometry {
                    opacity,
                    show_dielectrics,
                    show_conductors,
                    show_outlines,
                    show_labels,
                    ..
                } => {
                    if let Some(scene) = data.scene {
                        draw_analytical_geometry(
                            &painter,
                            rect,
                            scene,
                            opacity,
                            show_dielectrics,
                            show_conductors,
                            show_outlines,
                            show_labels,
                            mirror,
                            scale,
                            dark_mode,
                            vp,
                            &to_screen,
                        );
                    }
                }
                Layer2d::MeshedGeometry {
                    opacity,
                    show_dielectric_cells,
                    dielectric_color_mode,
                    show_conductor_cells,
                    ..
                } => {
                    draw_meshed_geometry(
                        &painter,
                        rect,
                        data.scene,
                        data.discrete,
                        opacity,
                        show_dielectric_cells,
                        dielectric_color_mode,
                        show_conductor_cells,
                        mirror,
                        dark_mode,
                        &to_screen,
                    );
                }
                Layer2d::Mesh {
                    opacity,
                    line_width,
                    ..
                } => {
                    draw_mesh_gridlines(
                        &painter,
                        rect,
                        data.discrete,
                        opacity,
                        line_width,
                        mirror,
                        vp,
                        &to_screen,
                    );
                }
                Layer2d::ScalarField {
                    opacity,
                    component,
                    colormap: cmap,
                    xray_transparent_zero,
                    ..
                } => {
                    if let Some(s) = sol {
                        let (v_min, v_max) = field_range(s, component);
                        draw_scalar_field(
                            &painter,
                            rect,
                            s,
                            component,
                            cmap,
                            opacity,
                            xray_transparent_zero,
                            v_min,
                            v_max,
                            mirror,
                            &to_screen,
                        );
                        colorbar_info = Some((v_min, v_max, cmap, component));
                    }
                }
                Layer2d::VectorField {
                    opacity,
                    density,
                    arrow_scale,
                    color_by_magnitude,
                    ..
                } => {
                    if let Some(s) = sol {
                        draw_e_vectors(
                            &painter,
                            rect,
                            s,
                            opacity,
                            density,
                            arrow_scale,
                            color_by_magnitude,
                            mirror,
                            vp,
                            &to_screen,
                        );
                    }
                }
            }
        }

        // Axisymmetric symmetry line r = 0
        if mirror {
            let sx0 = to_screen(0.0, 0.0).x;
            painter.line_segment(
                [
                    Pos2::new(sx0, to_screen(0.0, y_hi).y),
                    Pos2::new(sx0, to_screen(0.0, y_lo).y),
                ],
                Stroke::new(1.0, ui::with_alpha(vp.axis_y, 140)),
            );
        }

        if let Some([low, high]) = self.marked_y_m {
            let [top, bottom] = [high, low].map(|y| to_screen(0.0, y.clamp(y_lo, y_hi)).y);
            let xs = to_screen(x_lo, 0.0).x..=to_screen(x_hi, 0.0).x;
            let band = Rect::from_x_y_ranges(xs.clone(), top..=bottom);
            // Dims the rest, as a tint would change the colours of the field
            for rest in [to_screen(0.0, y_hi).y..=top, bottom..=to_screen(0.0, y_lo).y] {
                painter.rect_filled(Rect::from_x_y_ranges(xs.clone(), rest), 0.0, ui::with_alpha(vp.canvas(), 150));
            }
            painter.rect_stroke(band, 0.0, Stroke::new(1.5, vp.highlight), StrokeKind::Outside);
        }

        // Colorbar HUD plate (top-right, theme-aware)
        if let Some((v_min, v_max, cmap, comp)) = colorbar_info {
            draw_colorbar(&painter, rect, v_min, v_max, cmap, comp, coord, vp);
        }

        // Screen-anchored 2D axis indicator (bottom-left, matching 3D visualiser triad)
        if self.show_axis_indicator {
            draw_axis_indicator(&painter, rect, coord, vp);
        }

        // 1 px viewport border matching SceneViewport::render_canvas
        painter.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0, pal.border_strong),
            StrokeKind::Inside,
        );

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

// =============================================================================
// Layer 1: Analytical Geometry (exact ContinuousScene2d shapes)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn draw_analytical_geometry(
    painter: &egui::Painter,
    clip: Rect,
    scene: &ContinuousScene2d,
    opacity: f32,
    show_dielectrics: bool,
    show_conductors: bool,
    show_outlines: bool,
    show_labels: bool,
    mirror: bool,
    scale: f64,
    dark_mode: bool,
    vp: &ViewportPalette,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let outline_alpha = (opacity * 220.0).round().clamp(0.0, 255.0) as u8;
    let label_font = FontId::proportional(10.0);

    for (shape_id, op) in scene.shapes() {
        let (fill, stroke_col, is_visible) = match op {
            CsgOp2d::AddDielectric { material, .. } => {
                if !show_dielectrics {
                    continue;
                }
                let Some(mat) = scene.material(*material) else {
                    continue;
                };
                if !mat.visual.visible {
                    continue;
                }
                let [r, g, b, a] = mat.visual.color;
                let alpha = (a * opacity * 255.0).round().clamp(0.0, 255.0) as u8;
                let base = Color32::from_rgba_unmultiplied(
                    (r.clamp(0.0, 1.0) * 255.0) as u8,
                    (g.clamp(0.0, 1.0) * 255.0) as u8,
                    (b.clamp(0.0, 1.0) * 255.0) as u8,
                    alpha,
                );
                let stroke = Color32::from_rgba_unmultiplied(
                    (r.clamp(0.0, 1.0) * 255.0) as u8,
                    (g.clamp(0.0, 1.0) * 255.0) as u8,
                    (b.clamp(0.0, 1.0) * 255.0) as u8,
                    outline_alpha,
                );
                (base, stroke, true)
            }
            CsgOp2d::AddConductor { net, .. } => {
                if !show_conductors {
                    continue;
                }
                let c = net_color(net.index());
                let c = if dark_mode {
                    c
                } else {
                    c.lerp_to_gamma(Color32::BLACK, 0.15)
                };
                let fill = ui::with_alpha(c, (opacity * 235.0).round().clamp(0.0, 255.0) as u8);
                let stroke = ui::with_alpha(c, outline_alpha);
                (fill, stroke, true)
            }
            CsgOp2d::Remove { .. } => {
                // Carve visual using background canvas colour
                let bg = vp.canvas();
                let fill = ui::with_alpha(bg, (opacity * 240.0).round().clamp(0.0, 255.0) as u8);
                (fill, ui::with_alpha(vp.guide, outline_alpha), true)
            }
        };

        if !is_visible {
            continue;
        }

        let outline = if show_outlines {
            Stroke::new(1.1, stroke_col)
        } else {
            Stroke::NONE
        };

        let signs: &[f64] = if mirror { &[1.0, -1.0] } else { &[1.0] };
        for &sx in signs {
            paint_shape_2d(
                painter,
                clip,
                op.shape(),
                sx,
                scale,
                fill,
                outline,
                to_screen,
            );
        }

        if show_labels
            && let Some(lbl) = scene.label_of(shape_id)
        {
            let [cx, cy] = op.shape().aabb().center();
            let pos = to_screen(cx, cy);
            if clip.contains(pos) {
                painter.text(pos, Align2::CENTER_CENTER, lbl, label_font.clone(), vp.text);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_shape_2d(
    painter: &egui::Painter,
    clip: Rect,
    shape: &Shape2d,
    x_sign: f64,
    scale: f64,
    fill: Color32,
    outline: Stroke,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    match shape {
        Shape2d::Rect { min, max } => {
            let p0 = to_screen(x_sign * min[0], max[1]);
            let p1 = to_screen(x_sign * max[0], min[1]);
            let r = Rect::from_two_pos(p0, p1);
            if r.intersects(clip) {
                painter.rect_filled(r, 0.0, fill);
                if outline.width > 0.0 {
                    painter.rect_stroke(r, 0.0, outline, StrokeKind::Inside);
                }
            }
        }
        Shape2d::Circle { center, radius } => {
            let c = to_screen(x_sign * center[0], center[1]);
            let r_px = (*radius * scale) as f32;
            if r_px > 0.5 {
                painter.circle(c, r_px, fill, outline);
            }
        }
        Shape2d::Polygon { vertices } => {
            if vertices.len() >= 3 {
                let mut pts: Vec<Pos2> = vertices
                    .iter()
                    .map(|&[x, y]| to_screen(x_sign * x, y))
                    .collect();
                if x_sign < 0.0 {
                    pts.reverse();
                }
                painter.add(Shape::convex_polygon(pts, fill, outline));
            }
        }
        Shape2d::Segment { a, b } => {
            let p0 = to_screen(x_sign * a[0], a[1]);
            let p1 = to_screen(x_sign * b[0], b[1]);
            let w = outline.width.max(2.0);
            painter.line_segment([p0, p1], Stroke::new(w, fill));
        }
    }
}

// =============================================================================
// Layer 2: Meshed Geometry (Rasterised dielectric and copper/conductor cells)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn draw_meshed_geometry(
    painter: &egui::Painter,
    clip: Rect,
    scene: Option<&ContinuousScene2d>,
    discrete: &DiscreteScene2d,
    opacity: f32,
    show_dielectric_cells: bool,
    dielectric_color_mode: DielectricColorMode,
    show_conductor_cells: bool,
    mirror: bool,
    dark_mode: bool,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let grid = discrete.grid();
    let nx = grid.nx();
    let ny = grid.ny();

    // An exact mesh, for the reason in `draw_scalar_field`
    let mut cells = egui::Mesh::default();

    // Rasterised dielectric cells
    if show_dielectric_cells {
        let use_material = dielectric_color_mode == DielectricColorMode::Material && scene.is_some();
        let tint_alpha = (opacity * 0.65 * 255.0).round().clamp(0.0, 255.0) as u8;
        for j in 0..ny {
            let sy0 = to_screen(0.0, grid.node_y(j + 1)).y;
            let sy1 = to_screen(0.0, grid.node_y(j)).y;
            if sy1 < clip.top() || sy0 > clip.bottom() {
                continue;
            }
            for i in 0..nx {
                let color = if use_material {
                    let mat_id = discrete.cell_material(i, j);
                    let Some(mat) = scene.and_then(|s| s.material(mat_id)) else {
                        continue;
                    };
                    if !mat.visual.visible {
                        continue;
                    }
                    let [r, g, b, a] = mat.visual.color;
                    let alpha = (a * opacity * 255.0).round().clamp(0.0, 255.0) as u8;
                    if alpha == 0 {
                        continue;
                    }
                    Color32::from_rgba_unmultiplied(
                        (r.clamp(0.0, 1.0) * 255.0) as u8,
                        (g.clamp(0.0, 1.0) * 255.0) as u8,
                        (b.clamp(0.0, 1.0) * 255.0) as u8,
                        alpha,
                    )
                } else {
                    let er = discrete.cell_eps_r(i, j);
                    if er <= 1.05 {
                        continue;
                    }
                    dielectric_tint(er, tint_alpha)
                };

                let x0 = grid.node_x(i);
                let x1 = grid.node_x(i + 1);
                let r1 = Rect::from_min_max(
                    Pos2::new(to_screen(x0, 0.0).x, sy0),
                    Pos2::new(to_screen(x1, 0.0).x, sy1),
                );
                if r1.right() >= clip.left() && r1.left() <= clip.right() {
                    cells.add_colored_rect(r1, color);
                }
                if mirror {
                    let r2 = Rect::from_min_max(
                        Pos2::new(to_screen(-x1, 0.0).x, sy0),
                        Pos2::new(to_screen(-x0, 0.0).x, sy1),
                    );
                    if r2.right() >= clip.left() && r2.left() <= clip.right() {
                        cells.add_colored_rect(r2, color);
                    }
                }
            }
        }
    }

    painter.add(cells);

    // Rasterised copper / conductor cells and edges
    if show_conductor_cells {
        draw_conductors(painter, clip, discrete, opacity, mirror, dark_mode, to_screen);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_conductors(
    painter: &egui::Painter,
    clip: Rect,
    discrete: &DiscreteScene2d,
    opacity: f32,
    mirror: bool,
    dark_mode: bool,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let grid = discrete.grid();
    let nx = grid.nx();
    let ny = grid.ny();
    let alpha = (opacity * 235.0).round().clamp(0.0, 255.0) as u8;
    let themed_net_color = |net_idx: usize| -> Color32 {
        let c = net_color(net_idx);
        let c = if dark_mode {
            c
        } else {
            c.lerp_to_gamma(Color32::BLACK, 0.15)
        };
        ui::with_alpha(c, alpha)
    };

    // An exact mesh, for the reason in `draw_scalar_field`
    let mut cells = egui::Mesh::default();

    // 1. Filled conductor cells (all 4 corner nodes belong to the same net)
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
            if let Some(net) = n00
                && n10 == Some(net)
                && n01 == Some(net)
                && n11 == Some(net)
            {
                let c = themed_net_color(net.index());
                let x0 = grid.node_x(i);
                let x1 = grid.node_x(i + 1);
                let r1 = Rect::from_min_max(
                    Pos2::new(to_screen(x0, 0.0).x, sy0),
                    Pos2::new(to_screen(x1, 0.0).x, sy1),
                );
                if r1.right() >= clip.left() && r1.left() <= clip.right() {
                    cells.add_colored_rect(r1, c);
                }
                if mirror {
                    let r2 = Rect::from_min_max(
                        Pos2::new(to_screen(-x1, 0.0).x, sy0),
                        Pos2::new(to_screen(-x0, 0.0).x, sy1),
                    );
                    if r2.right() >= clip.left() && r2.left() <= clip.right() {
                        cells.add_colored_rect(r2, c);
                    }
                }
            }
        }
    }

    painter.add(cells);

    // 2. Thin / boundary conductor segments (horizontal + vertical) and isolated nodes
    for net_idx in 0..discrete.num_nets() {
        let net_id = electrostatic_2d::NetId(net_idx as u32);
        let col = themed_net_color(net_idx);
        let stroke = Stroke::new(2.0, col);
        for &(i, j) in discrete.net_nodes(net_id) {
            let x = grid.node_x(i);
            let y = grid.node_y(j);
            let p0 = to_screen(x, y);
            let mut has_neighbor = false;

            if i < nx && discrete.node_net(i + 1, j) == Some(net_id) {
                has_neighbor = true;
                let p1 = to_screen(grid.node_x(i + 1), y);
                if Rect::from_two_pos(p0, p1).intersects(clip) {
                    painter.line_segment([p0, p1], stroke);
                }
                if mirror {
                    let m0 = to_screen(-x, y);
                    let m1 = to_screen(-grid.node_x(i + 1), y);
                    if Rect::from_two_pos(m0, m1).intersects(clip) {
                        painter.line_segment([m0, m1], stroke);
                    }
                }
            }
            if j < ny && discrete.node_net(i, j + 1) == Some(net_id) {
                has_neighbor = true;
                let p1 = to_screen(x, grid.node_y(j + 1));
                if Rect::from_two_pos(p0, p1).intersects(clip) {
                    painter.line_segment([p0, p1], stroke);
                }
                if mirror {
                    let m0 = to_screen(-x, y);
                    let m1 = to_screen(-x, grid.node_y(j + 1));
                    if Rect::from_two_pos(m0, m1).intersects(clip) {
                        painter.line_segment([m0, m1], stroke);
                    }
                }
            }
            if !has_neighbor {
                let left_same = i > 0 && discrete.node_net(i - 1, j) == Some(net_id);
                let down_same = j > 0 && discrete.node_net(i, j - 1) == Some(net_id);
                if !left_same && !down_same {
                    if clip.contains(p0) {
                        painter.circle_filled(p0, 2.0, col);
                    }
                    if mirror {
                        let m0 = to_screen(-x, y);
                        if clip.contains(m0) {
                            painter.circle_filled(m0, 2.0, col);
                        }
                    }
                }
            }
        }
    }
}

// =============================================================================
// Layer 3: Mesh (Graded finite-volume gridlines)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn draw_mesh_gridlines(
    painter: &egui::Painter,
    clip: Rect,
    discrete: &DiscreteScene2d,
    opacity: f32,
    gridline_width: f32,
    mirror: bool,
    vp: &ViewportPalette,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let grid = discrete.grid();
    let nx = grid.nx();
    let ny = grid.ny();

    let base_a = vp.guide.a() as f32;
    let a = (base_a * opacity * 1.4).round().clamp(12.0, 220.0) as u8;
    let stroke = Stroke::new(gridline_width, ui::with_alpha(vp.guide, a));

    let x_lo = if mirror {
        -grid.node_x(nx)
    } else {
        grid.node_x(0)
    };
    let x_hi = grid.node_x(nx);
    let top_y = to_screen(0.0, grid.node_y(ny)).y;
    let bot_y = to_screen(0.0, grid.node_y(0)).y;
    let left_x = to_screen(x_lo, 0.0).x;
    let right_x = to_screen(x_hi, 0.0).x;

    for &x in grid.x_lines() {
        let sx = to_screen(x, 0.0).x;
        if sx >= clip.left() && sx <= clip.right() {
            painter.line_segment([Pos2::new(sx, top_y), Pos2::new(sx, bot_y)], stroke);
        }
        if mirror && x > 0.0 {
            let sx_m = to_screen(-x, 0.0).x;
            if sx_m >= clip.left() && sx_m <= clip.right() {
                painter.line_segment([Pos2::new(sx_m, top_y), Pos2::new(sx_m, bot_y)], stroke);
            }
        }
    }
    for &y in grid.y_lines() {
        let sy = to_screen(0.0, y).y;
        if sy >= clip.top() && sy <= clip.bottom() {
            painter.line_segment([Pos2::new(left_x, sy), Pos2::new(right_x, sy)], stroke);
        }
    }
}

// =============================================================================
// Layer 3: Voltage / Electric Scalar (with Transparent Zero / X-Ray mode)
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn draw_scalar_field(
    painter: &egui::Painter,
    clip: Rect,
    sol: &Solution2d,
    comp: FieldComponent2d,
    cmap: Colormap2d,
    opacity: f32,
    xray_transparent_zero: bool,
    v_min: f64,
    v_max: f64,
    mirror: bool,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let grid = sol.grid();
    let nx = grid.nx();
    let ny = grid.ny();
    let span = (v_max - v_min).max(1e-18);
    let abs_max = v_min.abs().max(v_max.abs()).max(1e-18);

    // One exact mesh: `rect_filled` rounds to pixels, which drops cells thinner than one
    let mut cells = egui::Mesh::default();
    for j in 0..ny {
        let sy0 = to_screen(0.0, grid.node_y(j + 1)).y;
        let sy1 = to_screen(0.0, grid.node_y(j)).y;
        if sy1 < clip.top() || sy0 > clip.bottom() {
            continue;
        }
        for i in 0..nx {
            let val = sample_cell_field(sol, i, j, comp);
            let t = ((val - v_min) / span).clamp(0.0, 1.0);

            let cell_alpha = if xray_transparent_zero {
                // Smoothly fade near-zero regions to transparent (matching 3D Slice3DLayer X-Ray)
                let strength = if comp.is_signed() {
                    (val.abs() / abs_max).clamp(0.0, 1.0)
                } else {
                    t
                };
                let fade = (strength.sqrt() as f32).clamp(0.0, 1.0);
                (opacity * fade * 255.0).round() as u8
            } else {
                (opacity * 255.0).round() as u8
            };

            if cell_alpha < 3 {
                continue;
            }

            let c = colormap(t, cmap, cell_alpha);
            let x0 = grid.node_x(i);
            let x1 = grid.node_x(i + 1);
            let r1 = Rect::from_min_max(
                Pos2::new(to_screen(x0, 0.0).x, sy0),
                Pos2::new(to_screen(x1, 0.0).x, sy1),
            );
            if r1.right() >= clip.left() && r1.left() <= clip.right() {
                cells.add_colored_rect(r1, c);
            }
            if mirror {
                let r2 = Rect::from_min_max(
                    Pos2::new(to_screen(-x1, 0.0).x, sy0),
                    Pos2::new(to_screen(-x0, 0.0).x, sy1),
                );
                if r2.right() >= clip.left() && r2.left() <= clip.right() {
                    cells.add_colored_rect(r2, c);
                }
            }
        }
    }
    painter.add(cells);
}

// =============================================================================
// Layer 4: Electric Field Vectors (Quiver arrows with arrowheads)
// =============================================================================

/// The cells along one axis, between the grid `lines`, that get an arrow. There are about `density` of
/// them, closer together where the cells are small, but never so close that the arrows overlap.
fn arrow_cells(lines: &[f64], density: usize) -> Vec<usize> {
    let (Some(first), Some(last)) = (lines.first(), lines.last()) else {
        return Vec::new();
    };
    let min_gap = (last - first) / (6 * density) as f64;
    let mut previous = f64::NEG_INFINITY;
    let mut cells = Vec::new();
    for (k, line) in lines.windows(2).enumerate() {
        let center = 0.5 * (line[0] + line[1]);
        if center - previous >= min_gap {
            cells.push(k);
            previous = center;
        }
    }
    let step = (cells.len() / density).max(1);
    cells.into_iter().step_by(step).collect()
}

#[allow(clippy::too_many_arguments)]
fn draw_e_vectors(
    painter: &egui::Painter,
    clip: Rect,
    sol: &Solution2d,
    opacity: f32,
    density: usize,
    arrow_scale: f32,
    color_by_magnitude: bool,
    mirror: bool,
    vp: &ViewportPalette,
    to_screen: &impl Fn(f64, f64) -> Pos2,
) {
    let grid = sol.grid();
    let columns = arrow_cells(grid.x_lines(), density.max(4));
    let rows = arrow_cells(grid.y_lines(), density.max(4));

    let mut max_e = 0.0_f64;
    for &j in &rows {
        for &i in &columns {
            let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
            let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
            max_e = max_e.max(ex.hypot(ey));
        }
    }
    if max_e <= 1e-12 {
        return;
    }

    let alpha = (opacity * 225.0).round().clamp(0.0, 255.0) as u8;
    let base_ink = ui::with_alpha(vp.text, alpha);

    for &j in &rows {
        for &i in &columns {
            let ex = 0.5 * (sol.ex(i, j) + sol.ex(i, j + 1));
            let ey = 0.5 * (sol.ey(i, j) + sol.ey(i + 1, j));
            let mag = ex.hypot(ey);
            if mag < 1.5e-3 * max_e {
                continue;
            }
            let norm = (mag / max_e).sqrt();
            let len = (14.0 * arrow_scale * norm as f32).clamp(4.0, 26.0);
            let ux = (ex / mag) as f32;
            let uy = -(ey / mag) as f32; // screen y is flipped
            let [cx, cy] = grid.cell_center(i, j);

            let col = if color_by_magnitude {
                colormap(norm.clamp(0.0, 1.0), Colormap2d::Inferno, alpha)
            } else {
                base_ink
            };
            let stroke = Stroke::new(1.15, col);

            let copies: &[(f32, f64)] = if mirror {
                &[(1.0, cx), (-1.0, -cx)]
            } else {
                &[(1.0, cx)]
            };
            for &(sx_sign, x_val) in copies {
                let p0 = to_screen(x_val, cy);
                if !clip.contains(p0) {
                    continue;
                }
                let dir = Vec2::new(ux * sx_sign, uy);
                let p1 = p0 + dir * len;
                painter.line_segment([p0, p1], stroke);

                // Arrowhead wings
                let head = (len * 0.30).clamp(2.5, 5.5);
                let perp = Vec2::new(-dir.y, dir.x);
                let w1 = p1 - dir * head + perp * (head * 0.55);
                let w2 = p1 - dir * head - perp * (head * 0.55);
                painter.line_segment([p1, w1], stroke);
                painter.line_segment([p1, w2], stroke);
            }
        }
    }
}

// =============================================================================
// Theme-aware Colorbar HUD Plate
// =============================================================================

#[allow(clippy::too_many_arguments)]
fn draw_colorbar(
    painter: &egui::Painter,
    rect: Rect,
    v_min: f64,
    v_max: f64,
    cmap: Colormap2d,
    comp: FieldComponent2d,
    coord: CoordSystem2d,
    vp: &ViewportPalette,
) {
    let plate_w = 108.0;
    let plate_h = 152.0;
    let plate_rect = Rect::from_min_size(
        Pos2::new(rect.right() - plate_w - 10.0, rect.top() + 10.0),
        Vec2::new(plate_w, plate_h),
    );
    painter.rect_filled(plate_rect, 6.0, vp.plate);
    painter.rect_stroke(
        plate_rect,
        6.0,
        Stroke::new(1.0, vp.plate_border),
        StrokeKind::Inside,
    );

    let font = FontId::proportional(10.0);
    painter.text(
        Pos2::new(plate_rect.left() + 8.0, plate_rect.top() + 6.0),
        Align2::LEFT_TOP,
        comp.label(coord),
        font.clone(),
        vp.text,
    );

    let bar_w = 14.0;
    let bar_h = 116.0;
    let bar_rect = Rect::from_min_size(
        Pos2::new(plate_rect.left() + 8.0, plate_rect.top() + 24.0),
        Vec2::new(bar_w, bar_h),
    );
    let steps = 24;
    for s in 0..steps {
        let t0 = s as f64 / steps as f64;
        let t1 = (s + 1) as f64 / steps as f64;
        let y0 = bar_rect.bottom() - (t1 as f32) * bar_h;
        let y1 = bar_rect.bottom() - (t0 as f32) * bar_h;
        let r = Rect::from_min_max(
            Pos2::new(bar_rect.left(), y0),
            Pos2::new(bar_rect.right(), y1),
        );
        painter.rect_filled(r, 0.0, colormap(0.5 * (t0 + t1), cmap, 255));
    }
    painter.rect_stroke(
        bar_rect,
        0.0,
        Stroke::new(1.0, vp.colorbar_frame),
        StrokeKind::Outside,
    );

    let fmt_val = |v: f64| {
        if v.abs() >= 1e4 || (v != 0.0 && v.abs() < 1e-2) {
            format!("{v:.2e}")
        } else {
            format!("{v:.3}")
        }
    };
    painter.text(
        Pos2::new(bar_rect.right() + 6.0, bar_rect.top()),
        Align2::LEFT_TOP,
        fmt_val(v_max),
        font.clone(),
        vp.text,
    );
    painter.text(
        Pos2::new(bar_rect.right() + 6.0, bar_rect.center().y),
        Align2::LEFT_CENTER,
        fmt_val(0.5 * (v_min + v_max)),
        font.clone(),
        vp.text_muted,
    );
    painter.text(
        Pos2::new(bar_rect.right() + 6.0, bar_rect.bottom()),
        Align2::LEFT_BOTTOM,
        fmt_val(v_min),
        font,
        vp.text,
    );
}

// =============================================================================
// Theme-aware 2D Axis Indicator HUD (bottom-left, matching 3D triad)
// =============================================================================

fn draw_axis_indicator(
    painter: &egui::Painter,
    rect: Rect,
    coord: CoordSystem2d,
    vp: &ViewportPalette,
) {
    if rect.width() < 96.0 || rect.height() < 96.0 {
        return;
    }

    let center = Pos2::new(rect.left() + 44.0, rect.bottom() - 44.0);
    let bg_radius = 34.0;
    painter.circle(
        center,
        bg_radius,
        vp.plate,
        Stroke::new(1.0, vp.plate_border),
    );

    let (h_label, h_color, v_label, v_color) = match coord {
        CoordSystem2d::Cartesian => ("X", vp.axis_x, "Y", vp.axis_y),
        CoordSystem2d::Cylindrical => ("r", vp.axis_x, "z", vp.axis_z),
    };

    let origin = center + Vec2::new(-10.0, 10.0);
    let arm_len = 22.0_f32;
    let label_offset = 9.0_f32;
    let font = FontId::monospace(10.5);

    // Horizontal axis (+X / +r)
    let h_tip = origin + Vec2::new(arm_len, 0.0);
    painter.line_segment([origin, h_tip], Stroke::new(2.0, h_color));
    painter.circle_filled(h_tip, 2.5, h_color);
    painter.text(
        h_tip + Vec2::new(label_offset, 0.0),
        Align2::CENTER_CENTER,
        h_label,
        font.clone(),
        h_color,
    );

    // Vertical axis (+Y / +z)
    let v_tip = origin + Vec2::new(0.0, -arm_len);
    painter.line_segment([origin, v_tip], Stroke::new(2.0, v_color));
    painter.circle_filled(v_tip, 2.5, v_color);
    painter.text(
        v_tip + Vec2::new(0.0, -label_offset),
        Align2::CENTER_CENTER,
        v_label,
        font,
        v_color,
    );

    painter.circle_filled(origin, 2.2, vp.text_muted);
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
    let nx = sol.grid().nx();
    let ny = sol.grid().ny();
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for j in 0..ny {
        for i in 0..nx {
            let v = sample_cell_field(sol, i, j, comp);
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
    }
    if !lo.is_finite() || !hi.is_finite() || (hi - lo).abs() < 1e-18 {
        (0.0, 1.0)
    } else {
        (lo, hi)
    }
}

fn colormap(t: f64, cmap: Colormap2d, alpha: u8) -> Color32 {
    let t = t.clamp(0.0, 1.0) as f32;
    let (r, g, b) = match cmap {
        Colormap2d::Coolwarm => {
            if t < 0.5 {
                let u = t * 2.0;
                (0.23 + 0.63 * u, 0.30 + 0.56 * u, 0.75 + 0.12 * u)
            } else {
                let u = (t - 0.5) * 2.0;
                (0.86 - 0.15 * u, 0.86 - 0.74 * u, 0.87 - 0.72 * u)
            }
        }
        Colormap2d::Inferno => {
            if t < 0.33 {
                let u = t / 0.33;
                (0.04 + 0.44 * u, 0.03 + 0.09 * u, 0.10 + 0.38 * u)
            } else if t < 0.66 {
                let u = (t - 0.33) / 0.33;
                (0.48 + 0.44 * u, 0.12 + 0.32 * u, 0.48 - 0.28 * u)
            } else {
                let u = (t - 0.66) / 0.34;
                (0.92 + 0.07 * u, 0.44 + 0.54 * u, 0.20 + 0.45 * u)
            }
        }
    };
    Color32::from_rgba_unmultiplied(
        (r.clamp(0.0, 1.0) * 255.0) as u8,
        (g.clamp(0.0, 1.0) * 255.0) as u8,
        (b.clamp(0.0, 1.0) * 255.0) as u8,
        alpha,
    )
}

fn dielectric_tint(er: f64, alpha: u8) -> Color32 {
    let t = ((er - 1.0) / 9.0).clamp(0.0, 1.0) as f32;
    let r = (34.0 + 30.0 * t) as u8;
    let g = (197.0 - 50.0 * t) as u8;
    let b = (94.0 + 110.0 * t) as u8;
    Color32::from_rgba_unmultiplied(r, g, b, alpha)
}

fn net_color(idx: usize) -> Color32 {
    const PALETTE: [Color32; 6] = [
        Color32::from_rgb(245, 158, 11), // amber (gnd)
        Color32::from_rgb(56, 189, 248), // sky (sig / via)
        Color32::from_rgb(244, 63, 94),  // rose (sig_n)
        Color32::from_rgb(168, 85, 247), // purple
        Color32::from_rgb(34, 197, 94),  // green
        Color32::from_rgb(251, 146, 60), // orange
    ];
    PALETTE[idx % PALETTE.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arrows_follow_the_cells_without_crowding_where_they_are_tiny() {
        let uniform: Vec<f64> = (0..=180).map(f64::from).collect();
        let cells = arrow_cells(&uniform, 18);
        assert!((18..=36).contains(&cells.len()), "{cells:?}");

        // 100 tiny cells in the middle of 20 wide ones
        let mut lines: Vec<f64> = (0..=10).map(f64::from).collect();
        lines.extend((1..=100).map(|k| 10.0 + 1e-3 * f64::from(k)));
        lines.extend((1..=10).map(|k| 10.1 + f64::from(k)));
        let cells = arrow_cells(&lines, 18);
        let tiny = cells.iter().filter(|&&k| (10..110).contains(&k)).count();
        assert!(tiny <= 1 && cells.len() >= 18, "{cells:?}");
    }

    #[test]
    fn default_layer_stack_separates_meshed_geometry_and_mesh() {
        let vp = Viewport2d::default();
        let names: Vec<&'static str> = vp.layers.iter().map(Layer2d::name).collect();
        assert_eq!(
            names,
            vec![
                "Analytical Geometry",
                "Meshed Geometry",
                "Mesh",
                "Voltage / Electric Scalar",
                "Electric Field Vectors",
            ]
        );
        assert!(vp.layers[0].visible(), "Analytical Geometry should default ON");
        assert!(!vp.layers[1].visible(), "Meshed Geometry should default OFF");
        assert!(vp.layers[2].visible(), "Mesh should default ON");
        assert!(vp.show_axis_indicator, "Axis indicator should default ON");

        match vp.layers[1] {
            Layer2d::MeshedGeometry {
                show_dielectric_cells,
                dielectric_color_mode,
                show_conductor_cells,
                ..
            } => {
                assert!(show_dielectric_cells);
                assert_eq!(dielectric_color_mode, DielectricColorMode::Material);
                assert!(show_conductor_cells);
            }
            _ => panic!("layer 1 must be MeshedGeometry"),
        }
    }
}
