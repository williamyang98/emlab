//! Shared 3D and 2D setup/probe overlay model and `egui::Painter` renderers for
//! [`crate::volume_viewer::VolumeViewer`] and [`crate::ec_fdtd_3d_viewer::GridViewer`].
//!
//! Extracts exact grid metadata, CPML boundaries, current sources, PEC sheets, lumped RLC elements,
//! and field probe bounding boxes directly from an [`ec_fdtd_3d::simulation::Simulation`] or
//! [`ec_fdtd_3d::runner::DiscreteScene`] so users can visually verify geometry and probe placement
//! directly over live GPU fields.

use std::ops::Range;

use cgmath::{InnerSpace, Vector2, Vector3};
use ec_fdtd_3d::{
    field_component::FieldComponent,
    grid::FieldData,
    lumped::LumpedKind,
    probes::ProbeReduction,
    runner::DiscreteScene,
    simulation::Simulation,
};
use gpu_common::primitives::Axis3D;

/// Visual metadata for one registered GPU field probe (`[offset .. offset + size)`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeOverlay {
    pub id: usize,
    pub label: String,
    pub field: FieldComponent,
    pub offset: [usize; 3],
    pub size: [usize; 3],
    pub reduction: ProbeReduction,
}

impl ProbeOverlay {
    pub fn field_short(&self) -> &'static str {
        match self.field {
            FieldComponent::Voltage(Axis3D::X) => "Vx",
            FieldComponent::Voltage(Axis3D::Y) => "Vy",
            FieldComponent::Voltage(Axis3D::Z) => "Vz",
            FieldComponent::Current(Axis3D::X) => "Ix",
            FieldComponent::Current(Axis3D::Y) => "Iy",
            FieldComponent::Current(Axis3D::Z) => "Iz",
            FieldComponent::EdgeCurrent(Axis3D::X) => "I_edge_x",
            FieldComponent::EdgeCurrent(Axis3D::Y) => "I_edge_y",
            FieldComponent::EdgeCurrent(Axis3D::Z) => "I_edge_z",
        }
    }

    pub fn reduction_short(&self) -> &'static str {
        match self.reduction {
            ProbeReduction::Sum => "sum",
            ProbeReduction::Mean => "mean",
            ProbeReduction::MaxAbs => "max_abs",
            ProbeReduction::SumSquares => "energy",
        }
    }
}

/// Visual metadata for one current source region.
#[derive(Clone, Debug, PartialEq)]
pub struct SourceOverlay {
    pub index: usize,
    pub direction: Axis3D,
    pub offset: [usize; 3],
    pub size: [usize; 3],
    pub value: f32,
}

/// Visual metadata for one zero-thickness 2D PEC sheet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PecOverlay {
    pub index: usize,
    pub normal: Axis3D,
    pub plane_index: usize,
    pub u_range: Range<usize>,
    pub v_range: Range<usize>,
}

/// Visual metadata for one lumped RLC / PEC circuit element.
#[derive(Clone, Debug, PartialEq)]
pub struct LumpedOverlay {
    pub index: usize,
    pub direction: Axis3D,
    pub offset: [usize; 3],
    pub size: [usize; 3],
    pub kind_label: String,
}

/// Summary of CPML absorber slabs along all 6 faces.
#[derive(Clone, Debug, PartialEq)]
pub struct PmlOverlay {
    pub enabled: bool,
    pub x_neg: usize,
    pub x_pos: usize,
    pub y_neg: usize,
    pub y_pos: usize,
    pub z_neg: usize,
    pub z_pos: usize,
    pub kappa_max: f32,
    pub epsilon_r_eff: f32,
}

/// Core grid & timing metadata extracted from a running simulation or setup.
#[derive(Clone, Debug, PartialEq)]
pub struct SimulationMetadata {
    pub grid_size: Vector3<usize>,
    pub physical_min: [f32; 3],
    pub physical_extent: [f32; 3],
    pub is_uniform: bool,
    pub cell_spacing_min: [f32; 3],
    pub cell_spacing_max: [f32; 3],
    pub dt: f64,
    pub recorded_probe_samples: usize,
}

/// Visual metadata for one closed NTFF Huygens surface probe box.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NtffOverlay {
    pub index: usize,
    pub label: String,
    pub offset: [usize; 3],
    pub size: [usize; 3],
    pub num_freqs: usize,
}

/// Complete setup & probe overlay snapshot rendered on top of the 3D/2D viewers.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneOverlay {
    pub metadata: SimulationMetadata,
    pub pml: PmlOverlay,
    pub probes: Vec<ProbeOverlay>,
    pub ntff_probes: Vec<NtffOverlay>,
    pub sources: Vec<SourceOverlay>,
    pub pec_sheets: Vec<PecOverlay>,
    pub lumped_elements: Vec<LumpedOverlay>,
}

/// Selects one specific setup/probe overlay element to emphasize in both 3D and 2D viewers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayHighlight {
    Probe(usize),
    Ntff(usize),
    Source(usize),
    PecSheet(usize),
    Lumped(usize),
}

/// Per-layer toggle state and optional highlighted overlay element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayVisibility {
    pub probes: bool,
    pub ntff_boxes: bool,
    pub sources: bool,
    pub pec_sheets: bool,
    pub lumped_elements: bool,
    pub pml_bounds: bool,
    pub axes: bool,
    pub labels: bool,
    pub highlighted: Option<OverlayHighlight>,
}

impl Default for OverlayVisibility {
    fn default() -> Self {
        Self {
            probes: true,
            ntff_boxes: true,
            sources: true,
            pec_sheets: true,
            lumped_elements: true,
            pml_bounds: true,
            axes: true,
            labels: true,
            highlighted: None,
        }
    }
}

impl OverlayVisibility {
    /// Clears [`Self::highlighted`] if its index is no longer valid for `overlay`.
    pub fn clamp_highlight(&mut self, overlay: &SceneOverlay) {
        let valid = match self.highlighted {
            None => true,
            Some(OverlayHighlight::Probe(i)) => i < overlay.probes.len(),
            Some(OverlayHighlight::Ntff(i)) => i < overlay.ntff_probes.len(),
            Some(OverlayHighlight::Source(i)) => i < overlay.sources.len(),
            Some(OverlayHighlight::PecSheet(i)) => i < overlay.pec_sheets.len(),
            Some(OverlayHighlight::Lumped(i)) => i < overlay.lumped_elements.len(),
        };
        if !valid {
            self.highlighted = None;
        }
    }
}

fn format_si(value: f32, unit: &str) -> String {
    let abs = value.abs();
    if abs >= 1e9 {
        format!("{:.2} G{unit}", value * 1e-9)
    } else if abs >= 1e6 {
        format!("{:.2} M{unit}", value * 1e-6)
    } else if abs >= 1e3 {
        format!("{:.2} k{unit}", value * 1e-3)
    } else if abs >= 1.0 || abs == 0.0 {
        format!("{:.2} {unit}", value)
    } else if abs >= 1e-3 {
        format!("{:.2} m{unit}", value * 1e3)
    } else if abs >= 1e-6 {
        format!("{:.2} u{unit}", value * 1e6)
    } else if abs >= 1e-9 {
        format!("{:.2} n{unit}", value * 1e9)
    } else if abs >= 1e-12 {
        format!("{:.2} p{unit}", value * 1e12)
    } else {
        format!("{:.2e} {unit}", value)
    }
}

fn format_lumped_kind(kind: LumpedKind) -> String {
    match kind {
        LumpedKind::Resistor(r) => format!("R={}", format_si(r, "Ohm")),
        LumpedKind::Capacitor(c) => format!("C={}", format_si(c, "F")),
        LumpedKind::Inductor(l) => format!("L={}", format_si(l, "H")),
        LumpedKind::ParallelRlc {
            r_ohms,
            c_farads,
            l_henries,
        } => {
            let mut parts = Vec::new();
            if let Some(r) = r_ohms {
                parts.push(format!("R={}", format_si(r, "Ohm")));
            }
            if let Some(c) = c_farads {
                parts.push(format!("C={}", format_si(c, "F")));
            }
            if let Some(l) = l_henries {
                parts.push(format!("L={}", format_si(l, "H")));
            }
            parts.join(" || ")
        }
        LumpedKind::Pec => "PEC".to_owned(),
    }
}

fn axis_spacing_stats(lines: &[f32]) -> (f32, f32, f32, f32) {
    if lines.len() < 2 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let min_pos = lines[0];
    let extent = (lines[lines.len() - 1] - min_pos).abs();
    let mut d_min = f32::INFINITY;
    let mut d_max = 0.0_f32;
    for pair in lines.windows(2) {
        let d = (pair[1] - pair[0]).abs();
        d_min = d_min.min(d);
        d_max = d_max.max(d);
    }
    if !d_min.is_finite() {
        d_min = 0.0;
    }
    (min_pos, extent, d_min, d_max)
}

impl SceneOverlay {
    fn from_lines_and_pml(
        grid_size: Vector3<usize>,
        x_lines: &[f32],
        y_lines: &[f32],
        z_lines: &[f32],
        dt: f64,
        pml_cfg: &ec_fdtd_3d::cpml::PmlConfig,
    ) -> Self {
        let (x0, lx, dx_min, dx_max) = axis_spacing_stats(x_lines);
        let (y0, ly, dy_min, dy_max) = axis_spacing_stats(y_lines);
        let (z0, lz, dz_min, dz_max) = axis_spacing_stats(z_lines);
        let is_uniform = (dx_max - dx_min) <= dx_max.max(1e-12) * 1e-4
            && (dy_max - dy_min) <= dy_max.max(1e-12) * 1e-4
            && (dz_max - dz_min) <= dz_max.max(1e-12) * 1e-4;

        let pml = PmlOverlay {
            enabled: pml_cfg.is_enabled(),
            x_neg: pml_cfg.thickness.x.neg,
            x_pos: pml_cfg.thickness.x.pos,
            y_neg: pml_cfg.thickness.y.neg,
            y_pos: pml_cfg.thickness.y.pos,
            z_neg: pml_cfg.thickness.z.neg,
            z_pos: pml_cfg.thickness.z.pos,
            kappa_max: pml_cfg.kappa_max,
            epsilon_r_eff: pml_cfg.epsilon_r_eff,
        };

        Self {
            metadata: SimulationMetadata {
                grid_size,
                physical_min: [x0, y0, z0],
                physical_extent: [lx, ly, lz],
                is_uniform,
                cell_spacing_min: [dx_min, dy_min, dz_min],
                cell_spacing_max: [dx_max, dy_max, dz_max],
                dt,
                recorded_probe_samples: 0,
            },
            pml,
            probes: Vec::new(),
            ntff_probes: Vec::new(),
            sources: Vec::new(),
            pec_sheets: Vec::new(),
            lumped_elements: Vec::new(),
        }
    }

    pub fn from_field_data(data: &FieldData) -> Self {
        Self::from_lines_and_pml(
            data.grid_size,
            &data.x_lines_cpu,
            &data.y_lines_cpu,
            &data.z_lines_cpu,
            data.dt,
            &data.pml,
        )
    }

    pub fn from_setup(setup: &DiscreteScene) -> Self {
        let mut overlay = Self::from_lines_and_pml(
            setup.size,
            setup.grid_lines.x.as_slice().unwrap_or(&[]),
            setup.grid_lines.y.as_slice().unwrap_or(&[]),
            setup.grid_lines.z.as_slice().unwrap_or(&[]),
            setup.dt,
            &setup.pml,
        );
        overlay.pec_sheets = setup
            .pec_sheets
            .iter()
            .enumerate()
            .map(|(index, p)| PecOverlay {
                index,
                normal: p.normal,
                plane_index: p.plane_index,
                u_range: p.u_range.clone(),
                v_range: p.v_range.clone(),
            })
            .collect();
        overlay.lumped_elements = setup
            .lumped_elements
            .iter()
            .enumerate()
            .map(|(index, l)| LumpedOverlay {
                index,
                direction: l.direction,
                offset: [l.offset.x as usize, l.offset.y as usize, l.offset.z as usize],
                size: [l.size.x as usize, l.size.y as usize, l.size.z as usize],
                kind_label: format_lumped_kind(l.kind),
            })
            .collect();
        overlay
    }

    pub fn from_simulation(sim: &Simulation) -> Self {
        let field_data = sim.field_data();
        let mut overlay = Self::from_field_data(&field_data);

        overlay.sources = sim
            .source_specs()
            .into_iter()
            .enumerate()
            .map(|(index, s)| SourceOverlay {
                index,
                direction: s.direction,
                offset: [s.offset.x as usize, s.offset.y as usize, s.offset.z as usize],
                size: [s.size.x as usize, s.size.y as usize, s.size.z as usize],
                value: s.value,
            })
            .collect();

        overlay.pec_sheets = sim
            .pec_sheets()
            .iter()
            .enumerate()
            .map(|(index, p)| PecOverlay {
                index,
                normal: p.normal,
                plane_index: p.plane_index,
                u_range: p.u_range.clone(),
                v_range: p.v_range.clone(),
            })
            .collect();

        overlay.lumped_elements = sim
            .lumped_elements()
            .iter()
            .enumerate()
            .map(|(index, l)| LumpedOverlay {
                index,
                direction: l.direction,
                offset: [l.offset.x as usize, l.offset.y as usize, l.offset.z as usize],
                size: [l.size.x as usize, l.size.y as usize, l.size.z as usize],
                kind_label: format_lumped_kind(l.kind),
            })
            .collect();

        let probe_handles = sim.probes();
        let mut max_samples = 0usize;
        overlay.probes = probe_handles
            .iter()
            .map(|handle| {
                max_samples = max_samples.max(handle.history().len());
                let spec = handle.spec();
                ProbeOverlay {
                    id: handle.id(),
                    label: spec.label.clone(),
                    field: spec.field,
                    offset: [
                        spec.offset.x as usize,
                        spec.offset.y as usize,
                        spec.offset.z as usize,
                    ],
                    size: [
                        spec.size.x as usize,
                        spec.size.y as usize,
                        spec.size.z as usize,
                    ],
                    reduction: spec.reduction,
                }
            })
            .collect();
        overlay.ntff_probes = sim
            .ntff_probe_specs()
            .into_iter()
            .enumerate()
            .map(|(index, spec)| NtffOverlay {
                index,
                label: spec.label,
                offset: [
                    spec.offset.x as usize,
                    spec.offset.y as usize,
                    spec.offset.z as usize,
                ],
                size: [
                    spec.size.x as usize,
                    spec.size.y as usize,
                    spec.size.z as usize,
                ],
                num_freqs: spec.freqs_hz.len(),
            })
            .collect();

        overlay.metadata.recorded_probe_samples = max_samples;
        overlay
    }
}

pub fn probe_palette_color(id: usize) -> egui::Color32 {
    const PALETTE: [egui::Color32; 8] = [
        egui::Color32::from_rgb(0, 229, 255),   // cyan
        egui::Color32::from_rgb(80, 250, 123),  // mint green
        egui::Color32::from_rgb(255, 184, 108), // peach/amber
        egui::Color32::from_rgb(189, 147, 249), // lavender
        egui::Color32::from_rgb(241, 250, 140), // soft yellow
        egui::Color32::from_rgb(139, 233, 253), // sky
        egui::Color32::from_rgb(255, 121, 198), // pink
        egui::Color32::from_rgb(100, 221, 160), // seafoam
    ];
    PALETTE[id % PALETTE.len()]
}

pub fn format_time_si(seconds: f64) -> String {
    let abs = seconds.abs();
    if abs >= 1.0 || abs == 0.0 {
        format!("{seconds:.3} s")
    } else if abs >= 1e-3 {
        format!("{:.3} ms", seconds * 1e3)
    } else if abs >= 1e-6 {
        format!("{:.3} us", seconds * 1e6)
    } else if abs >= 1e-9 {
        format!("{:.3} ns", seconds * 1e9)
    } else if abs >= 1e-12 {
        format!("{:.3} ps", seconds * 1e12)
    } else {
        format!("{:.3} fs", seconds * 1e15)
    }
}

pub fn format_length_si(meters: f32) -> String {
    format_si(meters, "m")
}

// ---------------------------------------------------------------------------
// 3D Volume Viewer Overlay Projection (matches shader_volume_render.wgsl)
// ---------------------------------------------------------------------------

pub struct VolumeProjection3D {
    pub rect: egui::Rect,
    pub position: Vector3<f32>,
    pub forward: Vector3<f32>,
    pub right: Vector3<f32>,
    pub up: Vector3<f32>,
    pub aspect_ratio: f32,
    pub tan_half_fov: f32,
    /// Maps the cell-index points the overlays are drawn with into the camera's world.
    pub frame: crate::frame::WorldFrame,
}

impl VolumeProjection3D {
    /// Screen position of a point in cell-index coordinates.
    pub fn project(&self, index: Vector3<f32>) -> Option<egui::Pos2> {
        let rel = self.frame.to_world(index) - self.position;
        let depth = rel.dot(self.forward);
        if depth <= 0.001 {
            return None;
        }
        let ndc_x = rel.dot(self.right) / (depth * self.aspect_ratio * self.tan_half_fov);
        let ndc_y = rel.dot(self.up) / (depth * self.tan_half_fov);
        let sx = self.rect.left() + (ndc_x * 0.5 + 0.5) * self.rect.width();
        let sy = self.rect.top() + (0.5 - ndc_y * 0.5) * self.rect.height();
        Some(egui::pos2(sx, sy))
    }
}

const BOX_EDGES: [(usize, usize); 12] = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
];

fn box_corners(min: [f32; 3], max: [f32; 3]) -> [Vector3<f32>; 8] {
    [
        Vector3::new(min[0], min[1], min[2]),
        Vector3::new(max[0], min[1], min[2]),
        Vector3::new(max[0], max[1], min[2]),
        Vector3::new(min[0], max[1], min[2]),
        Vector3::new(min[0], min[1], max[2]),
        Vector3::new(max[0], min[1], max[2]),
        Vector3::new(max[0], max[1], max[2]),
        Vector3::new(min[0], max[1], max[2]),
    ]
}

const HIGHLIGHT_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 255, 110);
pub const SOURCE_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 92, 128);
pub const PEC_COLOR: egui::Color32 = egui::Color32::from_rgb(165, 215, 255);
pub const LUMPED_COLOR: egui::Color32 = egui::Color32::from_rgb(255, 196, 64);

fn draw_wire_box_3d(
    painter: &egui::Painter,
    proj: &VolumeProjection3D,
    min: [f32; 3],
    max: [f32; 3],
    stroke: egui::Stroke,
    label: Option<&str>,
    label_color: egui::Color32,
) {
    let corners = box_corners(min, max);
    let projected: [Option<egui::Pos2>; 8] = corners.map(|c| proj.project(c));
    for (a, b) in BOX_EDGES {
        if let (Some(pa), Some(pb)) = (projected[a], projected[b]) {
            painter.line_segment([pa, pb], stroke);
        }
    }
    if let Some(text) = label {
        let anchor = Vector3::new(
            0.5 * (min[0] + max[0]),
            max[1],
            0.5 * (min[2] + max[2]),
        );
        if let Some(pos) = proj.project(anchor)
            && proj.rect.contains(pos)
        {
            draw_tag(painter, pos + egui::vec2(4.0, -12.0), text, label_color);
        }
    }
}

fn draw_compact_center_dot_3d(
    painter: &egui::Painter,
    proj: &VolumeProjection3D,
    min: [f32; 3],
    max: [f32; 3],
    size: [usize; 3],
    color: egui::Color32,
    highlighted: bool,
) {
    if size[0] <= 2 && size[1] <= 2 && size[2] <= 2 {
        let center = Vector3::new(
            0.5 * (min[0] + max[0]),
            0.5 * (min[1] + max[1]),
            0.5 * (min[2] + max[2]),
        );
        if let Some(pos) = proj.project(center)
            && proj.rect.contains(pos)
        {
            painter.circle_filled(pos, if highlighted { 4.5 } else { 3.0 }, color);
        }
    }
}

fn draw_quad_fill_3d(
    painter: &egui::Painter,
    proj: &VolumeProjection3D,
    corners: [Vector3<f32>; 4],
    fill: egui::Color32,
) {
    let projected: [Option<egui::Pos2>; 4] = corners.map(|c| proj.project(c));
    if let [Some(p0), Some(p1), Some(p2), Some(p3)] = projected {
        // Two triangles avoid convex_polygon winding/inversion issues from arbitrary camera angles.
        let mut mesh = egui::Mesh::default();
        for p in [p0, p1, p2, p3] {
            mesh.colored_vertex(p, fill);
        }
        mesh.add_triangle(0, 1, 2);
        mesh.add_triangle(0, 2, 3);
        painter.add(egui::Shape::mesh(mesh));
    }
}

fn draw_tag(painter: &egui::Painter, pos: egui::Pos2, text: &str, color: egui::Color32) {
    let font = egui::FontId::monospace(10.5);
    let galley = painter.layout_no_wrap(text.to_owned(), font, color);
    let bg_rect = egui::Rect::from_min_size(pos - egui::vec2(2.0, 1.0), galley.size() + egui::vec2(4.0, 2.0));
    painter.rect_filled(bg_rect, 2.0, egui::Color32::from_rgba_unmultiplied(10, 14, 24, 195));
    painter.galley(pos, galley, color);
}

fn box_bounds_cells(offset: [usize; 3], size: [usize; 3]) -> ([f32; 3], [f32; 3]) {
    let min = [offset[0] as f32, offset[1] as f32, offset[2] as f32];
    let max = [
        (offset[0] + size[0].max(1)) as f32,
        (offset[1] + size[1].max(1)) as f32,
        (offset[2] + size[2].max(1)) as f32,
    ];
    (min, max)
}

fn pec_box_bounds_3d(pec: &PecOverlay, half_thickness: f32) -> ([f32; 3], [f32; 3], [Vector3<f32>; 4]) {
    let p = pec.plane_index as f32;
    let u0 = pec.u_range.start as f32;
    let u1 = pec.u_range.end as f32;
    let v0 = pec.v_range.start as f32;
    let v1 = pec.v_range.end as f32;
    match pec.normal {
        Axis3D::X => (
            [p - half_thickness, u0, v0],
            [p + half_thickness, u1, v1],
            [
                Vector3::new(p, u0, v0),
                Vector3::new(p, u1, v0),
                Vector3::new(p, u1, v1),
                Vector3::new(p, u0, v1),
            ],
        ),
        Axis3D::Y => (
            [u0, p - half_thickness, v0],
            [u1, p + half_thickness, v1],
            [
                Vector3::new(u0, p, v0),
                Vector3::new(u1, p, v0),
                Vector3::new(u1, p, v1),
                Vector3::new(u0, p, v1),
            ],
        ),
        Axis3D::Z => (
            [u0, v0, p - half_thickness],
            [u1, v1, p + half_thickness],
            [
                Vector3::new(u0, v0, p),
                Vector3::new(u1, v0, p),
                Vector3::new(u1, v1, p),
                Vector3::new(u0, v1, p),
            ],
        ),
    }
}

/// Paints CPML inner bounds, PEC sheets, lumped elements, sources, and field probes over the 3D
/// volume viewport using `egui::Painter` clipped to `proj.rect`.
pub fn paint_3d_overlays(
    painter: &egui::Painter,
    proj: &VolumeProjection3D,
    overlay: &SceneOverlay,
    vis: OverlayVisibility,
) {
    let clipped = painter.with_clip_rect(proj.rect);
    let sz = overlay.metadata.grid_size;

    // 1. CPML inner boundary box (interior non-PML region)
    if vis.pml_bounds && overlay.pml.enabled {
        let min = [
            overlay.pml.x_neg as f32,
            overlay.pml.y_neg as f32,
            overlay.pml.z_neg as f32,
        ];
        let max = [
            sz.x.saturating_sub(overlay.pml.x_pos) as f32,
            sz.y.saturating_sub(overlay.pml.y_pos) as f32,
            sz.z.saturating_sub(overlay.pml.z_pos) as f32,
        ];
        if min[0] < max[0] && min[1] < max[1] && min[2] < max[2] {
            let col = egui::Color32::from_rgba_unmultiplied(160, 130, 220, 130);
            draw_wire_box_3d(
                &clipped,
                proj,
                min,
                max,
                egui::Stroke::new(1.0, col),
                None,
                col,
            );
        }
    }

    // 2. Zero-thickness 2D PEC sheets (3D wireframe bounding box + subtle translucent fill + label)
    if vis.pec_sheets {
        for pec in &overlay.pec_sheets {
            let is_hl = vis.highlighted == Some(OverlayHighlight::PecSheet(pec.index));
            let col = if is_hl { HIGHLIGHT_COLOR } else { PEC_COLOR };
            let width = if is_hl { 2.6 } else { 1.6 };
            let fill = egui::Color32::from_rgba_unmultiplied(
                col.r(),
                col.g(),
                col.b(),
                if is_hl { 60 } else { 26 },
            );
            let half_t = if is_hl { 0.16 } else { 0.08 };
            let (min, max, quad_corners) = pec_box_bounds_3d(pec, half_t);
            draw_quad_fill_3d(&clipped, proj, quad_corners, fill);
            let tag = format!("PEC#{} ({:?}={})", pec.index, pec.normal, pec.plane_index);
            let lbl = (vis.labels || is_hl).then_some(tag.as_str());
            draw_wire_box_3d(
                &clipped,
                proj,
                min,
                max,
                egui::Stroke::new(width, col),
                lbl,
                col,
            );
        }
    }

    // 3. Lumped RLC / PEC elements (3D wireframe bounding box + center dot + label + highlight)
    if vis.lumped_elements {
        for elem in &overlay.lumped_elements {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Lumped(elem.index));
            let col = if is_hl { HIGHLIGHT_COLOR } else { LUMPED_COLOR };
            let width = if is_hl { 2.8 } else { 1.8 };
            let (min, max) = box_bounds_cells(elem.offset, elem.size);
            let tag = format!("Lmp#{} {}", elem.index, elem.kind_label);
            let lbl = (vis.labels || is_hl).then_some(tag.as_str());
            draw_wire_box_3d(
                &clipped,
                proj,
                min,
                max,
                egui::Stroke::new(width, col),
                lbl,
                col,
            );
            draw_compact_center_dot_3d(&clipped, proj, min, max, elem.size, col, is_hl);
        }
    }

    // 4. Current sources (3D wireframe bounding box + center dot + label + highlight)
    if vis.sources {
        for src in &overlay.sources {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Source(src.index));
            let col = if is_hl { HIGHLIGHT_COLOR } else { SOURCE_COLOR };
            let width = if is_hl { 2.8 } else { 2.0 };
            let (min, max) = box_bounds_cells(src.offset, src.size);
            let tag = format!("Src#{}({:?})", src.index, src.direction);
            let lbl = (vis.labels || is_hl).then_some(tag.as_str());
            draw_wire_box_3d(
                &clipped,
                proj,
                min,
                max,
                egui::Stroke::new(width, col),
                lbl,
                col,
            );
            draw_compact_center_dot_3d(&clipped, proj, min, max, src.size, col, is_hl);
        }
    }

    // 5. Field probes (3D wireframe bounding box + center dot + label + highlight)
    if vis.probes {
        for probe in &overlay.probes {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Probe(probe.id));
            let col = if is_hl {
                HIGHLIGHT_COLOR
            } else {
                probe_palette_color(probe.id)
            };
            let width = if is_hl { 2.8 } else { 1.6 };
            let (min, max) = box_bounds_cells(probe.offset, probe.size);
            let tag = format!("{} [{}]", probe.label, probe.field_short());
            let lbl = (vis.labels || is_hl).then_some(tag.as_str());
            draw_wire_box_3d(
                &clipped,
                proj,
                min,
                max,
                egui::Stroke::new(width, col),
                lbl,
                col,
            );
            draw_compact_center_dot_3d(&clipped, proj, min, max, probe.size, col, is_hl);
        }
    }

    // 6. NTFF Huygens-box surfaces (distinct cyan 3D wireframe + label + highlight)
    if vis.ntff_boxes {
        for ntff in &overlay.ntff_probes {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Ntff(ntff.index));
            let col = if is_hl { HIGHLIGHT_COLOR } else { NTFF_COLOR };
            let width = if is_hl { 2.8 } else { 1.8 };
            let (min, max) = box_bounds_cells(ntff.offset, ntff.size);
            let tag = format!("NTFF: {}", ntff.label);
            let lbl = (vis.labels || is_hl).then_some(tag.as_str());
            draw_wire_box_3d(
                &clipped,
                proj,
                min,
                max,
                egui::Stroke::new(width, col),
                lbl,
                col,
            );
        }
    }

    // 7. Screen-anchored 3D X/Y/Z orientation triad (bottom-left)
    if vis.axes {
        paint_axis_triad_3d(&clipped, proj);
    }
}

const NTFF_COLOR: egui::Color32 = egui::Color32::from_rgb(0, 229, 255);

/// Paints a screen-anchored 3D orientation triad (`+X` red, `+Y` green, `+Z` blue) in the
/// bottom-left corner of `proj.rect` using the camera's exact `(right, up, forward)` basis.
fn paint_axis_triad_3d(painter: &egui::Painter, proj: &VolumeProjection3D) {
    if proj.rect.width() < 96.0 || proj.rect.height() < 96.0 {
        return;
    }
    let center = egui::pos2(proj.rect.left() + 44.0, proj.rect.bottom() - 44.0);
    let bg_radius = 34.0;
    painter.circle(
        center,
        bg_radius,
        egui::Color32::from_rgba_unmultiplied(12, 16, 24, 185),
        egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(110, 125, 150, 90)),
    );

    let arm_len = 24.0_f32;
    let mut axes = [
        ("X", Vector3::unit_x(), egui::Color32::from_rgb(245, 92, 92)),
        ("Y", Vector3::unit_y(), egui::Color32::from_rgb(92, 232, 125)),
        ("Z", Vector3::unit_z(), egui::Color32::from_rgb(92, 168, 255)),
    ];
    // Sort back-to-front by camera-forward depth so nearer axes draw on top.
    axes.sort_by(|a, b| {
        b.1.dot(proj.forward)
            .partial_cmp(&a.1.dot(proj.forward))
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    for (label, dir, color) in axes {
        let sx = dir.dot(proj.right) * arm_len;
        let sy = -dir.dot(proj.up) * arm_len;
        let tip = center + egui::vec2(sx, sy);
        let len2d = sx.hypot(sy);
        painter.line_segment([center, tip], egui::Stroke::new(2.0, color));
        painter.circle_filled(tip, 2.5, color);
        let label_pos = if len2d > 4.0 {
            tip + egui::vec2(sx / len2d, sy / len2d) * 7.5
        } else {
            tip + egui::vec2(6.0, -6.0)
        };
        painter.text(
            label_pos,
            egui::Align2::CENTER_CENTER,
            label,
            egui::FontId::monospace(10.5),
            color,
        );
    }
    painter.circle_filled(center, 2.2, egui::Color32::from_gray(210));
}

// ---------------------------------------------------------------------------
// 2D Slice Viewer Overlay Projection (matches Camera2D + GridLines)
// ---------------------------------------------------------------------------

pub struct SliceProjection2D<'a> {
    pub rect: egui::Rect,
    pub zoom: f32,
    pub offset: Vector2<f32>,
    pub aspect_ratio: f32,
    pub z_slice: usize,
    pub x_lines: &'a [f32],
    pub y_lines: &'a [f32],
}

impl SliceProjection2D<'_> {
    fn sample_line(lines: &[f32], idx: usize) -> f32 {
        if lines.is_empty() {
            return idx as f32;
        }
        lines[idx.min(lines.len() - 1)]
    }

    pub fn project_cell_rect(&self, x0: usize, x1: usize, y0: usize, y1: usize) -> egui::Rect {
        let px0 = Self::sample_line(self.x_lines, x0);
        let px1 = Self::sample_line(self.x_lines, x1);
        let py0 = Self::sample_line(self.y_lines, y0);
        let py1 = Self::sample_line(self.y_lines, y1);
        let a = self.project_phys(px0, py0);
        let b = self.project_phys(px1, py1);
        egui::Rect::from_two_pos(a, b)
    }

    fn project_phys(&self, x: f32, y: f32) -> egui::Pos2 {
        let ndc_x = (self.zoom / self.aspect_ratio) * (x + self.offset.x);
        let ndc_y = self.zoom * (y + self.offset.y);
        let sx = self.rect.left() + (ndc_x * 0.5 + 0.5) * self.rect.width();
        let sy = self.rect.top() + (0.5 - ndc_y * 0.5) * self.rect.height();
        egui::pos2(sx, sy)
    }
}

fn intersects_z(offset_z: usize, size_z: usize, z_slice: usize) -> bool {
    z_slice >= offset_z && z_slice < offset_z + size_z.max(1)
}

#[allow(clippy::too_many_arguments)]
fn paint_2d_box_overlay(
    clipped: &egui::Painter,
    proj: &SliceProjection2D<'_>,
    offset: [usize; 3],
    size: [usize; 3],
    base_color: egui::Color32,
    is_hl: bool,
    show_labels: bool,
    on_slice_tag: &str,
    off_slice_tag: &str,
) {
    let on_slice = intersects_z(offset[2], size[2], proj.z_slice);
    if !on_slice && !is_hl {
        return;
    }
    let base = if is_hl { HIGHLIGHT_COLOR } else { base_color };
    let col = if on_slice {
        base
    } else {
        egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 120)
    };
    let fill = egui::Color32::from_rgba_unmultiplied(
        base.r(),
        base.g(),
        base.b(),
        if is_hl { 58 } else if on_slice { 36 } else { 14 },
    );
    let r = proj.project_cell_rect(
        offset[0],
        offset[0] + size[0].max(1),
        offset[1],
        offset[1] + size[1].max(1),
    );
    let stroke_w = if is_hl { 2.6 } else { 1.8 };
    clipped.rect(r, 0.0, fill, egui::Stroke::new(stroke_w, col), egui::StrokeKind::Middle);
    if (show_labels || is_hl) && proj.rect.contains(r.center()) {
        let tag = if on_slice { on_slice_tag } else { off_slice_tag };
        draw_tag(clipped, r.left_top() + egui::vec2(2.0, -14.0), tag, col);
    }
}

/// Paints setup and probe bounding boxes over the 2D Z-slice viewport.
///
/// Elements intersecting `z_slice` are drawn at full opacity; any element explicitly highlighted
/// from the inspector panel is also drawn as a translucent ghost box with its Z range if it lies
/// on a different Z slice.
pub fn paint_2d_overlays(
    painter: &egui::Painter,
    proj: &SliceProjection2D<'_>,
    overlay: &SceneOverlay,
    vis: OverlayVisibility,
) {
    let clipped = painter.with_clip_rect(proj.rect);
    let sz = overlay.metadata.grid_size;

    // 1. CPML inner XY box
    if vis.pml_bounds && overlay.pml.enabled {
        let x0 = overlay.pml.x_neg;
        let x1 = sz.x.saturating_sub(overlay.pml.x_pos);
        let y0 = overlay.pml.y_neg;
        let y1 = sz.y.saturating_sub(overlay.pml.y_pos);
        if x0 < x1 && y0 < y1 {
            let r = proj.project_cell_rect(x0, x1, y0, y1);
            let col = egui::Color32::from_rgba_unmultiplied(160, 130, 220, 145);
            clipped.rect_stroke(r, 0.0, egui::Stroke::new(1.2, col), egui::StrokeKind::Middle);
        }
    }

    // 2. PEC sheets (full rect on plane, edge line if cross-sectioned, or ghost if highlighted)
    if vis.pec_sheets {
        for pec in &overlay.pec_sheets {
            let is_hl = vis.highlighted == Some(OverlayHighlight::PecSheet(pec.index));
            let (on_slice, rect_opt, z_note) = match pec.normal {
                Axis3D::Z => {
                    let on = pec.plane_index == proj.z_slice;
                    let r = (on || is_hl).then(|| {
                        proj.project_cell_rect(
                            pec.u_range.start,
                            pec.u_range.end,
                            pec.v_range.start,
                            pec.v_range.end,
                        )
                    });
                    (on, r, format!("z={}", pec.plane_index))
                }
                Axis3D::Y => {
                    let on = pec.v_range.contains(&proj.z_slice);
                    let r = (on || is_hl).then(|| {
                        proj.project_cell_rect(
                            pec.u_range.start,
                            pec.u_range.end,
                            pec.plane_index,
                            pec.plane_index,
                        )
                    });
                    (on, r, format!("z={}..{}", pec.v_range.start, pec.v_range.end))
                }
                Axis3D::X => {
                    let on = pec.v_range.contains(&proj.z_slice);
                    let r = (on || is_hl).then(|| {
                        proj.project_cell_rect(
                            pec.plane_index,
                            pec.plane_index,
                            pec.u_range.start,
                            pec.u_range.end,
                        )
                    });
                    (on, r, format!("z={}..{}", pec.v_range.start, pec.v_range.end))
                }
            };
            if let Some(r) = rect_opt {
                let base = if is_hl { HIGHLIGHT_COLOR } else { PEC_COLOR };
                let col = if on_slice {
                    base
                } else {
                    egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 120)
                };
                let fill = egui::Color32::from_rgba_unmultiplied(
                    base.r(),
                    base.g(),
                    base.b(),
                    if is_hl { 52 } else if on_slice { 36 } else { 14 },
                );
                let stroke_w = if is_hl { 2.6 } else { 1.6 };
                clipped.rect(r, 0.0, fill, egui::Stroke::new(stroke_w, col), egui::StrokeKind::Middle);
                if (vis.labels || is_hl) && proj.rect.contains(r.center()) {
                    let tag = if on_slice {
                        format!("PEC#{} ({:?}={})", pec.index, pec.normal, pec.plane_index)
                    } else {
                        format!("PEC#{} [{z_note}]", pec.index)
                    };
                    draw_tag(&clipped, r.left_top() + egui::vec2(2.0, -14.0), &tag, col);
                }
            }
        }
    }

    // 3. Lumped RLC / PEC elements
    if vis.lumped_elements {
        for elem in &overlay.lumped_elements {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Lumped(elem.index));
            let on_tag = format!("Lmp#{} {}", elem.index, elem.kind_label);
            let off_tag = format!(
                "Lmp#{} {} [z={}..{}]",
                elem.index,
                elem.kind_label,
                elem.offset[2],
                elem.offset[2] + elem.size[2].max(1),
            );
            paint_2d_box_overlay(
                &clipped,
                proj,
                elem.offset,
                elem.size,
                LUMPED_COLOR,
                is_hl,
                vis.labels,
                &on_tag,
                &off_tag,
            );
        }
    }

    // 4. Current sources
    if vis.sources {
        for src in &overlay.sources {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Source(src.index));
            let on_tag = format!("Src#{}({:?})", src.index, src.direction);
            let off_tag = format!(
                "Src#{}({:?}) [z={}..{}]",
                src.index,
                src.direction,
                src.offset[2],
                src.offset[2] + src.size[2].max(1),
            );
            paint_2d_box_overlay(
                &clipped,
                proj,
                src.offset,
                src.size,
                SOURCE_COLOR,
                is_hl,
                vis.labels,
                &on_tag,
                &off_tag,
            );
        }
    }

    // 5. Field probes
    if vis.probes {
        for probe in &overlay.probes {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Probe(probe.id));
            let on_tag = format!("{} [{}]", probe.label, probe.field_short());
            let off_tag = format!(
                "{} [z={}..{}]",
                probe.label,
                probe.offset[2],
                probe.offset[2] + probe.size[2].max(1),
            );
            paint_2d_box_overlay(
                &clipped,
                proj,
                probe.offset,
                probe.size,
                probe_palette_color(probe.id),
                is_hl,
                vis.labels,
                &on_tag,
                &off_tag,
            );
        }
    }

    // 6. NTFF Huygens-box surfaces
    if vis.ntff_boxes {
        for ntff in &overlay.ntff_probes {
            let is_hl = vis.highlighted == Some(OverlayHighlight::Ntff(ntff.index));
            let on_tag = format!("NTFF: {}", ntff.label);
            let off_tag = format!(
                "NTFF: {} [z={}..{}]",
                ntff.label,
                ntff.offset[2],
                ntff.offset[2] + ntff.size[2].max(1),
            );
            paint_2d_box_overlay(
                &clipped,
                proj,
                ntff.offset,
                ntff.size,
                NTFF_COLOR,
                is_hl,
                vis.labels,
                &on_tag,
                &off_tag,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Shared egui Inspector Widget for 3D / 2D Overlays & Elements
// ---------------------------------------------------------------------------

fn toggle_highlight(vis: &mut OverlayVisibility, target: OverlayHighlight) {
    if vis.highlighted == Some(target) {
        vis.highlighted = None;
    } else {
        vis.highlighted = Some(target);
    }
}

/// Reusable `egui` inspector widget for toggling 3D/2D setup overlays and interactively
/// highlighting individual field probes, current sources, PEC sheets, and lumped elements.
///
/// Used by both [`crate::running_driver::RunningSimDriver`] (`visualise_running`) and
/// `page_tests::scenario_ui::ScenarioDriver`.
pub fn render_overlays_widget(
    ui: &mut egui::Ui,
    id_prefix: &str,
    overlay: &SceneOverlay,
    vis: &mut OverlayVisibility,
) {
    ui.small("Click any row below to highlight its 3D / 2D bounding box if the layer is visible:");
    if vis.highlighted.is_some() && ui.small_button("Clear highlight").clicked() {
        vis.highlighted = None;
    }

    // 1. Field Probes
    egui::CollapsingHeader::new(
        egui::RichText::new(format!("Field Probes ({})", overlay.probes.len()))
            .color(probe_palette_color(0))
            .strong(),
    )
    .id_salt(format!("{id_prefix}:probes_hdr"))
    .default_open(!overlay.probes.is_empty())
    .show(ui, |ui| {
        if overlay.probes.is_empty() {
            ui.weak("No field probes registered.");
            return;
        }
        egui::Grid::new(format!("{id_prefix}:probes_table"))
            .num_columns(5)
            .striped(true)
            .spacing([6.0, 3.0])
            .show(ui, |ui| {
                ui.strong("Label");
                ui.strong("Field");
                ui.strong("Offset");
                ui.strong("Size");
                ui.strong("Op");
                ui.end_row();

                for probe in &overlay.probes {
                    let target = OverlayHighlight::Probe(probe.id);
                    let is_hl = vis.highlighted == Some(target);
                    let col = if is_hl {
                        HIGHLIGHT_COLOR
                    } else {
                        probe_palette_color(probe.id)
                    };
                    let text =
                        egui::RichText::new(format!("#{} {}", probe.id, probe.label)).color(col);
                    if ui.selectable_label(is_hl, text).clicked() {
                        vis.probes = true;
                        toggle_highlight(vis, target);
                    }
                    ui.monospace(probe.field_short());
                    ui.monospace(format!(
                        "({},{},{})",
                        probe.offset[0], probe.offset[1], probe.offset[2]
                    ));
                    ui.monospace(format!(
                        "{}×{}×{}",
                        probe.size[0], probe.size[1], probe.size[2]
                    ));
                    ui.monospace(probe.reduction_short());
                    ui.end_row();
                }
            });
    });

    // 2. Ntff Probes
    egui::CollapsingHeader::new(
        egui::RichText::new(format!("Ntff Probes ({})", overlay.ntff_probes.len()))
            .color(probe_palette_color(0))
            .strong(),
    )
    .id_salt(format!("{id_prefix}:ntff_probes_hdr"))
    .default_open(!overlay.ntff_probes.is_empty())
    .show(ui, |ui| {
        if overlay.ntff_probes.is_empty() {
            ui.weak("No ntff probes registered.");
            return;
        }
        egui::Grid::new(format!("{id_prefix}:probes_table"))
            .num_columns(5)
            .striped(true)
            .spacing([6.0, 3.0])
            .show(ui, |ui| {
                ui.strong("Label");
                ui.strong("Offset");
                ui.strong("Size");
                ui.strong("Total Freqs");
                ui.end_row();

                for probe in &overlay.ntff_probes {
                    let target = OverlayHighlight::Probe(probe.index);
                    let is_hl = vis.highlighted == Some(target);
                    let col = if is_hl {
                        HIGHLIGHT_COLOR
                    } else {
                        probe_palette_color(probe.index)
                    };
                    let text =
                        egui::RichText::new(format!("#{} {}", probe.index, probe.label)).color(col);
                    if ui.selectable_label(is_hl, text).clicked() {
                        vis.probes = true;
                        toggle_highlight(vis, target);
                    }
                    ui.monospace(format!(
                        "({},{},{})",
                        probe.offset[0], probe.offset[1], probe.offset[2]
                    ));
                    ui.monospace(format!(
                        "{}×{}×{}",
                        probe.size[0], probe.size[1], probe.size[2]
                    ));
                    ui.monospace(format!("{}", probe.num_freqs));
                    ui.end_row();
                }
            });
    });

    // 3. Current Sources
    egui::CollapsingHeader::new(
        egui::RichText::new(format!("Current Sources ({})", overlay.sources.len()))
            .color(SOURCE_COLOR)
            .strong(),
    )
    .id_salt(format!("{id_prefix}:sources_hdr"))
    .default_open(!overlay.sources.is_empty())
    .show(ui, |ui| {
        if overlay.sources.is_empty() {
            ui.weak("No current sources registered.");
            return;
        }
        egui::Grid::new(format!("{id_prefix}:sources_table"))
            .num_columns(4)
            .striped(true)
            .spacing([6.0, 3.0])
            .show(ui, |ui| {
                ui.strong("Source");
                ui.strong("Dir");
                ui.strong("Offset / Size");
                ui.strong("Value");
                ui.end_row();

                for src in &overlay.sources {
                    let target = OverlayHighlight::Source(src.index);
                    let is_hl = vis.highlighted == Some(target);
                    let col = if is_hl { HIGHLIGHT_COLOR } else { SOURCE_COLOR };
                    let text = egui::RichText::new(format!("Src#{}", src.index)).color(col);
                    if ui.selectable_label(is_hl, text).clicked() {
                        vis.sources = true;
                        toggle_highlight(vis, target);
                    }
                    ui.monospace(format!("{:?}", src.direction));
                    ui.monospace(format!(
                        "({},{},{}) + {}×{}×{}",
                        src.offset[0],
                        src.offset[1],
                        src.offset[2],
                        src.size[0],
                        src.size[1],
                        src.size[2],
                    ));
                    ui.monospace(format!("{:.3e}", src.value));
                    ui.end_row();
                }
            });
    });

    // 4. PEC Sheets
    egui::CollapsingHeader::new(
        egui::RichText::new(format!("PEC Sheets ({})", overlay.pec_sheets.len()))
            .color(PEC_COLOR)
            .strong(),
    )
    .id_salt(format!("{id_prefix}:pec_hdr"))
    .default_open(!overlay.pec_sheets.is_empty())
    .show(ui, |ui| {
        if overlay.pec_sheets.is_empty() {
            ui.weak("No PEC sheets registered.");
            return;
        }
        egui::Grid::new(format!("{id_prefix}:pec_table"))
            .num_columns(4)
            .striped(true)
            .spacing([6.0, 3.0])
            .show(ui, |ui| {
                ui.strong("Sheet");
                ui.strong("Plane");
                ui.strong("U");
                ui.strong("V");
                ui.end_row();

                for pec in &overlay.pec_sheets {
                    let target = OverlayHighlight::PecSheet(pec.index);
                    let is_hl = vis.highlighted == Some(target);
                    let col = if is_hl { HIGHLIGHT_COLOR } else { PEC_COLOR };
                    let text = egui::RichText::new(format!("PEC#{}", pec.index)).color(col);
                    if ui.selectable_label(is_hl, text).clicked() {
                        vis.pec_sheets = true;
                        toggle_highlight(vis, target);
                    }
                    ui.monospace(format!("{:?}={}", pec.normal, pec.plane_index));
                    ui.monospace(format!("{}..{}", pec.u_range.start, pec.u_range.end));
                    ui.monospace(format!("{}..{}", pec.v_range.start, pec.v_range.end));
                    ui.end_row();
                }
            });
    });

    // 5. Lumped RLC Elements
    egui::CollapsingHeader::new(
        egui::RichText::new(format!("Lumped Elements ({})", overlay.lumped_elements.len()))
            .color(LUMPED_COLOR)
            .strong(),
    )
    .id_salt(format!("{id_prefix}:lumped_hdr"))
    .default_open(!overlay.lumped_elements.is_empty())
    .show(ui, |ui| {
        if overlay.lumped_elements.is_empty() {
            ui.weak("No lumped elements registered.");
            return;
        }
        egui::Grid::new(format!("{id_prefix}:lumped_table"))
            .num_columns(4)
            .striped(true)
            .spacing([6.0, 3.0])
            .show(ui, |ui| {
                ui.strong("Elem");
                ui.strong("Kind");
                ui.strong("Dir");
                ui.strong("Offset / Size");
                ui.end_row();

                for elem in &overlay.lumped_elements {
                    let target = OverlayHighlight::Lumped(elem.index);
                    let is_hl = vis.highlighted == Some(target);
                    let col = if is_hl { HIGHLIGHT_COLOR } else { LUMPED_COLOR };
                    let text = egui::RichText::new(format!("Lmp#{}", elem.index)).color(col);
                    if ui.selectable_label(is_hl, text).clicked() {
                        vis.lumped_elements = true;
                        toggle_highlight(vis, target);
                    }
                    ui.monospace(&elem.kind_label);
                    ui.monospace(format!("{:?}", elem.direction));
                    ui.monospace(format!(
                        "({},{},{}) + {}×{}×{}",
                        elem.offset[0],
                        elem.offset[1],
                        elem.offset[2],
                        elem.size[0],
                        elem.size[1],
                        elem.size[2],
                    ));
                    ui.end_row();
                }
            });
    });
}
