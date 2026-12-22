//! Shared 3D and 2D setup/probe overlay model and `egui::Painter` renderers for
//! [`crate::layers::OverlayLayer`] and [`crate::scene_viewport::SceneViewport`].
//!
//! Extracts exact grid metadata, CPML boundaries, current sources, PEC sheets, lumped RLC elements,
//! and field probe bounding boxes directly from an [`ec_fdtd_3d::simulation::Simulation`] or
//! [`ec_fdtd_3d::runner::DiscreteScene`] so users can visually verify geometry and probe placement
//! directly over live GPU fields.

use std::ops::Range;

mod groups;
pub use groups::OverlayGroup;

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

use crate::ui::theme::{ViewportPalette, with_alpha};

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
    /// The [`OverlayGroup`] it belongs to, once grouped by declaration.
    pub group: Option<usize>,
}

/// Visual metadata for one lumped RLC / PEC circuit element.
#[derive(Clone, Debug, PartialEq)]
pub struct LumpedOverlay {
    pub index: usize,
    pub direction: Axis3D,
    pub offset: [usize; 3],
    pub size: [usize; 3],
    pub kind_label: String,
    /// The [`OverlayGroup`] it belongs to, once grouped by declaration.
    pub group: Option<usize>,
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
    /// PEC sheets and lumped elements gathered by the declaration that made them; empty until
    /// [`group_by_declaration`](Self::group_by_declaration).
    pub groups: Vec<OverlayGroup>,
}

/// Selects one specific setup/probe overlay element to emphasize in both 3D and 2D viewers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayHighlight {
    Probe(usize),
    Ntff(usize),
    Source(usize),
    PecSheet(usize),
    Lumped(usize),
    /// Every element of one [`OverlayGroup`].
    Group(usize),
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
            pec_sheets: false,
            lumped_elements: false,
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
            Some(OverlayHighlight::Group(i)) => i < overlay.groups.len(),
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
            groups: Vec::new(),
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
                group: None,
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
                group: None,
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
                group: None,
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
                group: None,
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
    /// Visual-only axis expansion `[sx, sy, sz]` matching `Camera3D::axis_scale`.
    pub axis_scale: [f32; 3],
}

impl VolumeProjection3D {
    /// Screen position of a point in cell-index coordinates.
    pub fn project(&self, index: Vector3<f32>) -> Option<egui::Pos2> {
        let w = self.frame.to_world(index);
        let ws = Vector3::new(
            w.x * self.axis_scale[0],
            w.y * self.axis_scale[1],
            w.z * self.axis_scale[2],
        );
        let rel = ws - self.position;
        let depth = rel.dot(self.forward);
        if depth <= 1e-6 {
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

/// Draws the box `min..max` as a wireframe, with `label` (in the stroke's colour) above its top face.
fn draw_wire_box_3d(
    painter: &egui::Painter,
    proj: &VolumeProjection3D,
    min: [f32; 3],
    max: [f32; 3],
    stroke: egui::Stroke,
    label: Option<&str>,
    vp: &ViewportPalette,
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
            draw_tag(painter, pos + egui::vec2(4.0, -12.0), text, stroke.color, vp);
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

fn draw_tag(
    painter: &egui::Painter,
    pos: egui::Pos2,
    text: &str,
    color: egui::Color32,
    vp: &ViewportPalette,
) {
    let font = egui::FontId::monospace(10.5);
    let galley = painter.layout_no_wrap(text.to_owned(), font, color);
    let bg_rect = egui::Rect::from_min_size(pos - egui::vec2(2.0, 1.0), galley.size() + egui::vec2(4.0, 2.0));
    painter.rect_filled(bg_rect, 2.0, vp.plate);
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
    vp: &ViewportPalette,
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
            let col = with_alpha(vp.pml, 130);
            draw_wire_box_3d(
                &clipped,
                proj,
                min,
                max,
                egui::Stroke::new(1.0, col),
                None,
                vp,
            );
        }
    }

    // 2. Zero-thickness 2D PEC sheets (drawn only when explicitly highlighted)
    for pec in &overlay.pec_sheets {
        let (is_hl, grouped) = member_highlight(
            vis,
            OverlayHighlight::PecSheet(pec.index),
            pec.group,
        );
        if !is_hl {
            continue;
        }
        let col = vp.highlight;
        let width = 2.6;
        let fill = with_alpha(col, 60);
        let half_t = 0.16;
        let (min, max, quad_corners) = pec_box_bounds_3d(pec, half_t);
        draw_quad_fill_3d(&clipped, proj, quad_corners, fill);
        let tag = format!("PEC#{} ({:?}={})", pec.index, pec.normal, pec.plane_index);
        let lbl = (!grouped).then_some(tag.as_str());
        draw_wire_box_3d(
            &clipped,
            proj,
            min,
            max,
            egui::Stroke::new(width, col),
            lbl,
            vp,
        );
    }

    // 3. Lumped RLC / PEC elements (drawn only when explicitly highlighted)
    for elem in &overlay.lumped_elements {
        let (is_hl, grouped) = member_highlight(
            vis,
            OverlayHighlight::Lumped(elem.index),
            elem.group,
        );
        if !is_hl {
            continue;
        }
        let col = vp.highlight;
        let width = 2.8;
        let (min, max) = box_bounds_cells(elem.offset, elem.size);
        let tag = format!("Lmp#{} {}", elem.index, elem.kind_label);
        let lbl = (!grouped).then_some(tag.as_str());
        draw_wire_box_3d(
            &clipped,
            proj,
            min,
            max,
            egui::Stroke::new(width, col),
            lbl,
            vp,
        );
        draw_compact_center_dot_3d(&clipped, proj, min, max, elem.size, col, true);
    }

    // 3b. Declaration groups (drawn only when explicitly highlighted)
    for g in &overlay.groups {
        let is_hl = vis.highlighted == Some(OverlayHighlight::Group(g.index));
        if !is_hl {
            continue;
        }
        let col = vp.highlight;
        let min = g.offset.map(|v| v as f32);
        let max = [0, 1, 2].map(|a| (g.offset[a] + g.size[a]) as f32);
        let tag = g.tag();
        draw_wire_box_3d(
            &clipped,
            proj,
            min,
            max,
            egui::Stroke::new(2.6, col),
            Some(tag.as_str()),
            vp,
        );
    }

    // 4. Current sources (3D wireframe bounding box + center dot + label + highlight)
    for src in &overlay.sources {
        let is_hl = vis.highlighted == Some(OverlayHighlight::Source(src.index));
        if !vis.sources && !is_hl {
            continue;
        }
        let col = if is_hl { vp.highlight } else { vp.source };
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
            vp,
        );
        draw_compact_center_dot_3d(&clipped, proj, min, max, src.size, col, is_hl);
    }

    // 5. Field probes (3D wireframe bounding box + center dot + label + highlight)
    for probe in &overlay.probes {
        let is_hl = vis.highlighted == Some(OverlayHighlight::Probe(probe.id));
        if !vis.probes && !is_hl {
            continue;
        }
        let col = if is_hl {
            vp.highlight
        } else {
            vp.probe(probe.id)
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
            vp,
        );
        draw_compact_center_dot_3d(&clipped, proj, min, max, probe.size, col, is_hl);
    }

    // 6. NTFF Huygens-box surfaces (distinct cyan 3D wireframe + label + highlight)
    for ntff in &overlay.ntff_probes {
        let is_hl = vis.highlighted == Some(OverlayHighlight::Ntff(ntff.index));
        if !vis.ntff_boxes && !is_hl {
            continue;
        }
        let col = if is_hl { vp.highlight } else { vp.ntff };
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
            vp,
        );
    }

    // 7. Screen-anchored 3D X/Y/Z orientation triad (bottom-left)
    if vis.axes {
        paint_axis_triad_3d(&clipped, proj, vp);
    }
}

/// Paints a screen-anchored 3D orientation triad (`+X` red, `+Y` green, `+Z` blue) in the
/// bottom-left corner of `proj.rect` using the camera's exact `(right, up, forward)` basis.
fn paint_axis_triad_3d(painter: &egui::Painter, proj: &VolumeProjection3D, vp: &ViewportPalette) {
    if proj.rect.width() < 96.0 || proj.rect.height() < 96.0 {
        return;
    }
    let center = egui::pos2(proj.rect.left() + 44.0, proj.rect.bottom() - 44.0);
    let bg_radius = 34.0;
    painter.circle(
        center,
        bg_radius,
        vp.plate,
        egui::Stroke::new(1.0, vp.plate_border),
    );

    let arm_len = 24.0_f32;
    let mut axes = [
        ("X", Vector3::unit_x(), vp.axis_x),
        ("Y", Vector3::unit_y(), vp.axis_y),
        ("Z", Vector3::unit_z(), vp.axis_z),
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
    painter.circle_filled(center, 2.2, vp.text_muted);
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

/// Whether an element is highlighted (itself or through its picked group), and whether it is
/// drawn as part of a group rather than on its own: grouped, and not picked individually.
fn member_highlight(
    vis: OverlayVisibility,
    own: OverlayHighlight,
    group: Option<usize>,
) -> (bool, bool) {
    let own_hl = vis.highlighted == Some(own);
    let group_hl = group.is_some_and(|g| vis.highlighted == Some(OverlayHighlight::Group(g)));
    (own_hl || group_hl, group.is_some() && !own_hl)
}

/// A group is drawn while any layer its elements belong to is on.
fn group_visible(g: &OverlayGroup, vis: OverlayVisibility) -> bool {
    (!g.pec_sheets.is_empty() && vis.pec_sheets) || (!g.lumped.is_empty() && vis.lumped_elements)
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
    vp: &ViewportPalette,
) {
    let on_slice = intersects_z(offset[2], size[2], proj.z_slice);
    if !on_slice && !is_hl {
        return;
    }
    let base = if is_hl { vp.highlight } else { base_color };
    let col = if on_slice {
        base
    } else {
        with_alpha(base, 120)
    };
    let fill = with_alpha(base, if is_hl { 58 } else if on_slice { 36 } else { 14 });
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
        draw_tag(clipped, r.left_top() + egui::vec2(2.0, -14.0), tag, col, vp);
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
    vp: &ViewportPalette,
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
            let col = with_alpha(vp.pml, 145);
            clipped.rect_stroke(r, 0.0, egui::Stroke::new(1.2, col), egui::StrokeKind::Middle);
        }
    }

    // 2. PEC sheets (full rect on plane, edge line if cross-sectioned, or ghost if highlighted)
    if vis.pec_sheets {
        for pec in &overlay.pec_sheets {
            let (is_hl, grouped) = member_highlight(
                vis,
                OverlayHighlight::PecSheet(pec.index),
                pec.group,
            );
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
                let base = if is_hl { vp.highlight } else { vp.pec };
                let col = if on_slice {
                    base
                } else {
                    with_alpha(base, 120)
                };
                let fill = with_alpha(base, if is_hl { 52 } else if on_slice { 36 } else { 14 });
                if grouped && !is_hl {
                    clipped.rect_filled(r, 0.0, fill);
                    continue;
                }
                let stroke_w = if is_hl { 2.6 } else { 1.6 };
                clipped.rect(r, 0.0, fill, egui::Stroke::new(stroke_w, col), egui::StrokeKind::Middle);
                if !grouped && (vis.labels || is_hl) && proj.rect.contains(r.center()) {
                    let tag = if on_slice {
                        format!("PEC#{} ({:?}={})", pec.index, pec.normal, pec.plane_index)
                    } else {
                        format!("PEC#{} [{z_note}]", pec.index)
                    };
                    draw_tag(
                        &clipped,
                        r.left_top() + egui::vec2(2.0, -14.0),
                        &tag,
                        col,
                        vp,
                    );
                }
            }
        }
    }

    // 3. Lumped RLC / PEC elements
    if vis.lumped_elements {
        for elem in &overlay.lumped_elements {
            let (is_hl, grouped) = member_highlight(
                vis,
                OverlayHighlight::Lumped(elem.index),
                elem.group,
            );
            if grouped {
                // Members of a picked group: outlines on this slice, no labels.
                if is_hl && intersects_z(elem.offset[2], elem.size[2], proj.z_slice) {
                    let r = proj.project_cell_rect(
                        elem.offset[0],
                        elem.offset[0] + elem.size[0].max(1),
                        elem.offset[1],
                        elem.offset[1] + elem.size[1].max(1),
                    );
                    let stroke = egui::Stroke::new(1.4, vp.highlight);
                    clipped.rect_stroke(r, 0.0, stroke, egui::StrokeKind::Middle);
                }
                continue;
            }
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
                vp.lumped,
                is_hl,
                vis.labels,
                &on_tag,
                &off_tag,
                vp,
            );
        }
    }

    // 3b. Declaration groups: an outline of everything a shape produced, labelled once
    for g in &overlay.groups {
        if !group_visible(g, vis) {
            continue;
        }
        let is_hl = vis.highlighted == Some(OverlayHighlight::Group(g.index));
        let on_slice = intersects_z(g.offset[2], g.size[2], proj.z_slice);
        if !on_slice && !is_hl {
            continue;
        }
        let base = if is_hl {
            vp.highlight
        } else if g.lumped.is_empty() {
            vp.pec
        } else {
            vp.lumped
        };
        let col = if on_slice { base } else { with_alpha(base, 120) };
        let r = proj.project_cell_rect(
            g.offset[0],
            g.offset[0] + g.size[0].max(1),
            g.offset[1],
            g.offset[1] + g.size[1].max(1),
        );
        let stroke = egui::Stroke::new(if is_hl { 2.6 } else { 1.6 }, col);
        clipped.rect_stroke(r, 0.0, stroke, egui::StrokeKind::Middle);
        if (vis.labels || is_hl) && proj.rect.contains(r.center()) {
            let tag = if on_slice {
                g.tag()
            } else {
                format!("{} [z={}..{}]", g.tag(), g.offset[2], g.offset[2] + g.size[2])
            };
            draw_tag(&clipped, r.left_top() + egui::vec2(2.0, -14.0), &tag, col, vp);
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
                &clipped, proj, src.offset, src.size, vp.source, is_hl, vis.labels, &on_tag,
                &off_tag, vp,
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
                vp.probe(probe.id),
                is_hl,
                vis.labels,
                &on_tag,
                &off_tag,
                vp,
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
                vp.ntff,
                is_hl,
                vis.labels,
                &on_tag,
                &off_tag,
                vp,
            );
        }
    }
}

