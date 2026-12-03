//! Shared 3D and 2D setup/probe overlay model and `egui::Painter` renderers for
//! [`crate::volume_viewer::VolumeViewer`] and [`crate::ec_fdtd_3d_viewer::GridViewer`].
//!
//! Extracts exact grid metadata, CPML boundaries, current sources, PEC sheets, lumped RLC
//! elements, and field probe bounding boxes directly from an [`ec_fdtd_3d::simulation::Simulation`]
//! or [`ec_fdtd_3d::runner::Setup`] so users can visually verify geometry and probe placement
//! directly over live GPU fields.

use std::ops::Range;

use cgmath::{InnerSpace, Vector2, Vector3};
use ec_fdtd_3d::{
    lumped::LumpedKind,
    probes::{FieldComponent, ProbeReduction},
    runner::Setup,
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
    pub dt: f32,
    pub recorded_probe_samples: usize,
}

/// Complete setup & probe overlay snapshot rendered on top of the 3D/2D viewers.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneOverlay {
    pub metadata: SimulationMetadata,
    pub pml: PmlOverlay,
    pub probes: Vec<ProbeOverlay>,
    pub sources: Vec<SourceOverlay>,
    pub pec_sheets: Vec<PecOverlay>,
    pub lumped_elements: Vec<LumpedOverlay>,
}

/// Per-layer toggle state and optional highlighted probe index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OverlayVisibility {
    pub probes: bool,
    pub sources: bool,
    pub pec_sheets: bool,
    pub lumped_elements: bool,
    pub pml_bounds: bool,
    pub labels: bool,
    pub highlighted_probe: Option<usize>,
}

impl Default for OverlayVisibility {
    fn default() -> Self {
        Self {
            probes: true,
            sources: true,
            pec_sheets: true,
            lumped_elements: true,
            pml_bounds: true,
            labels: true,
            highlighted_probe: None,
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
    pub fn from_setup(setup: &Setup) -> Self {
        let g = &setup.grid;
        let (x0, lx, dx_min, dx_max) = axis_spacing_stats(g.grid_lines.x.cpu.as_slice().unwrap_or(&[]));
        let (y0, ly, dy_min, dy_max) = axis_spacing_stats(g.grid_lines.y.cpu.as_slice().unwrap_or(&[]));
        let (z0, lz, dz_min, dz_max) = axis_spacing_stats(g.grid_lines.z.cpu.as_slice().unwrap_or(&[]));
        let is_uniform = (dx_max - dx_min) <= dx_max.max(1e-12) * 1e-4
            && (dy_max - dy_min) <= dy_max.max(1e-12) * 1e-4
            && (dz_max - dz_min) <= dz_max.max(1e-12) * 1e-4;

        let pml = PmlOverlay {
            enabled: g.pml.is_enabled(),
            x_neg: g.pml.thickness.x.neg,
            x_pos: g.pml.thickness.x.pos,
            y_neg: g.pml.thickness.y.neg,
            y_pos: g.pml.thickness.y.pos,
            z_neg: g.pml.thickness.z.neg,
            z_pos: g.pml.thickness.z.pos,
            kappa_max: g.pml.kappa_max,
            epsilon_r_eff: g.pml.epsilon_r_eff,
        };

        let sources = setup
            .sources
            .iter()
            .enumerate()
            .map(|(index, s)| SourceOverlay {
                index,
                direction: s.cpu.direction,
                offset: [
                    s.cpu.offset.x as usize,
                    s.cpu.offset.y as usize,
                    s.cpu.offset.z as usize,
                ],
                size: [
                    s.cpu.size.x as usize,
                    s.cpu.size.y as usize,
                    s.cpu.size.z as usize,
                ],
                value: s.cpu.value,
            })
            .collect();

        let pec_sheets = setup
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

        let lumped_elements = setup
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

        Self {
            metadata: SimulationMetadata {
                grid_size: setup.size,
                physical_min: [x0, y0, z0],
                physical_extent: [lx, ly, lz],
                is_uniform,
                cell_spacing_min: [dx_min, dy_min, dz_min],
                cell_spacing_max: [dx_max, dy_max, dz_max],
                dt: g.dt,
                recorded_probe_samples: 0,
            },
            pml,
            probes: Vec::new(),
            sources,
            pec_sheets,
            lumped_elements,
        }
    }

    pub fn from_simulation(sim: &Simulation) -> Self {
        let mut overlay = Self::from_setup(sim.setup());
        overlay.metadata.recorded_probe_samples = sim.probes().recorded_samples();
        overlay.probes = sim
            .probes()
            .specs()
            .iter()
            .enumerate()
            .map(|(id, spec)| ProbeOverlay {
                id,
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
            })
            .collect();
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
}

impl VolumeProjection3D {
    pub fn project(&self, world: Vector3<f32>) -> Option<egui::Pos2> {
        let rel = world - self.position;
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

fn draw_quad_3d(
    painter: &egui::Painter,
    proj: &VolumeProjection3D,
    corners: [Vector3<f32>; 4],
    stroke: egui::Stroke,
    fill: egui::Color32,
) {
    let projected: [Option<egui::Pos2>; 4] = corners.map(|c| proj.project(c));
    if projected.iter().all(Option::is_some) {
        let pts: Vec<egui::Pos2> = projected.into_iter().flatten().collect();
        painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
    } else {
        for i in 0..4 {
            if let (Some(a), Some(b)) = (projected[i], projected[(i + 1) % 4]) {
                painter.line_segment([a, b], stroke);
            }
        }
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

    // 2. Zero-thickness 2D PEC sheets
    if vis.pec_sheets {
        let stroke = egui::Stroke::new(1.2, egui::Color32::from_rgba_unmultiplied(190, 215, 245, 190));
        let fill = egui::Color32::from_rgba_unmultiplied(150, 190, 235, 32);
        for pec in &overlay.pec_sheets {
            let p = pec.plane_index as f32;
            let u0 = pec.u_range.start as f32;
            let u1 = pec.u_range.end as f32;
            let v0 = pec.v_range.start as f32;
            let v1 = pec.v_range.end as f32;
            let corners = match pec.normal {
                Axis3D::X => [
                    Vector3::new(p, u0, v0),
                    Vector3::new(p, u1, v0),
                    Vector3::new(p, u1, v1),
                    Vector3::new(p, u0, v1),
                ],
                Axis3D::Y => [
                    Vector3::new(u0, p, v0),
                    Vector3::new(u1, p, v0),
                    Vector3::new(u1, p, v1),
                    Vector3::new(u0, p, v1),
                ],
                Axis3D::Z => [
                    Vector3::new(u0, v0, p),
                    Vector3::new(u1, v0, p),
                    Vector3::new(u1, v1, p),
                    Vector3::new(u0, v1, p),
                ],
            };
            draw_quad_3d(&clipped, proj, corners, stroke, fill);
        }
    }

    // 3. Lumped RLC / PEC elements
    if vis.lumped_elements {
        let col = egui::Color32::from_rgb(255, 210, 64);
        for elem in &overlay.lumped_elements {
            let (min, max) = box_bounds_cells(elem.offset, elem.size);
            let lbl = vis.labels.then_some(elem.kind_label.as_str());
            draw_wire_box_3d(&clipped, proj, min, max, egui::Stroke::new(1.8, col), lbl, col);
        }
    }

    // 4. Current sources
    if vis.sources {
        let col = egui::Color32::from_rgb(255, 92, 128);
        for src in &overlay.sources {
            let (min, max) = box_bounds_cells(src.offset, src.size);
            let tag = format!("Src#{}({:?})", src.index, src.direction);
            let lbl = vis.labels.then_some(tag.as_str());
            draw_wire_box_3d(&clipped, proj, min, max, egui::Stroke::new(2.0, col), lbl, col);
        }
    }

    // 5. Field probes (location + exact box extent + highlighted probe emphasis)
    if vis.probes {
        for probe in &overlay.probes {
            let is_hl = vis.highlighted_probe == Some(probe.id);
            let col = if is_hl {
                egui::Color32::from_rgb(255, 255, 110)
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
            // Draw center dot for compact / point probes so 1x1x1 probes remain easy to locate.
            if probe.size[0] <= 2 && probe.size[1] <= 2 && probe.size[2] <= 2 {
                let center = Vector3::new(
                    0.5 * (min[0] + max[0]),
                    0.5 * (min[1] + max[1]),
                    0.5 * (min[2] + max[2]),
                );
                if let Some(pos) = proj.project(center)
                    && proj.rect.contains(pos)
                {
                    clipped.circle_filled(pos, if is_hl { 4.5 } else { 3.0 }, col);
                }
            }
        }
    }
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

/// Paints setup and probe boxes intersecting the active `z_slice` over the 2D slice viewport.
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

    // 2. PEC sheets intersecting z_slice
    if vis.pec_sheets {
        let stroke = egui::Stroke::new(1.4, egui::Color32::from_rgba_unmultiplied(190, 215, 245, 200));
        let fill = egui::Color32::from_rgba_unmultiplied(150, 190, 235, 36);
        for pec in &overlay.pec_sheets {
            let rect_opt = match pec.normal {
                Axis3D::Z if pec.plane_index == proj.z_slice => Some(proj.project_cell_rect(
                    pec.u_range.start,
                    pec.u_range.end,
                    pec.v_range.start,
                    pec.v_range.end,
                )),
                Axis3D::Y if pec.v_range.contains(&proj.z_slice) => Some(proj.project_cell_rect(
                    pec.u_range.start,
                    pec.u_range.end,
                    pec.plane_index,
                    pec.plane_index,
                )),
                Axis3D::X if pec.v_range.contains(&proj.z_slice) => Some(proj.project_cell_rect(
                    pec.plane_index,
                    pec.plane_index,
                    pec.u_range.start,
                    pec.u_range.end,
                )),
                _ => None,
            };
            if let Some(r) = rect_opt {
                clipped.rect(r, 0.0, fill, stroke, egui::StrokeKind::Middle);
            }
        }
    }

    // 3. Lumped RLC elements intersecting z_slice
    if vis.lumped_elements {
        let col = egui::Color32::from_rgb(255, 210, 64);
        let fill = egui::Color32::from_rgba_unmultiplied(255, 210, 64, 40);
        for elem in &overlay.lumped_elements {
            if !intersects_z(elem.offset[2], elem.size[2], proj.z_slice) {
                continue;
            }
            let r = proj.project_cell_rect(
                elem.offset[0],
                elem.offset[0] + elem.size[0].max(1),
                elem.offset[1],
                elem.offset[1] + elem.size[1].max(1),
            );
            clipped.rect(r, 0.0, fill, egui::Stroke::new(1.8, col), egui::StrokeKind::Middle);
            if vis.labels && proj.rect.contains(r.left_top()) {
                draw_tag(&clipped, r.left_top() + egui::vec2(2.0, -14.0), &elem.kind_label, col);
            }
        }
    }

    // 4. Current sources intersecting z_slice
    if vis.sources {
        let col = egui::Color32::from_rgb(255, 92, 128);
        let fill = egui::Color32::from_rgba_unmultiplied(255, 92, 128, 45);
        for src in &overlay.sources {
            if !intersects_z(src.offset[2], src.size[2], proj.z_slice) {
                continue;
            }
            let r = proj.project_cell_rect(
                src.offset[0],
                src.offset[0] + src.size[0].max(1),
                src.offset[1],
                src.offset[1] + src.size[1].max(1),
            );
            clipped.rect(r, 0.0, fill, egui::Stroke::new(2.0, col), egui::StrokeKind::Middle);
            if vis.labels && proj.rect.contains(r.left_top()) {
                let tag = format!("Src#{}({:?})", src.index, src.direction);
                draw_tag(&clipped, r.left_top() + egui::vec2(2.0, -14.0), &tag, col);
            }
        }
    }

    // 5. Field probes (full highlight when intersecting z_slice; faint ghost outline otherwise if highlighted)
    if vis.probes {
        for probe in &overlay.probes {
            let on_slice = intersects_z(probe.offset[2], probe.size[2], proj.z_slice);
            let is_hl = vis.highlighted_probe == Some(probe.id);
            if !on_slice && !is_hl {
                continue;
            }
            let base = if is_hl {
                egui::Color32::from_rgb(255, 255, 110)
            } else {
                probe_palette_color(probe.id)
            };
            let col = if on_slice {
                base
            } else {
                egui::Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), 110)
            };
            let fill = egui::Color32::from_rgba_unmultiplied(
                base.r(),
                base.g(),
                base.b(),
                if is_hl { 55 } else if on_slice { 32 } else { 12 },
            );
            let r = proj.project_cell_rect(
                probe.offset[0],
                probe.offset[0] + probe.size[0].max(1),
                probe.offset[1],
                probe.offset[1] + probe.size[1].max(1),
            );
            let stroke_w = if is_hl { 2.6 } else { 1.6 };
            clipped.rect(r, 0.0, fill, egui::Stroke::new(stroke_w, col), egui::StrokeKind::Middle);
            if vis.labels || is_hl {
                let anchor = r.left_top() + egui::vec2(2.0, -14.0);
                if proj.rect.contains(r.center()) {
                    let tag = if on_slice {
                        format!("{} [{}]", probe.label, probe.field_short())
                    } else {
                        format!(
                            "{} [z={}..{}]",
                            probe.label,
                            probe.offset[2],
                            probe.offset[2] + probe.size[2]
                        )
                    };
                    draw_tag(&clipped, anchor, &tag, col);
                }
            }
        }
    }
}
