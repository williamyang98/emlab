//! Tessellates a [`PcbBoard`] into GPU-ready opaque (copper + PTH via barrels) and translucent
//! (dielectric slabs + solder mask) vertex/index buffers.

use std::f64::consts::TAU;

use bytemuck::{Pod, Zeroable};
use pcb_stackup::{DielectricKind, StackupLayerKind};

use crate::{
    CopperShape, FeatureRole, PcbBoard, Polarity,
    geometry::{hypot2, sample_arc_points},
    triangulate::triangulate_ring,
};

/// One GPU vertex for the 3D board preview.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BoardVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

/// CPU-side indexed mesh split into opaque (`0..opaque_index_count`) and translucent
/// (`opaque_index_count..indices.len()`) index ranges.
#[derive(Clone, Debug, Default)]
pub struct BoardMesh3d {
    pub vertices: Vec<BoardVertex>,
    pub indices: Vec<u32>,
    pub opaque_index_count: u32,
    /// Half-extent of the board in the X–Y plane (metres), for framing the orbit camera.
    pub radius_m: f32,
}

impl BoardMesh3d {
    pub fn translucent_range(&self) -> std::ops::Range<u32> {
        self.opaque_index_count..self.indices.len() as u32
    }
}

/// Cached triangulation of one polygon (shared with the 2D Board Inspector).
#[derive(Clone, Debug, Default)]
pub struct CachedPolygon {
    pub verts: Vec<[f64; 2]>,
    pub tris: Vec<[usize; 3]>,
}

/// Options controlling what is included in the 3D board mesh.
pub struct Mesh3dOptions<'a> {
    pub layer_visible: &'a [bool],
    pub show_pth_drills: bool,
    pub show_npth_drills: bool,
    pub fill_pours: bool,
    pub highlighted_net: Option<&'a str>,
    pub z_scale: f64,
    /// Opacity multiplier for translucent dielectric & solder-mask slabs (`0.0` = hidden, `1.0` = default).
    pub dielectric_alpha: f32,
}

/// Builds a centred 3D GPU mesh for `board` (origin at the board's X–Y–Z centre, coordinates in
/// metres with `Z` stretched by `opts.z_scale`).
pub fn build_board_mesh_3d(
    board: &PcbBoard,
    poly_cache: &[Vec<Option<CachedPolygon>>],
    opts: &Mesh3dOptions<'_>,
) -> BoardMesh3d {
    let mut b = MeshBuilder::default();

    let (bmin, bmax) = board
        .bounds_m()
        .unwrap_or(([-10e-3, -10e-3], [10e-3, 10e-3]));
    let cx = 0.5 * (bmin[0] + bmax[0]);
    let cy = 0.5 * (bmin[1] + bmax[1]);
    let z_spans = board.stackup.z_spans_from_bottom();
    let total_h = board.stackup.total_thickness_m();
    let cz = 0.5 * total_h * opts.z_scale;
    let map_z = |z: f64| -> f32 { (z * opts.z_scale - cz) as f32 };
    let map_xy = |p: [f64; 2]| -> [f32; 2] { [(p[0] - cx) as f32, (p[1] - cy) as f32] };

    let dim_others = opts.highlighted_net.is_some();
    // Small role-separation epsilon (visually invisible, ~100x above Depth32Float quantization).
    let eps = (1.5e-6 * opts.z_scale.max(1.0)) as f32;

    // -------------------------------------------------------------------------
    // 1. OPAQUE PASS: Copper layers + PTH via barrels
    // -------------------------------------------------------------------------
    for (l_idx, layer) in board.layers.iter().enumerate() {
        if !opts.layer_visible.get(l_idx).copied().unwrap_or(true) {
            continue;
        }
        let (z0_raw, z1_raw) = z_spans[layer.stackup_row];
        // Give 0-thickness PEC sheets a tiny visual thickness so top/bottom copper pops cleanly.
        let min_t = 0.015e-3;
        let base_z0 = map_z(z0_raw);
        let base_z1 = map_z(z1_raw.max(z0_raw + min_t));
        let base_rgb = layer_rgb(l_idx);

        for (f_idx, feat) in layer.features.iter().enumerate() {
            if feat.polarity != Polarity::Dark {
                continue;
            }
            if feat.role == FeatureRole::Pour && !opts.fill_pours {
                continue;
            }
            // Deterministic Z-hierarchy per layer: Pour < Trace < Pad, plus tiny per-feature
            // micro-stagger so overlapping trace corners / teardrops never Z-fight.
            let role_off = match feat.role {
                FeatureRole::Pour => 0.0,
                FeatureRole::Trace | FeatureRole::Unknown => eps,
                FeatureRole::Pad => 2.5 * eps,
            };
            let micro = ((f_idx % 64) as f32) * (0.012 * eps);
            let z0 = base_z0 - role_off - micro;
            let z1 = base_z1 + role_off + micro;
            let is_hl = opts
                .highlighted_net
                .is_some_and(|hn| feat.net.as_deref() == Some(hn));
            let col = if is_hl {
                [1.0, 0.86, 0.25, 1.0]
            } else if dim_others {
                let f = if feat.role == FeatureRole::Pour { 0.35 } else { 0.48 };
                [base_rgb[0] * f, base_rgb[1] * f, base_rgb[2] * f, 1.0]
            } else if feat.role == FeatureRole::Pour {
                [base_rgb[0] * 0.80, base_rgb[1] * 0.80, base_rgb[2] * 0.80, 1.0]
            } else {
                [base_rgb[0], base_rgb[1], base_rgb[2], 1.0]
            };

            match &feat.shape {
                CopperShape::Segment { a, b: end, width_m } => {
                    let pa = map_xy(*a);
                    let pb = map_xy(*end);
                    b.push_extruded_capsule(pa, pb, (0.5 * width_m) as f32, z0, z1, col);
                }
                CopperShape::Arc {
                    center,
                    radius_m,
                    start_rad,
                    sweep_rad,
                    width_m,
                } => {
                    let pts = sample_arc_points(*center, *radius_m, *start_rad, *sweep_rad);
                    let r = (0.5 * width_m) as f32;
                    for w in pts.windows(2) {
                        b.push_extruded_capsule(map_xy(w[0]), map_xy(w[1]), r, z0, z1, col);
                    }
                }
                CopperShape::Circle { center, radius_m } => {
                    b.push_cylinder(map_xy(*center), *radius_m as f32, z0, z1, 16, col);
                }
                CopperShape::RoundedRect {
                    center,
                    width_m,
                    height_m,
                    rotation_rad,
                    ..
                } => {
                    let c = map_xy(*center);
                    b.push_oriented_box(
                        c,
                        (0.5 * width_m) as f32,
                        (0.5 * height_m) as f32,
                        *rotation_rad as f32,
                        z0,
                        z1,
                        col,
                    );
                }
                CopperShape::Polygon { .. } => {
                    if let Some(poly) = poly_cache
                        .get(l_idx)
                        .and_then(|l| l.get(f_idx))
                        .and_then(|p| p.as_ref())
                    {
                        b.push_triangulated_slab(&poly.verts, &poly.tris, cx, cy, z0, z1, col);
                    }
                }
            }
        }
    }

    // PTH via barrels (opaque metallic gold cylinders)
    if opts.show_pth_drills {
        for d in &board.drills {
            if !d.plated {
                continue;
            }
            let lo = d.start_layer.min(d.end_layer);
            let hi = d.start_layer.max(d.end_layer);
            // Remember stackup rows are top-to-bottom (`lo` = higher Z, `hi` = lower Z).
            // Stand slightly proud of via pads (+4*eps) so barrel plating never Z-fights with pads.
            let z_top = map_z(z_spans[lo].1) + 4.0 * eps;
            let z_bot = map_z(z_spans[hi].0) - 4.0 * eps;
            let is_hl = opts
                .highlighted_net
                .is_some_and(|hn| d.net.as_deref() == Some(hn));
            let col = if is_hl {
                [1.0, 0.90, 0.30, 1.0]
            } else if dim_others {
                [0.45, 0.38, 0.22, 1.0]
            } else {
                [0.92, 0.76, 0.28, 1.0]
            };
            b.push_cylinder(
                map_xy(d.center),
                (0.5 * d.drill_diameter_m) as f32,
                z_bot,
                z_top,
                16,
                col,
            );
        }
    }

    let opaque_index_count = b.indices.len() as u32;

    // -------------------------------------------------------------------------
    // 2. TRANSLUCENT PASS: Dielectric slabs + Solder Mask + NPTH holes
    // -------------------------------------------------------------------------
    let outline_ring: Vec<[f64; 2]> = if board.outline.len() >= 3 {
        board.outline.clone()
    } else {
        vec![
            [bmin[0], bmin[1]],
            [bmax[0], bmin[1]],
            [bmax[0], bmax[1]],
            [bmin[0], bmax[1]],
        ]
    };
    let (out_verts, out_tris) = triangulate_ring(&outline_ring);

    let mut diel_idx = 0usize;
    if opts.dielectric_alpha > 0.005 {
        for (row, layer) in board.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric { kind, .. } = layer.kind {
                let (z0_raw, z1_raw) = z_spans[row];
                if z1_raw - z0_raw <= 1e-12 {
                    continue;
                }
                let z0_raw_f = map_z(z0_raw);
                let z1_raw_f = map_z(z1_raw);
                // Inset dielectric slabs slightly away from adjacent copper faces so they never fight.
                let inset = (2.0 * eps).min(0.15 * (z1_raw_f - z0_raw_f));
                let z0 = z0_raw_f + inset;
                let z1 = z1_raw_f - inset;
                let a = opts.dielectric_alpha.clamp(0.0, 1.0);
                let col = match kind {
                    DielectricKind::Dielectric if diel_idx.is_multiple_of(2) => {
                        [0.18, 0.48, 0.26, 0.28 * a]
                    }
                    DielectricKind::Dielectric => [0.24, 0.56, 0.32, 0.24 * a],
                    DielectricKind::SolderMask => [0.08, 0.44, 0.28, 0.16 * a],
                };
                if kind == DielectricKind::Dielectric {
                    diel_idx += 1;
                }
                b.push_extruded_prism(&out_verts, &out_tris, cx, cy, z0, z1, col);
            }
        }
    }

    if opts.show_npth_drills {
        let z_bot = map_z(0.0);
        let z_top = map_z(total_h);
        for d in &board.drills {
            if d.plated {
                continue;
            }
            b.push_cylinder(
                map_xy(d.center),
                (0.5 * d.drill_diameter_m) as f32,
                z_bot,
                z_top,
                16,
                [0.62, 0.65, 0.70, 0.45],
            );
        }
    }

    let rx = 0.5 * (bmax[0] - bmin[0]);
    let ry = 0.5 * (bmax[1] - bmin[1]);
    let rz = 0.5 * total_h * opts.z_scale;
    let radius_m = (rx * rx + ry * ry + rz * rz).sqrt().max(1e-3) as f32;

    BoardMesh3d {
        vertices: b.vertices,
        indices: b.indices,
        opaque_index_count,
        radius_m,
    }
}

fn layer_rgb(idx: usize) -> [f32; 3] {
    const PALETTE: [[f32; 3]; 6] = [
        [0.86, 0.30, 0.27], // F.Cu
        [0.27, 0.59, 0.90], // In1 / B.Cu
        [0.29, 0.73, 0.45], // In2
        [0.84, 0.61, 0.22], // In3 / B.Cu
        [0.67, 0.41, 0.86],
        [0.27, 0.75, 0.76],
    ];
    PALETTE[idx % PALETTE.len()]
}

#[derive(Default)]
struct MeshBuilder {
    vertices: Vec<BoardVertex>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn push_vert(&mut self, pos: [f32; 3], normal: [f32; 3], color: [f32; 4]) -> u32 {
        let id = self.vertices.len() as u32;
        self.vertices.push(BoardVertex { pos, normal, color });
        id
    }

    fn push_quad(&mut self, a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3], n: [f32; 3], col: [f32; 4]) {
        let base = self.vertices.len() as u32;
        self.push_vert(a, n, col);
        self.push_vert(b, n, col);
        self.push_vert(c, n, col);
        self.push_vert(d, n, col);
        self.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    #[allow(clippy::too_many_arguments)]
    fn push_oriented_box(
        &mut self,
        center: [f32; 2],
        hx: f32,
        hy: f32,
        rot: f32,
        z0: f32,
        z1: f32,
        col: [f32; 4],
    ) {
        let (s, c) = rot.sin_cos();
        let xform = |lx: f32, ly: f32| -> [f32; 2] {
            [center[0] + lx * c - ly * s, center[1] + lx * s + ly * c]
        };
        let p = [
            xform(-hx, -hy),
            xform(hx, -hy),
            xform(hx, hy),
            xform(-hx, hy),
        ];
        // Top & bottom faces
        self.push_quad(
            [p[0][0], p[0][1], z1],
            [p[1][0], p[1][1], z1],
            [p[2][0], p[2][1], z1],
            [p[3][0], p[3][1], z1],
            [0.0, 0.0, 1.0],
            col,
        );
        self.push_quad(
            [p[3][0], p[3][1], z0],
            [p[2][0], p[2][1], z0],
            [p[1][0], p[1][1], z0],
            [p[0][0], p[0][1], z0],
            [0.0, 0.0, -1.0],
            col,
        );
        // 4 side walls
        for i in 0..4 {
            let a = p[i];
            let b = p[(i + 1) % 4];
            let ex = b[0] - a[0];
            let ey = b[1] - a[1];
            let len = ex.hypot(ey).max(1e-9);
            let n = [ey / len, -ex / len, 0.0];
            self.push_quad(
                [a[0], a[1], z0],
                [b[0], b[1], z0],
                [b[0], b[1], z1],
                [a[0], a[1], z1],
                n,
                col,
            );
        }
    }

    /// Single non-overlapping extruded stadium/capsule (semicircle + straight sides + semicircle),
    /// eliminating self-Z-fighting between the segment body and its rounded endcaps.
    fn push_extruded_capsule(
        &mut self,
        a: [f32; 2],
        b: [f32; 2],
        r: f32,
        z0: f32,
        z1: f32,
        col: [f32; 4],
    ) {
        if r <= 1e-8 {
            return;
        }
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len = hypot2(dx as f64, dy as f64) as f32;
        if len <= 1e-7 {
            self.push_cylinder(a, r, z0, z1, 12, col);
            return;
        }
        let half_segs = 6usize;
        let base_ang = dy.atan2(dx);
        let mut ring: Vec<[f32; 2]> = Vec::with_capacity(2 * (half_segs + 1));
        // Semicircle around `b` from base_ang - pi/2 to base_ang + pi/2
        for i in 0..=half_segs {
            let t = i as f32 / half_segs as f32;
            let ang = base_ang - std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * t;
            let (s, c) = ang.sin_cos();
            ring.push([b[0] + r * c, b[1] + r * s]);
        }
        // Semicircle around `a` from base_ang + pi/2 to base_ang + 3*pi/2
        for i in 0..=half_segs {
            let t = i as f32 / half_segs as f32;
            let ang = base_ang + std::f32::consts::FRAC_PI_2 + std::f32::consts::PI * t;
            let (s, c) = ang.sin_cos();
            ring.push([a[0] + r * c, a[1] + r * s]);
        }

        let n = ring.len();
        let mid = [0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])];
        // Top cap fan (convex stadium)
        let top_c = self.push_vert([mid[0], mid[1], z1], [0.0, 0.0, 1.0], col);
        let top_base = self.vertices.len() as u32;
        for &p in &ring {
            self.push_vert([p[0], p[1], z1], [0.0, 0.0, 1.0], col);
        }
        for i in 0..n {
            let j = (i + 1) % n;
            self.indices
                .extend_from_slice(&[top_c, top_base + i as u32, top_base + j as u32]);
        }
        // Bottom cap fan
        let bot_c = self.push_vert([mid[0], mid[1], z0], [0.0, 0.0, -1.0], col);
        let bot_base = self.vertices.len() as u32;
        for &p in &ring {
            self.push_vert([p[0], p[1], z0], [0.0, 0.0, -1.0], col);
        }
        for i in 0..n {
            let j = (i + 1) % n;
            self.indices
                .extend_from_slice(&[bot_c, bot_base + j as u32, bot_base + i as u32]);
        }
        // Perimeter side walls
        for i in 0..n {
            let p0 = ring[i];
            let p1 = ring[(i + 1) % n];
            let ex = p1[0] - p0[0];
            let ey = p1[1] - p0[1];
            let el = ex.hypot(ey);
            if el <= 1e-9 {
                continue;
            }
            let normal = [ey / el, -ex / el, 0.0];
            self.push_quad(
                [p0[0], p0[1], z0],
                [p1[0], p1[1], z0],
                [p1[0], p1[1], z1],
                [p0[0], p0[1], z1],
                normal,
                col,
            );
        }
    }

    fn push_cylinder(
        &mut self,
        center: [f32; 2],
        radius: f32,
        z0: f32,
        z1: f32,
        segs: usize,
        col: [f32; 4],
    ) {
        if radius <= 1e-8 || segs < 3 {
            return;
        }
        let ring_pts: Vec<([f32; 2], [f32; 2])> = (0..segs)
            .map(|i| {
                let ang = (TAU * i as f64 / segs as f64) as f32;
                let (s, c) = ang.sin_cos();
                ([center[0] + radius * c, center[1] + radius * s], [c, s])
            })
            .collect();

        // Top & bottom caps
        let top_c = self.push_vert([center[0], center[1], z1], [0.0, 0.0, 1.0], col);
        let top_base = self.vertices.len() as u32;
        for &(p, _) in &ring_pts {
            self.push_vert([p[0], p[1], z1], [0.0, 0.0, 1.0], col);
        }
        for i in 0..segs {
            let a = top_base + i as u32;
            let b = top_base + ((i + 1) % segs) as u32;
            self.indices.extend_from_slice(&[top_c, a, b]);
        }

        let bot_c = self.push_vert([center[0], center[1], z0], [0.0, 0.0, -1.0], col);
        let bot_base = self.vertices.len() as u32;
        for &(p, _) in &ring_pts {
            self.push_vert([p[0], p[1], z0], [0.0, 0.0, -1.0], col);
        }
        for i in 0..segs {
            let a = bot_base + i as u32;
            let b = bot_base + ((i + 1) % segs) as u32;
            self.indices.extend_from_slice(&[bot_c, b, a]);
        }

        // Smooth cylindrical side wall
        let side_base = self.vertices.len() as u32;
        for &(p, n) in &ring_pts {
            self.push_vert([p[0], p[1], z0], [n[0], n[1], 0.0], col);
            self.push_vert([p[0], p[1], z1], [n[0], n[1], 0.0], col);
        }
        for i in 0..segs {
            let j = (i + 1) % segs;
            let i0 = side_base + (2 * i) as u32;
            let i1 = i0 + 1;
            let j0 = side_base + (2 * j) as u32;
            let j1 = j0 + 1;
            self.indices.extend_from_slice(&[i0, j0, j1, i0, j1, i1]);
        }
    }

    /// Top & bottom faces of a triangulated copper pour slab (no per-edge side walls on 300-vert
    /// pours keeps vertex count tiny and avoids drawing internal keyhole seam walls).
    #[allow(clippy::too_many_arguments)]
    fn push_triangulated_slab(
        &mut self,
        verts: &[[f64; 2]],
        tris: &[[usize; 3]],
        cx: f64,
        cy: f64,
        z0: f32,
        z1: f32,
        col: [f32; 4],
    ) {
        if tris.is_empty() {
            return;
        }
        let top_base = self.vertices.len() as u32;
        for p in verts {
            self.push_vert(
                [(p[0] - cx) as f32, (p[1] - cy) as f32, z1],
                [0.0, 0.0, 1.0],
                col,
            );
        }
        for &[a, b, c] in tris {
            self.indices
                .extend_from_slice(&[top_base + a as u32, top_base + b as u32, top_base + c as u32]);
        }

        let bot_base = self.vertices.len() as u32;
        for p in verts {
            self.push_vert(
                [(p[0] - cx) as f32, (p[1] - cy) as f32, z0],
                [0.0, 0.0, -1.0],
                col,
            );
        }
        for &[a, b, c] in tris {
            self.indices
                .extend_from_slice(&[bot_base + a as u32, bot_base + c as u32, bot_base + b as u32]);
        }
    }

    /// Full extruded prism (top + bottom + outer perimeter side walls) for dielectric slabs.
    #[allow(clippy::too_many_arguments)]
    fn push_extruded_prism(
        &mut self,
        verts: &[[f64; 2]],
        tris: &[[usize; 3]],
        cx: f64,
        cy: f64,
        z0: f32,
        z1: f32,
        col: [f32; 4],
    ) {
        self.push_triangulated_slab(verts, tris, cx, cy, z0, z1, col);
        let n = verts.len();
        if n < 3 {
            return;
        }
        for i in 0..n {
            let a = [(verts[i][0] - cx) as f32, (verts[i][1] - cy) as f32];
            let b = [
                (verts[(i + 1) % n][0] - cx) as f32,
                (verts[(i + 1) % n][1] - cy) as f32,
            ];
            let ex = b[0] - a[0];
            let ey = b[1] - a[1];
            let len = ex.hypot(ey);
            if len <= 1e-8 {
                continue;
            }
            let normal = [ey / len, -ex / len, 0.0];
            self.push_quad(
                [a[0], a[1], z0],
                [b[0], b[1], z0],
                [b[0], b[1], z1],
                [a[0], a[1], z1],
                normal,
                col,
            );
        }
    }
}
