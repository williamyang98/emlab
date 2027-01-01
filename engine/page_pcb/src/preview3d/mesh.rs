//! Tessellates a [`PcbBoard`] into GPU-ready opaque (copper + PTH via barrels) and translucent
//! (dielectric slabs + solder mask) vertex/index buffers.

use std::{collections::BTreeMap, f64::consts::TAU, sync::Arc};

use bytemuck::{Pod, Zeroable};
use pcb_stackup::{DielectricAppearance, DielectricKind, PcbRole, PcbTheme, StackupLayerKind};

use crate::highlight::{FADED, FADED_POUR, Highlight};
use pcb_import::{
    CopperShape, FeatureRole, PcbBoard, Polarity,
    geometry::{hypot2, sample_arc_points},
    triangulate::{polygon_signed_area, triangulate_polygon},
};

/// One GPU vertex for the 3D board preview.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BoardVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
    /// Normalized depth-priority tie-breaker in `[0, 1]` (`Pour < Trace < Pad < Via`) applied as
    /// a tiny view-space bias in `board3d.wgsl`.
    pub priority: f32,
    /// Index into [`CopperMaps::maps`] of the one that is on it, or -1.
    pub map: f32,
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

/// What is left of the opacity of dielectrics while something is highlighted. There are several over each other.
const FADED_DIELECTRIC: f32 = 0.3;
/// And over a map, whose colours have to be those of its scale.
const DIELECTRIC_OVER_MAP: f32 = 0.08;

/// Copper with a map that has nothing to say about it.
const UNMAPPED: [f32; 4] = [0.45, 0.45, 0.45, 1.0];

/// Cached triangulation of one polygon (shared with the board in 2D).
#[derive(Clone, Debug, Default)]
pub struct CachedPolygon {
    pub verts: Vec<[f64; 2]>,
    pub tris: Vec<[usize; 3]>,
}

impl CachedPolygon {
    /// Triangulates a closed ring, which may have notches, with holes inside it.
    pub fn of_polygon(outer: &[[f64; 2]], holes: &[Vec<[f64; 2]>]) -> Self {
        let (verts, tris) = triangulate_polygon(outer, holes);
        Self { verts, tris }
    }
}

/// A see-through region with vertical sides, such as that of a via.
#[derive(Clone, Debug, PartialEq)]
pub struct Volume {
    /// Seen from above, in board coordinates (metres).
    pub outline: Vec<[f64; 2]>,
    /// Lowest and highest point, from the bottom of the board (metres).
    pub z_m: [f64; 2],
    pub color: [f32; 4],
}

/// A stretch of the barrel of a via with a colour of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct BarrelPart {
    /// Lowest and highest point, from the bottom of the board (metres).
    pub z_m: [f64; 2],
    pub color: [f32; 3],
}

/// A picture on the copper of one layer.
pub struct CopperMap {
    /// Of the layer in the stackup.
    pub row: usize,
    /// The only net that it is on, or all of them.
    pub net: Option<String>,
    /// Row by row from the lowest y. Copper under empty pixels is grey.
    pub image: egui::ColorImage,
}

/// How opaque a pixel of [`CopperMaps`] is whose cell is one with its neighbours. They have no line between them.
pub const JOINED_ALPHA: u8 = 200;

/// Pictures on the copper, all with the same size and on the same part of the board.
pub struct CopperMaps {
    /// The lowest and the highest corner of that part (metres).
    pub corners_m: [[f64; 2]; 2],
    pub maps: Vec<CopperMap>,
    /// Each pixel is a cell of a mesh. They take the place of the copper, as flat sheets with lines between the cells.
    pub is_cells: bool,
    /// For each of the maps, the colour of what leads from a cell to the next one in x and in y. Alpha is how wide it is,
    /// without an effect on the colour, or 0 if there is nothing. Empty if none are shown.
    pub links: Vec<[egui::ColorImage; 2]>,
}

impl CopperMaps {
    fn on(&self, row: usize, net: Option<&str>) -> Option<usize> {
        self.maps.iter().position(|map| map.row == row && (map.net.is_none() || map.net.as_deref() == net))
    }
}

/// Options controlling what is included in the 3D board mesh.
pub struct Mesh3dOptions<'a> {
    pub layer_visible: &'a [bool],
    pub show_pth_drills: bool,
    pub show_npth_drills: bool,
    pub fill_pours: bool,
    pub highlight: &'a Highlight,
    pub z_scale: f64,
    /// Opacity multiplier for translucent dielectric & solder-mask slabs (`0.0` = hidden, `1.0` = default).
    pub dielectric_alpha: f32,
    /// Active shared PCB colour theme (`KiCad`, `Altium`, `Copper`).
    pub theme: PcbTheme,
    pub volumes: &'a [Volume],
    /// All but the copper that they are on is see-through, whatever is highlighted.
    pub maps: Option<&'a Arc<CopperMaps>>,
    /// Vias with colours of their own, by the index of their hole.
    pub barrels: &'a BTreeMap<usize, Vec<BarrelPart>>,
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

    let fades_others = opts.highlight.is_some() || opts.maps.is_some();
    let pal = opts.theme.palette();

    // -------------------------------------------------------------------------
    // 1. Copper layers + PTH via barrels: opaque, or see-through if something else is highlighted
    // -------------------------------------------------------------------------
    let mut faded = MeshBuilder::default();
    // The cells of a mesh take the place of all copper
    let is_mesh = opts.maps.is_some_and(|maps| maps.is_cells);
    for (l_idx, layer) in board.layers.iter().enumerate() {
        if is_mesh || !opts.layer_visible.get(l_idx).copied().unwrap_or(true) {
            continue;
        }
        let (z0_raw, z1_raw) = z_spans[layer.stackup_row];
        // Give 0-thickness PEC sheets a tiny visual thickness so top/bottom copper pops cleanly.
        let min_t = 0.015e-3;
        let base_z0 = map_z(z0_raw);
        let base_z1 = map_z(z1_raw.max(z0_raw + min_t));

        for (f_idx, feat) in layer.features.iter().enumerate() {
            if feat.polarity != Polarity::Dark {
                continue;
            }
            if feat.role == FeatureRole::Pour && !opts.fill_pours {
                continue;
            }
            // Deterministic view-space depth priority per layer: Pour < Trace < Pad < Via, plus a
            // small per-feature tie-breaker so overlapping trace corners / teardrops never fight.
            let micro = ((f_idx % 64) as f32) / 64.0;
            let pcb_role = match feat.role {
                FeatureRole::Pour => PcbRole::Pour,
                FeatureRole::Trace => PcbRole::Trace,
                FeatureRole::Pad => PcbRole::Pad,
                FeatureRole::Unknown => PcbRole::Other,
            };
            let z0 = base_z0;
            let z1 = base_z1;
            let map = opts.maps.and_then(|maps| maps.on(layer.stackup_row, feat.net.as_deref()));
            let is_hl = opts.maps.is_none() && opts.highlight.has_feature(feat);
            let is_pour = feat.role == FeatureRole::Pour;
            let b = if fades_others && !is_hl && map.is_none() { &mut faded } else { &mut b };
            b.priority = pcb_role.depth_priority(micro);
            b.map = map.map_or(-1.0, |map| map as f32);
            let col = if map.is_some() {
                UNMAPPED
            } else if is_hl {
                let h = pal.highlight;
                [h[0], h[1], h[2], 1.0]
            } else if fades_others {
                let [r, g, b] = pal.copper_layer_rgb(l_idx);
                [r, g, b, if is_pour { FADED_POUR } else { FADED }]
            } else {
                pal.copper_rgba(l_idx, is_pour)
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

    for (index, map) in opts.maps.iter().filter(|maps| maps.is_cells).flat_map(|maps| maps.maps.iter().enumerate()) {
        let is_shown = |(at, layer): (usize, &pcb_import::CopperLayer)| {
            layer.stackup_row == map.row && opts.layer_visible.get(at).copied().unwrap_or(true)
        };
        if let Some(maps) = opts.maps.filter(|_| board.layers.iter().enumerate().any(is_shown)) {
            let [[x0, y0], [x1, y1]] = maps.corners_m.map(map_xy);
            let z = map_z(z_spans[map.row].1);
            b.map = index as f32;
            b.push_quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], [0.0, 0.0, 1.0], UNMAPPED);
        }
    }
    b.map = -1.0;
    // PTH via barrels (opaque metallic gold cylinders)
    if opts.show_pth_drills {
        for (d_idx, d) in board.drills.iter().enumerate() {
            if !d.plated {
                continue;
            }
            let lo = d.start_layer.min(d.end_layer);
            let hi = d.start_layer.max(d.end_layer);
            // Remember stackup rows are top-to-bottom (`lo` = higher Z, `hi` = lower Z).
            let z_top = map_z(z_spans[lo].1);
            let z_bot = map_z(z_spans[hi].0);
            if let Some(parts) = opts.barrels.get(&d_idx) {
                b.priority = PcbRole::Via.depth_priority((d_idx % 64) as f32 / 64.0);
                for BarrelPart { z_m, color: [red, green, blue] } in parts {
                    let [low, high] = z_m.map(map_z);
                    let radius = (0.5 * d.drill_diameter_m) as f32;
                    b.push_hole(d.ends().map(map_xy), radius, low, high, [*red, *green, *blue, 1.0]);
                }
                continue;
            }
            // Once it is solved, those without a colour aren't part of the mesh
            if is_mesh && !opts.barrels.is_empty() {
                continue;
            }
            let is_hl = opts.highlight.has_drill(d);
            let b = if fades_others && !is_hl { &mut faded } else { &mut b };
            b.priority = PcbRole::Via.depth_priority((d_idx % 64) as f32 / 64.0);
            let col = if is_hl {
                let h = pal.via_highlight;
                [h[0], h[1], h[2], 1.0]
            } else if fades_others {
                let [r, g, b, _] = pal.via_rgba();
                [r, g, b, FADED]
            } else {
                pal.via_rgba()
            };
            b.push_hole(d.ends().map(map_xy), (0.5 * d.drill_diameter_m) as f32, z_bot, z_top, col);
        }
    }

    let opaque_index_count = b.indices.len() as u32;
    b.append(faded);

    // -------------------------------------------------------------------------
    // 2. TRANSLUCENT PASS: Faded copper + Dielectric slabs + Solder Mask + NPTH holes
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
    let board_shape = CachedPolygon::of_polygon(&outline_ring, &board.cutouts);

    let mut diel_idx = 0usize;
    b.priority = PcbRole::Dielectric.depth_priority(0.0);
    if opts.dielectric_alpha > 0.005 {
        for (row, layer) in board.stackup.layers.iter().enumerate() {
            if let StackupLayerKind::Dielectric { kind, material, .. } = &layer.kind {
                let (z0_raw, z1_raw) = z_spans[row];
                if z1_raw - z0_raw <= 1e-12 {
                    continue;
                }
                let z0 = map_z(z0_raw);
                let z1 = map_z(z1_raw);
                let fade = match opts.maps {
                    Some(_) => DIELECTRIC_OVER_MAP,
                    None if fades_others => FADED_DIELECTRIC,
                    None => 1.0,
                };
                let a = fade * opts.dielectric_alpha.clamp(0.0, 1.0);
                let app = DielectricAppearance::classify(
                    *kind,
                    material,
                    &layer.name,
                    diel_idx,
                    false,
                );
                let col = pal.dielectric_rgba_scaled(app, a);
                if *kind == DielectricKind::Dielectric {
                    diel_idx += 1;
                }
                b.push_extruded_prism(&board_shape, &outline_ring, &board.cutouts, [cx, cy], [z0, z1], col);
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
            let col = [0.62, 0.65, 0.70, if fades_others { FADED } else { 0.45 }];
            b.push_hole(d.ends().map(map_xy), (0.5 * d.drill_diameter_m) as f32, z_bot, z_top, col);
        }
    }

    // Last, so that the board doesn't cover them
    for volume in opts.volumes {
        let shape = CachedPolygon::of_polygon(&volume.outline, &[]);
        b.push_extruded_prism(&shape, &volume.outline, &[], [cx, cy], volume.z_m.map(map_z), volume.color);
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

struct MeshBuilder {
    vertices: Vec<BoardVertex>,
    indices: Vec<u32>,
    priority: f32,
    map: f32,
}

impl Default for MeshBuilder {
    fn default() -> Self {
        Self { vertices: Vec::new(), indices: Vec::new(), priority: 0.0, map: -1.0 }
    }
}

impl MeshBuilder {
    fn append(&mut self, other: Self) {
        let first = self.vertices.len() as u32;
        self.vertices.extend(other.vertices);
        self.indices.extend(other.indices.into_iter().map(|i| first + i));
    }

    fn push_vert(&mut self, pos: [f32; 3], normal: [f32; 3], color: [f32; 4]) -> u32 {
        let id = self.vertices.len() as u32;
        self.vertices.push(BoardVertex {
            pos,
            normal,
            color,
            priority: self.priority,
            map: self.map,
        });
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

    /// A round hole, or a slot if its ends are apart.
    fn push_hole(&mut self, [a, b]: [[f32; 2]; 2], r: f32, z0: f32, z1: f32, col: [f32; 4]) {
        if a == b {
            self.push_cylinder(a, r, z0, z1, 16, col);
        } else {
            self.push_extruded_capsule(a, b, r, z0, z1, col);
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

    /// Full extruded prism (top + bottom + side walls, also round `holes`) for dielectric slabs. `shape` is
    /// the triangulated polygon.
    fn push_extruded_prism(
        &mut self,
        shape: &CachedPolygon,
        outer: &[[f64; 2]],
        holes: &[Vec<[f64; 2]>],
        [cx, cy]: [f64; 2],
        [z0, z1]: [f32; 2],
        col: [f32; 4],
    ) {
        self.push_triangulated_slab(&shape.verts, &shape.tris, cx, cy, z0, z1, col);
        self.push_walls(outer, true, [cx, cy], [z0, z1], col);
        for hole in holes {
            self.push_walls(hole, false, [cx, cy], [z0, z1], col);
        }
    }

    /// Side walls along a ring that face away from it, or with `faces_out` off, into it.
    fn push_walls(&mut self, ring: &[[f64; 2]], faces_out: bool, [cx, cy]: [f64; 2], [z0, z1]: [f32; 2], col: [f32; 4]) {
        let n = ring.len();
        if n < 3 {
            return;
        }
        let is_forward = (polygon_signed_area(ring) > 0.0) == faces_out;
        for i in 0..n {
            let ends = if is_forward { [i, (i + 1) % n] } else { [(i + 1) % n, i] };
            let [a, b] = ends.map(|k| [(ring[k][0] - cx) as f32, (ring[k][1] - cy) as f32]);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_notch_in_an_outline_is_not_filled() {
        // Both windings, as an outline can have either
        let mut ring = vec![[0.0, 0.0], [9.0, 0.0], [9.0, 6.0], [6.0, 6.0], [6.0, 2.0], [3.0, 2.0], [3.0, 6.0], [0.0, 6.0]];
        for _ in 0..2 {
            let polygon = CachedPolygon::of_polygon(&ring, &[]);
            let is_filled = |p: [f64; 2]| {
                polygon.tris.iter().any(|tri| {
                    let [a, b, c] = tri.map(|i| polygon.verts[i]);
                    let side = |a: [f64; 2], b: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]);
                    let sides = [side(a, b), side(b, c), side(c, a)];
                    sides.iter().all(|s| *s >= 0.0) || sides.iter().all(|s| *s <= 0.0)
                })
            };
            assert!(!is_filled([4.5, 4.0]));
            assert!([[1.5, 5.0], [7.5, 5.0], [4.5, 1.0]].into_iter().all(is_filled));
            ring.reverse();
        }
    }

    #[test]
    fn cutouts_go_through_the_board() {
        let mut board = PcbBoard::demo_4layer_single_ended();
        let cutout = vec![[1e-3, 3e-3], [3e-3, 3e-3], [3e-3, 5e-3], [1e-3, 5e-3]];
        let mesh = |board: &PcbBoard| {
            let opts = Mesh3dOptions {
                layer_visible: &[false; 4],
                show_pth_drills: false,
                show_npth_drills: false,
                fill_pours: true,
                highlight: &Highlight::default(),
                z_scale: 1.0,
                dielectric_alpha: 1.0,
                theme: PcbTheme::default(),
                volumes: &[],
                maps: None,
                barrels: &BTreeMap::new(),
            };
            build_board_mesh_3d(board, &[], &opts)
        };
        // Area of the triangles that face up, over all dielectrics, and of the walls of 2 mm
        let areas = |mesh: &BoardMesh3d| {
            let (mut up, mut walls) = (0.0, 0.0);
            for tri in mesh.indices.as_chunks::<3>().0 {
                let [a, b, c] = [0, 1, 2].map(|k| &mesh.vertices[tri[k] as usize]);
                let [u, v] = [b, c].map(|p| [0, 1, 2].map(|k| f64::from(p.pos[k] - a.pos[k])));
                let cross = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
                let area = 0.5 * cross.iter().map(|x| x * x).sum::<f64>().sqrt();
                if a.normal[2] > 0.5 { up += area } else if a.normal[2].abs() < 0.5 { walls += area }
            }
            (up, walls)
        };
        let whole = areas(&mesh(&board));
        board.cutouts.push(cutout);
        let cut = areas(&mesh(&board));
        let dielectrics = board.stackup.layers.iter().filter(|l| l.is_dielectric());
        let (n, height) = dielectrics.fold((0.0, 0.0), |(n, h), l| (n + 1.0, h + l.thickness_m));
        assert!((whole.0 - cut.0 - n * 4e-6).abs() < 1e-9, "{whole:?} {cut:?}");
        assert!((cut.1 - whole.1 - height * 8e-3).abs() < 1e-9, "{whole:?} {cut:?}");
    }

    /// Only what is highlighted hides what is behind it.
    #[test]
    fn everything_but_the_highlighted_net_is_see_through() {
        let board = PcbBoard::demo_4layer_single_ended();
        let mesh = |highlight: &Highlight| {
            let opts = Mesh3dOptions {
                layer_visible: &[],
                show_pth_drills: true,
                show_npth_drills: true,
                fill_pours: true,
                highlight,
                z_scale: 1.0,
                dielectric_alpha: 1.0,
                theme: PcbTheme::default(),
                volumes: &[],
                maps: None,
                barrels: &BTreeMap::new(),
            };
            build_board_mesh_3d(&board, &[], &opts)
        };
        let all = mesh(&Highlight::None);
        let one = mesh(&Highlight::Nets(vec!["SIG1".into()]));
        assert_eq!(one.indices.len(), all.indices.len());
        assert!(0 < one.opaque_index_count && one.opaque_index_count < all.opaque_index_count);
        let alpha = |mesh: &BoardMesh3d, i: usize| mesh.vertices[mesh.indices[i] as usize].color[3];
        for i in 0..one.indices.len() {
            assert_eq!(alpha(&one, i) == 1.0, i < one.opaque_index_count as usize);
        }
    }

    #[test]
    fn a_map_is_only_on_the_copper_that_it_is_about() {
        let board = PcbBoard::demo_4layer_single_ended();
        let image = egui::ColorImage::new([1, 1], vec![egui::Color32::RED]);
        let map = CopperMap { row: 0, net: Some("SIG1".into()), image };
        let maps = Arc::new(CopperMaps { corners_m: [[0.0; 2], [1.0; 2]], maps: vec![map], is_cells: false, links: Vec::new() });
        let parts = [[0.0, 0.8e-3], [0.8e-3, 1.6e-3]].map(|z_m| BarrelPart { z_m, color: [1.0, 0.0, 0.0] });
        let hole = board.drills.iter().position(|hole| hole.net.as_deref() == Some("SIG1")).unwrap();
        let barrels = BTreeMap::from([(hole, parts.to_vec())]);
        let opts = Mesh3dOptions {
            layer_visible: &[],
            show_pth_drills: true,
            show_npth_drills: true,
            fill_pours: true,
            // It doesn't stand out next to a map
            highlight: &Highlight::Nets(vec!["GND".into()]),
            z_scale: 1.0,
            dielectric_alpha: 0.0,
            theme: PcbTheme::default(),
            volumes: &[],
            maps: Some(&maps),
            barrels: &barrels,
        };
        let mesh = build_board_mesh_3d(&board, &[], &opts);
        let (_, top_m) = board.stackup.z_spans_from_bottom()[0];
        let half_m = 0.5 * board.stackup.total_thickness_m();
        let mapped: Vec<&BoardVertex> = mesh.vertices.iter().filter(|v| v.map >= 0.0).collect();
        assert!(!mapped.is_empty());
        assert!(mapped.iter().all(|v| f64::from(v.pos[2]) > top_m - half_m - 0.1e-3), "all of it is on the top layer");
        let copper = (0..mesh.opaque_index_count as usize).map(|i| &mesh.vertices[mesh.indices[i] as usize]);
        let is_red = |v: &&BoardVertex| v.map < 0.0 && v.color == [1.0, 0.0, 0.0, 1.0];
        assert!(copper.clone().any(|v| is_red(&v)), "the via has the colour of its load");
        let highlight = PcbTheme::default().palette().highlight;
        assert!(copper.into_iter().all(|v| v.color[..3] != highlight[..3]));
    }

    #[test]
    fn the_cells_of_a_mesh_take_the_place_of_the_copper() {
        let board = PcbBoard::demo_4layer_single_ended();
        let map = |row: usize| {
            let image = egui::ColorImage::new([1, 1], vec![egui::Color32::RED]);
            CopperMap { row, net: Some("SIG1".into()), image }
        };
        let rows: Vec<usize> = board.layers.iter().map(|layer| layer.stackup_row).collect();
        let corners_m = [[1e-3; 2], [3e-3; 2]];
        let maps = Arc::new(CopperMaps { corners_m, maps: vec![map(rows[0]), map(rows[1])], is_cells: true, links: Vec::new() });
        let opts = Mesh3dOptions {
            // Without the second layer
            layer_visible: &[true, false],
            show_pth_drills: false,
            show_npth_drills: false,
            fill_pours: true,
            highlight: &Highlight::default(),
            z_scale: 1.0,
            dielectric_alpha: 0.0,
            theme: PcbTheme::default(),
            volumes: &[],
            maps: Some(&maps),
            barrels: &BTreeMap::new(),
        };
        let mesh = build_board_mesh_3d(&board, &[], &opts);
        assert_eq!(mesh.opaque_index_count, 6, "a flat sheet, and no copper");
        assert!(mesh.vertices[..4].iter().all(|vertex| vertex.map == 0.0));
        let width = mesh.vertices[1].pos[0] - mesh.vertices[0].pos[0];
        assert!((width - 2e-3).abs() < 1e-8, "{width}");
    }
}
