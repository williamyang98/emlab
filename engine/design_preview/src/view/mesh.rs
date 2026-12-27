//! A [`Preview`] as triangles for the GPU: solids as meshes, cuts as primitives the fragment
//! shader tests each pixel against (so holes need no triangulation), in model units: centred on
//! the board and scaled to fit a unit sphere.

use bytemuck::{Pod, Zeroable};
use cgmath::{InnerSpace, Quaternion, Rad, Rotation, Rotation3, Vector3};
use ec_fdtd_3d::{Profile2d, Shape};
use gpu_common::primitives::Axis3D;
use pcb_stackup::{DielectricAppearance, PcbRole, PcbTheme};

use crate::{Features, HoleGrid, Look, Part, Preview, Step};

/// Segments round a cylinder's circumference.
const CYLINDER_SEGMENTS: usize = 28;
/// Drawn thickness of a copper sheet, as a share of the board's drawn height.
const SHEET_SHARE: f64 = 0.018;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// RGBA, 8 bits each.
    pub color: [u8; 4],
    /// The solid's cuts: offset into [`CpuMesh::cut_lists`] and count.
    pub cuts: [u32; 2],
    /// Which opacity it takes, [`Class`], in the low byte; its feature's bit number (see
    /// [`Features`]) in the next; and above them the index of its layer in the stackup plus one,
    /// or 0 when it isn't on just one.
    pub class: u32,
    /// Normalised view-space depth priority in `[0, 1]` (`Dielectric < Pour < Trace < Pad < Via`)
    /// so coplanar faces and sidewalls never Z-fight in `preview.wgsl`.
    pub priority: f32,
}

/// What sets a solid's opacity: solid copper is always opaque, the rest take the widget's
/// settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Class {
    Solid = 0,
    Dielectric = 1,
    SolderMask = 2,
    Plane = 3,
    Pour = 4,
}

impl Class {
    pub fn of(look: Look) -> Self {
        match look {
            Look::Dielectric => Self::Dielectric,
            Look::SolderMask => Self::SolderMask,
            Look::Plane { hides: true } => Self::Plane,
            Look::Pour { hides: true } => Self::Pour,
            _ => Self::Solid,
        }
    }
}

/// A cut for the shader: `a.w` is the kind. A box (0) is `a.xyz..b.xyz`. An upright cylinder (1)
/// is centre `a.xy`, radius `a.z`, heights `b.xy`. A box turned about `z` (2) is centre `a.xy`,
/// angle `a.z`, half sizes `b.xy` and heights `b.zw`. A [`HoleGrid`] (3) has a crossing at `a.xy`, angle `a.z`, pitch
/// `b.x`, holes of `b.y` and heights `b.zw`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CutPrimitive {
    pub a: [f32; 4],
    pub b: [f32; 4],
}

/// A see-through solid's indices, drawn back to front.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TranslucentRange {
    pub first_index: u32,
    pub index_count: u32,
    pub centre: [f32; 3],
}

/// Everything the GPU draws, in model units.
#[derive(Clone, Debug, PartialEq)]
pub struct CpuMesh {
    /// How thick a sheet (a zero-thickness copper layer) is drawn, in drawn metres.
    pub sheet_m: f64,
    pub vertices: Vec<Vertex>,
    /// Opaque solids first, then each see-through one.
    pub indices: Vec<u32>,
    pub opaque_index_count: u32,
    pub translucent: Vec<TranslucentRange>,
    pub cuts: Vec<CutPrimitive>,
    pub cut_lists: Vec<u32>,
    /// Each single feature's bounds, by bit number, in model units: min and max corners.
    pub feature_bounds: [Option<[[f32; 3]; 2]>; Features::EACH.len()],
    /// World (metres) to model units: `(p - centre) * scale`.
    pub centre: Vector3<f64>,
    pub scale: f64,
}

impl CpuMesh {
    pub fn to_model(&self, p: Vector3<f64>) -> Vector3<f32> {
        ((p - self.centre) * self.scale).cast().unwrap_or(Vector3::new(0.0, 0.0, 0.0))
    }
}

fn rgb_to_u8(rgb: [f32; 3]) -> [u8; 4] {
    [
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
        255,
    ]
}

/// The colour of a part under `theme`. The opacity of the see-through classes is the widget's to
/// set.
fn color_of(look: Look, cu_ord: usize, diel_stripe: usize, theme: PcbTheme) -> [u8; 4] {
    let pal = theme.palette();
    let dielectric = |appearance| {
        let c = pal.dielectric_rgba(appearance);
        rgb_to_u8([c[0], c[1], c[2]])
    };
    match look {
        Look::Dielectric if diel_stripe.is_multiple_of(2) => dielectric(DielectricAppearance::Core),
        Look::Dielectric => dielectric(DielectricAppearance::Inner),
        Look::SolderMask => dielectric(DielectricAppearance::SolderMask),
        Look::Plane { .. } | Look::Pour { .. } => rgb_to_u8(pal.copper_rgb(cu_ord, true)),
        Look::Trace | Look::Pad { functional: true } => rgb_to_u8(pal.copper_rgb(cu_ord, false)),
        Look::Pad { functional: false } => {
            let c = pal.copper_rgb(cu_ord, true);
            rgb_to_u8([c[0] * 0.88, c[1] * 0.88, c[2] * 0.88])
        }
        Look::Via => rgb_to_u8(pal.via_gold),
        Look::Unwanted => [222, 76, 62, 255],
        Look::Problem => [238, 48, 48, 255],
        Look::Other => [160, 160, 160, 255],
        Look::Cut => [0, 0, 0, 0],
    }
}

/// Builds the mesh of `preview` coloured with `theme`.
pub fn build_mesh<P: Part, S, N>(preview: &Preview<P, S, N>, theme: PcbTheme) -> CpuMesh {
    let b = &preview.bounds;
    let centre = 0.5 * (b.min + b.max);
    let sheet = SHEET_SHARE * (b.max.z - b.min.z).max(1e-9);
    // Fit what is drawn: a sheet on the board's face is half its drawn thickness proud of it.
    let drawn = (b.max - b.min) + Vector3::new(0.0, 0.0, sheet);
    let radius = (0.5 * drawn.magnitude()).max(1e-9);
    let mut mesh = CpuMesh {
        vertices: Vec::new(),
        indices: Vec::new(),
        opaque_index_count: 0,
        translucent: Vec::new(),
        cuts: Vec::new(),
        cut_lists: Vec::new(),
        centre,
        scale: 1.0 / radius,
        sheet_m: sheet,
        feature_bounds: [None; Features::EACH.len()],
    };

    // Cuts first, so each solid can name the ones that reach it.
    let mut cut_index = vec![u32::MAX; preview.solids.len()];
    for (i, solid) in preview.solids.iter().enumerate() {
        let cut = match &solid.step {
            Step::Add { .. } => continue,
            Step::Cut { .. } => cut_primitive(&mesh, &solid.shape, sheet),
            Step::CutGrid(grid) => grid_primitive(&mesh, grid, &solid.shape, sheet),
        };
        cut_index[i] = mesh.cuts.len() as u32;
        mesh.cuts.push(cut);
    }

    // Map stackup copper layer indices to 0-based copper ordinals (0 = top copper, 1 = next, ...).
    let mut copper_layers: Vec<usize> = preview
        .solids
        .iter()
        .filter(|s| matches!(s.part.look(), Look::Plane { .. } | Look::Pour { .. } | Look::Trace | Look::Pad { .. }))
        .filter_map(|s| s.part.layer())
        .collect();
    copper_layers.sort_unstable();
    copper_layers.dedup();

    let mut opaque = Vec::new();
    let mut translucent = Vec::new();
    let mut diel_stripe = 0usize;
    for (i, solid) in preview.solids.iter().enumerate() {
        let Step::Add { .. } = solid.step else { continue };
        let cu_ord = solid
            .part
            .layer()
            .and_then(|l| copper_layers.binary_search(&l).ok())
            .unwrap_or(0);
        let look = solid.part.look();
        let stripe = diel_stripe;
        if look == Look::Dielectric {
            diel_stripe += 1;
        }
        let color = color_of(look, cu_ord, stripe, theme);
        let tie = (i as f32) / (preview.solids.len().max(1) as f32);
        let pcb_role = match look {
            Look::Dielectric | Look::SolderMask => PcbRole::Dielectric,
            Look::Plane { .. } | Look::Pour { .. } => PcbRole::Pour,
            Look::Trace => PcbRole::Trace,
            Look::Pad { .. } => PcbRole::Pad,
            Look::Via | Look::Unwanted | Look::Problem => PcbRole::Via,
            Look::Cut | Look::Other => PcbRole::Other,
        };
        let priority = pcb_role.depth_priority(tie);
        let class = Class::of(look);
        let bit = solid.part.features().bit().unwrap_or(0);
        let layer = solid.part.layer().map_or(0, |l| l as u32 + 1);
        let first = mesh.cut_lists.len() as u32;
        mesh.cut_lists.extend(preview.cuts_of(i).map(|j| cut_index[j]));
        let cuts = [first, mesh.cut_lists.len() as u32 - first];
        let mut indices = Vec::new();
        let first_vertex = mesh.vertices.len();
        add_shape(&mut mesh, &mut indices, &solid.shape, sheet, color, cuts);
        for v in &mut mesh.vertices[first_vertex..] {
            v.class = class as u32 | bit << 8 | layer << 16;
            v.priority = priority;
            let b = mesh.feature_bounds[bit as usize].get_or_insert([v.position; 2]);
            for k in 0..3 {
                b[0][k] = b[0][k].min(v.position[k]);
                b[1][k] = b[1][k].max(v.position[k]);
            }
        }
        if class != Class::Solid {
            let c = mesh.to_model(solid.shape.aabb().centre());
            translucent.push((indices, [c.x, c.y, c.z]));
        } else {
            opaque.extend(indices);
        }
    }
    mesh.opaque_index_count = opaque.len() as u32;
    mesh.indices = opaque;
    for (indices, centre) in translucent {
        mesh.translucent.push(TranslucentRange {
            first_index: mesh.indices.len() as u32,
            index_count: indices.len() as u32,
            centre,
        });
        mesh.indices.extend(indices);
    }
    mesh
}

trait AabbCentre {
    fn centre(&self) -> Vector3<f64>;
}

impl AabbCentre for ec_fdtd_3d::Aabb {
    fn centre(&self) -> Vector3<f64> {
        0.5 * (self.min + self.max)
    }
}

fn cut_primitive(mesh: &CpuMesh, shape: &Shape, sheet: f64) -> CutPrimitive {
    let s = mesh.scale;
    let m = |p: Vector3<f64>| mesh.to_model(p);
    // Reach past the drawn thickness of the sheets the cut goes through.
    let pad = 0.5 * sheet + 1e-9;
    match shape {
        Shape::Cylinder { axis: Axis3D::Z, center, radius, height } => {
            let c = m(*center);
            let half = ((0.5 * height + pad) * s) as f32;
            CutPrimitive {
                a: [c.x, c.y, (*radius * s) as f32, 1.0],
                b: [c.z - half, c.z + half, 0.0, 0.0],
            }
        }
        Shape::Transformed { inner, translation, rotation } if matches!(**inner, Shape::Box { .. }) => {
            let Shape::Box { min, max } = **inner else { unreachable!() };
            let c = m(*translation);
            let angle = 2.0 * rotation.v.z.atan2(rotation.s);
            CutPrimitive {
                a: [c.x, c.y, angle as f32, 2.0],
                b: [
                    (0.5 * (max.x - min.x) * s) as f32,
                    (0.5 * (max.y - min.y) * s) as f32,
                    c.z + ((min.z - pad) * s) as f32,
                    c.z + ((max.z + pad) * s) as f32,
                ],
            }
        }
        other => {
            let a = other.aabb();
            let (lo, hi) = (m(a.min - Vector3::new(0.0, 0.0, pad)), m(a.max + Vector3::new(0.0, 0.0, pad)));
            CutPrimitive {
                a: [lo.x, lo.y, lo.z, 0.0],
                b: [hi.x, hi.y, hi.z, 0.0],
            }
        }
    }
}

fn grid_primitive(mesh: &CpuMesh, grid: &HoleGrid, shape: &Shape, sheet: f64) -> CutPrimitive {
    let (s, b) = (mesh.scale, shape.aabb());
    let pad = Vector3::new(0.0, 0.0, 0.5 * sheet + 1e-9);
    let [x, y] = grid.crossing;
    let c = mesh.to_model(Vector3::new(x, y, 0.0));
    let [z0, z1] = [b.min - pad, b.max + pad].map(|p| mesh.to_model(p).z);
    CutPrimitive {
        a: [c.x, c.y, grid.angle as f32, 3.0],
        b: [(grid.pitch_m * s) as f32, (grid.hole_m * s) as f32, z0, z1],
    }
}

fn add_shape(
    mesh: &mut CpuMesh,
    indices: &mut Vec<u32>,
    shape: &Shape,
    sheet: f64,
    color: [u8; 4],
    cuts: [u32; 2],
) {
    let identity = Quaternion::new(1.0, 0.0, 0.0, 0.0);
    match shape {
        Shape::Box { min, max } => add_box(mesh, indices, *min, *max, Vector3::new(0.0, 0.0, 0.0), identity, color, cuts),
        Shape::Sheet { normal: Axis3D::Z, coord, u_range, v_range } => {
            let min = Vector3::new(u_range.0, v_range.0, coord - 0.5 * sheet);
            let max = Vector3::new(u_range.1, v_range.1, coord + 0.5 * sheet);
            add_box(mesh, indices, min, max, Vector3::new(0.0, 0.0, 0.0), identity, color, cuts);
        }
        Shape::Sheet2d {
            normal: Axis3D::Z,
            coord,
            profile: Profile2d::Capsule { a, b, radius },
        } => {
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            let len = dx.hypot(dy);
            if len <= 1e-12 {
                add_cylinder(
                    mesh,
                    indices,
                    Vector3::new(a[0], a[1], *coord),
                    *radius,
                    sheet,
                    color,
                    cuts,
                );
            } else {
                let angle = dy.atan2(dx);
                let rot = Quaternion::from_angle_z(Rad(angle));
                let mid = Vector3::new(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), *coord);
                add_box(
                    mesh,
                    indices,
                    Vector3::new(-0.5 * len, -*radius, -0.5 * sheet),
                    Vector3::new(0.5 * len, *radius, 0.5 * sheet),
                    mid,
                    rot,
                    color,
                    cuts,
                );
                add_cylinder(mesh, indices, Vector3::new(a[0], a[1], *coord), *radius, sheet, color, cuts);
                add_cylinder(mesh, indices, Vector3::new(b[0], b[1], *coord), *radius, sheet, color, cuts);
            }
        }
        Shape::Extruded2d { axis, range, profile: Profile2d::Polygon { vertices } } => {
            add_prism(mesh, indices, *axis, *range, vertices, color, cuts);
        }
        Shape::Sheet2d { normal, coord, profile: Profile2d::Polygon { vertices } } => {
            let range = (coord - 0.5 * sheet, coord + 0.5 * sheet);
            add_prism(mesh, indices, *normal, range, vertices, color, cuts);
        }
        Shape::Cylinder { axis: Axis3D::Z, center, radius, height } => {
            add_cylinder(mesh, indices, *center, *radius, *height, color, cuts);
        }
        Shape::Transformed { inner, translation, rotation } if matches!(**inner, Shape::Box { .. }) => {
            let Shape::Box { min, max } = **inner else { unreachable!() };
            add_box(mesh, indices, min, max, *translation, *rotation, color, cuts);
        }
        other => {
            let a = other.aabb();
            add_box(mesh, indices, a.min, a.max, Vector3::new(0.0, 0.0, 0.0), identity, color, cuts);
        }
    }
}

/// A convex polygon from one end of `range` to the other along `axis`.
fn add_prism(
    mesh: &mut CpuMesh,
    indices: &mut Vec<u32>,
    axis: Axis3D,
    range: (f64, f64),
    polygon: &[[f64; 2]],
    color: [u8; 4],
    cuts: [u32; 2],
) {
    let point = |[u, v]: [f64; 2], along: f64| match axis {
        Axis3D::X => Vector3::new(along, u, v),
        Axis3D::Y => Vector3::new(u, along, v),
        Axis3D::Z => Vector3::new(u, v, along),
    };
    if polygon.len() < 3 {
        return;
    }
    // Anticlockwise as seen from the far end
    let next = |k: usize| polygon[(k + 1) % polygon.len()];
    let doubled_area: f64 = (0..polygon.len()).map(|k| polygon[k][0] * next(k)[1] - next(k)[0] * polygon[k][1]).sum();
    let is_turned = (doubled_area < 0.0) != (axis == Axis3D::Y);
    let corners: Vec<[f64; 2]> = if is_turned { polygon.iter().rev().copied().collect() } else { polygon.to_vec() };
    let far = point([0.0, 0.0], 1.0);
    for k in 0..corners.len() {
        let (a, b) = (corners[k], corners[(k + 1) % corners.len()]);
        let side = [point(a, range.0), point(b, range.0), point(b, range.1), point(a, range.1)];
        let normal = (side[1] - side[0]).cross(far);
        if normal.magnitude2() > 0.0 {
            add_quad(mesh, indices, side, normal.normalize(), color, cuts);
        }
    }
    // The ends as fans, two triangles at a time
    for k in (1..corners.len() - 1).step_by(2) {
        let fan = [corners[0], corners[k], corners[k + 1], corners[(k + 2) % corners.len()]];
        add_quad(mesh, indices, fan.map(|c| point(c, range.1)), far, color, cuts);
        let [a, b, c, d] = fan.map(|c| point(c, range.0));
        add_quad(mesh, indices, [a, d, c, b], -far, color, cuts);
    }
}

#[allow(clippy::too_many_arguments)]
fn add_box(
    mesh: &mut CpuMesh,
    indices: &mut Vec<u32>,
    min: Vector3<f64>,
    max: Vector3<f64>,
    translation: Vector3<f64>,
    rotation: Quaternion<f64>,
    color: [u8; 4],
    cuts: [u32; 2],
) {
    let corner = |x: bool, y: bool, z: bool| {
        let p = Vector3::new(
            if x { max.x } else { min.x },
            if y { max.y } else { min.y },
            if z { max.z } else { min.z },
        );
        rotation.rotate_vector(p) + translation
    };
    // Each face: its normal and its corners anticlockwise seen from outside, each corner as which
    // of max (true) or min (false) it takes along x, y and z.
    type Corner = (bool, bool, bool);
    let faces: [([f64; 3], [Corner; 4]); 6] = [
        ([1.0, 0.0, 0.0], [(true, false, false), (true, true, false), (true, true, true), (true, false, true)]),
        ([-1.0, 0.0, 0.0], [(false, true, false), (false, false, false), (false, false, true), (false, true, true)]),
        ([0.0, 1.0, 0.0], [(true, true, false), (false, true, false), (false, true, true), (true, true, true)]),
        ([0.0, -1.0, 0.0], [(false, false, false), (true, false, false), (true, false, true), (false, false, true)]),
        ([0.0, 0.0, 1.0], [(false, false, true), (true, false, true), (true, true, true), (false, true, true)]),
        ([0.0, 0.0, -1.0], [(false, true, false), (true, true, false), (true, false, false), (false, false, false)]),
    ];
    for (n, quad) in faces {
        let normal = rotation.rotate_vector(Vector3::from(n));
        let ps = quad.map(|(x, y, z)| corner(x, y, z));
        add_quad(mesh, indices, ps, normal, color, cuts);
    }
}

fn add_quad(
    mesh: &mut CpuMesh,
    indices: &mut Vec<u32>,
    ps: [Vector3<f64>; 4],
    normal: Vector3<f64>,
    color: [u8; 4],
    cuts: [u32; 2],
) {
    let base = mesh.vertices.len() as u32;
    let n: Vector3<f32> = normal.cast().unwrap_or(Vector3::new(0.0, 0.0, 1.0));
    for p in ps {
        let q = mesh.to_model(p);
        mesh.vertices.push(Vertex {
            position: [q.x, q.y, q.z],
            normal: [n.x, n.y, n.z],
            color,
            cuts,
            class: 0,
            priority: 0.0,
        });
    }
    indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
}

fn add_cylinder(
    mesh: &mut CpuMesh,
    indices: &mut Vec<u32>,
    center: Vector3<f64>,
    radius: f64,
    height: f64,
    color: [u8; 4],
    cuts: [u32; 2],
) {
    let (z0, z1) = (center.z - 0.5 * height, center.z + 0.5 * height);
    let at = |k: usize| {
        let t = std::f64::consts::TAU * k as f64 / CYLINDER_SEGMENTS as f64;
        (t.cos(), t.sin())
    };
    for k in 0..CYLINDER_SEGMENTS {
        let ((c0, s0), (c1, s1)) = (at(k), at(k + 1));
        let p = |c: f64, s: f64, z: f64| Vector3::new(center.x + radius * c, center.y + radius * s, z);
        // Side, with smooth normals.
        let base = mesh.vertices.len() as u32;
        for (c, s, z) in [(c0, s0, z0), (c1, s1, z0), (c1, s1, z1), (c0, s0, z1)] {
            let q = mesh.to_model(p(c, s, z));
            mesh.vertices.push(Vertex {
                position: [q.x, q.y, q.z],
                normal: [c as f32, s as f32, 0.0],
                color,
                cuts,
                class: 0,
                priority: 0.0,
            });
        }
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
        // Caps, as fans of triangles from the centre.
        for (z, nz, flip) in [(z1, 1.0f32, false), (z0, -1.0, true)] {
            let base = mesh.vertices.len() as u32;
            for q in [Vector3::new(center.x, center.y, z), p(c0, s0, z), p(c1, s1, z)] {
                let q = mesh.to_model(q);
                mesh.vertices.push(Vertex {
                    position: [q.x, q.y, q.z],
                    normal: [0.0, 0.0, nz],
                    color,
                    cuts,
                    class: 0,
                    priority: 0.0,
                });
            }
            if flip {
                indices.extend([base, base + 2, base + 1]);
            } else {
                indices.extend([base, base + 1, base + 2]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> CpuMesh {
        CpuMesh {
            sheet_m: 0.0,
            vertices: Vec::new(),
            indices: Vec::new(),
            opaque_index_count: 0,
            translucent: Vec::new(),
            cuts: Vec::new(),
            cut_lists: Vec::new(),
            feature_bounds: [None; Features::EACH.len()],
            centre: Vector3::new(0.0, 0.0, 0.0),
            scale: 1.0,
        }
    }

    /// Every triangle of a prism faces out, whichever way round its outline is given.
    #[test]
    fn prisms_are_closed_and_face_out() {
        let outline = [[0.0, 0.0], [3.0, 0.0], [2.5, 1.0], [0.5, 1.0]];
        let mut hexagon: Vec<[f64; 2]> = Vec::new();
        hexagon.extend((0..6).map(|k| f64::from(k) * std::f64::consts::FRAC_PI_3).map(|a| [a.cos(), a.sin()]));
        for polygon in [outline.to_vec(), hexagon] {
            let doubled_area = |p: &[[f64; 2]]| -> f64 {
                (0..p.len()).map(|k| (p[k], p[(k + 1) % p.len()])).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum()
            };
            let volume = 0.5 * doubled_area(&polygon) * 2.0;
            for is_turned in [false, true] {
                let mut polygon = polygon.clone();
                if is_turned {
                    polygon.reverse();
                }
                for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
                    let mut mesh = empty();
                    let mut indices = Vec::new();
                    add_prism(&mut mesh, &mut indices, axis, (1.0, 3.0), &polygon, [0; 4], [0; 2]);
                    let at = |i: u32| Vector3::from(mesh.vertices[i as usize].position).cast::<f64>().unwrap();
                    let mut enclosed = 0.0;
                    for t in indices.as_chunks::<3>().0 {
                        let [a, b, c] = [at(t[0]), at(t[1]), at(t[2])];
                        enclosed += a.dot(b.cross(c)) / 6.0;
                        let normal = Vector3::from(mesh.vertices[t[0] as usize].normal).cast::<f64>().unwrap();
                        assert!((b - a).cross(c - a).dot(normal) >= -1e-9, "{axis:?} {is_turned}");
                    }
                    assert!((enclosed - volume).abs() < 1e-5, "{axis:?} {is_turned}: {enclosed} of {volume}");
                }
            }
        }
    }
}
