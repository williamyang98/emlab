//! GPU packing for the geometry views: `#[repr(C)]` `bytemuck::Pod` structs matching the WGSL
//! layouts of the CSG raymarcher and the non-uniform Yee-grid DDA shaders (@pitfall(PIT-003)),
//! built from a [`ContinuousScene`] (CSG view) or a meshed [`DiscreteScene`] + [`MeshReport`]
//! (Yee view).
//!
//! @design(pcb_visualisation#gpu-colour-plumbing)

use bytemuck::{Pod, Zeroable};
use cgmath::{InnerSpace, Matrix3, Quaternion, Rad, Rotation, Vector3};
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, Material, MeshReport, Shape,
    scene::{CsgOp, Profile2d, sheet_point_to_3d, sheet_tangential_axes},
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

pub const OP_ADD: u32 = 0;
pub const OP_SUBTRACT: u32 = 1;

pub const PRIM_BOX: u32 = 0;
pub const PRIM_SHEET: u32 = 1;
pub const PRIM_CYLINDER: u32 = 2;
pub const PRIM_SPHERE: u32 = 3;
pub const PRIM_FRUSTUM: u32 = 4;

pub const TARGET_ALL: u32 = u32::MAX;

/// Per-op visual flag bits stored in `GpuCsgOp::inv_rot_row0[3]` (encoded as integer float).
pub const OP_FLAG_HIDDEN: u32 = 1 << 0;
pub const OP_FLAG_HIGHLIGHT: u32 = 1 << 1;

/// Visual material entry uploaded to GPU storage buffers (32 bytes, 16-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuMaterialVisual {
    pub color: [f32; 4],
    pub metallic: f32,
    pub visible: u32,
    pub _pad_0: u32,
    pub _pad_1: u32,
}

const _: () = {
    assert!(std::mem::size_of::<GpuMaterialVisual>() == 32);
};

impl From<&Material> for GpuMaterialVisual {
    fn from(m: &Material) -> Self {
        Self {
            color: m.visual.color,
            metallic: m.visual.metallic,
            visible: u32::from(m.visual.visible),
            _pad_0: 0,
            _pad_1: 0,
        }
    }
}

/// Flattened CSG primitive + operation for GPU sphere tracing (96 bytes, 16-byte aligned).
///
/// The raymarcher transforms world point `p` into primitive-local space via:
/// `q = p - origin.xyz`, `p_local = vec3(dot(inv_row0.xyz, q), dot(inv_row1.xyz, q), dot(inv_row2.xyz, q))`.
/// Local shapes are centered at the origin with their primary axis along local `Z` (for Cylinder,
/// Frustum, and Sheet).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuCsgOp {
    pub op_kind: u32,
    pub prim_kind: u32,
    pub material_id: u32,
    pub target_material_id: u32,
    /// Shape center in world coordinates (`w` = per-op opacity multiplier in `[0.0, 1.0]`).
    pub origin: [f32; 4],
    /// Shape parameters:
    /// - `Box`: `(hx, hy, hz, 0)`
    /// - `Sheet`: `(hu, hv, 0, 0)` (normal is local +Z)
    /// - `Cylinder`: `(radius, half_height, 0, 0)` (axis is local Z)
    /// - `Sphere`: `(radius, 0, 0, 0)`
    /// - `Frustum`: `(r_bottom, r_top, half_height, 0)` (axis is local Z)
    pub params: [f32; 4],
    /// Rows of the inverse rotation matrix (`R^T`); `inv_rot_row0[3]` stores `OP_FLAG_*` bits.
    pub inv_rot_row0: [f32; 4],
    pub inv_rot_row1: [f32; 4],
    pub inv_rot_row2: [f32; 4],
    /// Optional per-op RGB colour override (`w > 0.5` overrides `materials[material_id].color.rgb`).
    pub color_override: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuCsgOp>() == 112);
};

fn axis_to_local_z_basis(axis: Axis3D) -> Matrix3<f64> {
    // Maps world vector -> local vector whose Z component is `axis` and (X, Y) are (u, v).
    let (u_ax, v_ax) = sheet_tangential_axes(axis);
    let basis = |a: Axis3D| -> Vector3<f64> {
        let mut v = Vector3::new(0.0, 0.0, 0.0);
        *v.get_axis_mut(a) = 1.0;
        v
    };
    // Rows of the world->local matrix are the local X, Y, Z unit vectors in world coords.
    // Matrix3 in cgmath is column-major, so we build from columns = transpose of rows.
    let rx = basis(u_ax);
    let ry = basis(v_ax);
    let rz = basis(axis);
    Matrix3::new(
        rx.x, ry.x, rz.x, // col 0
        rx.y, ry.y, rz.y, // col 1
        rx.z, ry.z, rz.z, // col 2
    )
}

/// The middle, half the size, and the turn (radians) of the smallest rectangle around `profile`: the profile itself if
/// that is a rectangle, however it is turned. All others get one along the axes.
fn rectangle_around(profile: &Profile2d) -> ([f64; 2], [f64; 2], f64) {
    if let Profile2d::Polygon { vertices } = profile
        && let &[a, b, c, d] = vertices.as_slice()
    {
        let to = |p: [f64; 2], q: [f64; 2]| [q[0] - p[0], q[1] - p[1]];
        let ([ux, uy], [vx, vy]) = (to(a, b), to(b, c));
        let size = [ux.hypot(uy), vx.hypot(vy)];
        let slack = 1e-6 * size[0].min(size[1]);
        // Its diagonals have the same middle, and its sides are at a right angle
        let middles = [[a, c], [b, d]].map(|[p, q]| [0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])]);
        let apart = to(middles[0], middles[1]);
        if slack > 0.0
            && apart[0].hypot(apart[1]) < slack
            && (ux * vx + uy * vy).abs() < slack * size[0].max(size[1])
        {
            return (middles[0], size.map(|side| 0.5 * side), uy.atan2(ux));
        }
    }
    let (lo, hi) = profile.aabb_2d();
    ([0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1])], [0.5 * (hi[0] - lo[0]), 0.5 * (hi[1] - lo[1])], 0.0)
}

fn flatten_shape(
    prim: &Shape,
    parent_rot: Quaternion<f64>,
    parent_trans: Vector3<f64>,
) -> (u32, Vector3<f64>, [f32; 4], Matrix3<f64>) {
    match prim {
        Shape::Transformed {
            inner,
            translation,
            rotation,
        } => {
            let combined_rot = (parent_rot * rotation.normalize()).normalize();
            let combined_trans = parent_rot.rotate_vector(*translation) + parent_trans;
            flatten_shape(inner, combined_rot, combined_trans)
        }
        Shape::Box { min, max } => {
            let local_center = (*min + *max) * 0.5;
            let half = (*max - *min) * 0.5;
            let world_center = parent_rot.rotate_vector(local_center) + parent_trans;
            let inv_rot = Matrix3::from(parent_rot.conjugate());
            (
                PRIM_BOX,
                world_center,
                [half.x as f32, half.y as f32, half.z as f32, 0.0],
                inv_rot,
            )
        }
        Shape::Sheet {
            normal,
            coord,
            u_range,
            v_range,
        } => {
            let u_mid = 0.5 * (u_range.0 + u_range.1);
            let v_mid = 0.5 * (v_range.0 + v_range.1);
            let hu = 0.5 * (u_range.1 - u_range.0);
            let hv = 0.5 * (v_range.1 - v_range.0);
            let local_center = sheet_point_to_3d(*normal, *coord, u_mid, v_mid);
            let world_center = parent_rot.rotate_vector(local_center) + parent_trans;
            let inv_rot = axis_to_local_z_basis(*normal) * Matrix3::from(parent_rot.conjugate());
            (
                PRIM_SHEET,
                world_center,
                [hu as f32, hv as f32, 0.0, 0.0],
                inv_rot,
            )
        }
        Shape::Cylinder {
            axis,
            center,
            radius,
            height,
        } => {
            let world_center = parent_rot.rotate_vector(*center) + parent_trans;
            let inv_rot = axis_to_local_z_basis(*axis) * Matrix3::from(parent_rot.conjugate());
            (
                PRIM_CYLINDER,
                world_center,
                [*radius as f32, (*height * 0.5) as f32, 0.0, 0.0],
                inv_rot,
            )
        }
        Shape::Sphere { center, radius } => {
            let world_center = parent_rot.rotate_vector(*center) + parent_trans;
            let inv_rot = Matrix3::from(parent_rot.conjugate());
            (
                PRIM_SPHERE,
                world_center,
                [*radius as f32, 0.0, 0.0, 0.0],
                inv_rot,
            )
        }
        Shape::Frustum {
            axis,
            center,
            r_bottom,
            r_top,
            height,
        } => {
            let world_center = parent_rot.rotate_vector(*center) + parent_trans;
            let inv_rot = axis_to_local_z_basis(*axis) * Matrix3::from(parent_rot.conjugate());
            (
                PRIM_FRUSTUM,
                world_center,
                [*r_bottom as f32, *r_top as f32, (*height * 0.5) as f32, 0.0],
                inv_rot,
            )
        }
        Shape::Extruded2d {
            axis,
            range,
            profile,
        } => {
            let ([u_mid, v_mid], [hu, hv], turn) = rectangle_around(profile);
            let w_mid = 0.5 * (range.0 + range.1);
            let local_center = sheet_point_to_3d(*axis, w_mid, u_mid, v_mid);
            let world_center = parent_rot.rotate_vector(local_center) + parent_trans;
            let inv_rot = Matrix3::from_angle_z(Rad(-turn))
                * axis_to_local_z_basis(*axis)
                * Matrix3::from(parent_rot.conjugate());
            (
                PRIM_BOX,
                world_center,
                [
                    hu as f32,
                    hv as f32,
                    (0.5 * (range.1 - range.0)) as f32,
                    0.0,
                ],
                inv_rot,
            )
        }
        Shape::Sheet2d {
            normal,
            coord,
            profile,
        } => {
            let ([u_mid, v_mid], [hu, hv], turn) = rectangle_around(profile);
            let local_center = sheet_point_to_3d(*normal, *coord, u_mid, v_mid);
            let world_center = parent_rot.rotate_vector(local_center) + parent_trans;
            let inv_rot = Matrix3::from_angle_z(Rad(-turn))
                * axis_to_local_z_basis(*normal)
                * Matrix3::from(parent_rot.conjugate());
            (
                PRIM_SHEET,
                world_center,
                [hu as f32, hv as f32, 0.0, 0.0],
                inv_rot,
            )
        }
    }
}

/// Packs every op of `scene` into GPU-ready [`GpuCsgOp`] records, index-aligned with
/// [`ContinuousScene::ops`]: record `i` is shape `ShapeId(i)`.
pub fn pack_csg_ops(scene: &ContinuousScene) -> Vec<GpuCsgOp> {
    let identity_q = Quaternion::new(1.0, 0.0, 0.0, 0.0);
    let zero_v = Vector3::new(0.0, 0.0, 0.0);
    scene
        .ops()
        .iter()
        .map(|op| {
            let (op_kind, material_id, target_material_id, shape) = match op {
                CsgOp::Add { shape, material } => (OP_ADD, material.0 as u32, TARGET_ALL, shape),
                CsgOp::Remove { shape, target, .. } => (
                    OP_SUBTRACT,
                    0,
                    target.map_or(TARGET_ALL, |m| m.0 as u32),
                    shape,
                ),
            };
            let (prim_kind, origin, params, inv_rot) = flatten_shape(shape, identity_q, zero_v);
            GpuCsgOp {
                op_kind,
                prim_kind,
                material_id,
                target_material_id,
                origin: [origin.x as f32, origin.y as f32, origin.z as f32, 1.0],
                params,
                inv_rot_row0: [
                    inv_rot.x.x as f32,
                    inv_rot.y.x as f32,
                    inv_rot.z.x as f32,
                    0.0,
                ],
                inv_rot_row1: [
                    inv_rot.x.y as f32,
                    inv_rot.y.y as f32,
                    inv_rot.z.y as f32,
                    0.0,
                ],
                inv_rot_row2: [
                    inv_rot.x.z as f32,
                    inv_rot.y.z as f32,
                    inv_rot.z.z as f32,
                    0.0,
                ],
                color_override: [0.0; 4],
            }
        })
        .collect()
}

/// Packs the scene's material palette (index = `MaterialId`) into [`GpuMaterialVisual`] records.
pub fn pack_materials(scene: &ContinuousScene) -> Vec<GpuMaterialVisual> {
    scene
        .materials()
        .iter()
        .map(GpuMaterialVisual::from)
        .collect()
}

/// Low-face PEC sheet flags in bits `16..18` of [`PackedYeeGrid::cell_data`].
pub const PEC_FACE_NEG_X: u32 = 1 << 16;
pub const PEC_FACE_NEG_Y: u32 = 1 << 17;
pub const PEC_FACE_NEG_Z: u32 = 1 << 18;

/// GPU-ready rectilinear Yee grid for the DDA raystepper.
#[derive(Clone, Debug)]
pub struct PackedYeeGrid {
    pub size: Vector3<u32>,
    /// Concatenated `[x_lines (nx+1) | y_lines (ny+1) | z_lines (nz+1)]` in metres.
    pub grid_lines: Vec<f32>,
    pub x_offset: u32,
    pub y_offset: u32,
    pub z_offset: u32,
    /// One `u32` per cell in `k * ny * nx + j * nx + i` order: bits `0..15` the `MaterialId`
    /// (`0` = air), bits `16..18` the `PEC_FACE_NEG_{X,Y,Z}` zero-thickness PEC sheet flags.
    pub cell_data: Vec<u32>,
}

impl Default for PackedYeeGrid {
    fn default() -> Self {
        Self {
            size: Vector3::new(0, 0, 0),
            grid_lines: Vec::new(),
            x_offset: 0,
            y_offset: 0,
            z_offset: 0,
            cell_data: Vec::new(),
        }
    }
}

/// Packs a meshed scene for the DDA view: grid lines and cell materials from the report, and the
/// low face of every cell covered by one of `discrete`'s PEC sheets flagged (faces on the
/// domain's far boundary have no cell and are dropped).
pub fn pack_yee_grid(discrete: &DiscreteScene, report: &MeshReport) -> PackedYeeGrid {
    let grid = &report.grid;
    let (nx, ny, nz) = (grid.size.x, grid.size.y, grid.size.z);
    let y_offset = grid.lines.x.len() as u32;
    let z_offset = y_offset + grid.lines.y.len() as u32;
    let grid_lines = [&grid.lines.x, &grid.lines.y, &grid.lines.z]
        .into_iter()
        .flat_map(|l| l.iter().map(|&v| v as f32))
        .collect();

    let mut cell_data: Vec<u32> = report.cell_materials.iter().map(|&m| m as u32).collect();
    for sheet in &discrete.pec_sheets {
        if sheet.plane_index >= *grid.size.get_axis(sheet.normal) {
            continue;
        }
        let (u, v) = sheet_tangential_axes(sheet.normal);
        let flag = match sheet.normal {
            Axis3D::X => PEC_FACE_NEG_X,
            Axis3D::Y => PEC_FACE_NEG_Y,
            Axis3D::Z => PEC_FACE_NEG_Z,
        };
        for iv in sheet.v_range.clone() {
            for iu in sheet.u_range.clone() {
                let mut c = Vector3::new(0, 0, 0);
                *c.get_axis_mut(sheet.normal) = sheet.plane_index;
                *c.get_axis_mut(u) = iu;
                *c.get_axis_mut(v) = iv;
                cell_data[(c.z * ny + c.y) * nx + c.x] |= flag;
            }
        }
    }

    PackedYeeGrid {
        size: Vector3::new(nx as u32, ny as u32, nz as u32),
        grid_lines,
        x_offset: 0,
        y_offset,
        z_offset,
        cell_data,
    }
}

/// Bounding box of a meshed grid as `f32` corners, for the layers' physical bounds.
pub fn grid_bounds_f32(report: &MeshReport) -> (Vector3<f32>, Vector3<f32>) {
    let b = report.grid.bounds();
    (b.min.map(|v| v as f32), b.max.map(|v| v as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `op` holds `p`, as the shader works it out.
    fn holds(op: &GpuCsgOp, p: [f32; 3]) -> bool {
        let q = [0, 1, 2].map(|i| p[i] - op.origin[i]);
        let local = [op.inv_rot_row0, op.inv_rot_row1, op.inv_rot_row2].map(|row| (0..3).map(|i| row[i] * q[i]).sum());
        (0..3).all(|i| f32::abs(local[i]) <= op.params[i] + 1e-6)
    }

    #[test]
    fn a_turned_square_is_cut_out_as_it_is_and_not_as_the_box_around_it() {
        // On its corner, 1 from its middle at (5, 3)
        let diamond = |centre: [f64; 2]| {
            let [x, y] = centre;
            Profile2d::Polygon { vertices: vec![[x + 1.0, y], [x, y + 1.0], [x - 1.0, y], [x, y - 1.0]] }
        };
        let mut scene = ContinuousScene::new();
        scene.add(Material::pec(), Shape::cuboid([0.0; 3], [9.0, 9.0, 1.0]));
        scene.remove_from(Material::pec(), Shape::extruded_xy((0.0, 1.0), diamond([5.0, 3.0])));
        scene.remove_from(Material::pec(), Shape::sheet2d_xy(0.0, diamond([5.0, 3.0])));
        let triangle = Profile2d::Polygon { vertices: vec![[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]] };
        scene.remove_from(Material::pec(), Shape::extruded_xy((0.0, 1.0), triangle));
        let ops = pack_csg_ops(&scene);
        for (op, z) in [(&ops[1], 0.5), (&ops[2], 0.0)] {
            for (x, y) in [(5.0, 3.0), (5.9, 3.0), (5.0, 2.1), (5.45, 3.45)] {
                assert!(holds(op, [x, y, z]), "{x} {y}");
            }
            for (x, y) in [(5.9, 3.9), (4.2, 2.2), (6.1, 3.0)] {
                assert!(!holds(op, [x, y, z]), "{x} {y}");
            }
        }
        assert!(holds(&ops[3], [1.9, 1.9, 0.5]), "other shapes still have a box around them");
    }
}
