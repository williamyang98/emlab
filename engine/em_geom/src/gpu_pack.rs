//! `#[repr(C)]` `bytemuck::Pod` structs matching the WGSL layouts for the CSG raymarcher and
//! non-uniform Yee-grid DDA shaders (@pitfall(PIT-003)).

use bytemuck::{Pod, Zeroable};
use cgmath::{InnerSpace, Matrix3, Quaternion, Rotation, Vector3};
use gpu_common::primitives::{Axis3D, HasAxis3D};

use crate::{
    material::Material,
    primitive::{Primitive, sheet_tangential_axes},
    scene::{CsgOp, GeometryScene},
};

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
    /// Primitive center in world coordinates (`w` = per-op opacity multiplier in `[0.0, 1.0]`).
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
}

const _: () = {
    assert!(std::mem::size_of::<GpuCsgOp>() == 96);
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

fn flatten_primitive(
    prim: &Primitive,
    parent_rot: Quaternion<f64>,
    parent_trans: Vector3<f64>,
) -> (u32, Vector3<f64>, [f32; 4], Matrix3<f64>) {
    match prim {
        Primitive::Transformed {
            inner,
            translation,
            rotation,
        } => {
            let combined_rot = (parent_rot * rotation.normalize()).normalize();
            let combined_trans = parent_rot.rotate_vector(*translation) + parent_trans;
            flatten_primitive(inner, combined_rot, combined_trans)
        }
        Primitive::Box { min, max } => {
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
        Primitive::Sheet {
            normal,
            coord,
            u_range,
            v_range,
        } => {
            let u_mid = 0.5 * (u_range.0 + u_range.1);
            let v_mid = 0.5 * (v_range.0 + v_range.1);
            let hu = 0.5 * (u_range.1 - u_range.0);
            let hv = 0.5 * (v_range.1 - v_range.0);
            let local_center = crate::primitive::sheet_point_to_3d(*normal, *coord, u_mid, v_mid);
            let world_center = parent_rot.rotate_vector(local_center) + parent_trans;
            let inv_rot = axis_to_local_z_basis(*normal) * Matrix3::from(parent_rot.conjugate());
            (PRIM_SHEET, world_center, [hu as f32, hv as f32, 0.0, 0.0], inv_rot)
        }
        Primitive::Cylinder {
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
        Primitive::Sphere { center, radius } => {
            let world_center = parent_rot.rotate_vector(*center) + parent_trans;
            let inv_rot = Matrix3::from(parent_rot.conjugate());
            (PRIM_SPHERE, world_center, [*radius as f32, 0.0, 0.0, 0.0], inv_rot)
        }
        Primitive::Frustum {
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
                [
                    *r_bottom as f32,
                    *r_top as f32,
                    (*height * 0.5) as f32,
                    0.0,
                ],
                inv_rot,
            )
        }
    }
}

/// Packs all [`CsgOp`]s in `scene` into GPU-ready [`GpuCsgOp`] records.
///
/// The output is index-aligned with [`GeometryScene::ops`] (and so with
/// [`GeometryScene::op_ids`]): record `i` is the op at painter position `i`. The GPU layout has no
/// id slot, so map a GPU op index back to its entity through `scene.op_ids()[i]`.
pub fn pack_csg_ops(scene: &GeometryScene) -> Vec<GpuCsgOp> {
    let identity_q = Quaternion::new(1.0, 0.0, 0.0, 0.0);
    let zero_v = Vector3::new(0.0, 0.0, 0.0);
    scene
        .ops()
        .iter()
        .map(|op| {
            let (op_kind, material_id, target_material_id, prim) = match op {
                CsgOp::Add {
                    primitive,
                    material,
                    ..
                } => (OP_ADD, material.0 as u32, TARGET_ALL, primitive),
                CsgOp::Subtract {
                    primitive, target, ..
                } => (
                    OP_SUBTRACT,
                    0,
                    target.map_or(TARGET_ALL, |m| m.0 as u32),
                    primitive,
                ),
            };
            let (prim_kind, origin, params, inv_rot) = flatten_primitive(prim, identity_q, zero_v);
            GpuCsgOp {
                op_kind,
                prim_kind,
                material_id,
                target_material_id,
                origin: [origin.x as f32, origin.y as f32, origin.z as f32, 1.0],
                params,
                inv_rot_row0: [inv_rot.x.x as f32, inv_rot.y.x as f32, inv_rot.z.x as f32, 0.0],
                inv_rot_row1: [inv_rot.x.y as f32, inv_rot.y.y as f32, inv_rot.z.y as f32, 0.0],
                inv_rot_row2: [inv_rot.x.z as f32, inv_rot.y.z as f32, inv_rot.z.z as f32, 0.0],
            }
        })
        .collect()
}

/// Packs the scene's material palette into GPU-ready [`GpuMaterialVisual`] records.
pub fn pack_materials(scene: &GeometryScene) -> Vec<GpuMaterialVisual> {
    scene.materials().iter().map(GpuMaterialVisual::from).collect()
}
