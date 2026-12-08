//! Pure-CPU 3D CSG geometry declaration, automatic smoothly graded Yee-grid meshing, and
//! rasterisation into [`ec_fdtd_3d::Setup`] + GPU-ready shader buffers.

pub mod error;
pub mod gpu_pack;
pub mod material;
pub mod mesher;
pub mod primitive;
pub mod rasterize;
pub mod scene;

pub use error::{GeomError, GeomResult};
pub use gpu_pack::{
    GpuCsgOp, GpuMaterialVisual, OP_ADD, OP_FLAG_HIDDEN, OP_FLAG_HIGHLIGHT, OP_SUBTRACT, PRIM_BOX,
    PRIM_CYLINDER, PRIM_FRUSTUM, PRIM_SHEET, PRIM_SPHERE, TARGET_ALL, pack_csg_ops, pack_materials,
};
pub use material::{Material, MaterialId, MaterialKind, MaterialVisual};
pub use mesher::{
    AxisIntervalOverride, C0, FaceSpec, GradedGrid3D, MeshConfig, MeshDiagnostics, ThirdsRuleConfig,
};
pub use primitive::{Aabb, Primitive, sheet_point_to_3d, sheet_tangential_axes};
pub use rasterize::{
    PEC_FACE_NEG_X, PEC_FACE_NEG_Y, PEC_FACE_NEG_Z, PackedYeeGrid, RasteriseConfig,
    RasterisedScene,
};
pub use scene::{CsgOp, GeometryScene, PrimitiveMeshHint};
