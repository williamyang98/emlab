//! Solver-neutral, pure-CPU 3D CSG geometry declaration, automatic smoothly graded rectilinear
//! grid meshing, material rasterisation, and GPU-ready visualisation buffers.
//!
//! This crate deliberately depends on no solver. The pipeline is
//! [`GeometryScene`] → [`GradedGrid3D`] (via a [`MeshPolicy`]) → [`SceneRaster`], with [`GridMap`]
//! resolving physical positions and ops to grid indices. Each
//! solver gets its own adapter crate that lowers a [`SceneRaster`] into that solver's setup (for
//! the time-domain equivalent-circuit FDTD solver, see `ec_fdtd_geom`).

pub mod constants;
pub mod error;
pub mod feature;
pub mod gpu_pack;
pub mod grid_map;
pub mod id;
pub mod material;
pub mod mesher;
pub mod primitive;
pub mod raster;
pub mod scene;

pub use constants::{AIR_EPSILON_R, C0, COPPER_SIGMA, FR4_EPSILON_R, VACUUM_MU_R};
pub use error::{GeomError, GeomResult};
pub use feature::{
    Coord, Excitation, ExcitationHandle, Extent, FarFieldSurface, Feature, FeatureKind,
    FieldQuantity, Load, Locus, LumpedLoad, LumpedLoadHandle, Observable, ObservableHandle,
    Observe, Port, PortHandle, Reduction,
};
pub use gpu_pack::{
    GpuCsgOp, GpuMaterialVisual, OP_ADD, OP_FLAG_HIDDEN, OP_FLAG_HIGHLIGHT, OP_SUBTRACT, PRIM_BOX,
    PRIM_CYLINDER, PRIM_FRUSTUM, PRIM_SHEET, PRIM_SPHERE, TARGET_ALL, pack_csg_ops, pack_materials,
};
pub use grid_map::{GridMap, IndexBlock, NodeBox, Round, Side, Snap};
pub use id::{EntityId, Handle, OpHandle};
pub use material::{Material, MaterialId, MaterialKind, MaterialVisual};
pub use mesher::{
    AnchorSource, AxisIntervalOverride, FaceSpec, GradedGrid3D, GridAnchor, GridConfig, MeshConfig,
    MeshDiagnostics, MeshPolicy, ThirdsRuleConfig, TimeDomainMeshPolicy,
};
pub use primitive::{Aabb, Primitive, sheet_point_to_3d, sheet_tangential_axes};
pub use raster::{MixedCells, OwnedCells, RasterConfig, SceneRaster, SheetPlane};
pub use scene::{CsgOp, GeometryScene, PrimitiveMeshHint};
