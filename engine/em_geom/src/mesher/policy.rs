use gpu_common::primitives::Axis3D;

use crate::{
    error::GeomResult,
    mesher::{FaceSpec, GridConfig, MeshDiagnostics},
    primitive::Aabb,
    scene::{CsgOp, GeometryScene},
};

/// Solver-specific meshing rules plugged into the generic rectilinear grid core
/// ([`crate::GradedGrid3D::generate`]).
///
/// The core owns everything every solver shares: snapping primitive corners/edges to grid lines,
/// per-primitive [`crate::PrimitiveMeshHint`]s, [`crate::AxisIntervalOverride`]s, the global
/// `max_cell_size`/`min_cell_size` bounds, and smooth ratio-bounded grading. A policy adds what
/// depends on the physics being solved:
///
/// - how fine cells must be in a region ([`max_step`](Self::max_step)), e.g. a fraction of the
///   local wavelength for wave solvers;
/// - extra anchors for particular ops ([`op_anchors`](Self::op_anchors)), e.g. the Thirds Rule
///   at 2D metal edges;
/// - extra clearance around the scene ([`min_padding`](Self::min_padding));
/// - cells extruded outside the padded domain ([`boundary_cells`](Self::boundary_cells)), e.g. a
///   PML. These stay part of the grid's index space;
/// - non-fatal guideline checks ([`diagnostics`](Self::diagnostics)).
///
/// [`crate::TimeDomainMeshPolicy`] is the policy for the time-domain EC-FDTD solver.
pub trait MeshPolicy {
    /// Validates the policy's own parameters.
    fn validate(&self) -> GeomResult<()>;

    /// Minimum air padding (meters) the policy requires on each face. The core uses the larger
    /// of this and [`GridConfig::padding`] per face.
    fn min_padding(&self) -> FaceSpec<f64> {
        FaceSpec::uniform(0.0)
    }

    /// Pushes anchors for `op` along `axis` into `out` and returns `true` if the policy handles
    /// this op. Returning `false` falls back to the primitive's own corner/edge anchors.
    fn op_anchors(
        &self,
        scene: &GeometryScene,
        op: &CsgOp,
        axis: Axis3D,
        padded_domain: Aabb,
        grid: &GridConfig,
        out: &mut Vec<f64>,
    ) -> bool {
        let _ = (scene, op, axis, padded_domain, grid, out);
        false
    }

    /// Physics-driven upper bound on cell width (meters) inside the anchor interval
    /// `interval = (a, b)` on `axis`. Return `f64::INFINITY` for no limit.
    fn max_step(
        &self,
        scene: &GeometryScene,
        axis: Axis3D,
        interval: (f64, f64),
        grid: &GridConfig,
    ) -> f64;

    /// Cells extruded uniformly outside the padded domain on each face, each as wide as the
    /// adjacent interior edge cell. They are included in the grid's size and lines.
    fn boundary_cells(&self) -> FaceSpec<usize> {
        FaceSpec::uniform(0)
    }

    /// Non-fatal advisories for this policy combined with `grid`.
    fn diagnostics(&self, grid: &GridConfig) -> MeshDiagnostics {
        let _ = grid;
        MeshDiagnostics::default()
    }
}
