//! Time-domain equivalent-circuit FDTD adapter for [`em_geom`].
//!
//! Rasterises a solver-neutral [`em_geom::GeometryScene`] onto a graded Yee grid and lowers it
//! into a validated [`ec_fdtd_3d::DiscreteScene`], plus GPU buffers for the Yee-grid DDA
//! visualiser.
//! Everything that depends on `ec_fdtd_3d` types lives here; the geometry itself lives in
//! `em_geom`.

pub mod circuit;
pub mod compile;
pub mod error;
pub mod inspect;
pub mod pml;
pub mod rasterize;

pub use compile::{
    Attached, AttachedFeature, CompileConfig, CompiledFeature, CompiledScene, ExcitationRuntime,
    LoweredFeature, ObservableRuntime, PortRuntime, ScaledProbe, ScaledProbeSpec,
};
pub use circuit::{
    CellCircuit, CircuitArrays, CircuitElement, CircuitQuantity, CircuitSlice, OPEN_RESISTANCE,
    PendingCircuit, format_circuit_value,
};
pub use error::{FdtdGeomError, FdtdGeomResult};
pub use inspect::{
    CellHit, CellQuantity, InspectItem, ItemKind, LineKind, MeshLine, PickHit, SceneInspector, Stage,
    cell_composition, cell_quantity, describe_source, entity_anchors, mesh_lines, pick_cell,
    solid_range,
};
pub use pml::pml_config;
pub use rasterize::{
    DerivedItems, PEC_FACE_NEG_X, PEC_FACE_NEG_Y, PEC_FACE_NEG_Z, PackedYeeGrid, RasteriseConfig,
    RasterisedScene,
};

#[cfg(test)]
mod tests {
    /// `em_geom` keeps its own copies of the reference constants so it does not depend on any
    /// solver; they must stay identical to the values the FDTD solver uses.
    #[test]
    fn constants_match_ec_fdtd_3d() {
        assert_eq!(em_geom::AIR_EPSILON_R, ec_fdtd_3d::AIR_EPSILON_R);
        assert_eq!(em_geom::VACUUM_MU_R, ec_fdtd_3d::VACUUM_MU_R);
        assert_eq!(em_geom::FR4_EPSILON_R, ec_fdtd_3d::FR4_EPSILON_R);
        assert_eq!(em_geom::COPPER_SIGMA, ec_fdtd_3d::COPPER_SIGMA);
    }
}
