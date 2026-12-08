use cgmath::Vector3;
use ec_fdtd_3d::cpml::{PmlConfig, PmlFaceThickness};
use em_geom::FaceSpec;

/// Builds the `ec_fdtd_3d` CPML configuration for `pml_cells` cells per face, normally
/// `TimeDomainMeshPolicy::pml_cells` (equal to the grid's `boundary_cells`, which the mesher
/// extruded onto the grid).
pub fn pml_config(pml_cells: FaceSpec<usize>) -> PmlConfig {
    let mut pml = PmlConfig::disabled();
    pml.thickness = Vector3::new(
        PmlFaceThickness {
            neg: pml_cells.neg.x,
            pos: pml_cells.pos.x,
        },
        PmlFaceThickness {
            neg: pml_cells.neg.y,
            pos: pml_cells.pos.y,
        },
        PmlFaceThickness {
            neg: pml_cells.neg.z,
            pos: pml_cells.pos.z,
        },
    );
    pml
}
