use cgmath::Vector3;
use ec_fdtd_3d::cpml::{PmlConfig, PmlFaceThickness};
use em_geom::MeshConfig;

/// Builds the `ec_fdtd_3d` CPML configuration matching `mesh_config.pml_cells`, the PML cell
/// counts the mesher extruded onto the grid.
pub fn pml_config(mesh_config: &MeshConfig) -> PmlConfig {
    let cells = &mesh_config.pml_cells;
    let mut pml = PmlConfig::disabled();
    pml.thickness = Vector3::new(
        PmlFaceThickness {
            neg: cells.neg.x,
            pos: cells.pos.x,
        },
        PmlFaceThickness {
            neg: cells.neg.y,
            pos: cells.pos.y,
        },
        PmlFaceThickness {
            neg: cells.neg.z,
            pos: cells.pos.z,
        },
    );
    pml
}
