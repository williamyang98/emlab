//! Solver-neutral rasterisation: cell classification, mixed-cell sample counts, and sheet planes.

use em_geom::{
    FaceSpec, GeometryScene, Material, MaterialId, MeshConfig, Primitive, RasterConfig,
    SceneRaster,
};
use gpu_common::primitives::Axis3D;

#[test]
fn mixed_cells_record_sample_counts_and_sheets_keep_any_material() {
    let mut scene = GeometryScene::new();
    let diel = scene
        .add_material(Material::dielectric("Ceramic", 5.0, 0.0, 1.0, [0.8, 0.3, 0.3, 1.0]))
        .unwrap();
    let resistive = scene
        .add_material(Material::dielectric("Film", 1.0, 1e3, 1.0, [0.2, 0.2, 0.2, 1.0]))
        .unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    scene.add(Primitive::sphere([0.0, 0.0, 0.0], 4e-3), diel);
    // Non-PEC sheet: the neutral raster must still classify it (an FDTD lowering ignores it).
    scene.add(Primitive::sheet_xy(0.0, (-2e-3, 2e-3), (-2e-3, 2e-3)), resistive);
    scene.add(Primitive::sheet_xy(3e-3, (-1e-3, 1e-3), (-1e-3, 1e-3)), pec);

    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.policy.cells_per_wavelength = 10.0;
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    let raster = SceneRaster::build(
        &scene,
        &cfg,
        &RasterConfig {
            subcell_samples: 3,
            ..RasterConfig::default()
        },
    )
    .unwrap();

    // Curved sphere boundary produces mixed cells whose counts sum to 27 and whose dominant
    // material matches `cell_materials`.
    assert!(!raster.mixed_cells.is_empty());
    assert_eq!(raster.samples_per_cell(), 27);
    for (&[k, j, i], samples) in &raster.mixed_cells {
        assert!(samples.len() > 1);
        assert_eq!(samples.iter().map(|&(_, n)| n).sum::<u32>(), 27);
        let dominant = samples
            .iter()
            .max_by_key(|&&(id, n)| (n, id))
            .map(|&(id, _)| id)
            .unwrap();
        assert_eq!(raster.cell_materials[[k, j, i]], dominant.0);
    }
    // Pure cells report a single full-count sample.
    let far = raster.cell_samples(0, 0, 0);
    assert_eq!(&*far, &[(MaterialId::AIR, 27)]);

    // Both sheet planes are recorded, each with its own material.
    assert_eq!(raster.sheet_planes.len(), 2);
    assert!(raster.sheet_planes.iter().all(|p| p.normal == Axis3D::Z));
    let materials: Vec<Vec<MaterialId>> = raster
        .sheet_planes
        .iter()
        .map(|p| {
            let mut ids: Vec<MaterialId> = p.cells.iter().flatten().copied().collect();
            ids.dedup();
            ids
        })
        .collect();
    assert_eq!(materials, vec![vec![resistive], vec![pec]]);
}
