//! Entity ids and provenance: handles, painter reordering, raster owners, and anchor sources.

use em_geom::{
    AnchorSource, AxisIntervalOverride, EntityId, FaceSpec, GeometryScene, GradedGrid3D, Material,
    MaterialId, MeshConfig, Primitive, RasterConfig, SceneRaster,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

fn cfg() -> MeshConfig {
    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.policy.cells_per_wavelength = 10.0;
    cfg.grid.padding = FaceSpec::uniform(2e-3);
    cfg.policy.pml_cells = FaceSpec::uniform(3);
    cfg
}

#[test]
fn handles_survive_reorder_and_removal_and_ids_are_never_reused() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let a = scene.add_labeled(
        "substrate",
        Primitive::cuboid([0.0; 3], [1e-3; 3]),
        fr4,
        None,
    );
    let b = scene.add(Primitive::sphere([0.0; 3], 1e-3), fr4);
    let c = scene.subtract(Primitive::cuboid([0.0; 3], [0.5e-3; 3]));
    assert_eq!(scene.op_ids(), &[a.id(), b.id(), c.id()]);
    assert_eq!(a.id().get(), 1);

    assert!(scene.move_to(c, 0));
    assert_eq!(scene.op_index(c), Some(0));
    assert_eq!(scene.op_index(a), Some(1));
    assert!(matches!(scene.op(c), Some(em_geom::CsgOp::Subtract { .. })));

    assert!(scene.remove(b).is_some());
    assert!(scene.op(b).is_none());
    assert!(!scene.move_to(b, 0));
    assert_eq!(scene.describe(b), format!("{} (not in scene)", b.id()));
    assert_eq!(scene.describe(a), format!("{} \"substrate\"", a.id()));
    assert_eq!(scene.describe(c), format!("{} Subtract Box", c.id()));

    let d = scene.add(Primitive::sphere([0.0; 3], 1e-3), fr4);
    assert!(d.id() > c.id(), "removed ids are never reissued");
    assert_eq!(EntityId::from_raw(d.id().get()), Some(d.id()));
    assert_eq!(EntityId::from_raw(0), None);
}

#[test]
fn raster_owner_is_last_op_that_changed_the_cell() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let slab = scene.add(Primitive::cuboid([0.0; 3], [10e-3, 10e-3, 2e-3]), fr4);
    let hole = scene.subtract(Primitive::cuboid([0.0; 3], [2e-3, 2e-3, 2e-3]));
    let patch = scene.add(Primitive::sheet_xy(2e-3, (4e-3, 8e-3), (4e-3, 8e-3)), pec);

    let raster = SceneRaster::build(&scene, &cfg(), &RasterConfig::default()).unwrap();
    let g = &raster.grid;
    let cell = |x: f64, y: f64, z: f64| {
        let i = g.span_to_cell_range(Axis3D::X, x, x).start;
        let j = g.span_to_cell_range(Axis3D::Y, y, y).start;
        let k = g.span_to_cell_range(Axis3D::Z, z, z).start;
        (k, j, i)
    };

    let (k, j, i) = cell(5e-3, 5e-3, 1e-3);
    assert_eq!(raster.cell_owner[[k, j, i]], Some(slab.id()));
    let (k, j, i) = cell(1e-3, 1e-3, 1e-3);
    assert_eq!(raster.cell_materials[[k, j, i]], MaterialId::AIR.0);
    assert_eq!(raster.cell_owner[[k, j, i]], Some(hole.id()));
    // Background air far from every op has no owner.
    assert_eq!(raster.cell_owner[[0, 0, 0]], None);

    let plane = &raster.sheet_planes[0];
    assert!(plane.owners.iter().flatten().all(|&o| o == patch.id()));
    assert!(plane.owners.iter().any(Option::is_some));

    let counts = raster.owned_cell_counts();
    assert!(counts[&slab.id()].volume > 0);
    assert!(counts[&hole.id()].volume > 0);
    assert!(counts[&patch.id()].sheet > 0);
    assert_eq!(counts[&patch.id()].volume, 0);
}

#[test]
fn grid_anchors_record_their_sources_and_line_indices() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let box_a = scene.add(Primitive::cuboid([0.0; 3], [4e-3, 4e-3, 1e-3]), fr4);
    // Shares its x = 4mm face with `box_a`, so that anchor has two sources.
    let box_b = scene.add(Primitive::cuboid([4e-3, 0.0, 0.0], [6e-3, 4e-3, 1e-3]), fr4);
    let mut cfg = cfg();
    cfg.grid
        .overrides
        .push(AxisIntervalOverride::min_cells(Axis3D::X, 1e-3, 2e-3, 4));
    let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();

    for axis in Axis3D::ALL {
        let anchors = grid.anchors.get_axis(axis);
        let lines = grid.lines.get_axis(axis);
        let (neg, pos) = grid.boundary_cells.axis(axis);
        assert_eq!(anchors.first().unwrap().line_index, neg);
        assert_eq!(anchors.last().unwrap().line_index, lines.len() - 1 - pos);
        for a in anchors {
            assert!(
                (lines[a.line_index] - a.coord).abs() < 1e-12,
                "{axis:?} {a:?}"
            );
            assert_eq!(grid.anchor_at_line(axis, a.line_index), Some(a));
            assert!(!a.sources.is_empty());
        }
        assert_eq!(
            anchors.first().unwrap().sources,
            [AnchorSource::DomainBoundary]
        );
    }

    let shared: Vec<_> = grid
        .anchors_from(Axis3D::X, AnchorSource::Op(box_b.id()))
        .collect();
    let at_4mm = shared
        .iter()
        .find(|a| (a.coord - 4e-3).abs() < 1e-12)
        .unwrap();
    assert_eq!(
        at_4mm.sources,
        [AnchorSource::Op(box_a.id()), AnchorSource::Op(box_b.id())]
    );
    assert_eq!(
        grid.anchors_from(Axis3D::X, AnchorSource::Override(0))
            .count(),
        2
    );
    assert_eq!(
        grid.anchors_from(Axis3D::Y, AnchorSource::Override(0))
            .count(),
        0
    );
}
