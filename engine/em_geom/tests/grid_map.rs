//! `GridMap`: physical position → node/cell/edge/face index mapping, and uniform grids.

use cgmath::Vector3;
use em_geom::{
    Aabb, FaceSpec, GeometryScene, GradedGrid3D, Material, MaterialId, MeshConfig, NodeBox,
    Primitive, RasterConfig, Round, SceneRaster, Side, Snap,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

const MM: f64 = 1e-3;

fn uniform_mm(size: usize, boundary: usize) -> GradedGrid3D {
    GradedGrid3D::uniform(
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(MM, MM, MM),
        Vector3::new(size, size, size),
        FaceSpec::uniform(boundary),
    )
    .unwrap()
}

#[test]
fn rounding_modes_on_a_uniform_grid() {
    let grid = uniform_mm(10, 0);
    let map = grid.map();
    let x = Axis3D::X;

    assert_eq!(map.node(x, 2.0 * MM, Round::Exact).unwrap(), 2);
    assert!(map.node(x, 2.4 * MM, Round::Exact).is_err());
    assert_eq!(map.node(x, 2.4 * MM, Round::Nearest).unwrap(), 2);
    assert_eq!(map.node(x, 2.6 * MM, Round::Nearest).unwrap(), 3);
    assert_eq!(map.node(x, 2.4 * MM, Round::Down).unwrap(), 2);
    assert_eq!(map.node(x, 2.4 * MM, Round::Up).unwrap(), 3);
    // Within tolerance of a line counts as on it, for every rounding.
    let nudged = 3.0 * MM + 1e-15;
    assert_eq!(map.node(x, nudged, Round::Up).unwrap(), 3);
    assert_eq!(map.node(x, nudged, Round::Exact).unwrap(), 3);
    assert_eq!(map.node(x, 3.0 * MM - 1e-15, Round::Down).unwrap(), 3);
    // Ends of the grid and beyond.
    assert_eq!(map.node(x, 0.0, Round::Down).unwrap(), 0);
    assert_eq!(map.node(x, 10.0 * MM, Round::Up).unwrap(), 10);
    assert!(map.node(x, -0.5 * MM, Round::Nearest).is_err());
    assert!(map.node(x, 10.5 * MM, Round::Nearest).is_err());
    assert!(map.node(x, f64::NAN, Round::Nearest).is_err());

    assert_eq!(
        map.cell_at(Vector3::new(2.5 * MM, 0.0, 10.0 * MM)).unwrap(),
        Vector3::new(2, 0, 9)
    );
    assert_eq!(
        map.position(Vector3::new(1, 2, 3)),
        Vector3::new(MM, 2.0 * MM, 3.0 * MM)
    );
}

#[test]
fn node_box_element_shapes_follow_yee_conventions() {
    let b = NodeBox::new(Vector3::new(5, 3, 7), Vector3::new(2, 3, 4));
    assert_eq!(b.lo, Vector3::new(2, 3, 4));
    assert_eq!(b.hi, Vector3::new(5, 3, 7));
    assert!(b.is_flat(Axis3D::Y));

    // Edges: cells along their direction, nodes across it.
    let ez = b.edges(Axis3D::Z);
    assert_eq!((ez.offset, ez.size), (b.lo, Vector3::new(4, 1, 3)));
    assert_eq!(b.edges(Axis3D::X).size, Vector3::new(3, 1, 4));
    assert!(b.edges(Axis3D::Y).is_empty());
    // Faces: nodes along their normal, cells across it.
    assert_eq!(b.faces(Axis3D::Y).size, Vector3::new(3, 1, 3));
    assert!(b.faces(Axis3D::X).is_empty());
    assert!(b.cells().is_empty());
    assert_eq!(b.nodes().size, Vector3::new(4, 1, 4));
    assert_eq!(b.nodes().len(), 16);

    let top = b.face(Axis3D::Z, Side::Pos);
    assert_eq!((top.lo.z, top.hi.z), (7, 7));
    assert_eq!(b.face(Axis3D::X, Side::Neg).hi.x, 2);
    assert!(b.contains(&top));
    assert_eq!(b.cell_range(Axis3D::Z), 4..7);
    assert_eq!(b.node_range(Axis3D::Z), 4..8);

    // Block shapes agree with the Yee edge/face array shapes for the whole grid.
    let size = Vector3::new(6, 5, 4);
    let all = NodeBox::new(Vector3::new(0, 0, 0), size);
    for axis in Axis3D::ALL {
        assert_eq!(all.edges(axis).size, axis.edge_shape(size));
        assert_eq!(all.faces(axis).size, axis.face_shape(size));
    }
}

/// The hand-indexed microstrip source (`ec_fdtd_scenarios::microstrip_z0`): a `Z`-directed
/// source at `x = source_x` spanning the trace width (`W + 1` nodes in `y`) and the substrate
/// height (`H` cells in `z`). The same block falls out of physical coordinates.
#[test]
fn physical_box_reproduces_hand_indexed_microstrip_source() {
    let dx = 0.2 * MM;
    let pml = 8;
    let size = Vector3::new(60, 40, 30);
    let grid = GradedGrid3D::uniform(
        Vector3::new(0.0, 0.0, 0.0),
        Vector3::new(dx, dx, dx),
        size,
        FaceSpec::uniform(pml),
    )
    .unwrap();
    let map = grid.map();

    let (source_x, tr_y, sub_z) = (12usize, 17..23usize, 10..14usize);
    let w_cells = tr_y.end - tr_y.start;
    let h_cells = sub_z.end - sub_z.start;
    let at = |i: usize| i as f64 * dx;
    let region = Aabb::new(
        Vector3::new(at(source_x), at(tr_y.start), at(sub_z.start)),
        Vector3::new(at(source_x), at(tr_y.end), at(sub_z.end)),
    );
    let block = map.node_box(region, Snap::Exact).unwrap().edges(Axis3D::Z);
    assert_eq!(
        block.offset,
        Vector3::new(source_x, tr_y.start, sub_z.start)
    );
    assert_eq!(block.size, Vector3::new(1, w_cells + 1, h_cells));

    assert_eq!(map.interior().lo, Vector3::new(pml, pml, pml));
    assert_eq!(map.interior().hi, size - Vector3::new(pml, pml, pml));
    assert_eq!(map.all().hi, size);
}

#[test]
fn op_boxes_snap_exactly_on_a_generated_grid() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let slab = scene.add(
        Primitive::cuboid([0.0, 0.0, 0.0], [10.0 * MM, 8.0 * MM, 1.6 * MM]),
        fr4,
    );
    let patch = scene.add(
        Primitive::sheet_xy(1.6 * MM, (2.0 * MM, 7.3 * MM), (1.0 * MM, 6.1 * MM)),
        pec,
    );
    let mut cfg = MeshConfig::for_max_frequency(15e9);
    cfg.grid.padding = FaceSpec::uniform(2.0 * MM);
    cfg.policy.pml_cells = FaceSpec::uniform(4);
    let grid = GradedGrid3D::generate(&scene, &cfg).unwrap();
    let map = grid.map();

    // Every face of an axis-aligned op lies on an anchored line, so `Exact` succeeds and the
    // node coordinates reproduce the primitive.
    let slab_box = map.op_box(&scene, slab, Snap::Exact).unwrap();
    let phys = map.aabb(&slab_box);
    assert!((phys.min.x - 0.0).abs() < 1e-12 && (phys.max.x - 10.0 * MM).abs() < 1e-12);
    assert!((phys.max.z - 1.6 * MM).abs() < 1e-12);
    assert!(map.interior().contains(&slab_box));

    let top = map
        .op_face(&scene, slab, Axis3D::Z, Side::Pos, Snap::Exact)
        .unwrap();
    let patch_box = map.op_box(&scene, patch, Snap::Exact).unwrap();
    assert!(patch_box.is_flat(Axis3D::Z));
    assert_eq!(patch_box.lo.z, top.lo.z);
    assert!(top.contains(&patch_box));

    // The op's anchors are exactly the lines its box snapped to.
    for axis in Axis3D::ALL {
        let lines: Vec<usize> = map.op_anchors(slab, axis).map(|a| a.line_index).collect();
        assert!(lines.contains(slab_box.lo.get_axis(axis)), "{axis:?}");
        assert!(lines.contains(slab_box.hi.get_axis(axis)), "{axis:?}");
    }

    // A box between grid lines: inward fits inside, outward contains, exact refuses.
    let off = Aabb::new(
        Vector3::new(3.01 * MM, 2.01 * MM, 0.31 * MM),
        Vector3::new(6.99 * MM, 4.99 * MM, 1.29 * MM),
    );
    assert!(map.node_box(off, Snap::Exact).is_err());
    let inner = map.node_box(off, Snap::Inward).unwrap();
    let outer = map.node_box(off, Snap::Outward).unwrap();
    assert!(outer.contains(&inner));
    let (ip, op) = (map.aabb(&inner), map.aabb(&outer));
    for axis in Axis3D::ALL {
        let (a, b) = off.axis_range(axis);
        assert!(ip.axis_range(axis).0 >= a && ip.axis_range(axis).1 <= b);
        assert!(op.axis_range(axis).0 <= a && op.axis_range(axis).1 >= b);
    }

    // An inward snap with no whole cell inside fails; a removed op is reported by id.
    let sliver = Aabb::new(
        Vector3::new(3.001 * MM, 2.0 * MM, 0.5 * MM),
        Vector3::new(3.002 * MM, 3.0 * MM, 1.0 * MM),
    );
    assert!(map.node_box(sliver, Snap::Inward).is_err());
    scene.remove(patch);
    let err = map
        .op_box(&scene, patch, Snap::Exact)
        .unwrap_err()
        .to_string();
    assert!(err.contains(&patch.id().to_string()), "{err}");
}

#[test]
fn uniform_grids_validate_and_rasterise() {
    let ok = |size: usize, cell: f64, b: usize| {
        GradedGrid3D::uniform(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(cell, cell, cell),
            Vector3::new(size, size, size),
            FaceSpec::uniform(b),
        )
    };
    assert!(ok(0, MM, 0).is_err());
    assert!(ok(4, 0.0, 0).is_err());
    assert!(ok(4, -MM, 0).is_err());
    assert!(ok(8, MM, 4).is_err());
    let grid = ok(8, MM, 2).unwrap();
    assert_eq!(grid.lines.x.len(), 9);
    assert_eq!(grid.anchors.x.len(), 2);
    assert_eq!(grid.anchor_at_line(Axis3D::X, 2).unwrap().coord, 2.0 * MM);
    assert_eq!(grid.max_ratio_on_axis(Axis3D::Y), 1.0);

    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let slab = scene.add(
        Primitive::cuboid(
            [2.0 * MM, 2.0 * MM, 2.0 * MM],
            [6.0 * MM, 6.0 * MM, 4.0 * MM],
        ),
        fr4,
    );
    let raster = SceneRaster::rasterise_onto(&scene, grid, &RasterConfig::default()).unwrap();
    let b = raster.grid.map().op_box(&scene, slab, Snap::Exact).unwrap();
    for k in b.cell_range(Axis3D::Z) {
        for j in b.cell_range(Axis3D::Y) {
            for i in b.cell_range(Axis3D::X) {
                assert_eq!(raster.cell_materials[[k, j, i]], fr4.0);
                assert_eq!(raster.cell_owner[[k, j, i]], Some(slab.id()));
            }
        }
    }
    assert_eq!(raster.cell_materials[[0, 0, 0]], MaterialId::AIR.0);
}
