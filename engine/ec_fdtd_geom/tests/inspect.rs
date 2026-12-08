//! `SceneInspector`: items tagged by entity id across stages, ray picking of ops and features,
//! and DDA cell picking through the raster.

use cgmath::Vector3;
use ec_fdtd_geom::{
    CellQuantity, CompileConfig, CompiledScene, ItemKind, LineKind, SceneInspector, Stage,
    cell_composition, cell_quantity, describe_source, entity_anchors, mesh_lines, pick_cell,
    solid_range,
};
use em_geom::{
    AnchorSource, Coord, Extent, FaceSpec, GeometryScene, Locus, Material, MaterialId, MeshConfig,
    OpHandle, Port, Primitive, Side,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

const MM: f64 = 1e-3;

struct Fixture {
    scene: GeometryScene,
    ground: OpHandle,
    substrate: OpHandle,
    trace: OpHandle,
    sub_material: MaterialId,
}

/// Ground sheet at `z = 0`, a substrate block `0..1.6 mm`, and a trace sheet on top.
fn fixture() -> Fixture {
    let mut scene = GeometryScene::new();
    let sub_material = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let ground = scene.add(
        Primitive::sheet_xy(0.0, (0.0, 20.0 * MM), (0.0, 10.0 * MM)),
        pec,
    );
    let substrate = scene.add(
        Primitive::cuboid([0.0, 0.0, 0.0], [20.0 * MM, 10.0 * MM, 1.6 * MM]),
        sub_material,
    );
    let trace = scene.add(
        Primitive::sheet_xy(1.6 * MM, (2.0 * MM, 18.0 * MM), (4.2 * MM, 5.8 * MM)),
        pec,
    );
    Fixture {
        scene,
        ground,
        substrate,
        trace,
        sub_material,
    }
}

fn mesh() -> MeshConfig {
    let mut cfg = MeshConfig::for_max_frequency(10e9);
    cfg.grid.padding = FaceSpec::uniform(3.0 * MM);
    cfg.policy.pml_cells = FaceSpec::uniform(4);
    cfg
}

fn with_port(f: &mut Fixture) -> em_geom::PortHandle {
    let locus = Locus::new(
        Extent::At(Coord::face(f.trace, Side::Neg)),
        Extent::Op(f.trace),
        Extent::Between(
            Coord::face(f.ground, Side::Pos),
            Coord::face(f.trace, Side::Neg),
        ),
    );
    f.scene.add_feature(Port::new("p1", locus, Axis3D::Z, 50.0))
}

#[test]
fn items_cover_every_stage_and_share_entity_ids() {
    let mut f = fixture();
    let port = with_port(&mut f);
    let c = CompiledScene::compile(&f.scene, &mesh(), &CompileConfig::default()).unwrap();
    let insp = SceneInspector::new(&f.scene, Some(&c));

    // One CSG item per op, in painter's order.
    let ops: Vec<_> = insp
        .items
        .iter()
        .filter(|i| i.stage == Stage::Csg)
        .collect();
    assert_eq!(ops.len(), 3);
    assert_eq!(ops[0].id, f.ground.id());
    assert!(ops.iter().all(|i| i.kind == ItemKind::AddOp));

    // The port appears as a feature box and as its lowered lumped element, both under its id.
    let port_items: Vec<_> = insp.items_for(port.id()).collect();
    assert!(
        port_items
            .iter()
            .any(|i| i.stage == Stage::Feature && i.kind == ItemKind::Port)
    );
    let lumped = port_items
        .iter()
        .find(|i| matches!(i.kind, ItemKind::LumpedElement { .. }))
        .expect("port lowers to a lumped element");
    assert_eq!(lumped.stage, Stage::Lowered);
    assert_eq!(lumped.direction, Some(Axis3D::Z));
    // The lumped block spans ground to trace in z.
    assert!(lumped.aabb.min.z.abs() < 1e-12, "{:?}", lumped.aabb);
    assert!(
        (lumped.aabb.max.z - 1.6 * MM).abs() < 1e-9,
        "{:?}",
        lumped.aabb
    );

    // The trace lowers to at least one PEC sheet, tagged with the trace's id and flat in z.
    let sheets: Vec<_> = insp
        .items_for(f.trace.id())
        .filter(|i| matches!(i.kind, ItemKind::PecSheet { .. }))
        .collect();
    assert!(!sheets.is_empty());
    for s in sheets {
        assert_eq!(s.aabb.min.z, s.aabb.max.z);
        assert!((s.aabb.min.z - 1.6 * MM).abs() < 1e-9);
    }
}

#[test]
fn csg_only_inspector_has_no_compiled_items() {
    let f = fixture();
    let insp = SceneInspector::new(&f.scene, None);
    assert_eq!(insp.items.len(), 3);
    assert!(insp.items.iter().all(|i| i.stage == Stage::Csg));
}

#[test]
fn pick_orders_hits_by_distance() {
    let mut f = fixture();
    let port = with_port(&mut f);
    let c = CompiledScene::compile(&f.scene, &mesh(), &CompileConfig::default()).unwrap();
    let insp = SceneInspector::new(&f.scene, Some(&c));
    let tol = 0.05 * MM;

    // Straight down through the trace: trace sheet, then substrate top, then ground.
    let hits = insp.pick(
        &f.scene,
        Vector3::new(10.0 * MM, 5.0 * MM, 10.0 * MM),
        Vector3::new(0.0, 0.0, -1.0),
        tol,
    );
    let ids: Vec<_> = hits.iter().map(|h| h.id).collect();
    assert_eq!(ids[0], f.trace.id(), "{hits:?}");
    assert!(ids.contains(&f.substrate.id()));
    assert_eq!(*ids.last().unwrap(), f.ground.id(), "{hits:?}");
    assert!(hits.windows(2).all(|w| w[0].t <= w[1].t));
    assert!((hits[0].t - (10.0 - 1.6) * MM).abs() < 2.0 * tol);

    // Beside the trace (y = 2 mm) the ray misses it but still hits substrate and ground.
    let hits = insp.pick(
        &f.scene,
        Vector3::new(10.0 * MM, 2.0 * MM, 10.0 * MM),
        Vector3::new(0.0, 0.0, -1.0),
        tol,
    );
    assert!(hits.iter().all(|h| h.id != f.trace.id()), "{hits:?}");
    assert_eq!(hits[0].id, f.substrate.id());

    // Horizontally from outside the board, through the substrate and the port's snapped box at
    // the trace's start: substrate first (its edge at x = 0), then the port at its box face.
    let fb = c.grid().map().aabb(&c.feature(port).unwrap().node_box);
    let x0 = -5.0 * MM;
    let hits = insp.pick(
        &f.scene,
        Vector3::new(x0, 5.0 * MM, 0.8 * MM),
        Vector3::new(1.0, 0.0, 0.0),
        tol,
    );
    assert_eq!(hits[0].id, f.substrate.id(), "{hits:?}");
    let p = hits.iter().find(|h| h.id == port.id()).expect("port hit");
    assert_eq!(p.kind, ItemKind::Port);
    assert!((p.t - (fb.min.x - tol - x0)).abs() < 1e-9, "{p:?} {fb:?}");

    // Pointing away from everything.
    let hits = insp.pick(
        &f.scene,
        Vector3::new(10.0 * MM, 5.0 * MM, 10.0 * MM),
        Vector3::new(0.0, 0.0, 1.0),
        tol,
    );
    assert!(hits.is_empty(), "{hits:?}");
}

#[test]
fn pick_cell_finds_first_solid_cell() {
    let f = fixture();
    let c = CompiledScene::compile(&f.scene, &mesh(), &CompileConfig::default()).unwrap();
    let raster = &c.raster.raster;
    let grid = &raster.grid;

    let origin = Vector3::new(10.0 * MM, 2.0 * MM, 10.0 * MM);
    let hit = pick_cell(raster, origin, Vector3::new(0.0, 0.0, -1.0)).expect("hits substrate");
    assert_eq!(hit.material, f.sub_material);
    assert_eq!(hit.owner, Some(f.substrate.id()));
    // The hit cell's top face is the substrate top, and t is the distance to it.
    let top = grid.lines.z[hit.cell.z + 1];
    assert!((top - 1.6 * MM).abs() < 1e-9, "top {top}");
    assert!((hit.t - (10.0 * MM - top)).abs() < 1e-9);
    assert!(grid.lines.x[hit.cell.x] <= origin.x && origin.x < grid.lines.x[hit.cell.x + 1]);

    // Oblique ray from outside the domain still lands in the substrate.
    let hit = pick_cell(
        raster,
        Vector3::new(-30.0 * MM, 5.0 * MM, 30.0 * MM),
        Vector3::new(1.0, 0.0, -1.0),
    )
    .expect("oblique hit");
    assert_eq!(hit.material, f.sub_material);

    // Upwards from above the board: only air.
    assert!(pick_cell(raster, origin, Vector3::new(0.0, 0.0, 1.0)).is_none());
}

#[test]
fn mesh_lines_classify_anchors_fill_and_boundary() {
    let mut f = fixture();
    let port = with_port(&mut f);
    let c = CompiledScene::compile(&f.scene, &mesh(), &CompileConfig::default()).unwrap();
    let grid = c.grid();
    let max_ratio = mesh().grid.max_grading_ratio;

    for axis in Axis3D::ALL {
        let lines = mesh_lines(grid, axis);
        assert_eq!(lines.len(), *grid.size.get_axis(axis) + 1);
        let pml = 4;
        let boundary = lines
            .iter()
            .filter(|l| l.kind == LineKind::Boundary)
            .count();
        assert_eq!(boundary, 2 * pml, "{axis:?}");
        // Anchor lines are exactly the grid's anchors, and the domain ends are anchors.
        let anchors: Vec<_> = lines
            .iter()
            .filter(|l| l.kind == LineKind::Anchor)
            .collect();
        assert_eq!(anchors.len(), grid.anchors.get_axis(axis).len(), "{axis:?}");
        assert!(anchors[0].sources.contains(&AnchorSource::DomainBoundary));
        assert_eq!(anchors[0].index, pml);
        assert!(lines.iter().any(|l| l.kind == LineKind::Fill), "{axis:?}");
        // Grading inside the domain respects the configured ratio.
        for l in lines.iter().filter(|l| l.kind != LineKind::Boundary) {
            assert!(
                l.ratio() <= max_ratio + 1e-9,
                "{axis:?} line {}: {}",
                l.index,
                l.ratio()
            );
        }
        assert_eq!(lines[0].cell_below, None);
        assert_eq!(lines.last().unwrap().cell_above, None);
    }

    // The trace's anchors: its z plane and its x/y edges.
    let trace = entity_anchors(grid, f.trace.id());
    let has = |axis: Axis3D, v: f64| {
        trace
            .iter()
            .any(|(a, g)| *a == axis && (g.coord - v).abs() < 1e-9)
    };
    assert!(has(Axis3D::Z, 1.6 * MM));
    assert!(has(Axis3D::X, 2.0 * MM) && has(Axis3D::X, 18.0 * MM));
    assert!(has(Axis3D::Y, 4.2 * MM) && has(Axis3D::Y, 5.8 * MM));
    // The port anchors its own faces too.
    assert!(!entity_anchors(grid, port.id()).is_empty());
    assert!(describe_source(&f.scene, AnchorSource::Op(f.trace.id())).contains('#'));
}

#[test]
fn cell_quantities_and_composition_follow_the_raster() {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let sphere = scene.add(
        Primitive::sphere([5.0 * MM, 5.0 * MM, 5.0 * MM], 3.0 * MM),
        fr4,
    );
    let mut cfg = CompileConfig::default();
    cfg.raster.raster.subcell_samples = 3;
    let c = CompiledScene::compile(&scene, &mesh(), &cfg).unwrap();
    let raster = &c.raster.raster;

    // Material quantities are the setup arrays.
    let eps = cell_quantity(&c, CellQuantity::EpsilonR);
    assert_eq!(eps, c.setup.epsilon_r);
    let (lo, hi) = solid_range(raster, &eps).unwrap();
    assert!(
        lo >= 1.0 && hi <= em_geom::FR4_EPSILON_R + 1e-4,
        "{lo}..{hi}"
    );
    assert!(hi > lo, "boundary cells average towards air");

    // The sphere's surface cells are mixed; its centre is clean.
    let frac = cell_quantity(&c, CellQuantity::DominantFraction);
    assert!(!raster.mixed_cells.is_empty());
    for &[k, j, i] in raster.mixed_cells.keys() {
        assert!(frac[[k, j, i]] < 1.0 && frac[[k, j, i]] >= 0.5 - 1e-6);
        let comp = cell_composition(raster, Vector3::new(i, j, k));
        assert!(comp.len() >= 2);
        assert!((comp.iter().map(|c| c.1).sum::<f32>() - 1.0).abs() < 1e-5);
        assert!(comp.windows(2).all(|w| w[0].1 >= w[1].1));
        assert!((comp[0].1 - frac[[k, j, i]]).abs() < 1e-6);
    }
    let centre = c
        .grid()
        .map()
        .cell_at(Vector3::new(5.0 * MM, 5.0 * MM, 5.0 * MM))
        .unwrap();
    assert_eq!(frac[[centre.z, centre.y, centre.x]], 1.0);
    assert_eq!(cell_composition(raster, centre), vec![(fr4, 1.0)]);
    assert_eq!(
        raster.cell_owner[[centre.z, centre.y, centre.x]],
        Some(sphere.id())
    );
}
