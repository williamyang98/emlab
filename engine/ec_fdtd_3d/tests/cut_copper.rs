//! Round copper cuts through cells: the free parts of edges and faces are those of the real shape, copper that is
//! thinner than a cell stays connected, and a run with them stays stable with the same timestep.

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FieldComponent, Material, Mesher, ProbeSpec, Shape, SourceSpec,
    lumped::PecSheet, mesher::MeshReport, scene::Profile2d,
};
use gpu_common::{
    GpuContext,
    primitives::{Axis3D, HasAxis3D},
    tests::get_test_context,
};

const CELL_M: f64 = 0.1e-3;
const HALF_M: f64 = 1.0e-3;

fn board() -> Aabb {
    Aabb::cuboid([-HALF_M; 3], [HALF_M; 3])
}

fn block(material: Material) -> ContinuousScene {
    let mut scene = ContinuousScene::new();
    scene.add(material, Shape::cuboid([-HALF_M; 3], [HALF_M; 3]));
    scene
}

fn fr4() -> Material {
    Material::dielectric("FR-4", 4.4, 0.0, 1.0, [0.2, 0.5, 0.2, 0.5])
}

fn mesher() -> Mesher {
    Axis3D::ALL.into_iter().fold(Mesher::new(20e9), |m, axis| m.max_step(board(), axis, CELL_M))
}

fn disc(at: [f64; 2], radius: f64) -> Shape {
    Shape::Sheet2d { normal: Axis3D::Z, coord: 0.0, profile: Profile2d::Capsule { a: at, b: at, radius } }
}

/// Every cut edge along `axis`: its start, its length and its free part.
fn cut_edges(d: &DiscreteScene, report: &MeshReport, axis: Axis3D) -> Vec<(Vector3<f64>, f64, f64)> {
    let shape = axis.edge_shape(d.size);
    let cuts = d.cut_copper.edges.get_axis(axis).iter();
    cuts.map(|cut| {
        let n = cut.edge_idx as usize;
        let at = Vector3::new(n % shape.x, n / shape.x % shape.y, n / (shape.x * shape.y));
        let start = Vector3::from_axes(|a| report.grid.lines.get_axis(a)[*at.get_axis(a)]);
        (start, report.grid.spacing.get_axis(axis)[*at.get_axis(axis)], f64::from(cut.free))
    })
    .collect()
}

#[test]
fn edges_end_where_a_barrel_does() {
    let radius = 0.33e-3;
    let mut scene = block(fr4());
    scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [0.0; 3], radius, 2.0 * HALF_M));
    let (d, report) = mesher().mesh(&scene).unwrap();
    let mut partly = 0;
    for (start, width, free) in cut_edges(&d, &report, Axis3D::X) {
        let half = (radius * radius - start.y * start.y).max(0.0).sqrt();
        let inside = ((start.x + width).min(half) - start.x.max(-half)).max(0.0);
        assert!((free - (1.0 - inside / width)).abs() < 0.03, "{start:?}: {free}");
        partly += usize::from(free > 0.0 && free < 1.0);
    }
    assert!(partly > 100, "{partly}");
    // Along the barrel, an edge is in or out
    assert!(cut_edges(&d, &report, Axis3D::Z).iter().all(|&(_, _, free)| free == 0.0 || free == 1.0));

    // What is left of the faces across it is what the circle leaves of the square around it
    let faces = &d.cut_copper.faces.z;
    let per_plane = (d.size.x * d.size.y) as u32;
    let spacing = &report.grid.spacing;
    let covered: f64 = faces
        .iter()
        .filter(|face| face.face_idx < per_plane)
        .map(|face| {
            let (i, j) = (face.face_idx as usize % d.size.x, face.face_idx as usize / d.size.x);
            (1.0 - f64::from(face.free)) * spacing.x[i] * spacing.y[j]
        })
        .sum();
    let whole: f64 = (0..d.size.x)
        .flat_map(|i| (0..d.size.y).map(move |j| (i, j)))
        .filter(|&(i, j)| {
            let far = |lines: &[f64], n: usize| lines[n].abs().max(lines[n + 1].abs());
            let in_all = far(&report.grid.lines.x, i).hypot(far(&report.grid.lines.y, j)) <= radius;
            in_all && !faces.iter().any(|f| f.face_idx as usize == j * d.size.x + i)
        })
        .map(|(i, j)| spacing.x[i] * spacing.y[j])
        .sum();
    let circle = std::f64::consts::PI * radius * radius;
    assert!(((covered + whole) / circle - 1.0).abs() < 0.03, "{} of {circle}", covered + whole);

    // The cells with a free part have the board in them, and none of the copper's
    assert!(d.epsilon_r.iter().filter(|&&er| er != 4.4).all(|&er| er == 1.0));
    let at = report.grid.cell_at(Vector3::new(radius - 0.2 * CELL_M, 0.0, 0.0)).unwrap();
    assert_eq!(d.epsilon_r[[at.z, at.y, at.x]], 4.4);
}

/// A via's mesher may leave copper almost half a cell off the grid lines, but a round shape is still cut where it is.
#[test]
fn a_loose_mesher_cuts_at_the_same_places() {
    let mut scene = block(fr4());
    scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [0.0; 3], 0.2e-3, 1.2e-3));
    let exact = mesher();
    let mut loose = mesher();
    loose.snap_tolerance = 0.4 * CELL_M;
    let [exact, loose] = [exact, loose].map(|m| m.mesh(&scene).unwrap());
    assert_eq!(exact.1.grid.lines.x, loose.1.grid.lines.x);
    let edges = cut_edges(&loose.0, &loose.1, Axis3D::X);
    assert!(edges.iter().any(|&(_, _, free)| free > 0.1 && free < 0.9));
    assert_eq!(edges, cut_edges(&exact.0, &exact.1, Axis3D::X));
}

/// A round hole touches a grid line on each side. The copper there has no free edges, along the hole or behind it.
#[test]
fn a_corner_where_a_hole_ends_belongs_to_the_copper() {
    let radius = 0.4e-3;
    let mut scene = block(Material::pec());
    scene.add(fr4(), Shape::cylinder(Axis3D::Z, [0.0; 3], radius, 2.0 * HALF_M));
    let (d, report) = mesher().mesh(&scene).unwrap();
    let along = cut_edges(&d, &report, Axis3D::Z);
    let touching: Vec<_> = along.iter().filter(|(at, ..)| (at.x.hypot(at.y) - radius).abs() < 1e-9).collect();
    assert!(touching.len() >= 4 * d.size.z, "{}", touching.len());
    assert!(touching.iter().all(|&&(_, _, free)| free == 0.0));
    for face in &d.cut_copper.faces.x {
        let shape = Axis3D::X.face_shape(d.size);
        let j = face.face_idx as usize / shape.x % shape.y;
        let y = &report.grid.lines.y;
        let nearest = y[j].abs().min(y[j + 1].abs());
        assert!(nearest < radius - 1e-9, "a face in the copper at {} is {} free", y[j], face.free);
    }
}

#[test]
fn copper_that_ends_on_grid_lines_is_not_cut() {
    let mut scene = block(fr4());
    scene.add(Material::pec(), Shape::cuboid([-0.4e-3, -0.33e-3, 0.0], [0.4e-3, 0.33e-3, 0.1e-3]));
    scene.add(Material::pec(), Shape::sheet_xy(-0.5e-3, (-1e-3, 1e-3), (-0.2e-3, 0.2e-3)));
    assert!(mesher().mesh(&scene).unwrap().0.cut_copper.is_empty());

    // Nor is anything if it is off
    scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [0.0; 3], 0.3e-3, 1e-3));
    assert!(!mesher().mesh(&scene).unwrap().0.cut_copper.is_empty());
    assert!(mesher().cut_copper(false).mesh(&scene).unwrap().0.cut_copper.is_empty());
}

#[test]
fn a_hole_in_a_sheet_and_a_disc_are_cut_only_on_their_plane() {
    let radius = 0.43e-3;
    let mut with_hole = block(fr4());
    with_hole.add(Material::pec(), Shape::sheet_xy(0.0, (-HALF_M, HALF_M), (-HALF_M, HALF_M)));
    with_hole.remove(disc([0.03e-3, 0.0], radius));
    let mut with_disc = block(fr4());
    with_disc.add(Material::pec(), disc([0.03e-3, 0.0], radius));
    let [hole, disc] = [with_hole, with_disc].map(|scene| mesher().mesh(&scene).unwrap());
    for (d, report) in [&hole, &disc] {
        assert!(d.cut_copper.faces.x.is_empty() && d.cut_copper.faces.y.is_empty());
        assert!(!d.cut_copper.faces.z.is_empty() && d.cut_copper.edges.z.is_empty());
        for axis in [Axis3D::X, Axis3D::Y] {
            assert!(cut_edges(d, report, axis).iter().all(|(start, ..)| start.z.abs() < 1e-9));
        }
    }
    // What is free of one is copper in the other. A line that only touches the circle is copper with the hole.
    let of = |(d, report): &(DiscreteScene, MeshReport)| cut_edges(d, report, Axis3D::X);
    let disc_edges = of(&disc);
    let mut compared = 0;
    for (start, _, free) in of(&hole).into_iter().filter(|(start, ..)| start.y.abs() < radius - 1e-9) {
        let is_same = |at: Vector3<f64>| (at.x - start.x).hypot(at.y - start.y) < 1e-9;
        if let Some(other) = disc_edges.iter().find(|(at, ..)| is_same(*at)) {
            assert!((free + other.2 - 1.0).abs() < 0.02, "{start:?}: {free} and {}", other.2);
            compared += 1;
        }
    }
    assert!(compared > 10, "{compared}");
}

/// A post thinner than a cell has no corner of the grid in it. It stays the cells it was, so that a current gets
/// through.
#[test]
fn copper_thinner_than_a_cell_stays_whole() {
    let mut scene = block(fr4());
    let post = scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [0.05e-3, 0.05e-3, 0.0], 0.03e-3, 2.0 * HALF_M));
    let (d, _) = mesher().unanchored(post).mesh(&scene).unwrap();
    let (steps, _) = mesher().unanchored(post).cut_copper(false).mesh(&scene).unwrap();
    assert!(!steps.lumped_elements.is_empty());
    assert_eq!(d.lumped_elements, steps.lumped_elements);
    for axis in Axis3D::ALL {
        let cuts = d.cut_copper.edges.get_axis(axis);
        assert!(!cuts.is_empty() && cuts.iter().all(|cut| cut.free == 0.0), "{cuts:?}");
    }
}

#[test]
fn a_sheet_put_over_cut_edges_covers_them() {
    let mut scene = block(fr4());
    scene.add(Material::pec(), disc([0.0, 0.0], 0.43e-3));
    let (mut d, report) = mesher().mesh(&scene).unwrap();
    assert!(!cut_edges(&d, &report, Axis3D::X).is_empty());
    let plane = report.sheet_planes[0].plane_index;
    d.add_pec_sheet(PecSheet::xy(plane, 0..d.size.x, 0..d.size.y)).unwrap();
    assert!(Axis3D::ALL.iter().all(|&axis| d.cut_copper.edges.get_axis(axis).is_empty()));
}

/// How many times larger the voltages near the copper are at the end than soon after a jolt.
async fn growth(ctx: &GpuContext, scene: &DiscreteScene, at: Vector3<u32>, steps: usize) -> f32 {
    let stream = ctx.stream(Some("cut_copper"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = scene.bake_simulation(stream).unwrap();
    let source = sim.add_source(SourceSpec::new("jolt", at, Vector3::new(1, 1, 1), Axis3D::Z, 0.0)).unwrap();
    let probes = Axis3D::ALL.map(|axis| {
        sim.add_probe(ProbeSpec::point(axis.label(), FieldComponent::Voltage(axis), at).with_batch_size(64)).unwrap()
    });
    for step in 0..steps {
        sim.update_source(source, [1.0, -1.0].get(step).copied().unwrap_or(0.0)).unwrap();
        sim.step();
        for probe in &probes {
            drop(sim.sample_probe(probe).unwrap());
        }
    }
    drop(sim.flush_probes(&probes.each_ref()).unwrap());
    let mut largest = [0.0f32; 2];
    for probe in &probes {
        for (k, sample) in probe.read_history().await.unwrap().iter().enumerate() {
            let size = if sample.value.is_finite() { sample.value.abs() } else { f32::INFINITY };
            if k < 20 || k >= steps - 200 {
                let part = usize::from(k >= 20);
                largest[part] = largest[part].max(size);
            }
        }
    }
    largest[1] / largest[0]
}

/// The rule for small faces is an estimate, so this tries shapes of many sizes at many places in the cells.
#[pollster::test]
async fn gpu_round_copper_is_stable_wherever_it_cuts_the_cells() {
    let ctx = get_test_context().await;
    // Always the same numbers, spread evenly from 0 to 1
    let mut n = 0.0f64;
    let mut next = || {
        n += 1.0;
        (n * 0.618_033_988_749_895).fract()
    };
    for case in 0..20 {
        let radius = (0.6 + 4.5 * next()) * CELL_M;
        let [x, y, z] = std::array::from_fn(|_| (next() - 0.5) * CELL_M);
        let mut scene = block(if case % 5 == 1 { Material::pec() } else { fr4() });
        let round = match case % 5 {
            0 => scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [x, y, 0.0], radius, 2.0 * HALF_M)),
            1 => scene.add(fr4(), Shape::cylinder(Axis3D::X, [0.0, y, z], radius, 1.6 * HALF_M)),
            2 => scene.add(Material::pec(), Shape::sphere([x, y, z], radius)),
            3 => scene.add(Material::pec(), Shape::frustum(Axis3D::Z, [x, y, z], radius, 0.4 * radius, 0.73e-3)),
            _ => {
                scene.add(Material::pec(), Shape::sheet_xy(0.0, (-HALF_M, HALF_M), (-HALF_M, HALF_M)));
                scene.remove(disc([x, y], radius))
            }
        };
        // Lines that don't follow the shape, thin layers in half of the cases, and the absorber in some
        let mut mesher = mesher().unanchored(round);
        if case % 2 == 1 {
            mesher = mesher.max_step(board(), Axis3D::Z, 0.3 * CELL_M);
        }
        if case % 3 == 0 {
            mesher = mesher.pml_axis(Axis3D::X, 6).pml_through_axis(Axis3D::X, true, true);
        }
        let (d, report) = mesher.mesh(&scene).unwrap();
        assert!(!d.cut_copper.is_empty(), "{case}");
        let beside = if case % 5 == 1 { 0.5 * radius } else { radius + CELL_M };
        let at = report.grid.cell_at(Vector3::new(x, y + beside, z + 0.1 * CELL_M)).unwrap().map(|i| i as u32);
        let growth = growth(&ctx, &d, at, 2000).await;
        println!("{case}: radius {:.2} cells, {:?} cells, {growth:.2}", radius / CELL_M, d.size);
        assert!(growth < 3.0, "{case}: {growth}");
    }
}
