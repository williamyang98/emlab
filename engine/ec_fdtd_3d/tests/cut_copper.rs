//! Round and slanted copper cuts through cells: the free parts of edges and faces are those of the real shape, copper that is
//! thinner than a cell stays connected, and a run with them stays stable with the same timestep.

use cgmath::{Quaternion, Rad, Rotation3, Vector3};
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

fn polygon(vertices: &[[f64; 2]]) -> Profile2d {
    Profile2d::Polygon { vertices: vertices.to_vec() }
}

/// A rectangle around the middle, turned by `angle`.
fn turned(half: [f64; 2], angle: f64) -> [[f64; 2]; 4] {
    let (sin, cos) = angle.sin_cos();
    [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]].map(|[u, v]| {
        let (u, v) = (u * half[0], v * half[1]);
        [cos * u - sin * v, sin * u + cos * v]
    })
}

/// The area of a face along z at its lowest plane that is covered by copper, over the whole plane.
fn covered_area(d: &DiscreteScene, report: &MeshReport, is_inside: impl Fn(f64, f64) -> bool) -> f64 {
    let (nx, ny) = (d.size.x, d.size.y);
    let free: std::collections::HashMap<_, _> =
        d.cut_copper.faces.z.iter().map(|face| (face.face_idx as usize, f64::from(face.free))).collect();
    let grid = &report.grid;
    let mut area = 0.0;
    for (i, j) in (0..nx).flat_map(|i| (0..ny).map(move |j| (i, j))) {
        let middle = (grid.cell_center(Axis3D::X, i), grid.cell_center(Axis3D::Y, j));
        let whole = f64::from(u8::from(is_inside(middle.0, middle.1)));
        let part = free.get(&(j * nx + i)).map_or(whole, |free| 1.0 - free);
        area += part * grid.spacing.x[i] * grid.spacing.y[j];
    }
    area
}

#[test]
fn edges_end_where_a_slanted_side_does() {
    let half = [0.52e-3, 0.31e-3];
    for degrees in [3.0f64, 30.0, 45.0, 71.0] {
        let angle = degrees.to_radians();
        let is_inside = |x: f64, y: f64| {
            let (sin, cos) = angle.sin_cos();
            (cos * x + sin * y).abs() < half[0] && (cos * y - sin * x).abs() < half[1]
        };
        let bar = Shape::extruded_xy((-HALF_M, HALF_M), polygon(&turned(half, angle)));
        // The same bar as a box that is turned
        let turned_box = Shape::cuboid([-half[0], -half[1], -HALF_M], [half[0], half[1], HALF_M])
            .transformed([0.0; 3], Quaternion::from_angle_z(Rad(angle)));
        let [bar, turned_box] = [bar, turned_box].map(|shape| {
            let mut scene = block(fr4());
            let id = scene.add(Material::pec(), shape);
            mesher().unanchored(id).mesh(&scene).unwrap()
        });
        assert_eq!(bar.0.cut_copper, turned_box.0.cut_copper, "{degrees}°");

        let (d, report) = bar;
        let mut partly = 0;
        for axis in [Axis3D::X, Axis3D::Y] {
            for (start, width, free) in cut_edges(&d, &report, axis) {
                let inside = (0..1000).filter(|n| {
                    let mut p = start;
                    *p.get_axis_mut(axis) += (f64::from(*n) + 0.5) / 1000.0 * width;
                    is_inside(p.x, p.y)
                });
                let expected = 1.0 - inside.count() as f64 / 1000.0;
                // One that touches the copper at a corner of the grid counts as free or not
                assert!((free - expected).abs() < 0.01, "{degrees}°, {axis:?} {start:?}: {free}, not {expected}");
                partly += usize::from(free > 0.0 && free < 1.0);
            }
        }
        assert!(partly > 100, "{degrees}°: {partly}");
        assert!(cut_edges(&d, &report, Axis3D::Z).iter().all(|&(_, _, free)| free == 0.0 || free == 1.0));

        let area = covered_area(&d, &report, is_inside) / (4.0 * half[0] * half[1]);
        assert!((area - 1.0).abs() < 0.02, "{degrees}°: {area} of the area");
        assert!(d.epsilon_r.iter().filter(|&&er| er != 4.4).all(|&er| er == 1.0));
    }
}

/// An etched trace: its flat sides are on grid lines, even if the mesher moved those a bit, and only its slanted ones cut.
#[test]
fn only_the_slanted_sides_of_an_etched_trace_cut() {
    let (lean, thickness) = (0.03e-3, 0.1e-3);
    for off_line in [0.0, 0.02e-3] {
        let (lo, hi) = (off_line, off_line + thickness);
        let profile = polygon(&[[-0.4e-3, lo], [0.4e-3, lo], [0.4e-3 - lean, hi], [-0.4e-3 + lean, hi]]);
        let mut scene = block(fr4());
        let trace = Shape::Extruded2d { axis: Axis3D::X, range: (-HALF_M, HALF_M), profile };
        let trace = scene.add(Material::pec(), trace);
        let mut mesher = mesher().unanchored(trace);
        mesher.snap_tolerance = 0.25 * CELL_M;
        let (d, report) = mesher.mesh(&scene).unwrap();
        let up = cut_edges(&d, &report, Axis3D::Z);
        assert!(!up.is_empty());
        for (start, width, free) in cut_edges(&d, &report, Axis3D::Y) {
            // Grid lines are at 0 and one thickness up
            assert!([0.0, thickness].iter().any(|z| (start.z - z).abs() < 1e-9), "{start:?}");
            let half = 0.4e-3 - lean * start.z / thickness;
            let inside = ((start.y + width).min(half) - start.y.max(-half)).max(0.0);
            assert!((free - (1.0 - inside / width)).abs() < 0.01, "{start:?}: {free}");
        }
        assert!(cut_edges(&d, &report, Axis3D::X).iter().all(|&(_, _, free)| free == 0.0 || free == 1.0));
    }
}

#[test]
fn outlines_on_grid_lines_are_not_cut() {
    let square = |r: f64| [[-r, -r], [r, -r], [r, r], [-r, r]];
    let rounded = |corner_radius| Profile2d::RoundedRect { center: [0.0; 2], half_u: 0.4e-3, half_v: 0.3e-3, corner_radius };
    let is_cut = |profile: Profile2d| {
        let mut scene = block(fr4());
        scene.add(Material::pec(), Shape::extruded_xy((0.0, 0.1e-3), profile.clone()));
        scene.add(Material::pec(), Shape::sheet2d_xy(-0.5e-3, profile));
        !mesher().mesh(&scene).unwrap().0.cut_copper.is_empty()
    };
    assert!(!is_cut(polygon(&square(0.4e-3))));
    assert!(!is_cut(rounded(0.0)));
    assert!(is_cut(rounded(0.1e-3)));
    // With one corner cut off
    assert!(is_cut(polygon(&[[-0.4e-3, -0.4e-3], [0.4e-3, -0.4e-3], [0.4e-3, 0.2e-3], [0.2e-3, 0.4e-3], [-0.4e-3, 0.4e-3]])));
}

/// A track is its outline: two sides and two round ends, at any angle.
#[test]
fn a_track_is_cut_all_around() {
    for degrees in [0.0f64, 45.0, 62.0] {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let (length, radius) = (0.45e-3, 0.17e-3);
        let end = [length * cos, length * sin];
        let track = Profile2d::Capsule { a: end.map(|x| -x), b: end, radius };
        let mut scene = block(fr4());
        let id = scene.add(Material::pec(), Shape::sheet2d_xy(0.0, track.clone()));
        let (d, report) = mesher().unanchored(id).mesh(&scene).unwrap();
        for axis in [Axis3D::X, Axis3D::Y] {
            for (start, width, free) in cut_edges(&d, &report, axis) {
                let inside = (0..1000).filter(|n| {
                    let mut p = start;
                    *p.get_axis_mut(axis) += (f64::from(*n) + 0.5) / 1000.0 * width;
                    track.sdf_2d(p.x, p.y) <= 0.0
                });
                let expected = 1.0 - inside.count() as f64 / 1000.0;
                assert!((free - expected).abs() < 0.01, "{degrees}°, {axis:?} {start:?}: {free}, not {expected}");
            }
        }
    }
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
    assert!(largest[0] > 0.0, "there is no field at {at:?}");
    largest[1] / largest[0]
}

/// Numbers that are always the same, spread evenly from 0 to 1.
fn spread_evenly() -> impl FnMut() -> f64 {
    let mut n = 0.0f64;
    move || {
        n += 1.0;
        (n * 0.618_033_988_749_895).fract()
    }
}

/// The rule for small faces is an estimate, so this tries shapes of many sizes at many places in the cells.
#[pollster::test]
async fn gpu_round_copper_is_stable_wherever_it_cuts_the_cells() {
    let ctx = get_test_context().await;
    let mut next = spread_evenly();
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

/// The same for slanted sides, at many angles. Sharp corners leave the smallest faces.
#[pollster::test]
async fn gpu_slanted_copper_is_stable_wherever_it_cuts_the_cells() {
    let ctx = get_test_context().await;
    let mut next = spread_evenly();
    let cases = std::env::var("CASES").map_or(20, |n| n.parse().unwrap());
    let mut most = 0.0f32;
    for case in 0..cases {
        let angle = std::f64::consts::PI * next();
        // A hole needs some room for a field
        let least = if case % 5 == 1 { 1.2 } else { 0.3 };
        let half = [least + 0.3 + 4.0 * next(), least + 2.5 * next()].map(|cells| cells * CELL_M);
        let [x, y, z] = std::array::from_fn(|_| (next() - 0.5) * CELL_M);
        let moved = |p: [f64; 2]| [p[0] + x, p[1] + y];
        let bar = turned(half, angle).map(moved);
        let (sin, cos) = angle.sin_cos();
        let ends = [-1.0, 1.0].map(|s| moved([s * half[0] * cos, s * half[0] * sin]));
        let mut scene = block(if case % 5 == 1 { Material::pec() } else { fr4() });
        let slanted = match case % 5 {
            0 => scene.add(Material::pec(), Shape::extruded_xy((-HALF_M, HALF_M), polygon(&bar))),
            1 => scene.add(fr4(), Shape::extruded_xy((-0.8 * HALF_M, 0.8 * HALF_M), polygon(&bar))),
            // A trace with sides that lean, one of them the wrong way
            2 => {
                let lean = (next() - 0.3) * CELL_M;
                let [lo, hi] = [0.0, (0.3 + next()) * CELL_M];
                let sides = [[y - half[1], lo], [y + half[1], lo], [y + half[1] - lean, hi], [y - half[1] + lean, hi]];
                let profile = polygon(&sides);
                scene.add(Material::pec(), Shape::Extruded2d { axis: Axis3D::X, range: (-HALF_M, HALF_M), profile })
            }
            // A thin triangle
            3 => scene.add(Material::pec(), Shape::extruded_xy((0.0, 0.3 * HALF_M), polygon(&bar[..3]))),
            _ => {
                scene.add(Material::pec(), Shape::sheet_xy(0.0, (-HALF_M, HALF_M), (-HALF_M, HALF_M)));
                scene.remove(Shape::sheet2d_xy(0.0, Profile2d::Capsule { a: ends[0], b: ends[1], radius: half[1] }))
            }
        };
        let mut mesher = mesher().unanchored(slanted);
        if case % 2 == 1 {
            mesher = mesher.max_step(board(), Axis3D::Z, 0.3 * CELL_M);
        }
        if case % 3 == 0 {
            mesher = mesher.pml_axis(Axis3D::X, 6).pml_through_axis(Axis3D::X, true, true);
        }
        let (d, report) = mesher.mesh(&scene).unwrap();
        assert!(!d.cut_copper.is_empty(), "{case}");
        // Just outside of the copper, or inside the hole
        let (across, along) = if case % 5 == 1 { (0.0, 0.0) } else { (half[1] + CELL_M, 0.3 * half[0]) };
        let beside = match case % 5 {
            2 => [x, y + half[1] + CELL_M],
            _ => moved([along * cos - across * sin, along * sin + across * cos]),
        };
        let at = report.grid.cell_at(Vector3::new(beside[0], beside[1], z + 0.1 * CELL_M)).unwrap();
        let growth = growth(&ctx, &d, at.map(|i| i as u32), 2000).await;
        println!("{case}: {:.0}°, {:.2?} cells, {:?} cells, {growth:.2}", angle.to_degrees(), half.map(|h| h / CELL_M), d.size);
        assert!(growth < 3.0, "{case}: {growth}");
        most = most.max(growth);
    }
    println!("at most {most:.2}");
}

/// Where the tip of an opening ends just past a corner of the grid, three small faces share an edge that is all free. Each
/// of them is large enough alone, but not together.
#[pollster::test]
async fn gpu_openings_with_tips_just_past_a_corner_of_the_grid_are_stable() {
    let ctx = get_test_context().await;
    for (thinness, past) in [(0.25, 0.02), (0.25, 0.05), (0.25, 0.08), (0.4, 0.06), (0.4, 0.12), (0.4, 0.18)] {
        let reach = (5.0 + past) * CELL_M;
        let mut scene = block(Material::pec());
        let diamond = polygon(&[[reach, 0.0], [0.0, reach], [-reach, 0.0], [0.0, -reach]]);
        let opening = scene.add(Material::air(), Shape::extruded_xy((-0.8 * HALF_M, 0.8 * HALF_M), diamond));
        // Thin layers further away make the timestep short, so that the faces may be smaller
        let thin = Aabb::cuboid([-HALF_M, -HALF_M, 0.8 * HALF_M], [HALF_M; 3]);
        let mesher = mesher().unanchored(opening).max_step(thin, Axis3D::Z, thinness * CELL_M);
        let (d, report) = mesher.mesh(&scene).unwrap();
        let at = report.grid.cell_at(Vector3::new(0.05 * CELL_M, 0.05 * CELL_M, 0.05 * CELL_M)).unwrap();
        let growth = growth(&ctx, &d, at.map(|i| i as u32), 1500).await;
        println!("{past} cells past, layers of {thinness}: {growth:.2}");
        assert!(growth < 3.0, "{past}: {growth}");
    }
}
