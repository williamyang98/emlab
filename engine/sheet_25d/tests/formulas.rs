//! Against exact solutions. The sheet has a conductance of 1 per square in all of them.

use std::f64::consts::PI;

use sheet_25d::{Contact, Footprint, Grid, Mesh, Post, PostLink, Scene, Sheet, SheetError, Solver};

const CELL: f64 = 0.1;

/// How much of the lines between the cells `is_open`, measured at 400 points of each.
fn sheet(grid: &Grid, is_open: impl Fn([f64; 2]) -> bool) -> Sheet {
    let share = |node: usize, is_y: bool| {
        let [x, y] = grid.position(node);
        let at = |k: usize| ((k as f64 + 0.5) / 400.0 - 0.5) * grid.cell_m;
        let half = 0.5 * grid.cell_m;
        let point = |k: usize| if is_y { [x + at(k), y + half] } else { [x + half, y + at(k)] };
        (0..400).filter(|&k| is_open(point(k))).count() as f64 / 400.0
    };
    let all = |is_y: bool| (0..grid.nodes()).map(|node| share(node, is_y)).collect();
    Sheet { to_next_x: all(false), to_next_y: all(true) }
}

/// From the first post to the second.
fn resistance(scene: &Scene<'_>) -> f64 {
    let mesh = Mesh::new(scene).unwrap();
    let conductances: Vec<f64> = mesh.links.iter().map(|link| link.conductance).collect();
    let [from, to] = [mesh.at_post(0), mesh.at_post(1)];
    let solver = Solver::new(&mesh, &conductances, &[to], &[from]).unwrap();
    let mut sources = vec![0.0; mesh.unknowns()];
    sources[from as usize] = 1.0;
    solver.solve(&mesh, &conductances, &[0.0], &sources).unwrap()[from as usize]
}

fn scene<'a>(grid: Grid, sheets: Vec<Sheet>, posts: Vec<Post<'a>>) -> Scene<'a> {
    Scene { grid, sheets, posts, links: Vec::new(), between: Vec::new(), leaks: Vec::new() }
}

fn area<'a>(contains: &'a dyn Fn([f64; 2]) -> bool) -> Post<'a> {
    let footprint = Footprint::Area { min: [-50.0; 2], max: [50.0; 2], contains };
    Post { contacts: vec![Contact { sheet: 0, footprint }] }
}

fn is_near(value: f64, expected: f64, part: f64, what: &str) {
    println!("{what}: {value:.5}, expected {expected:.5}, {:+.2} %", 100.0 * (value / expected - 1.0));
    assert!((value / expected - 1.0).abs() < part, "{what}: {value} instead of {expected}");
}

/// Its length in widths, also if it is slanted, narrower than a cell, or between two nodes.
#[test]
fn a_strip_is_exact_at_any_angle() {
    const LENGTH: f64 = 6.0;
    for (degrees, width, limit) in [(0.0, 0.73, 1e-3), (0.0, 0.04, 1e-3), (45.0, 0.5, 0.01), (30.0, 0.5, 0.01), (17.0, 0.07, 0.02)] {
        let (sin, cos) = f64::to_radians(degrees).sin_cos();
        let along = |p: [f64; 2]| p[0] * cos + p[1] * sin;
        let across = |p: [f64; 2]| p[1] * cos - p[0] * sin - 0.013;
        let grid = Grid::over([-4.0; 2], [4.0; 2], CELL);
        let sheet = sheet(&grid, |p| across(p).abs() < 0.5 * width);
        let start = |p: [f64; 2]| along(p) < -0.5 * LENGTH;
        let end = |p: [f64; 2]| along(p) > 0.5 * LENGTH;
        let found = resistance(&scene(grid, vec![sheet], vec![area(&start), area(&end)]));
        is_near(found, LENGTH / width, limit, &format!("{width} wide at {degrees} degrees"));
    }
}

/// The square at the corner of an L counts for 0.559 squares. The current crowds at its inner corner, which smaller cells
/// get closer to.
#[test]
fn a_corner_counts_for_half_a_square() {
    let missing = [0.1, 0.05].map(|cell| {
        let grid = Grid::over([0.0; 2], [5.0; 2], cell);
        let sheet = sheet(&grid, |p| p[0] < 1.0 || p[1] < 1.0);
        let (start, end) = (|p: [f64; 2]| p[0] > 4.0, |p: [f64; 2]| p[1] > 4.0);
        let found = resistance(&scene(grid, vec![sheet], vec![area(&start), area(&end)]));
        is_near(found, 6.5590, 0.006, &format!("corner with cells of {cell}"));
        6.5590 - found
    });
    assert!(missing[1].abs() < 0.5 * missing[0].abs(), "{missing:?}");
}

/// From a disc to a ring around it: ln(R / r) / 2 pi. The disc is from far smaller to far larger than a cell, and anywhere
/// between the nodes.
#[test]
fn a_disc_spreads_what_flows_in() {
    const OUTER: f64 = 3.0;
    let grid = Grid::over([-3.2; 2], [3.2; 2], CELL);
    let sheet = sheet(&grid, |_| true);
    for radius_m in [0.01, 0.04, 0.075, 0.15, 0.4] {
        for center in [[0.0, 0.0], [0.031, 0.017], [0.05, 0.05]] {
            let ring = |p: [f64; 2]| (p[0] - center[0]).hypot(p[1] - center[1]) > OUTER;
            let disc = Post { contacts: vec![Contact { sheet: 0, footprint: Footprint::Disc { center, radius_m } }] };
            let found = resistance(&scene(grid, vec![sheet.clone()], vec![disc, area(&ring)]));
            is_near(found, (OUTER / radius_m).ln() / (2.0 * PI), 0.02, &format!("radius {radius_m} at {center:?}"));
        }
    }
}

/// Two strips above each other, joined at one end: there, down and back.
#[test]
fn posts_join_sheets() {
    let grid = Grid::over([0.0, 0.0], [6.0, 1.0], CELL);
    let strip = sheet(&grid, |p| p[0] > 0.0 && p[0] < 6.0 && p[1] > 0.0 && p[1] < 1.0);
    let (start, end) = (|p: [f64; 2]| p[0] < 1.0, |p: [f64; 2]| p[0] > 5.0);
    let on = |sheet, contains| {
        let footprint = Footprint::Area { min: [0.0; 2], max: [6.0; 2], contains };
        Post { contacts: vec![Contact { sheet, footprint }] }
    };
    let posts = vec![on(0, &start), on(1, &start), on(0, &end), on(1, &end)];
    let mut scene = scene(grid, vec![strip.clone(), strip], posts);
    scene.links = vec![PostLink { posts: [2, 3], conductance: 0.5 }];
    is_near(resistance(&scene), 4.0 + 2.0 + 4.0, 1e-3, "there and back");
}

#[test]
fn what_flows_in_has_to_flow_out() {
    let grid = Grid::over([0.0, 0.0], [4.0, 1.0], CELL);
    let strip = sheet(&grid, |_| true);
    let (start, end) = (|p: [f64; 2]| p[0] < 1.0, |p: [f64; 2]| p[0] > 3.0);
    let scene = scene(grid, vec![strip], vec![area(&start), area(&end)]);
    let mesh = Mesh::new(&scene).unwrap();
    let conductances: Vec<f64> = mesh.links.iter().map(|link| link.conductance).collect();
    let [from, to] = [0, 1].map(|post| mesh.at_post(post));
    let solver = Solver::new(&mesh, &conductances, &[], &[from, to]).unwrap();
    let mut sources = vec![0.0; mesh.unknowns()];
    sources[from as usize] = 2.0;
    let result = solver.solve(&mesh, &conductances, &[], &sources);
    assert!(matches!(result, Err(SheetError::Unbalanced { excess: 2.0, .. })), "{result:?}");
    sources[to as usize] = -2.0;
    let potentials = solver.solve(&mesh, &conductances, &[], &sources).unwrap();
    let width = grid.ny as f64 * CELL;
    is_near(potentials[from as usize] - potentials[to as usize], 2.0 * 2.0 / width, 1e-3, "floating");
}
