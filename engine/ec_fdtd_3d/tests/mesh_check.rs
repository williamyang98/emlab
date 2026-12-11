//! `Mesher::check` against hand-built grids that break exactly one PIT-007 rule, so a checker that
//! never fires cannot pass, plus the mesher's own grids, including the cases PIT-007 once listed
//! as known gaps.

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, Material, MeshGrid, MeshReport, Mesher, Shape,
    mesher::{FaceSpec, Rule, Violation},
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

const MM: f64 = 1e-3;
const F_MAX: f64 = 10e9;

/// `n` cells of `step` mm from `lo` mm.
fn ticks(lo: f64, step: f64, n: usize) -> Vec<f64> {
    (0..=n).map(|i| (lo + i as f64 * step) * MM).collect()
}

/// Lines in mm.
fn mm(lines: &[f64]) -> Vec<f64> {
    lines.iter().map(|v| v * MM).collect()
}

/// A grid through the given lines (metres), with `pml` boundary cells on every face.
fn grid(x: Vec<f64>, y: Vec<f64>, z: Vec<f64>, pml: usize) -> MeshGrid {
    let lines = Vector3::new(x, y, z);
    let spacing = Vector3::from_axes(|a| {
        lines
            .get_axis(a)
            .windows(2)
            .map(|w| w[1] - w[0])
            .collect::<Vec<_>>()
    });
    MeshGrid {
        size: Vector3::from_axes(|a| spacing.get_axis(a).len()),
        spacing,
        lines,
        boundary_cells: FaceSpec::uniform(pml),
        anchors: Vector3::new(Vec::new(), Vec::new(), Vec::new()),
    }
}

/// A 10 x 10 mm board, 1 mm of eps_r = 4 (refractive index 2): at 10 GHz and 15 cells per
/// wavelength, cells may be 1.9986 mm wide in air and 0.9993 mm in the substrate.
fn board() -> ContinuousScene {
    let mut scene = ContinuousScene::new();
    let sub = Material::dielectric("Sub", 4.0, 0.0, 1.0, [0.5; 4]);
    scene.add(sub, Shape::cuboid([0.0; 3], [10.0 * MM, 10.0 * MM, MM]));
    scene
}

/// The board with a PEC trace on top spanning `x0..x1` mm and the whole board in y.
fn board_with_trace(x0: f64, x1: f64) -> ContinuousScene {
    let mut scene = board();
    scene.add(
        Material::pec(),
        Shape::sheet_xy(MM, (x0 * MM, x1 * MM), (0.0, 10.0 * MM)),
    );
    scene
}

/// 0.5 mm cells over the board, 3 mm high: within every limit.
fn fine_grid() -> MeshGrid {
    grid(
        ticks(0.0, 0.5, 20),
        ticks(0.0, 0.5, 20),
        ticks(0.0, 0.5, 6),
        0,
    )
}

fn check(m: &Mesher, scene: &ContinuousScene, g: MeshGrid) -> (Vec<Violation>, MeshReport) {
    let (_, report) = m.mesh_onto(scene, g).unwrap();
    (m.check(scene, &report), report)
}

/// All of `v` break `rule`, and there are `n` of them.
fn assert_only(v: &[Violation], rule: Rule, n: usize) {
    let shown: Vec<String> = v.iter().map(ToString::to_string).collect();
    assert_eq!(v.len(), n, "{shown:#?}");
    assert!(v.iter().all(|v| v.rule == rule), "{shown:#?}");
}

/// The coordinates (mm) on `axis` that `v` points at.
fn at_mm(v: &[Violation], axis: Axis3D) -> Vec<f64> {
    v.iter()
        .filter_map(|v| v.at)
        .filter(|&(a, _)| a == axis)
        .map(|(_, c)| (c / MM * 1e4).round() / 1e4)
        .collect()
}

#[test]
fn a_grid_within_every_rule_is_clean() {
    // Thirds-rule trace on 0.5 mm cells: the low edge 2/3 of a cell above line 2.0, the high
    // edge 1/3 of a cell above line 4.0. Its y edges lie on the domain's edge, so are exempt.
    let scene = board_with_trace(2.0 + 1.0 / 3.0, 4.0 + 1.0 / 6.0);
    let m = Mesher::new(F_MAX).thirds_rule(true);
    let (v, _) = check(&m, &scene, fine_grid());
    assert_only(&v, Rule::CellSize, 0);
}

#[test]
fn cell_size_uses_the_local_material() {
    // 1 mm cells: too wide in the substrate (limit 0.9993 mm), fine in the air above it.
    let scene = board();
    let g = grid(
        ticks(0.0, 0.5, 20),
        ticks(0.0, 0.5, 20),
        mm(&[0.0, 1.0, 2.0, 3.0]),
        0,
    );
    let m = Mesher::new(F_MAX).max_ratio(2.0);
    let (v, _) = check(&m, &scene, g);
    assert_only(&v, Rule::CellSize, 1);
    assert_eq!(at_mm(&v, Axis3D::Z), vec![0.5]);

    // Fewer cells per wavelength allow them.
    let m = m.cells_per_wavelength(14.0);
    let g = grid(
        ticks(0.0, 0.5, 20),
        ticks(0.0, 0.5, 20),
        mm(&[0.0, 1.0, 2.0, 3.0]),
        0,
    );
    assert_only(&check(&m, &scene, g).0, Rule::CellSize, 0);
}

#[test]
fn grading_flags_each_jump_above_max_ratio() {
    let scene = board();
    let z = mm(&[0.0, 0.5, 1.0, 1.5, 2.5, 3.0]);
    let g = || grid(ticks(0.0, 0.5, 20), ticks(0.0, 0.5, 20), z.clone(), 0);
    let (v, _) = check(&Mesher::new(F_MAX), &scene, g());
    assert_only(&v, Rule::Grading, 2);
    assert_eq!(at_mm(&v, Axis3D::Z), vec![1.5, 2.5]);

    // A ratio of exactly 2 is within `max_ratio(2)`, and within the ceiling `max_ratio(1)` gets.
    for ratio in [2.0, 1.0] {
        let (v, _) = check(&Mesher::new(F_MAX).max_ratio(ratio), &scene, g());
        assert_only(&v, Rule::Grading, 0);
    }
}

#[test]
fn clearance_is_checked_only_when_enabled() {
    // 2 PML cells per face, 1 mm from the board; lambda/4 at 5 GHz is 14.99 mm.
    let scene = board();
    let g = || {
        grid(
            ticks(-2.0, 0.5, 28),
            ticks(-2.0, 0.5, 28),
            ticks(-2.0, 0.5, 10),
            2,
        )
    };
    let on = Mesher::new(F_MAX)
        .min_frequency(5e9)
        .quarter_wave_padding(true);
    let (v, _) = check(&on, &scene, g());
    assert_only(&v, Rule::PmlClearance, 6);
    assert_eq!(at_mm(&v, Axis3D::X), vec![-1.0, 11.0]);

    assert_only(
        &check(&Mesher::new(F_MAX), &scene, g()).0,
        Rule::PmlClearance,
        0,
    );

    // Turned on without a lowest frequency, it does nothing: that is a violation of its own.
    let (v, _) = check(&Mesher::new(F_MAX).quarter_wave_padding(true), &scene, g());
    assert_only(&v, Rule::PmlClearance, 1);
    assert!(v[0].at.is_none());
}

#[test]
fn thirds_rule_flags_edges_on_lines_and_wrong_splits() {
    let m = Mesher::new(F_MAX).thirds_rule(true);

    // Both edges on grid lines.
    let (v, _) = check(&m, &board_with_trace(2.0, 4.0), fine_grid());
    assert_only(&v, Rule::ThirdsRule, 2);
    assert_eq!(at_mm(&v, Axis3D::X), vec![2.0, 4.0]);
    assert!(v.iter().all(|v| v.message.contains("grid line lies on")));

    // Both edges halfway across their cell.
    let (v, _) = check(&m, &board_with_trace(2.25, 4.25), fine_grid());
    assert_only(&v, Rule::ThirdsRule, 2);
    assert!(v.iter().all(|v| v.message.contains("50.0% inside")));

    // With the rule off, neither is checked.
    let (v, _) = check(
        &Mesher::new(F_MAX),
        &board_with_trace(2.0, 4.0),
        fine_grid(),
    );
    assert_only(&v, Rule::ThirdsRule, 0);
}

#[test]
fn thirds_rule_ignores_seams_between_touching_sheets() {
    // Two sheets meeting on line 3.0 make one trace: the seam is not a metal edge.
    let mut scene = board();
    for (x0, x1) in [(2.0 + 1.0 / 3.0, 3.0), (3.0, 4.0 + 1.0 / 6.0)] {
        scene.add(
            Material::pec(),
            Shape::sheet_xy(MM, (x0 * MM, x1 * MM), (0.0, 10.0 * MM)),
        );
    }
    let m = Mesher::new(F_MAX).thirds_rule(true);
    assert_only(&check(&m, &scene, fine_grid()).0, Rule::ThirdsRule, 0);
}

/// A 20 x 20 mm FR-4 board with a 3 mm trace spanning `y0..y1` mm.
fn fr4_trace(y0: f64, y1: f64) -> ContinuousScene {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [20.0 * MM, 20.0 * MM, 1.6 * MM]),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(1.6 * MM, (8.5 * MM, 11.5 * MM), (y0 * MM, y1 * MM)),
    );
    scene
}

/// Meshes `scene` with `m` and returns the report's violations, after checking that they are
/// exactly what `Mesher::check` finds and that each is also a warning.
fn mesh(m: &Mesher, scene: &ContinuousScene) -> Vec<Violation> {
    let (_, report) = m.mesh(scene).unwrap();
    assert_eq!(report.violations, m.check(scene, &report));
    for v in &report.violations {
        assert!(
            report.warnings.contains(&v.to_string()),
            "{v} not in warnings"
        );
    }
    report.violations
}

#[test]
fn the_mesher_s_own_grids_pass() {
    let scene = fr4_trace(2.0, 18.0);
    for m in [
        Mesher::new(F_MAX).padding(2.0 * MM),
        Mesher::new(F_MAX)
            .padding(2.0 * MM)
            .thirds_rule(true)
            .thirds_edge(0.6 * MM),
        Mesher::rf_band(5e9, F_MAX).thirds_edge(0.6 * MM),
    ] {
        let v = mesh(&m, &scene);
        assert!(v.is_empty(), "{m:?}\n{v:#?}");
    }
}

#[test]
fn mesh_onto_reports_no_violations_but_can_be_checked() {
    let m = Mesher::new(F_MAX).thirds_rule(true);
    let scene = board_with_trace(2.0, 4.0);
    let (_, report) = m.mesh_onto(&scene, fine_grid()).unwrap();
    assert!(report.violations.is_empty() && report.is_clean());
    assert_only(&m.check(&scene, &report), Rule::ThirdsRule, 2);
}

/// `report`'s grid has no line within 1 nm of `coord` (mm) on `axis`: the edge there is straddled.
fn straddled(report: &MeshReport, axis: Axis3D, coord: f64) -> bool {
    report.grid.nearest_line(axis, coord * MM).1.abs() > 1e-9
}

/// The width (mm) of the cell containing `coord` (mm) on `axis`.
fn cell_width(report: &MeshReport, axis: Axis3D, coord: f64) -> f64 {
    let lines = report.grid.lines.get_axis(axis);
    let i = lines.partition_point(|&l| l < coord * MM) - 1;
    (lines[i + 1] - lines[i]) / MM
}

/// Formerly PIT-007 known gap 1: the edges a removal cuts (a slot) are outline edges and get
/// straddling cells.
#[test]
fn slot_edges_get_straddling_cells() {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [20.0 * MM, 20.0 * MM, 1.6 * MM]),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(1.6 * MM, (2.0 * MM, 18.0 * MM), (2.0 * MM, 18.0 * MM)),
    );
    scene.remove_from(
        Material::pec(),
        Shape::cuboid([9.0 * MM, 4.0 * MM, MM], [11.0 * MM, 16.0 * MM, 2.0 * MM]),
    );
    let m = Mesher::new(F_MAX)
        .padding(2.0 * MM)
        .thirds_rule(true)
        .thirds_edge(0.6 * MM);
    let (_, report) = m.mesh(&scene).unwrap();
    assert!(report.violations.is_empty(), "{:#?}", report.violations);
    for (axis, c) in [
        (Axis3D::X, 9.0),
        (Axis3D::X, 11.0),
        (Axis3D::Y, 4.0),
        (Axis3D::Y, 16.0),
    ] {
        assert!(straddled(&report, axis, c), "{} = {c} mm", axis.label());
    }
}

/// Formerly PIT-007 known gap 2: two edges closer than 4/3 of the straddling cell share its outer
/// line, with the cell shrunk to 3/4 of the gap.
#[test]
fn narrow_gaps_shrink_the_straddling_cells() {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [20.0 * MM, 20.0 * MM, 1.6 * MM]),
    );
    for (x0, x1) in [(6.0, 9.0), (9.6, 12.6)] {
        scene.add(
            Material::pec(),
            Shape::sheet_xy(1.6 * MM, (x0 * MM, x1 * MM), (0.0, 20.0 * MM)),
        );
    }
    let m = Mesher::new(F_MAX)
        .padding(2.0 * MM)
        .thirds_rule(true)
        .thirds_edge(0.6 * MM);
    let v = mesh(&m, &scene);
    assert!(v.is_empty(), "{v:#?}");
    let (_, report) = m.mesh(&scene).unwrap();
    for c in [9.0, 9.6] {
        assert!(straddled(&report, Axis3D::X, c));
        assert!(cell_width(&report, Axis3D::X, c) <= 0.45 + 1e-9);
    }
    assert!(!straddled(&report, Axis3D::X, 9.3), "the shared outer line");
}

/// Formerly PIT-007 known gap 2: the default straddling cell is sized for the substrate around
/// the edge, so grading no longer splits it on a long FR-4 trace.
#[test]
fn default_straddle_fits_the_substrate() {
    let scene = fr4_trace(2.0, 18.0);
    for m in [
        Mesher::new(F_MAX).padding(2.0 * MM).thirds_rule(true),
        Mesher::rf_band(5e9, F_MAX),
    ] {
        let v = mesh(&m, &scene);
        assert!(v.is_empty(), "{v:#?}");
        let (_, report) = m.mesh(&scene).unwrap();
        for c in [2.0, 18.0] {
            assert!(straddled(&report, Axis3D::Y, c));
        }
    }
}

/// An edge on a solid's face (a trace that ends at the board's edge) cannot be straddled: the
/// face stays a grid line, the edge keeps it, and the checker accepts that.
#[test]
fn edges_on_a_solid_face_keep_a_plain_line() {
    let scene = fr4_trace(0.0, 20.0);
    let m = Mesher::new(F_MAX)
        .padding(2.0 * MM)
        .thirds_rule(true)
        .thirds_edge(0.6 * MM);
    let v = mesh(&m, &scene);
    assert!(v.is_empty(), "{v:#?}");
    let (_, report) = m.mesh(&scene).unwrap();
    for c in [0.0, 20.0] {
        assert!(!straddled(&report, Axis3D::Y, c));
    }
    for c in [8.5, 11.5] {
        assert!(straddled(&report, Axis3D::X, c));
    }
}

/// Two sheets meeting along a line make one piece of metal: the seam gets no lines at all.
#[test]
fn seams_get_no_lines() {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [20.0 * MM, 20.0 * MM, 1.6 * MM]),
    );
    for (x0, x1) in [(6.0, 10.0), (10.0, 14.0)] {
        scene.add(
            Material::pec(),
            Shape::sheet_xy(1.6 * MM, (x0 * MM, x1 * MM), (2.0 * MM, 18.0 * MM)),
        );
    }
    let m = Mesher::new(F_MAX)
        .padding(2.0 * MM)
        .thirds_rule(true)
        .thirds_edge(0.6 * MM);
    let v = mesh(&m, &scene);
    assert!(v.is_empty(), "{v:#?}");
    let (_, report) = m.mesh(&scene).unwrap();
    let seam = report
        .grid
        .anchors
        .x
        .iter()
        .find(|a| (a.coord - 10.0 * MM).abs() < 1e-9);
    assert!(seam.is_none(), "{seam:?}");
}

/// A trace that ends under a solid round pad has no edge there (the metal goes on through the
/// pad), and its side edges, 17 um inside the pad's bounding box, still get straddling cells:
/// the box's faces are not faces of the pad, so a straddling cell may drop them.
#[test]
fn trace_ends_under_a_pad_and_its_sides_still_straddle() {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [16.0 * MM, 8.0 * MM, 1.6 * MM]),
    );
    let (y0, y1) = (3.1172, 3.8828);
    scene.add(
        Material::pec(),
        Shape::sheet_xy(1.6 * MM, (MM, 8.0 * MM), (y0 * MM, y1 * MM)),
    );
    scene.add(
        Material::pec(),
        Shape::cylinder(
            Axis3D::Z,
            [8.0 * MM, 3.5 * MM, 1.7 * MM],
            0.4 * MM,
            0.2 * MM,
        ),
    );
    for m in [
        Mesher::new(F_MAX).padding(2.0 * MM).thirds_rule(true),
        Mesher::rf_band(4e9, 12e9).thirds_edge(0.3 * MM),
    ] {
        let v = mesh(&m, &scene);
        assert!(v.is_empty(), "{v:#?}");
        let (_, report) = m.mesh(&scene).unwrap();
        for c in [y0, y1] {
            assert!(straddled(&report, Axis3D::Y, c), "y = {c} mm");
        }
        assert!(straddled(&report, Axis3D::X, 1.0));
    }
}

#[test]
fn clearance_is_checked_per_face() {
    // Quarter-wave padding asked for on z only: the four x and y faces are not checked.
    let scene = board();
    let g = || {
        grid(
            ticks(-2.0, 0.5, 28),
            ticks(-2.0, 0.5, 28),
            ticks(-2.0, 0.5, 10),
            2,
        )
    };
    let m = Mesher::new(F_MAX)
        .min_frequency(5e9)
        .quarter_wave_padding_axis(Axis3D::Z, true, true);
    let (v, _) = check(&m, &scene, g());
    assert_only(&v, Rule::PmlClearance, 2);
    assert_eq!(at_mm(&v, Axis3D::Z), vec![-1.0, 2.0]);

    // A through face must be reached by the scene: here 1 mm of air separates them.
    let m = Mesher::new(F_MAX).pml_through_axis(Axis3D::X, true, false);
    let (v, _) = check(&m, &scene, g());
    assert_only(&v, Rule::PmlClearance, 1);
    assert!(v[0].message.contains("stops 1.0000 mm short"), "{}", v[0]);
}

#[test]
fn through_faces_get_no_padding_and_no_warning() {
    // A line terminated in the x PML: rf_band pads every face but the two through faces.
    let scene = fr4_trace(0.0, 20.0);
    let m = Mesher::rf_band(4e9, F_MAX)
        .thirds_edge(0.6 * MM)
        .pml_through_axis(Axis3D::Y, true, true);
    let pad = m.effective_padding();
    assert_eq!(pad.axis(Axis3D::Y), (0.0, 0.0));
    let qwave = 299_792_458.0 / (4.0 * 4e9);
    assert_eq!(pad.axis(Axis3D::X), (qwave, qwave));
    assert!(
        m.guideline_warnings().is_empty(),
        "{:?}",
        m.guideline_warnings()
    );

    let (_, report) = m.mesh(&scene).unwrap();
    assert!(report.violations.is_empty(), "{:#?}", report.violations);
    let lines = &report.grid.lines.y;
    let pml = report.grid.boundary_cells.neg.y;
    assert!(
        lines[pml].abs() < 1e-12,
        "the -y PML starts at the board's edge"
    );
}
