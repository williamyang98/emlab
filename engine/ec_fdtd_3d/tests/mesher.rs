//! `ContinuousScene` → `Mesher::mesh` → `DiscreteScene` + `MeshReport`.
//!
//! The two golden tests pin the exact bits of generated grids and rasterised scenes. If a change
//! is *meant* to alter meshing, re-run with `--nocapture`, check the printed hashes, and update
//! `EXPECTED`.

use cgmath::{Deg, Quaternion, Rotation3, Vector3};
use ec_fdtd_3d::{
    AIR_EPSILON_R, Aabb, ContinuousScene, DiscreteScene, Element, FR4_EPSILON_R, FieldComponent,
    LumpedKind, Material, Measure, MeshGrid, MeshReport, Mesher, SceneId, Shape, mesher::FaceSpec,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

const C0: f64 = 299_792_458.0;

struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn eat(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 ^= b as u64;
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn grid_hash(grid: &MeshGrid) -> u64 {
    let mut h = Fnv::new();
    for axis in Axis3D::ALL {
        h.eat(*grid.size.get_axis(axis) as u64);
        for &w in grid.spacing.get_axis(axis) {
            h.eat(w.to_bits());
        }
        for &l in grid.lines.get_axis(axis) {
            h.eat(l.to_bits());
        }
    }
    h.0
}

fn scene_hash(d: &DiscreteScene, r: &MeshReport) -> u64 {
    let mut h = Fnv::new();
    for &m in r.cell_materials.iter() {
        h.eat(m as u64);
    }
    for arr in [&d.epsilon_r, &d.sigma_k, &d.mu_r] {
        for &v in arr.iter() {
            h.eat(v.to_bits() as u64);
        }
    }
    h.eat(d.pec_sheets.len() as u64);
    for s in &d.pec_sheets {
        h.eat(s.normal as u64);
        h.eat(s.plane_index as u64);
        for v in [
            s.u_range.start,
            s.u_range.end,
            s.v_range.start,
            s.v_range.end,
        ] {
            h.eat(v as u64);
        }
    }
    h.eat(d.lumped_elements.len() as u64);
    for e in &d.lumped_elements {
        h.eat(e.direction as u64);
        for v in [
            e.offset.x, e.offset.y, e.offset.z, e.size.x, e.size.y, e.size.z,
        ] {
            h.eat(v as u64);
        }
        h.eat(matches!(e.kind, LumpedKind::Pec) as u64);
    }
    for t in [d.pml.thickness.x, d.pml.thickness.y, d.pml.thickness.z] {
        h.eat(t.neg as u64);
        h.eat(t.pos as u64);
    }
    h.0
}

/// The scenes here are small, so only the lambda/4 PML clearance advisory is expected.
fn only_clearance(r: &MeshReport) -> bool {
    r.warnings.iter().all(|w| w.contains("PML clearance"))
}

/// A box spanning `lo..hi` on `axis` (and nothing on the others), for one-axis refinements.
fn span(axis: Axis3D, lo: f64, hi: f64) -> Aabb {
    let mut a = Vector3::new(0.0, 0.0, 0.0);
    let mut b = a;
    *a.get_axis_mut(axis) = lo;
    *b.get_axis_mut(axis) = hi;
    Aabb::new(a, b)
}

fn mm3(v: [f64; 3]) -> Vector3<f64> {
    Vector3::new(v[0] * 1e-3, v[1] * 1e-3, v[2] * 1e-3)
}

fn boxed(lo: [f64; 3], hi: [f64; 3]) -> Aabb {
    Aabb::new(mm3(lo), mm3(hi))
}

fn microstrip_scene() -> (ContinuousScene, ec_fdtd_3d::ShapeId) {
    let mut scene = ContinuousScene::new();
    let sub = scene.add(
        Material::fr4(),
        Shape::cuboid([0.0, 0.0, 0.0], [20e-3, 30e-3, 1.6e-3]),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(1.6e-3, (8.5e-3, 11.5e-3), (0.0, 30e-3)),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 20e-3), (0.0, 30e-3)),
    );
    (scene, sub)
}

fn ceramic() -> Material {
    Material::dielectric("Ceramic", 5.0, 0.0, 1.0, [0.8, 0.3, 0.3, 1.0])
}

fn mixed_scene() -> (ContinuousScene, ec_fdtd_3d::ShapeId) {
    let mut scene = ContinuousScene::new();
    scene.add(ceramic(), Shape::sphere([0.0, 0.0, 0.0], 4e-3));
    scene.add(
        ceramic(),
        Shape::cuboid([-1e-3, -1e-3, -1e-3], [1e-3, 1e-3, 1e-3])
            .transformed([6e-3, 0.0, 0.0], Quaternion::from_angle_z(Deg(45.0))),
    );
    let gap = scene.add(
        Material::copper(),
        Shape::cuboid([-8e-3, -2e-3, 0.0], [-7.9e-3, 2e-3, 0.2e-3]),
    );
    scene.remove(Shape::cuboid([-1e-3, -1e-3, -5e-3], [1e-3, 1e-3, 0.0]));
    (scene, gap)
}

fn grid_cases() -> Vec<(&'static str, ContinuousScene, Mesher)> {
    let mut out = Vec::new();

    let (scene, sub) = microstrip_scene();
    let mut m = Mesher::new(10e9)
        .max_ratio(1.25)
        .pml(6)
        .min_cells(span(Axis3D::X, 8.5e-3, 11.5e-3), Axis3D::X, 6)
        .min_cells(sub, Axis3D::Z, 4);
    m.padding = FaceSpec::new(Vector3::new(5e-3, 0.0, 3e-3), Vector3::new(5e-3, 0.0, 8e-3));
    out.push(("microstrip_overrides", scene, m));

    let (scene, sub) = microstrip_scene();
    out.push((
        "microstrip_rf_band",
        scene,
        Mesher::rf_band(4e9, 12e9).min_cells(sub, Axis3D::Z, 4),
    ));

    let (scene, sub) = microstrip_scene();
    let mut m = Mesher::new(8e9)
        .padding(3e-3)
        .max_cell(1.1e-3)
        .thirds_rule(true)
        .thirds_edge(0.6e-3)
        .min_cells(sub, Axis3D::Z, 4);
    m.pml = FaceSpec::new(Vector3::new(4, 0, 2), Vector3::new(8, 0, 6));
    out.push(("microstrip_thirds_explicit", scene, m));

    let (scene, gap) = mixed_scene();
    let m = Mesher::new(15e9)
        .cells_per_wavelength(10.0)
        .max_ratio(1.5)
        .padding(2e-3)
        .pml(3)
        .min_cells(gap, Axis3D::X, 2)
        .max_step(gap, Axis3D::Y, 0.4e-3)
        .max_step(span(Axis3D::Z, -2e-3, 2e-3), Axis3D::Z, 0.3e-3);
    out.push(("mixed_graded", scene, m));

    let (scene, gap) = mixed_scene();
    let m = Mesher::new(15e9)
        .max_ratio(1.0)
        .padding(1e-3)
        .pml(2)
        .min_cells(gap, Axis3D::X, 2)
        .max_step(gap, Axis3D::Y, 0.4e-3);
    out.push(("mixed_uniform", scene, m));
    out
}

#[test]
fn generated_grids_match_golden_hashes() {
    const EXPECTED: &[(&str, u64)] = &[
        ("microstrip_overrides", 0x199b_b1c5_9175_2498),
        ("microstrip_rf_band", 0x3a51_33d5_e00c_b4a8),
        ("microstrip_thirds_explicit", 0xd811_b556_d246_94ad),
        ("mixed_graded", 0x76d0_01eb_fa4f_1356),
        ("mixed_uniform", 0xcf1a_46af_0eca_9cc7),
    ];
    let mut actual = Vec::new();
    for (name, scene, mesher) in grid_cases() {
        let grid = mesher.grid(&scene).unwrap();
        let h = grid_hash(&grid);
        let min = grid
            .spacing
            .map(|w| w.iter().copied().fold(f64::INFINITY, f64::min));
        println!(
            "(\"{name}\", 0x{h:016x}), // size {:?}, min {min:?}",
            grid.size
        );
        actual.push((name, h));

        // Every golden grid keeps the PIT-007 rules its mesher enabled.
        let (_, report) = mesher.mesh(&scene).unwrap();
        assert!(
            report.violations.is_empty(),
            "{name}: {:#?}",
            report.violations
        );
    }
    assert_eq!(actual, EXPECTED);
}

fn notched_patch_scene() -> ContinuousScene {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [10e-3, 10e-3, 2e-3]),
    );
    scene.remove(Shape::cuboid([0.0; 3], [2e-3, 2e-3, 2e-3]));
    scene.add(
        Material::pec(),
        Shape::sheet_xy(2e-3, (2e-3, 8e-3), (2e-3, 8e-3)),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 10e-3), (0.0, 10e-3)),
    );
    scene.remove_from(
        Material::pec(),
        Shape::cuboid([4e-3, 2e-3, 1.5e-3], [6e-3, 5e-3, 2.5e-3]),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_yz(9e-3, (1e-3, 9e-3), (0.0, 2e-3)),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xz(1e-3, (3e-3, 7e-3), (0.0, 2e-3)),
    );
    scene
}

fn mixed_volume_scene() -> (ContinuousScene, ec_fdtd_3d::ShapeId) {
    let mut scene = ContinuousScene::new();
    scene.add(ceramic(), Shape::sphere([0.0; 3], 4e-3));
    scene.add(
        Material::copper(),
        Shape::cuboid([-1e-3; 3], [1e-3; 3])
            .transformed([6e-3, 0.0, 0.0], Quaternion::from_angle_z(Deg(45.0))),
    );
    scene.add(
        Material::pec(),
        Shape::cylinder(Axis3D::Z, [-6e-3, 0.0, 0.0], 1.5e-3, 6e-3),
    );
    let block = scene.add(
        Material::pec(),
        Shape::cuboid([1e-3, 2e-3, -2e-3], [3e-3, 5e-3, 2e-3]),
    );
    scene.remove_from(ceramic(), Shape::sphere([0.0; 3], 2e-3));
    (scene, block)
}

#[test]
fn discretised_scenes_match_golden_hashes() {
    let mut cases = vec![
        (
            "notched_patch",
            notched_patch_scene(),
            Mesher::new(15e9).padding(2e-3).pml(4),
        ),
        (
            "notched_patch_rf_band",
            notched_patch_scene(),
            Mesher::rf_band(5e9, 15e9).padding(2e-3),
        ),
    ];
    for (name, sub) in [("mixed_center", 1), ("mixed_sub3", 3)] {
        let (scene, block) = mixed_volume_scene();
        let m = Mesher::new(15e9)
            .cells_per_wavelength(10.0)
            .padding(2e-3)
            .pml(2)
            .subcell_samples(sub)
            .min_cells(block, Axis3D::X, 3);
        cases.push((name, scene, m));
    }
    const EXPECTED: &[(&str, u64)] = &[
        ("notched_patch", 0xd535_4507_3e5e_f4a3),
        ("notched_patch_rf_band", 0xd806_49df_cfe9_59c8),
        ("mixed_center", 0x2e13_c3ad_ba7b_772c),
        ("mixed_sub3", 0x0924_b4c8_98c6_6c2e),
    ];
    let mut actual = Vec::new();
    for (name, scene, mesher) in cases {
        // Without cuts, which `cut_copper.rs` tests
        let (d, report) = mesher.courant_number(0.98).cut_copper(false).mesh(&scene).unwrap();
        let h = scene_hash(&d, &report);
        println!(
            "(\"{name}\", 0x{h:016x}), // sheets {} lumped {}",
            d.pec_sheets.len(),
            d.lumped_elements.len()
        );
        actual.push((name, h));
        assert!(
            report.violations.is_empty(),
            "{name}: {:#?}",
            report.violations
        );
    }
    assert_eq!(actual, EXPECTED);
}

#[test]
fn faces_snap_to_grid_lines_and_grading_holds() {
    let (scene, _) = microstrip_scene();
    let mesher = grid_cases().swap_remove(0).2;
    let grid = mesher.grid(&scene).unwrap();
    for (axis, coords) in [
        (Axis3D::X, &[0.0, 20e-3, 8.5e-3, 11.5e-3][..]),
        (Axis3D::Y, &[0.0, 30e-3][..]),
        (Axis3D::Z, &[0.0, 1.6e-3][..]),
    ] {
        for &c in coords {
            let (_, err) = grid.nearest_line(axis, c);
            assert!(
                err.abs() < 1e-11,
                "{} = {c} missed a line by {err}",
                axis.label()
            );
        }
    }
    let cells_between = |axis, a, b| grid.nearest_line(axis, b).0 - grid.nearest_line(axis, a).0;
    assert!(cells_between(Axis3D::X, 8.5e-3, 11.5e-3) >= 6);
    assert!(cells_between(Axis3D::Z, 0.0, 1.6e-3) >= 4);
    for axis in Axis3D::ALL {
        assert!(grid.max_ratio_on_axis(axis) <= 1.25 * (1.0 + 1e-4));
        let ds = grid.spacing.get_axis(axis);
        for k in 1..6 {
            assert!((ds[k] - ds[0]).abs() < 1e-12, "-PML not uniform");
            assert!((ds[ds.len() - 1 - k] - ds[ds.len() - 1]).abs() < 1e-12);
        }
    }

    // A tiny feature in a large domain still grades within the ratio, and grows the cells.
    for ratio in [1.15, 1.2, 1.3, 1.5] {
        let mut scene = ContinuousScene::new();
        let gap = scene.add(
            Material::copper(),
            Shape::cuboid([0.0; 3], [0.1e-3, 10e-3, 0.2e-3]),
        );
        let m = Mesher::new(5e9)
            .cells_per_wavelength(12.0)
            .max_ratio(ratio)
            .padding(30e-3)
            .min_cells(gap, Axis3D::X, 2)
            .min_cells(gap, Axis3D::Z, 2);
        let grid = m.grid(&scene).unwrap();
        for axis in Axis3D::ALL {
            assert!(grid.max_ratio_on_axis(axis) <= ratio * (1.0 + 1e-4));
        }
        let dx = &grid.spacing.x;
        let min = dx.iter().copied().fold(f64::INFINITY, f64::min);
        let max = dx.iter().copied().fold(0.0, f64::max);
        assert!(max > 5.0 * min);
    }
}

#[test]
fn wavelength_rule_and_quarter_wave_pml_clearance() {
    let mut scene = ContinuousScene::new();
    let alumina = Material::dielectric("Alumina", 9.0, 0.0, 1.0, [0.9; 4]);
    scene.add(alumina, Shape::cuboid([0.0; 3], [10e-3; 3]));
    let grid = Mesher::new(10e9).padding(20e-3).grid(&scene).unwrap();
    let limit = C0 / (10e9 * 3.0 * 15.0);
    let (a, b) = (
        grid.nearest_line(Axis3D::X, 0.0).0,
        grid.nearest_line(Axis3D::X, 10e-3).0,
    );
    assert!(
        grid.spacing.x[a..b]
            .iter()
            .all(|&w| w <= limit * (1.0 + 1e-6))
    );

    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [10e-3, 10e-3, 2e-3]),
    );
    let m = Mesher::rf_band(5e9, 10e9);
    assert!(
        m.guideline_warnings().is_empty(),
        "{:?}",
        m.guideline_warnings()
    );
    let grid = m.grid(&scene).unwrap();
    let qwave = C0 / (4.0 * 5e9);
    assert!(-grid.lines.x[8] >= qwave * (1.0 - 1e-6));
    assert!(grid.lines.x[grid.size.x - 8] - 10e-3 >= qwave * (1.0 - 1e-6));

    let bad = Mesher::new(10e9)
        .cells_per_wavelength(8.0)
        .max_ratio(2.5)
        .pml(6)
        .padding(1e-3);
    assert!(bad.guideline_warnings().len() >= 3);
}

#[test]
fn painters_order_scoped_removal_and_pec_sheets() {
    let mut scene = ContinuousScene::new();
    let slab = scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [10e-3, 10e-3, 2e-3]),
    );
    let hole = scene.remove(Shape::cuboid([0.0; 3], [2e-3, 2e-3, 2e-3]));
    let patch = scene.add(
        Material::pec(),
        Shape::sheet_xy(2e-3, (2e-3, 8e-3), (2e-3, 8e-3)),
    );
    let slot = scene.remove_from(
        Material::pec(),
        Shape::cuboid([4e-3, 2e-3, 1.5e-3], [6e-3, 5e-3, 2.5e-3]),
    );
    let via = scene.add(
        Material::pec(),
        Shape::cuboid([9e-3, 9e-3, 0.0], [10e-3, 10e-3, 2e-3]),
    );
    let (d, report) = Mesher::new(15e9).padding(2e-3).pml(4).mesh(&scene).unwrap();
    let g = &report.grid;
    let cell = |x: f64, y: f64, z: f64| g.cell_at(Vector3::new(x, y, z)).unwrap();

    // The hole is air, owned by the removal; FR-4 survives under the PEC-only slot.
    let c = cell(1e-3, 1e-3, 1e-3);
    assert_eq!(report.owner(c), Some(hole));
    assert_eq!(d.epsilon_r[[c.z, c.y, c.x]], AIR_EPSILON_R);
    let c = cell(5e-3, 3e-3, 1e-3);
    assert_eq!(report.owner(c), Some(slab));
    assert_eq!(d.epsilon_r[[c.z, c.y, c.x]], FR4_EPSILON_R);

    // The notched patch splits into several sheets, all traced to the patch.
    assert!(d.pec_sheets.len() >= 2);
    assert_eq!(report.pec_sheet_sources.len(), d.pec_sheets.len());
    assert!(report.pec_sheet_sources.iter().all(|s| s == &[patch]));
    let t = report.trace(patch).unwrap();
    assert_eq!(
        t.elements,
        (0..d.pec_sheets.len())
            .map(Element::PecSheet)
            .collect::<Vec<_>>()
    );
    let (declared, got) = t.extent.unwrap();
    assert!((declared - 36e-6).abs() < 1e-12);
    assert!(
        (got - (36e-6 - 6e-6)).abs() < 1e-9,
        "patch area on grid {got}"
    );
    // The slot carved sheet cells, so it owns them.
    assert!(report.trace(slot).unwrap().owned_cells > 0);

    // Volumetric PEC becomes PEC edges, traced to the via.
    assert!(!d.lumped_elements.is_empty());
    let from_via: Vec<SceneId> = vec![via.into()];
    assert!(report.lumped_sources.iter().all(|s| s == &from_via));
    assert!(report.trace(slab).unwrap().elements.is_empty());

    // Every face of the slab is an anchor line on every axis.
    let anchors = &report.trace(slab).unwrap().anchors;
    for axis in Axis3D::ALL {
        assert_eq!(anchors.iter().filter(|(a, _)| *a == axis).count(), 2);
    }
    assert!(only_clearance(&report), "{:?}", report.warnings);
}

#[test]
fn thirds_rule_straddles_pec_sheet_edges() {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [20e-3, 20e-3, 1.6e-3]),
    );
    let (x0, x1, de) = (8.5e-3, 11.5e-3, 0.6e-3);
    scene.add(
        Material::pec(),
        Shape::sheet_xy(1.6e-3, (x0, x1), (0.0, 20e-3)),
    );
    let m = Mesher::new(10e9)
        .padding(2e-3)
        .thirds_rule(true)
        .thirds_edge(de);
    let (d, report) = m.mesh(&scene).unwrap();
    let lines = &report.grid.lines.x;
    for c in [
        x0 - 2.0 / 3.0 * de,
        x0 + de / 3.0,
        x1 - de / 3.0,
        x1 + 2.0 / 3.0 * de,
    ] {
        assert!(report.grid.nearest_line(Axis3D::X, c).1.abs() < 1e-11);
    }
    assert_eq!(d.pec_sheets.len(), 1);
    let s = &d.pec_sheets[0];
    assert!((lines[s.u_range.start] - (x0 + de / 3.0)).abs() < 1e-11);
    assert!((lines[s.u_range.end] - (x1 - de / 3.0)).abs() < 1e-11);
}

#[test]
fn features_snap_to_the_grid_and_keep_their_ids() {
    let mut scene = ContinuousScene::new();
    let sub = scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [16e-3, 24e-3, 1.2e-3]),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 16e-3), (0.0, 24e-3)),
    );
    let trace = scene.add(
        Material::pec(),
        Shape::sheet_xy(1.2e-3, (6e-3, 7.6e-3), (0.0, 24e-3)),
    );
    scene.label(trace, "trace").label(sub, "substrate");
    let port = scene.add_port(boxed([6.0, 0.0, 0.0], [7.6, 0.0, 1.2]), Axis3D::Z, 50.0);
    let load = scene.add_load(
        boxed([6.0, 24.0, 0.0], [7.6, 24.0, 1.2]),
        Axis3D::Z,
        LumpedKind::Resistor(50.0),
    );
    let probe = scene.add_probe(
        boxed([7.6, 12.0, 1.2], [8.4, 12.0, 1.2]),
        Measure::Voltage(Axis3D::X),
    );
    let src = scene.add_source(boxed([6.0, 12.0, 0.0], [7.6, 12.0, 1.2]), Axis3D::Z);
    let ff = scene.add_far_field(ec_fdtd_3d::FarFieldRegion::Inset(2), vec![5e9]);
    scene.label(port, "feed");

    let m = Mesher::new(10e9)
        .padding(3e-3)
        .pml(4)
        .min_cells(trace, Axis3D::X, 4);
    let (d, report) = m.mesh(&scene).unwrap();
    assert!(only_clearance(&report), "{:?}", report.warnings);

    // The port lowers to a resistor block across the trace and substrate, labelled by id.
    let t = report.trace(port).unwrap();
    let edges = t.cells.edges(Axis3D::Z);
    let p = &d.ports[port.index()];
    assert_eq!(p.label, "feed");
    assert_eq!(p.offset, edges.offset.map(|v| v as u32));
    assert_eq!(p.size, edges.size.map(|v| v as u32));
    assert!(p.size.x >= 5 && p.size.y == 1 && p.size.z >= 1);
    assert_eq!(t.elements, vec![Element::Port(0)]);
    let snapped = t.snapped.unwrap();
    assert!((snapped.max.z - 1.2e-3).abs() < 1e-12 && (snapped.max.x - 7.6e-3).abs() < 1e-12);

    // The load is the last lumped element (after any PEC edges), traced back to its id.
    let tl = report.trace(load).unwrap();
    let Element::Lumped(i) = tl.elements[0] else {
        panic!("{:?}", tl.elements)
    };
    assert_eq!(report.lumped_sources[i], vec![SceneId::from(load)]);
    assert_eq!(d.lumped_elements[i].kind, LumpedKind::Resistor(50.0));

    // Probe, source and far field land in their DiscreteScene lists at their id's index.
    let pr = &d.probes[probe.index()];
    assert_eq!(pr.spec.field, FieldComponent::Voltage(Axis3D::X));
    assert_eq!(
        pr.scale,
        report.trace(probe).unwrap().cells.extent(Axis3D::X) as f64
    );
    assert_eq!(d.sources[src.index()].direction, Axis3D::Z);
    assert_eq!(d.far_fields.len(), 1);
    assert_eq!(report.trace(ff).unwrap().cells.lo, Vector3::new(6, 6, 6));

    // Traces print, and shapes report their owned cells and anchors.
    let text = report.trace(trace).unwrap().to_string();
    assert!(text.starts_with("shape #2 \"trace\""), "{text}");
    assert!(!report.trace(sub).unwrap().anchors.is_empty());
}

#[test]
fn problems_are_reported_or_rejected() {
    // A shape painted over entirely is a warning.
    let mut scene = ContinuousScene::new();
    let hidden = scene.add(Material::copper(), Shape::cuboid([0.0; 3], [1e-3; 3]));
    scene.add(Material::fr4(), Shape::cuboid([-1e-3; 3], [2e-3; 3]));
    let (_, report) = Mesher::new(10e9).mesh(&scene).unwrap();
    assert_eq!(report.trace(hidden).unwrap().owned_cells, 0);
    assert!(
        report.warnings.iter().any(|w| w.contains("shape #0")),
        "{:?}",
        report.warnings
    );

    // A port with no length along its direction cannot be lowered.
    scene.add_port(boxed([0.0; 3], [1.0, 1.0, 0.0]), Axis3D::Z, 50.0);
    let err = Mesher::new(10e9).mesh(&scene).unwrap_err().to_string();
    assert!(
        err.contains("port #0") && err.contains("zero length"),
        "{err}"
    );

    // Bad settings and bad shapes are errors, naming the culprit.
    let err = Mesher::new(-1.0).mesh(&ContinuousScene::new()).unwrap_err();
    assert!(err.to_string().contains("no shapes") || err.to_string().contains("frequency"));
    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::sphere([0.0; 3], -1.0));
    let err = Mesher::new(10e9).mesh(&scene).unwrap_err().to_string();
    assert!(err.contains("shape #0"), "{err}");
}

#[test]
fn far_field_boxes_get_their_interval_and_decay_from_the_timestep() {
    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [8e-3, 8e-3, 1e-3]));
    let plain = scene.add_far_field(ec_fdtd_3d::FarFieldRegion::Inset(2), vec![5e9]);
    let leaky = scene.add_far_field(ec_fdtd_3d::FarFieldRegion::Inset(2), vec![5e9]);
    let tau = 4.0 / 5e9;
    scene.far_field_decay_time(leaky, tau);

    let m = Mesher::new(10e9).padding(3e-3).pml(4);
    let (d, _) = m.mesh(&scene).unwrap();
    assert_eq!(d.far_fields[plain.index()].decay, 1.0);
    let stride = d.far_fields[leaky.index()].sample_stride;
    let per_period = 1.0 / (10e9 * stride as f64 * d.dt);
    assert!(stride > 1 && (8.0..9.0).contains(&per_period), "{stride} steps, {per_period}");
    let expected = (-(stride as f64) * d.dt / tau).exp() as f32;
    assert_eq!(d.far_fields[leaky.index()].decay, expected);
    assert!(expected < 1.0);

    // A box above the mesher's highest frequency is sampled for its own.
    let high = scene.add_far_field(ec_fdtd_3d::FarFieldRegion::Inset(2), vec![5e9, 20e9]);
    let (d, _) = m.mesh(&scene).unwrap();
    assert_eq!(d.far_fields[high.index()].sample_stride, stride / 2);

    // A decay time that is not finite and positive is rejected, naming the box.
    scene.far_field_decay_time(leaky, 0.0);
    let err = m.mesh(&scene).unwrap_err().to_string();
    assert!(err.contains("far field #1") && err.contains("decay time"), "{err}");
}

#[test]
fn mesh_onto_checks_sampling_and_skips_grid_guidelines() {
    let mm = 1e-3;
    let mut scene = ContinuousScene::new();
    scene.add(ceramic(), Shape::cuboid([0.0; 3], [4.0 * mm; 3]));
    let grid = || {
        MeshGrid::uniform(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(mm, mm, mm),
            Vector3::new(8, 8, 8),
            FaceSpec::uniform(2),
        )
        .unwrap()
    };

    let bad = Mesher::new(10e9)
        .subcell_samples(0)
        .mesh_onto(&scene, grid());
    assert!(bad.is_err(), "subcell_samples = 0 must be rejected");

    // rf_band's PML and padding would warn about clearance, but they do not apply here.
    let (_, report) = Mesher::rf_band(1e9, 10e9)
        .mesh_onto(&scene, grid())
        .unwrap();
    assert!(report.is_clean(), "{:?}", report.warnings);
}

#[test]
fn removing_a_solid_leaves_sheets_on_its_faces() {
    let mm = 1e-3;
    let grid = || {
        MeshGrid::uniform(
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(mm, mm, mm),
            Vector3::new(8, 8, 8),
            FaceSpec::uniform(0),
        )
        .unwrap()
    };
    let sheet = || Shape::sheet_xy(4.0 * mm, (2.0 * mm, 6.0 * mm), (2.0 * mm, 6.0 * mm));
    let pec_cells = |scene: &ContinuousScene| {
        let (d, _) = Mesher::new(10e9).mesh_onto(scene, grid()).unwrap();
        d.pec_sheets
            .iter()
            .map(|s| s.u_range.len() * s.v_range.len())
            .sum::<usize>()
    };

    // A cavity whose top face is the sheet's plane leaves the sheet whole.
    let mut touching = ContinuousScene::new();
    touching.add(Material::pec(), sheet());
    touching.remove(Shape::cuboid(
        [1.0 * mm, 1.0 * mm, 1.0 * mm],
        [7.0 * mm, 7.0 * mm, 4.0 * mm],
    ));
    assert_eq!(pec_cells(&touching), 16);

    // A solid that encloses the sheet still carves it.
    let mut enclosing = ContinuousScene::new();
    enclosing.add(Material::pec(), sheet());
    enclosing.remove(Shape::cuboid(
        [1.0 * mm, 1.0 * mm, 3.0 * mm],
        [7.0 * mm, 7.0 * mm, 5.0 * mm],
    ));
    assert_eq!(pec_cells(&enclosing), 0);
}

#[test]
fn line_ports_resolve_their_gap_and_land_on_the_grid() {
    use ec_fdtd_3d::LinePort;

    // A strip above a ground wall along +y (the gap axis is y, not z), propagating along x.
    let mut scene = ContinuousScene::new();
    let ground = scene.add(
        Material::pec(),
        Shape::sheet_xz(0.0, (0.0, 16e-3), (0.0, 6e-3)),
    );
    let strip = scene.add(
        Material::pec(),
        Shape::sheet_xz(1.0e-3, (0.0, 16e-3), (2.5e-3, 3.5e-3)),
    );
    let port = scene
        .add_line_port(LinePort::new(Axis3D::X, 7.3e-3, strip, ground).margins(0.5e-3, 0.5e-3));
    let (d, report) = Mesher::new(10e9).padding(2e-3).pml(4).mesh(&scene).unwrap();
    let grid = &report.grid;
    let lp = &d.line_ports[port.index()];

    // The plane is a grid line, and the probes sit on it.
    assert_eq!(lp.axis, Axis3D::X);
    assert!((grid.lines.x[lp.plane_index] - 7.3e-3).abs() < 1e-12);
    assert_eq!(lp.voltage.field, FieldComponent::Voltage(Axis3D::Y));
    assert_eq!(lp.voltage.offset.x as usize, lp.plane_index);
    assert_eq!(lp.current.field, FieldComponent::EdgeCurrent(Axis3D::X));
    assert_eq!(lp.current.offset.x as usize, lp.plane_index - 1);
    assert_eq!(lp.current.size.x, 2);

    // The voltage spans the gap from the ground node to the strip node.
    let (y_ground, _) = grid.nearest_line(Axis3D::Y, 0.0);
    let (y_strip, _) = grid.nearest_line(Axis3D::Y, 1.0e-3);
    assert_eq!(lp.voltage.offset.y as usize, y_ground);
    assert_eq!(lp.voltage.size.y as usize, y_strip - y_ground);

    // The current loop starts at the strip and spans its width plus the margins, on exact lines.
    let (z0, _) = grid.nearest_line(Axis3D::Z, 2.0e-3);
    let (z1, _) = grid.nearest_line(Axis3D::Z, 4.0e-3);
    assert_eq!(lp.current.offset.y as usize, y_strip);
    assert_eq!(lp.current.offset.z as usize, z0);
    assert_eq!(lp.current.size.z as usize, z1 - z0 + 1);
    assert!((grid.lines.z[z0] - 2.0e-3).abs() < 1e-12);
    assert!((grid.lines.z[z1] - 4.0e-3).abs() < 1e-12);

    let trace = report.trace(port).expect("line ports are traced");
    assert!(trace.elements.contains(&Element::LinePort(port.index())));
}

#[test]
fn line_ports_reject_bad_layouts() {
    use ec_fdtd_3d::LinePort;

    let mut scene = ContinuousScene::new();
    let ground = scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 8e-3), (0.0, 8e-3)),
    );
    let trace = scene.add(
        Material::pec(),
        Shape::sheet_xy(1e-3, (0.0, 8e-3), (3e-3, 5e-3)),
    );
    let mesh = |port: LinePort| {
        let mut s = scene.clone();
        s.add_line_port(port);
        Mesher::new(10e9).padding(1e-3).mesh(&s)
    };

    // Signal and reference swapped: the signal is not on the positive side.
    assert!(mesh(LinePort::new(Axis3D::X, 4e-3, ground, trace)).is_err());
    // The plane lies outside the signal.
    assert!(mesh(LinePort::new(Axis3D::X, 9e-3, trace, ground)).is_err());
    // Negative margin.
    assert!(mesh(LinePort::new(Axis3D::X, 4e-3, trace, ground).margins(-1e-3, 0.0)).is_err());
    // A sound port meshes.
    assert!(mesh(LinePort::new(Axis3D::X, 4e-3, trace, ground)).is_ok());
}

#[test]
fn load_shorthands_and_pml_settings_carry_through() {
    use ec_fdtd_3d::cpml::PmlConfig;

    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [8e-3, 8e-3, 1e-3]));
    let gap = Aabb::cuboid([4e-3, 3e-3, 0.0], [4e-3, 5e-3, 1e-3]);
    let r = scene.add_resistor(gap, Axis3D::Z, 50.0);
    let c = scene.add_capacitor(gap, Axis3D::Z, 1e-12);
    let l = scene.add_inductor(gap, Axis3D::Z, 1e-9);
    let s = scene.add_short(gap, Axis3D::Z);
    let kinds = [r, c, l, s].map(|id| scene.loads[id.index()].kind);
    assert_eq!(
        kinds,
        [
            LumpedKind::Resistor(50.0),
            LumpedKind::Capacitor(1e-12),
            LumpedKind::Inductor(1e-9),
            LumpedKind::Pec,
        ]
    );

    let settings = PmlConfig {
        epsilon_r_eff: 2.5,
        ..PmlConfig::uniform(99)
    };
    let (d, _) = Mesher::new(10e9)
        .padding(1e-3)
        .pml(3)
        .pml_settings(settings.clone())
        .mesh(&scene)
        .unwrap();
    assert_eq!(d.pml.epsilon_r_eff, 2.5);
    assert_eq!(d.pml.polynomial_order, settings.polynomial_order);
    assert_eq!(
        d.pml.thickness.x.neg, 3,
        "thickness comes from the grid, not the settings"
    );
}

#[test]
fn structures_reaching_a_domain_face_continue_through_the_pml() {
    // A substrate and trace that run to the -x/+x faces (no padding there), and a patch that
    // stops short of them.
    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [8e-3, 4e-3, 1e-3]));
    scene.add(
        Material::pec(),
        Shape::sheet_xy(1e-3, (0.0, 8e-3), (1.5e-3, 2.5e-3)),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (1e-3, 7e-3), (0.0, 4e-3)),
    );
    let mut m = Mesher::new(10e9).pml(4);
    m.padding = FaceSpec::new(Vector3::new(0.0, 1e-3, 1e-3), Vector3::new(0.0, 1e-3, 1e-3));
    let (d, report) = m.mesh(&scene).unwrap();
    let grid = &report.grid;
    let nx = grid.size.x;
    let k_sub = grid.cell_at(Vector3::new(4e-3, 2e-3, 0.5e-3)).unwrap().z;
    let j_mid = grid.cell_at(Vector3::new(4e-3, 2e-3, 0.5e-3)).unwrap().y;

    // The substrate fills the x PML cells too.
    for i in [0, 3, nx - 4, nx - 1] {
        assert_eq!(d.epsilon_r[[k_sub, j_mid, i]], FR4_EPSILON_R, "cell x={i}");
    }
    // The trace sheet runs out to both x ends of the grid; the patch stops inside.
    let covered = |k: usize| {
        let mut xs = std::collections::BTreeSet::new();
        for s in d.pec_sheets.iter().filter(|s| s.plane_index == k) {
            xs.extend(s.u_range.clone());
        }
        xs
    };
    let (k_trace, _) = grid.nearest_line(Axis3D::Z, 1e-3);
    let (k_ground, _) = grid.nearest_line(Axis3D::Z, 0.0);
    let trace = covered(k_trace);
    assert!(trace.contains(&0) && trace.contains(&(nx - 1)), "{trace:?}");
    let patch = covered(k_ground);
    assert!(
        !patch.contains(&0) && !patch.contains(&(nx - 1)),
        "{patch:?}"
    );
    // In y the substrate stops before the padding, so the y PML stays air.
    assert_eq!(d.epsilon_r[[k_sub, 0, nx / 2]], AIR_EPSILON_R);

    // On a uniform grid whose interior ends exactly on the board's `max` faces (which shapes
    // do not contain), the +x PML still continues the board.
    let pml = FaceSpec::uniform(4);
    let grid = MeshGrid::uniform(
        Vector3::new(-2e-3, -2e-3, -2e-3),
        Vector3::new(0.5e-3, 0.5e-3, 0.5e-3),
        Vector3::new(24, 16, 10),
        pml,
    )
    .unwrap();
    let (d, _) = Mesher::new(10e9).mesh_onto(&scene, grid).unwrap();
    for i in [0, 23] {
        assert_eq!(
            d.epsilon_r[[3 + 1, 8, i]],
            FR4_EPSILON_R,
            "uniform cell x={i}"
        );
    }
    let trace: Vec<_> = d.pec_sheets.iter().filter(|s| s.plane_index == 6).collect();
    assert!(
        trace.iter().any(|s| s.u_range.start == 0) && trace.iter().any(|s| s.u_range.end == 24)
    );
}

#[test]
fn metre_rounding_does_not_cost_a_cell() {
    // 2.8 mm and 0.0052 - 0.0048 = 0.4 mm (plus rounding) at 0.2 mm cells: 14 and 2 cells.
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 1e-3), (2.0e-3, 4.8e-3)),
    );
    scene.add(
        Material::pec(),
        Shape::sheet_xy(0.0, (0.0, 1e-3), (5.2e-3, 6.0e-3)),
    );
    let (_, report) = Mesher::new(1e9)
        .max_cell(0.2e-3)
        .padding(0.4e-3)
        .mesh(&scene)
        .unwrap();
    let g = &report.grid;
    let line = |y: f64| g.nearest_line(Axis3D::Y, y).0;
    assert_eq!(line(4.8e-3) - line(2.0e-3), 14);
    assert_eq!(line(5.2e-3) - line(4.8e-3), 2);
    assert!(g.spacing.y.iter().all(|&dy| (dy - 0.2e-3).abs() < 1e-12));
}

#[test]
fn grading_never_shrinks_cells_below_the_resolution() {
    // A 0.6 mm FR-4 substrate under a 0.2 mm metal trace, then 0.8 mm of air. The air interval
    // grades up from the trace's 0.2 mm cells; fitting it used to scale its first cell to
    // ~130 µm, and the anchor check then shrank the trace and substrate cells (down to 88 µm).
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0; 3], [4e-3, 4e-3, 0.6e-3]),
    );
    scene.add(
        Material::pec(),
        Shape::cuboid([0.0, 1.8e-3, 0.6e-3], [4e-3, 2.2e-3, 0.8e-3]),
    );
    let r = 0.2e-3;
    let grid = Mesher::new(10e9)
        .resolution(r)
        .padding_axis(Axis3D::Z, 0.0, 0.8e-3)
        .grid(&scene)
        .unwrap();
    let dz = &grid.spacing.z;
    assert!(
        dz.iter().all(|&w| w >= r * (1.0 - 1e-9)),
        "cells below the resolution: {dz:?}"
    );
    // The substrate and trace keep exactly the resolution: 3 and 1 cells.
    let line = |z: f64| grid.nearest_line(Axis3D::Z, z).0;
    assert_eq!(line(0.6e-3) - line(0.0), 3);
    assert_eq!(line(0.8e-3) - line(0.6e-3), 1);
}

#[test]
fn per_axis_pml_padding_and_resolution() {
    // FR-4 (n ≈ 2.1) below air.
    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [4e-3, 4e-3, 1e-3]));
    let m = Mesher::new(30e9)
        .resolution(0.1e-3)
        .pml(6)
        .pml_axis(Axis3D::Z, 4)
        .padding_axis(Axis3D::Z, 0.0, 3e-3);
    let n = f64::from(FR4_EPSILON_R).sqrt();

    // The resolution becomes the cells per wavelength that gives it in FR-4.
    let r = m.resolved(&scene);
    let want = 299_792_458.0 / (30e9 * n * 0.1e-3);
    assert!((r.cells_per_wavelength - want).abs() < 1e-9 * want);
    assert_eq!(
        Mesher::new(30e9).resolved(&scene).cells_per_wavelength,
        15.0
    );

    let (_, report) = m.mesh(&scene).unwrap();
    let g = &report.grid;
    assert_eq!(
        g.boundary_cells,
        FaceSpec::new(Vector3::new(6, 6, 4), Vector3::new(6, 6, 4))
    );
    // Padding only above, in z.
    let first = |a: Axis3D| g.lines.get_axis(a)[*g.boundary_cells.neg.get_axis(a)];
    let last = |a: Axis3D| {
        let l = g.lines.get_axis(a);
        l[l.len() - 1 - *g.boundary_cells.pos.get_axis(a)]
    };
    let near = |a: f64, b: f64| (a - b).abs() < 1e-12;
    assert!(near(first(Axis3D::X), 0.0) && near(last(Axis3D::X), 4e-3));
    assert!(near(first(Axis3D::Z), 0.0) && near(last(Axis3D::Z), 4e-3));
    // 0.1 mm cells in the FR-4; the air above grades up to n times that.
    let k_sub = g.cell_at(Vector3::new(2e-3, 2e-3, 0.5e-3)).unwrap().z;
    assert!((g.spacing.z[k_sub] - 0.1e-3).abs() < 1e-12);
    let widest_air = g.spacing.z[g.size.z - 5];
    assert!(widest_air > 0.15e-3 && widest_air <= n * 0.1e-3 * (1.0 + 1e-9));
    assert!(Mesher::new(30e9).resolution(0.0).mesh(&scene).is_err());
}

/// Solid PEC packs into boxes of one shape's cells, and the boxes short exactly the edges of
/// every PEC cell: a barrel through a slab, a ring of posts and an overlapping block.
#[test]
fn solid_pec_packs_into_per_shape_boxes_that_short_every_metal_cell_edge() {
    use std::collections::BTreeSet;

    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [4e-3, 4e-3, 2e-3]));
    let barrel = scene.add(
        Material::pec(),
        Shape::cylinder(Axis3D::Z, [2e-3, 2e-3, 1e-3], 0.4e-3, 2e-3),
    );
    let mut posts = Vec::new();
    for k in 0..6 {
        let phi = std::f64::consts::TAU * k as f64 / 6.0;
        posts.push(scene.add(
            Material::pec(),
            Shape::cylinder(
                Axis3D::Z,
                [2e-3 + 1.3e-3 * phi.cos(), 2e-3 + 1.3e-3 * phi.sin(), 1e-3],
                0.2e-3,
                2e-3,
            ),
        ));
    }
    // A block painted over part of the barrel and one post: neither shape's boxes may cross it.
    let block = scene.add(
        Material::pec(),
        Shape::cuboid([2.2e-3, 1.5e-3, 0.6e-3], [3.6e-3, 2.5e-3, 1.4e-3]),
    );
    let (d, report) = Mesher::new(20e9)
        .resolution(0.1e-3)
        .padding(0.5e-3)
        .mesh(&scene)
        .unwrap();

    let pec_id = scene
        .materials()
        .iter()
        .position(|m| matches!(m.kind, ec_fdtd_3d::MaterialKind::Pec))
        .unwrap() as u16;
    let (nz, ny, nx) = report.cell_materials.dim();
    let mut expected = BTreeSet::new();
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if report.cell_materials[[k, j, i]] != pec_id {
                    continue;
                }
                for a in 0..2 {
                    for b in 0..2 {
                        expected.insert((0u8, i, j + a, k + b));
                        expected.insert((1u8, i + a, j, k + b));
                        expected.insert((2u8, i + a, j + b, k));
                    }
                }
            }
        }
    }
    let mut shorted = BTreeSet::new();
    for e in d.lumped_elements.iter().filter(|e| e.kind == LumpedKind::Pec) {
        let (o, s) = (e.offset, e.size);
        for k in o.z..o.z + s.z {
            for j in o.y..o.y + s.y {
                for i in o.x..o.x + s.x {
                    shorted.insert((e.direction as u8, i as usize, j as usize, k as usize));
                }
            }
        }
    }
    assert!(!expected.is_empty());
    assert_eq!(shorted, expected);

    // Every box traces back to exactly one shape, and none is left unowned.
    assert_eq!(report.lumped_sources.len(), d.lumped_elements.len());
    assert!(report.lumped_sources.iter().all(|s| s.len() == 1));
    let owners: BTreeSet<_> = report.lumped_sources.iter().map(|s| s[0]).collect();
    let mut declared: BTreeSet<SceneId> = posts.iter().map(|&p| SceneId::Shape(p)).collect();
    declared.extend([SceneId::Shape(barrel), SceneId::Shape(block)]);
    assert_eq!(owners, declared);

    // The barrel runs through the whole slab unchanged, apart from where the block covers it,
    // so it packs into a handful of boxes per row of its cross-section, not one per cell layer.
    let barrel_boxes = report
        .lumped_sources
        .iter()
        .filter(|s| s[0] == SceneId::Shape(barrel))
        .count()
        / 3;
    let barrel_rows = (0.8e-3f64 / 0.1e-3).ceil() as usize;
    let layers = (2e-3f64 / 0.1e-3).round() as usize;
    assert!(
        barrel_boxes <= 3 * barrel_rows && barrel_boxes < layers,
        "barrel packed into {barrel_boxes} boxes"
    );
}

/// The outline of a round post merges with the edges of a strip, which keeps its width.
#[test]
fn flat_faces_keep_their_place_beside_round_shapes() {
    let half_m = 0.16e-3;
    for radius_m in [0.15e-3, 0.17e-3] {
        let mut scene = ContinuousScene::new();
        scene.add(Material::fr4(), Shape::cuboid([-2e-3, -2e-3, 0.0], [2e-3, 2e-3, 0.4e-3]));
        scene.add(Material::pec(), Shape::cuboid([-1e-3, -half_m, 0.4e-3], [1e-3, half_m, 0.43e-3]));
        let centre = [0.0, 0.0, 0.2e-3];
        scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, centre, radius_m, 0.4e-3));
        let mut mesher = Mesher::new(10e9).resolution(0.05e-3).thirds_rule(true);
        mesher.snap_tolerance = 0.02e-3;
        let lines = mesher.grid(&scene).unwrap().lines.y;
        for edge in [-half_m, half_m] {
            let error = lines.iter().map(|y| (y - edge).abs()).fold(f64::MAX, f64::min);
            assert!(error < 1e-9, "{radius_m}: the edge at {edge} moved by {error}");
        }
    }
}

#[test]
fn unanchored_shape_adds_no_grid_lines_and_fills_its_cells() {
    let mut scene = ContinuousScene::new();
    scene.add(
        Material::fr4(),
        Shape::cuboid([0.0, 0.0, 0.0], [10e-3, 10e-3, 1.6e-3]),
    );
    let mesher = Mesher::new(5e9).resolution(0.5e-3);
    let bare = mesher.grid(&scene).unwrap();
    // A PEC post with faces off the grid lines, which would add lines if anchored.
    let (x0, x1) = (bare.lines.x[4] + 0.13e-3, bare.lines.x[6] + 0.07e-3);
    let (y0, y1) = (bare.lines.y[3] + 0.11e-3, bare.lines.y[5] + 0.17e-3);
    let post = scene.add(Material::pec(), Shape::cuboid([x0, y0, 0.0], [x1, y1, 1.6e-3]));
    let anchored = mesher.grid(&scene).unwrap();
    let mesher = mesher.unanchored(post);
    let (_, report) = mesher.mesh(&scene).unwrap();
    assert_eq!(grid_hash(&report.grid), grid_hash(&bare));
    assert_ne!(grid_hash(&anchored), grid_hash(&bare), "anchored, the post moves the grid");
    let cell = report
        .grid
        .cell_at(Vector3::new(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.8e-3))
        .unwrap();
    assert_eq!(report.owner(cell), Some(post));
}
