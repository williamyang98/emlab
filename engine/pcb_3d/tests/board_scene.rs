//! Pieces of a board as the 3D solver gets them.

use std::path::PathBuf;

use ec_fdtd_3d::{
    Mesher, ShapeRole,
    scene::{MaterialId, sheet_point_to_3d},
};
use gpu_common::primitives::Axis3D;
use pcb_3d::{BoardCrop3d, BoardFdtdScene, build_fdtd_scene};
use pcb_features::extract_trace_path;
use pcb_import::{BadFiles, PcbBoard, load_gerber_bundle, load_gerber_dir};

/// A board with this copper on both sides, this outline and this drill file.
fn board(copper: &str, outline: &str, drills: &str) -> PcbBoard {
    let gerber = |body: &str| format!("%FSLAX46Y46*%\n%MOMM*%\n%ADD10C,0.2*%\nD10*\n{body}\nM02*\n");
    let (copper, outline) = (gerber(copper), gerber(outline));
    let drills = format!("M48\nMETRIC\n{drills}\nM30\n");
    let files = [("a-F_Cu.gbr", &*copper), ("a-B_Cu.gbr", &copper), ("a-Edge_Cuts.gbr", &outline), ("a.drl", &drills)];
    load_gerber_bundle(&files, None, BadFiles::Reject).unwrap()
}

/// A closed square of this size in mm.
fn square(x: u32, y: u32, size: u32) -> String {
    let [x0, y0, x1, y1] = [x, y, x + size, y + size].map(|v| v * 1_000_000);
    format!("X{x0}Y{y0}D02*\nX{x1}Y{y0}D01*\nX{x1}Y{y1}D01*\nX{x0}Y{y1}D01*\nX{x0}Y{y0}D01*\n")
}

#[test]
fn a_cutout_is_air_in_the_simulation() {
    // Copper all over the board, also where the cut-out is
    let copper = format!("G36*\n{}G37*", square(0, 0, 9));
    let board = board(&copper, &[square(0, 0, 9), square(3, 3, 2)].concat(), "T1C0.3\n%\nT1\nX3.0Y4.0");
    let whole = PcbBoard { cutouts: Vec::new(), ..board.clone() };
    for copper_as_sheets in [true, false] {
        // The second crop ends inside the cut-out
        for x_range_m in [(0.0, 9e-3), (2e-3, 4.5e-3)] {
            let crop = BoardCrop3d { copper_as_sheets, x_range_m, ..BoardCrop3d::full_board(&board).unwrap() };
            let [cut, whole] = [&board, &whole].map(|b| build_fdtd_scene(b, &crop).unwrap());
            let height = cut.size_m[2];
            for (x, is_hole) in [(2.5e-3, false), (3.05e-3, true), (4.4e-3, true)] {
                let x = x - x_range_m.0;
                for step in 0..=20 {
                    let z = height * (f64::from(step) * 0.999 + 0.01) / 20.0;
                    let at = |scene: &BoardFdtdScene| scene.scene.eval_volume(sheet_point_to_3d(Axis3D::Z, z, x, 4e-3)).0;
                    assert_ne!(at(&whole), MaterialId::AIR, "x={x} z={z}");
                    assert_eq!(at(&cut) == MaterialId::AIR, is_hole, "x={x} z={z}");
                }
                for z in [0.0, height].into_iter().filter(|_| copper_as_sheets) {
                    let has_sheet = |scene: &BoardFdtdScene| scene.scene.eval_sheet(Axis3D::Z, z, x, 4e-3, 1e-9).0.is_some();
                    assert_eq!((has_sheet(&whole), has_sheet(&cut)), (true, !is_hole), "x={x} z={z}");
                }
            }
        }
    }
}

#[test]
fn the_barrel_of_a_slot_is_as_long_as_it() {
    let board = board("X0Y0D02*\nX1000000Y0D01*", &square(0, 0, 9), "T1C0.6\n%\nT1\nX3.0Y4.0G85X5.0Y4.0");
    let built = build_fdtd_scene(&board, &BoardCrop3d::full_board(&board).unwrap()).unwrap();
    let is_via = |id| built.scene.meta(id).is_some_and(|meta| meta.role == ShapeRole::Via);
    let (_, op) = built.scene.shapes().find(|(id, _)| is_via(*id)).expect("a barrel");
    for (axis, length_m) in [(Axis3D::X, 2.6e-3), (Axis3D::Y, 0.6e-3)] {
        let (low, high) = op.shape().aabb().axis_range(axis);
        assert!((high - low - length_m).abs() < 1e-5, "{axis:?}: {low} {high}");
    }
}

#[test]
fn lowers_and_meshes_cropped_real_kicad_board_into_3d_fdtd() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/boards/via_2_layer_differential/output");
    let board = load_gerber_dir(&fixture_dir, None, BadFiles::Reject).expect("load real KiCad Gerber directory");
    let path = extract_trace_path(&board, "/D+", None, None).expect("extract /D+ path");

    // 1. Sheet-copper mode (zero-thickness Sheet2d copper + 3D Cylinder via barrels).
    let mut crop = BoardCrop3d::around_path(&path, 1.5e-3).expect("crop around /D+");
    crop.copper_as_sheets = true;
    let built_sheet = build_fdtd_scene(&board, &crop).expect("build sheet-copper 3D FDTD scene");
    assert!(built_sheet.copper_op_count > 10);
    assert!(built_sheet.via_count >= 2, "expected signal + return vias in crop");

    // Verify every via cylinder spans all the way between bottom and top copper planes.
    // Copper has no thickness in this mode, and what is between keeps its own.
    let rows = [0, 1].map(|i| board.layers[i].stackup_row);
    let expected_h: f64 = board.stackup.layers[rows[0] + 1..rows[1]].iter().map(|layer| layer.thickness_m).sum();
    let mut checked_vias = 0usize;
    for (id, op) in built_sheet.scene.shapes() {
        if built_sheet.scene.meta(id).is_some_and(|meta| meta.role == ec_fdtd_3d::ShapeRole::Via) {
            let (z_lo, z_hi) = op.shape().aabb().axis_range(Axis3D::Z);
            assert!(
                (z_hi - z_lo - expected_h).abs() < 1e-6,
                "via barrel height {:.4} mm does not span B.Cu..F.Cu ({:.4} mm)",
                (z_hi - z_lo) * 1e3,
                expected_h * 1e3
            );
            checked_vias += 1;
        }
    }
    assert_eq!(checked_vias, built_sheet.via_count);

    let (discrete_sheet, _report_sheet) = Mesher::new(10e9)
        .cells_per_wavelength(10.0)
        .min_cell(0.15e-3)
        .max_ratio(1.5)
        .padding(0.5e-3)
        .pml(4)
        .mesh(&built_sheet.scene)
        .expect("mesh sheet-copper cropped PCB into DiscreteScene");

    assert!(
        !discrete_sheet.pec_sheets.is_empty(),
        "expected greedy-merged PEC sheets from Sheet2d copper layers"
    );
    let max_er = discrete_sheet
        .epsilon_r
        .iter()
        .copied()
        .fold(0.0_f32, f32::max);
    assert!(
        (max_er - 4.5).abs() < 0.25,
        "expected FR-4 core epsilon_r ≈ 4.5 in meshed volume, got {max_er}"
    );

    // 2. Extruded-copper mode (true-thickness Extruded2d copper + 3D Cylinder via barrels).
    crop.copper_as_sheets = false;
    let built_solid = build_fdtd_scene(&board, &crop).expect("build extruded-copper 3D FDTD scene");
    let (discrete_solid, _report_solid) = Mesher::new(10e9)
        .cells_per_wavelength(10.0)
        .min_cell(0.15e-3)
        .max_ratio(1.5)
        .padding(0.5e-3)
        .pml(4)
        .mesh(&built_solid.scene)
        .expect("mesh extruded-copper cropped PCB into DiscreteScene");

    assert!(
        !discrete_solid.lumped_elements.is_empty(),
        "expected volumetric PEC edges from Extruded2d copper & via barrels"
    );
    eprintln!(
        "Cropped KiCad 3D FDTD mesh: sheet_grid={:?} ({} PEC sheets), solid_grid={:?} ({} PEC edge blocks), vias={}",
        discrete_sheet.epsilon_r.dim(),
        discrete_sheet.pec_sheets.len(),
        discrete_solid.epsilon_r.dim(),
        discrete_solid.lumped_elements.len(),
        built_sheet.via_count,
    );
}
