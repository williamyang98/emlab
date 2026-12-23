//! Integration test loading a real KiCad 10.0.9 Gerber + Excellon + `.gbrjob` export.

use std::path::PathBuf;

use ec_fdtd_3d::Mesher;
use gpu_common::primitives::Axis3D;
use pcb_import::{
    BadFiles, BoardCrop3d, CopperShape, CrossSectionConfig, DrillHole, PcbBoard,
    TraceProfileResults, analyze_trace_differential,
    analyze_trace_single_ended, build_fdtd_scene,
    extract_trace_path, load_gerber_dir,
    triangulate::{polygon_signed_area, triangulate_ring},
};

#[test]
fn triangulates_real_kicad_keyhole_ground_pours_with_exact_area() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("via_2_layer_differential")
        .join("output");
    let board = load_gerber_dir(&fixture_dir, None, BadFiles::Reject).expect("load real KiCad Gerber directory");

    let mut checked = 0usize;
    for layer in &board.layers {
        for feat in &layer.features {
            if let CopperShape::Polygon { outer, .. } = &feat.shape {
                let exact_area = polygon_signed_area(outer).abs();
                let (verts, tris) = triangulate_ring(outer);
                let tri_area: f64 = tris
                    .iter()
                    .map(|&[i, j, k]| {
                        let a = verts[i];
                        let b = verts[j];
                        let c = verts[k];
                        0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
                    })
                    .sum();
                let rel_err = (tri_area - exact_area).abs() / exact_area.max(1e-12);
                assert!(
                    rel_err < 1e-3,
                    "layer {} polygon triangulation area mismatch: exact={:.4} mm², tri={:.4} mm² ({} tris)",
                    layer.name,
                    exact_area * 1e6,
                    tri_area * 1e6,
                    tris.len()
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 2, "expected at least 2 ground pour polygons");
}

#[test]
fn loads_and_profiles_real_kicad_2layer_differential_via_board() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("via_2_layer_differential")
        .join("output");

    let board = load_gerber_dir(&fixture_dir, None, BadFiles::Reject).expect("load real KiCad Gerber directory");
    assert_eq!(board.name, "via_2_layer_differential");
    assert_eq!(board.layers.len(), 2, "expected F.Cu and B.Cu");
    assert_eq!(board.drills.len(), 16, "expected 16 plated drills from PTH.drl");
    assert!(board.outline.len() >= 4, "expected closed Edge.Cuts outline");

    let nets = board.net_names();
    assert!(nets.iter().any(|n| n == "/D+"), "missing /D+ in {nets:?}");
    assert!(nets.iter().any(|n| n == "/D-"), "missing /D- in {nets:?}");
    assert!(nets.iter().any(|n| n == "GND"), "missing GND in {nets:?}");

    let cfg = CrossSectionConfig::default();
    let res = analyze_trace_differential(&board, "/D+", "/D-", &cfg)
        .expect("profile /D+ and /D- across 2-layer via jump");

    assert!(res.is_differential);
    assert_eq!(res.via_jumps.len(), 1, "expected 1 differential via jump");
    assert!(
        (res.via_jumps[0].via_pitch_m.unwrap() - 2.25e-3).abs() < 1e-5,
        "expected 2.25 mm via pitch, got {:?}",
        res.via_jumps[0].via_pitch_m
    );
    assert!(
        res.via_jumps[0].return_via_count >= 2,
        "expected nearby GND return vias"
    );

    let zs: Vec<f64> = res.samples.iter().map(|s| s.primary_z_ohms()).collect();
    let z_min = zs.iter().copied().fold(f64::INFINITY, f64::min);
    let z_max = zs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    eprintln!(
        "Real KiCad 2-layer diff board: len={:.2} mm, slices={}, 2D Z_diff={:.1}..{:.1} ohm, \
         via Z={:.1} ohm, of its barrel {:.1} ohm (pitch={:.2} mm, antipad={:.2} mm, ret_vias={})",
        res.total_length_m * 1e3,
        res.samples.len(),
        z_min,
        z_max,
        res.via_jumps[0].z0_ohms,
        res.via_jumps[0].core_z_ohms,
        res.via_jumps[0].via_pitch_m.unwrap() * 1e3,
        res.via_jumps[0].antipad_radius_m * 1e3,
        res.via_jumps[0].return_via_count,
    );
    assert!(z_min > 50.0 && z_max < 200.0, "unexpected Z_diff range {z_min:.1}..{z_max:.1}");
    assert!(!res.tdr_by_distance_mm.is_empty());
    // Its pads make up for much of what its barrel is too high
    let via = &res.via_jumps[0];
    assert!(via.z0_ohms < 0.9 * via.core_z_ohms && via.z0_ohms > 80.0, "{} ohm", via.z0_ohms);
}

#[test]
fn lowers_and_meshes_cropped_real_kicad_board_into_3d_fdtd() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("fixtures")
        .join("via_2_layer_differential")
        .join("output");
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

/// The via of a single net has an odd number of return vias here, with no room for one on the trace.
#[test]
fn profiles_each_net_of_the_pair_alone() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/via_2_layer_differential/output");
    let board = load_gerber_dir(&fixture_dir, None, BadFiles::Reject).unwrap();
    let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
    let results = ["/D+", "/D-"].map(|net| analyze_trace_single_ended(&board, net, &cfg).unwrap());
    let [z_pos, z_neg] = results.each_ref().map(|res| res.via_jumps[0].core_z_ohms);
    assert_eq!(results[0].via_jumps[0].return_via_count % 2, 1);
    assert!((z_pos / z_neg - 1.0).abs() < 0.02, "they mirror each other: {z_pos} and {z_neg}");
}

/// Such a via counts as one with a return via that is just near enough, and the results say so.
#[test]
fn a_via_without_ground_vias_still_has_a_result() {
    let real = PcbBoard::demo_4layer_differential();
    let is_ground = |d: &DrillHole| !matches!(d.net.as_deref(), Some("USB_DP" | "USB_DN"));
    let mut bare = real.clone();
    bare.drills.retain(|d| !is_ground(d));
    let mut far = bare.clone();
    let mut ground = real.drills.iter().find(|d| is_ground(d)).unwrap().clone();
    let signal = bare.drills.iter().find(|d| d.net.as_deref() == Some("USB_DP")).unwrap();
    ground.center = [signal.center[0] + 2.49e-3, signal.center[1]];
    far.drills.push(ground);

    let cfg = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
    let single = |board| analyze_trace_single_ended(board, "USB_DP", &cfg).unwrap();
    let pair = |board| analyze_trace_differential(board, "USB_DP", "USB_DN", &cfg).unwrap();
    let is_assumed = |res: &TraceProfileResults| res.caveats.iter().any(|c| c.contains("no ground via"));
    for (real, bare) in [(single(&real), single(&bare)), (pair(&real), pair(&bare))] {
        assert!(!is_assumed(&real) && is_assumed(&bare));
        assert_eq!(bare.via_jumps[0].return_via_count, 0);
        assert!(bare.via_jumps[0].core_z_ohms > real.via_jumps[0].core_z_ohms);
    }
    let [far, bare] = [single(&far), single(&bare)];
    assert!(!is_assumed(&far));
    let ratio = far.via_jumps[0].core_z_ohms / bare.via_jumps[0].core_z_ohms;
    assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
}
