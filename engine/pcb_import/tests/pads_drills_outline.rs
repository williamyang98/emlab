//! Pads, holes and outlines as board tools write them, on small boards made here.

use ec_fdtd_3d::{ShapeRole, scene::{MaterialId, sheet_point_to_3d}};
use gpu_common::primitives::Axis3D;
use pcb_import::{BadFiles, BoardCrop3d, CopperShape, MissingPart, PcbBoard, build_fdtd_scene, load_gerber_bundle};

const PLAIN: &str = "%ADD10C,0.2*%\nD10*\nX0Y0D02*\nX1000000Y0D01*";
const SQUARE: &str = "X0Y0D02*\nX9000000Y0D01*\nX9000000Y9000000D01*\nX0Y9000000D01*\nX0Y0D01*";

/// A board with this top copper, outline and drill file.
fn load(copper: &str, outline: &str, drills: &str, bad_files: BadFiles) -> Result<PcbBoard, String> {
    let gerber = |body: &str| format!("%FSLAX46Y46*%\n%MOMM*%\n{body}\nM02*\n");
    let (copper, outline) = (gerber(copper), gerber(&format!("%ADD10C,0.1*%\nD10*\n{outline}")));
    let drills = format!("M48\nMETRIC\n{drills}\nM30\n");
    let files = [("a-F_Cu.gbr", &*copper), ("a-B_Cu.gbr", &copper), ("a-Edge_Cuts.gbr", &outline), ("a.drl", &drills)];
    load_gerber_bundle(&files, None, bad_files).map_err(|e| e.to_string())
}

fn board(copper: &str, outline: &str, drills: &str) -> PcbBoard {
    load(copper, outline, drills, BadFiles::Reject).unwrap()
}

fn size_mm(board: &PcbBoard) -> [f64; 2] {
    let (min, max) = board.bounds_m().unwrap();
    [0, 1].map(|k| ((max[k] - min[k]) * 1e6).round() / 1e3)
}

#[test]
fn a_custom_pad_has_its_own_shape_and_not_the_size_of_its_angle() {
    let pad = "%AMFreePoly0*4,1,4,-0.5,-0.2,0.5,-0.2,0.5,0.2,-0.5,0.2,-0.5,-0.2,$1*%\n\
        %ADD11FreePoly0,90.000000*%\n%TO.N,A*%\n%TO.P,U1,3*%\nD11*\nX5000000Y5000000D03*";
    let board = board(pad, SQUARE, "T1C0.3");
    assert!(board.import_warnings.is_empty(), "{:?}", board.import_warnings);
    let [pad] = board.layers[0].features.as_slice() else { panic!("{:?}", board.layers[0].features) };
    assert_eq!((pad.net.as_deref(), pad.refdes.as_deref(), pad.pin.as_deref()), (Some("A"), Some("U1"), Some("3")));
    let (min, max) = pad.shape.aabb();
    for (value, expected) in [(min[0], 4.8e-3), (max[0], 5.2e-3), (min[1], 4.5e-3), (max[1], 5.5e-3)] {
        assert!((value - expected).abs() < 1e-9, "{min:?} {max:?}");
    }
}

#[test]
fn what_is_not_supported_gives_a_warning() {
    for (command, text) in [
        ("%AMOld*6,0,0,5,0.5,0.5,2,0.1,6,0*%\n%ADD11Old*%", "a-F_Cu.gbr: pads with the aperture 'D11Old' are left out"),
        ("%ADD11Unknown,1*%", "its shape isn't defined"),
        ("%SRX3Y1I5.0J0*%", "%SR"),
        ("%ABD12*%", "%AB"),
        ("%LR45*%\n%LR45*%", "%LR"),
        ("%LMX*%", "%LM"),
        ("%LS0.5*%", "%LS"),
    ] {
        let board = board(&format!("{PLAIN}\n{command}"), SQUARE, "T1C0.3");
        let mentions = board.import_warnings.iter().filter(|w| w.contains(text) && w.starts_with("a-F_Cu")).count();
        assert_eq!(mentions, 1, "{command}: {:?}", board.import_warnings);
    }
    // As they are when nothing is changed
    let copper = format!("{PLAIN}\n%SRX1Y1I0J0*%\n%SR*%\n%LR0*%\n%LMN*%\n%LS1.0*%");
    assert_eq!(board(&copper, SQUARE, "T1C0.3").import_warnings, Vec::<String>::new());
}

#[test]
fn the_outline_is_the_largest_ring() {
    let cutout = "X1000000Y1000000D02*\nX2000000Y1000000D01*\nX2000000Y3000000D01*\nX1000000Y1000000D01*";
    for outline in [format!("{cutout}\n{SQUARE}"), format!("{SQUARE}\n{cutout}")] {
        let board = board(PLAIN, &outline, "T1C0.3");
        assert_eq!((size_mm(&board), board.outline.len()), ([9.0, 9.0], 4));
        assert_eq!(board.cutouts.iter().map(Vec::len).collect::<Vec<_>>(), [3]);
        assert!(board.import_warnings.is_empty(), "{:?}", board.import_warnings);
    }
    // Lines in any order and direction, the first in the middle of the ring
    let mixed = "X9000000Y0D02*\nX9000000Y9000000D01*\nX0Y0D02*\nX0Y9000000D01*\n\
        X0Y0D02*\nX9000000Y0D01*\nX9000000Y9000000D02*\nX0Y9000000D01*";
    let whole = board(PLAIN, mixed, "T1C0.3");
    assert_eq!((size_mm(&whole), whole.outline.len(), whole.import_warnings.len()), ([9.0, 9.0], 4, 0));

    let open = SQUARE.rsplit_once('\n').unwrap().0;
    let with_gap = board(PLAIN, &format!("{cutout}\n{open}"), "T1C0.3");
    assert_eq!(size_mm(&with_gap), [9.0, 9.0]);
    assert!(with_gap.import_warnings[0].contains("has a gap"), "{:?}", with_gap.import_warnings);
}

/// A closed square of this size in mm.
fn square(x: u32, y: u32, size: u32) -> String {
    let [x0, y0, x1, y1] = [x, y, x + size, y + size].map(|v| v * 1_000_000);
    format!("X{x0}Y{y0}D02*\nX{x1}Y{y0}D01*\nX{x1}Y{y1}D01*\nX{x0}Y{y1}D01*\nX{x0}Y{y0}D01*\n")
}

#[test]
fn only_closed_rings_inside_the_board_are_cut_out() {
    let line = "X7000000Y1000000D02*\nX8000000Y1000000D01*\nX8000000Y2000000D01*\n";
    // Two cut-outs, a piece inside one of them, another board, and an open line
    let outline = [square(2, 2, 1), square(1, 1, 4), square(6, 6, 2), square(20, 0, 5), line.into(), SQUARE.into()].concat();
    let board = board(PLAIN, &outline, "T1C0.3");
    let corners = |ring: &Vec<[f64; 2]>| ring.iter().map(|p| p.map(|v| (v * 1e3).round())).fold([9.0_f64; 2], |a, p| [a[0].min(p[0]), a[1].min(p[1])]);
    assert_eq!(board.cutouts.iter().map(corners).collect::<Vec<_>>(), [[1.0, 1.0], [6.0, 6.0]]);
    assert_eq!(size_mm(&board), [9.0, 9.0]);
    assert!(board.import_warnings[0].ends_with("are left out: 3"), "{:?}", board.import_warnings);
    assert_eq!(PcbBoard::from_json(&board.to_json().unwrap()).unwrap().cutouts, board.cutouts);
}

#[test]
fn a_cutout_is_air_in_the_simulation() {
    // Copper all over the board, also where the cut-out is
    let copper = format!("G36*\n{SQUARE}\nG37*");
    let board = board(&copper, &format!("{SQUARE}\n{}", square(3, 3, 2)), "T1C0.3\n%\nT1\nX3.0Y4.0");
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
                    let at = |scene: &pcb_import::BoardFdtdScene| scene.scene.eval_volume(sheet_point_to_3d(Axis3D::Z, z, x, 4e-3)).0;
                    assert_ne!(at(&whole), MaterialId::AIR, "x={x} z={z}");
                    assert_eq!(at(&cut) == MaterialId::AIR, is_hole, "x={x} z={z}");
                }
                for z in [0.0, height].into_iter().filter(|_| copper_as_sheets) {
                    let has_sheet = |scene: &pcb_import::BoardFdtdScene| scene.scene.eval_sheet(Axis3D::Z, z, x, 4e-3, 1e-9).0.is_some();
                    assert_eq!((has_sheet(&whole), has_sheet(&cut)), (true, !is_hole), "x={x} z={z}");
                }
            }
        }
    }
}

#[test]
fn plated_and_unplated_holes_can_share_a_file() {
    let drills = "; #@! TF.FileFunction,MixedPlating,1,2\n; #@! TA.AperFunction,Plated,PTH,ViaDrill\nT1C0.3\n\
        ; #@! TA.AperFunction,NonPlated,NPTH,ComponentDrill\nT2C2.5\n%\nT1\nX1.0Y0.0\nT2\nX5.0Y5.0";
    let board = board(PLAIN, SQUARE, drills);
    assert_eq!(board.drills.iter().map(|d| d.plated).collect::<Vec<_>>(), [true, false]);
    // A hole without copper is on no net
    assert!(board.drills[0].net.is_some() && board.drills[1].net.is_none());
    assert!(board.source_files.iter().any(|f| f.role == "PTH and NPTH Drill (L1..L2)"), "{:?}", board.source_files);
}

#[test]
fn a_slot_keeps_its_length() {
    let board = board(PLAIN, SQUARE, "T1C0.6\n%\nT1\nX3.0Y4.0G85X5.0Y4.0");
    let [slot] = board.drills.as_slice() else { panic!("{:?}", board.drills) };
    assert_eq!(slot.size_label(), "0.60 × 2.60 mm");
    let CopperShape::Segment { a, b, width_m } = slot.shape() else { panic!("{:?}", slot.shape()) };
    assert_eq!([a, b].map(|p| p.map(|v| (v * 1e6).round())), [[3000.0, 4000.0], [5000.0, 4000.0]]);
    assert!((width_m - 0.6e-3).abs() < 1e-12);
    assert_eq!(PcbBoard::from_json(&board.to_json().unwrap()).unwrap().drills, board.drills);

    let built = build_fdtd_scene(&board, &BoardCrop3d::full_board(&board).unwrap()).unwrap();
    let is_via = |id| built.scene.meta(id).is_some_and(|meta| meta.role == ShapeRole::Via);
    let (_, op) = built.scene.shapes().find(|(id, _)| is_via(*id)).expect("a barrel");
    for (axis, length_m) in [(Axis3D::X, 2.6e-3), (Axis3D::Y, 0.6e-3)] {
        let (low, high) = op.shape().aabb().axis_range(axis);
        assert!((high - low - length_m).abs() < 1e-5, "{axis:?}: {low} {high}");
    }
}

#[test]
fn a_tool_without_a_size_only_loses_its_own_holes() {
    let drills = "T1C0.000\nT2C0.3\nT3C0\n%\nT1\nX1.0Y1.0\nX2.0Y1.0\nT2\nX3.0Y1.0";
    let board = load(PLAIN, SQUARE, drills, BadFiles::LeaveOut).unwrap();
    assert_eq!(board.drills.len(), 1);
    let problems: Vec<_> = board.import_problems.iter().filter(|p| p.missing == MissingPart::SomeDrills).collect();
    // The third tool has no holes
    let [problem] = problems.as_slice() else { panic!("{:?}", board.import_problems) };
    assert_eq!(problem.to_string(), "a.drl: tool T1 has no valid diameter, so its 2 holes are left out");
    assert!(problem.affects_results());
    let error = load(PLAIN, SQUARE, drills, BadFiles::Reject).unwrap_err();
    assert!(error.starts_with("a.drl: tool T1 has no valid diameter"), "{error}");
}

/// KiCad gives all pads without a net the net `N/C`, and leaves it out if the next pad has it too.
#[test]
fn unconnected_pads_dont_share_a_net() {
    let copper = format!(
        "{PLAIN}\n%TO.P,U1,2*%\n%TO.N,N/C*%\nX5000000Y5000000D03*\n%TO.P,U1,3*%\nX7000000Y5000000D03*\n\
         %TO.P,U1,4*%\n%TO.N,A*%\nX7000000Y7000000D03*"
    );
    let board = board(&copper, SQUARE, "T1C0.3");
    let of_pin = |pin: &str| {
        let pad = board.layers[0].features.iter().find(|f| f.pin.as_deref() == Some(pin));
        pad.and_then(|pad| pad.net.as_deref())
    };
    let nets = ["2", "3", "4"].map(of_pin);
    assert_eq!(nets, [Some("unconnected-(U1-Pad2)"), Some("unconnected-(U1-Pad3)"), Some("A")]);

    // As on an inner layer, where the pin is missing
    let gerber = |body: &str| format!("%FSLAX46Y46*%\n%MOMM*%\n{PLAIN}\n{body}\nM02*\n");
    let files = [
        ("a-F_Cu.gbr", gerber("%TO.P,J1,1*%\n%TO.N,N/C*%\nX5000000Y5000000D03*")),
        ("a-B_Cu.gbr", gerber("%TO.N,N/C*%\n%TO.C,J1*%\nX5000000Y5000000D03*")),
        ("a.drl", "M48\nMETRIC\nT1C0.3\n%\nT1\nX5.0Y5.0\nM30\n".to_owned()),
    ];
    let files = files.each_ref().map(|(name, text)| (*name, &**text));
    let board = load_gerber_bundle(&files, None, BadFiles::Reject).unwrap();
    for layer in &board.layers {
        let pad = layer.features.iter().find(|f| f.refdes.as_deref() == Some("J1")).unwrap();
        assert_eq!(pad.net.as_deref(), Some("unconnected-(J1-Pad1)"), "{}", layer.name);
    }
}

/// The header is KiCad's.
#[test]
fn a_backdrill_file_gives_a_warning() {
    let header = "; #@! TF.FileFunction,NonPlated,1,2,Blind\n; #@! TA.AperFunction,NonPlated,BackDrill\nT1C0.6";
    let board = board(PLAIN, SQUARE, &format!("{header}\n%\nT1\nX1.0Y0.0"));
    let [warning] = board.import_warnings.as_slice() else { panic!("{:?}", board.import_warnings) };
    assert!(warning.starts_with("a.drl: backdrills are read as holes of their own"), "{warning}");
}
