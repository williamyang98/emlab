//! Files that are not a board, or are damaged, give an error that names the file and never panic.

use std::path::PathBuf;

use pcb_import::{
    BadFiles, CopperShape, MissingPart, PcbBoard, PickedFile, load_board_files,
    triangulate::triangulate_ring,
};

type Files = Vec<(String, Vec<u8>)>;

fn fixture() -> Files {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/boards/via_2_layer_differential/output");
    let mut files: Files = std::fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (entry.file_name().into_string().unwrap(), std::fs::read(entry.path()).unwrap())
        })
        .collect();
    files.sort();
    files
}

/// The index of the fixture file whose name ends in `suffix`.
fn index_of(files: &Files, suffix: &str) -> usize {
    files
        .iter()
        .position(|(name, _)| name.ends_with(suffix))
        .unwrap_or_else(|| panic!("no fixture file ends in {suffix}"))
}

fn gerber(body: &str) -> Files {
    let text = format!("%FSLAX46Y46*%\n%MOMM*%\n%ADD10C,0.2*%\nD10*\n{body}\nM02*\n");
    vec![("a-F_Cu.gbr".into(), text.into_bytes())]
}

fn drill(body: &str) -> Files {
    let mut files = gerber("X0Y0D02*\nX1000000Y0D01*");
    files.push(("a-PTH.drl".into(), format!("M48\nMETRIC\n{body}\nM30\n").into_bytes()));
    files
}

fn load(files: &Files, bad_files: BadFiles) -> Result<PcbBoard, pcb_import::PcbImportError> {
    let picked: Vec<PickedFile> =
        files.iter().map(|(name, bytes)| (name.clone(), Ok(bytes.clone()))).collect();
    load_board_files(&picked, None, bad_files)
}

fn error(files: &Files) -> String {
    load(files, BadFiles::Reject).expect_err("expected an error").to_string()
}

#[test]
fn unreadable_values_are_errors_that_name_the_file() {
    for (files, file, reason) in [
        (gerber("X10é5Y0D01*"), "a-F_Cu.gbr", "unexpected character 'é'"),
        (gerber("X1.2.3Y0D01*"), "a-F_Cu.gbr", "unreadable number '1.2.3'"),
        (gerber("X99999999999999999999Y0D01*"), "a-F_Cu.gbr", "too large"),
        (gerber("%FSLAX.5Y45*%"), "a-F_Cu.gbr", "coordinate format"),
        (gerber("%FSLAX4*%"), "a-F_Cu.gbr", "coordinate format"),
        (gerber("%AMDot*1,1,$1,0,0*%\n%ADD11Dot,-0.1*%"), "a-F_Cu.gbr", "negative size"),
        (gerber("%AMDot*1,1,$1,0,0*%\n%ADD11Dot,1e9*%"), "a-F_Cu.gbr", "size too large"),
        (gerber("%ADD11C,-1*%"), "a-F_Cu.gbr", "negative size"),
        (gerber("%ADD11C,abc*%"), "a-F_Cu.gbr", "unreadable number"),
        (gerber("%ADD11P,1X1e12*%"), "a-F_Cu.gbr", "number of corners"),
        (drill("T1C0.3\n%\nT1\nX1é0Y0"), "a-PTH.drl", "unexpected character 'é'"),
        (drill("T1C0.3\n%\nT1\nX1-0Y0"), "a-PTH.drl", "unreadable number '1-0'"),
        (drill("T1C0\n%\nT1\nX1Y0"), "a-PTH.drl", "T1 has no valid diameter"),
    ] {
        let message = error(&files);
        assert!(
            message.starts_with(&format!("{file}: ")) && message.contains(reason),
            "expected '{file}: ...{reason}...', got '{message}'"
        );
    }
}

#[test]
fn a_manifest_with_a_negative_corner_radius_is_an_error() {
    let json = PcbBoard::demo_4layer_differential().to_json().unwrap();
    let mut board: PcbBoard = serde_json::from_str(&json).unwrap();
    board.layers[0].features[0].shape = CopperShape::RoundedRect {
        center: [0.0; 2],
        width_m: 1e-3,
        height_m: 1e-3,
        corner_radius_m: -1e-4,
        rotation_rad: 0.0,
    };
    let message = error(&vec![("board.json".into(), board.to_json().unwrap().into_bytes())]);
    assert!(message.starts_with("board.json: ") && message.contains("negative"), "{message}");
}

#[test]
fn other_files_are_skipped_and_listed() {
    let mut files = fixture();
    let expected = load(&files, BadFiles::Reject).unwrap();
    files.insert(0, ("report.txt".into(), "Rotated 90° for the café".into()));
    files.push(("board.png".into(), vec![0x89, b'P', b'N', b'G', 0, 0xff]));
    let board = load(&files, BadFiles::Reject).unwrap();
    assert_eq!(board.layers, expected.layers);
    assert_eq!(board.drills, expected.drills);
    let skipped: Vec<&str> = board
        .source_files
        .iter()
        .filter(|f| f.role.starts_with("Skipped"))
        .map(|f| f.filename.as_str())
        .collect();
    assert!(skipped.contains(&"report.txt") && skipped.contains(&"board.png"), "{skipped:?}");
}

/// A folder on Linux lists its files in any order.
#[test]
fn the_order_of_the_files_does_not_matter() {
    let mut files = fixture();
    let expected = load(&files, BadFiles::Reject).unwrap();
    files.reverse();
    assert!(load(&files, BadFiles::Reject).unwrap() == expected);
}

#[test]
fn files_that_are_no_board_give_an_error() {
    let text = "Rotated 90° for the café".as_bytes().to_vec();
    let one = |name: &str| vec![(name.to_owned(), text.clone())];
    assert_eq!(error(&one("report.txt")), "report.txt: this is not a KiCad board, or a Gerber, drill or job file");
    assert_eq!(error(&one("a-F_Cu.gbr")), "a-F_Cu.gbr: this is not a Gerber file");
    assert_eq!(error(&one("a.drl")), "a.drl: this is not a drill file");
    assert!(error(&one("a.gbrjob")).starts_with("a.gbrjob: "));
    assert!(error(&one("a.json")).starts_with("a.json: "));
    assert!(error(&[one("a.txt"), one("b.txt")].concat()).contains("none of the files"));
}

#[test]
fn comments_in_an_older_encoding_still_load() {
    let mut files = gerber("X0Y0D02*\nX1000000Y0D01*");
    // `°` in Latin-1, which is not valid UTF-8
    files[0].1.splice(0..0, *b"G04 rotated 90\xb0*\n");
    assert_eq!(load(&files, BadFiles::Reject).unwrap().layers.len(), 1);
}

/// Four copper layers with one trace each, an outline, a drill file and a job file.
fn four_layers() -> Files {
    let copper = |name: &str| (name.to_owned(), gerber("X0Y0D02*\nX1000000Y0D01*")[0].1.clone());
    let row = |ty: &str| format!(r#"{{"Type": "{ty}", "Thickness": 0.1}}"#);
    let stackup = ["Copper", "Dielectric", "Copper", "Dielectric", "Copper", "Dielectric", "Copper"];
    let listed = [("F_Cu", 1), ("In1_Cu", 2), ("In2_Cu", 3), ("B_Cu", 4)]
        .map(|(n, l)| format!(r#"{{"Path": "a-{n}.gbr", "FileFunction": "Copper,L{l}"}}"#));
    let job = format!(
        r#"{{"FilesAttributes": [{}], "MaterialStackup": [{}]}}"#,
        listed.join(","),
        stackup.map(row).join(",")
    );
    let outline = "X0Y0D02*\nX9000000Y0D01*\nX9000000Y9000000D01*\nX0Y0D01*";
    let mut files = vec![
        copper("a-F_Cu.gbr"),
        copper("a-In1_Cu.gbr"),
        copper("a-In2_Cu.gbr"),
        copper("a-B_Cu.gbr"),
        ("a-Edge_Cuts.gbr".into(), gerber(outline)[0].1.clone()),
        ("a-job.gbrjob".into(), job.into_bytes()),
    ];
    files.push(drill("T1C0.3\n%\nT1\nX1.0Y0.0").remove(1));
    files
}

#[test]
fn one_bad_file_leaves_the_rest_of_the_board() {
    let whole = load(&four_layers(), BadFiles::LeaveOut).unwrap();
    assert_eq!(whole.import_problems, []);
    let copper_rows: Vec<usize> = whole.layers.iter().map(|l| l.stackup_row).collect();
    assert_eq!(copper_rows, [0, 2, 4, 6]);

    for (suffix, missing) in [
        ("-In1_Cu.gbr", MissingPart::CopperLayer { stackup_row: 2 }),
        ("-B_Cu.gbr", MissingPart::CopperLayer { stackup_row: 6 }),
        ("-Edge_Cuts.gbr", MissingPart::Outline),
        ("-PTH.drl", MissingPart::Drills),
        (".gbrjob", MissingPart::Stackup),
    ] {
        let mut files = four_layers();
        let bad = index_of(&files, suffix);
        files[bad].1 = "é".into();
        assert!(load(&files, BadFiles::Reject).is_err());
        let board = load(&files, BadFiles::LeaveOut).unwrap();

        let [problem] = board.import_problems.as_slice() else {
            panic!("{suffix}: {:?}", board.import_problems);
        };
        assert_eq!(problem.file.as_deref(), Some(files[bad].0.as_str()));
        assert_eq!(problem.missing, missing);
        // The other layers stay on their stackup rows
        let rows: Vec<usize> = board.layers.iter().map(|l| l.stackup_row).collect();
        assert_eq!(rows, copper_rows, "{suffix}");
        for (layer, original) in board.layers.iter().zip(&whole.layers) {
            let is_missing = missing == MissingPart::CopperLayer { stackup_row: layer.stackup_row };
            assert_eq!(layer.features.len(), if is_missing { 0 } else { original.features.len() });
        }
        assert_eq!(board.outline.is_empty(), missing == MissingPart::Outline);
        assert_eq!(board.drills.is_empty(), missing == MissingPart::Drills);
        let is_guess = board.stackup.total_thickness_m() != whole.stackup.total_thickness_m();
        assert_eq!(is_guess, missing == MissingPart::Stackup);
    }
}

#[test]
fn a_layer_that_was_not_picked_keeps_its_place() {
    let mut files = four_layers();
    files.remove(index_of(&files, "-In1_Cu.gbr"));
    let board = load(&files, BadFiles::LeaveOut).unwrap();
    let [problem] = board.import_problems.as_slice() else {
        panic!("{:?}", board.import_problems);
    };
    assert_eq!(problem.file.as_deref(), Some("a-in1_cu.gbr"));
    assert_eq!(problem.missing, MissingPart::CopperLayer { stackup_row: 2 });
    assert_eq!(board.layers.len(), 4);
}

#[test]
fn every_problem_is_listed() {
    let mut files = four_layers();
    for suffix in ["-In1_Cu.gbr", "-PTH.drl", ".gbrjob"] {
        let bad = index_of(&files, suffix);
        files[bad].1 = "é".into();
    }
    assert_eq!(load(&files, BadFiles::LeaveOut).unwrap().import_problems.len(), 3);
}

#[test]
fn a_board_without_readable_copper_is_an_error() {
    let mut files = four_layers();
    for (_, bytes) in &mut files[..4] {
        *bytes = "é".into();
    }
    let message = load(&files, BadFiles::LeaveOut).unwrap_err().to_string();
    assert_eq!(message, "a-B_Cu.gbr: this is not a Gerber file");
}

#[test]
fn a_file_that_cannot_be_opened_is_a_problem() {
    let mut picked: Vec<PickedFile> =
        four_layers().into_iter().map(|(name, bytes)| (name, Ok(bytes))).collect();
    picked[1].1 = Err("access denied".into());
    let board = load_board_files(&picked, None, BadFiles::LeaveOut).unwrap();
    assert_eq!(board.import_problems[0].to_string(), "a-In1_Cu.gbr: can't be opened: access denied");
}

#[test]
fn a_stackup_without_a_job_file_is_marked_as_a_guess() {
    let mut files = four_layers();
    files.remove(index_of(&files, ".gbrjob"));
    let board = load(&files, BadFiles::Reject).unwrap();
    assert_eq!(board.import_problems[0].missing, MissingPart::Stackup);
}

/// Loads copies of the fixture with one file cut off, or with a few bytes changed. Whether each loads
/// doesn't matter, only that none panics.
#[test]
fn damaged_copies_of_a_board_never_panic() {
    let files = fixture();
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut random = move |n: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % n as u64) as usize
    };
    const BYTES: &[u8] = b"XYIJDGMTC%*,.+-0123456789\xc3\xa9\n \0";
    for suffix in ["-F_Cu.gbr", "-Edge_Cuts.gbr", "-PTH.drl", ".gbrjob"] {
        let target = index_of(&files, suffix);
        // Next to one small copper layer, so that every copy loads quickly
        let mut copy = gerber("X0Y0D02*\nX1000000Y0D01*");
        copy.push(files[target].clone());
        let original = files[target].1.clone();
        for round in 0..3000 {
            let mut bytes = original.clone();
            if round % 3 == 0 {
                bytes.truncate(random(original.len()));
            } else {
                for _ in 0..=random(4) {
                    // Half of the changes near the start, where the formats and sizes are
                    let range = if random(2) == 0 { original.len().min(1500) } else { original.len() };
                    bytes[random(range)] = BYTES[random(BYTES.len())];
                }
            }
            copy[1].1 = bytes;
            // The page triangulates a board as soon as it is loaded
            for layer in load(&copy, BadFiles::LeaveOut).into_iter().flat_map(|board| board.layers) {
                for feature in layer.features {
                    if let CopperShape::Polygon { outer, .. } = feature.shape {
                        triangulate_ring(&outer);
                    }
                }
            }
        }
    }
}
