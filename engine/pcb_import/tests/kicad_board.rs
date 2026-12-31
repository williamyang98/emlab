//! KiCad boards, compared with KiCad's own Gerber files of the same board, and small ones made here.

use std::path::{Path, PathBuf};

use pcb_import::{
    BadFiles, CopperFeature, CopperShape, DrillHole, FeatureRole, MissingPart, PcbBoard, geometry::sample_layer_point, load_board_dir,
    load_board_files, load_gerber_dir, load_kicad_pcb,
};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/via_2_layer_differential")
}

const STACKUP: &str = r#"(setup (stackup
    (layer "F.SilkS" (type "Top Silk Screen"))
    (layer "F.Mask" (type "Top Solder Mask") (thickness 0.015) (epsilon_r 3.8))
    (layer "F.Cu" (type "copper") (thickness 0.05))
    (layer "dielectric 1" (type "prepreg") (thickness 0.1) (material "A") (epsilon_r 4.1) (loss_tangent 0.02)
        addsublayer (thickness 0.2) (material "B") (epsilon_r 3.9) (loss_tangent 0.004))
    (layer "In1.Cu" (type "copper") (thickness 0.0175))
    (layer "dielectric 2" (type "core") (thickness 0.8) (material "FR4") (epsilon_r 4.6) (loss_tangent 0))
    (layer "In2.Cu" (type "copper") (thickness 0.0175))
    (layer "dielectric 3" (type "prepreg") (thickness 0.1) (material "A") (epsilon_r 4.1))
    (layer "B.Cu" (type "copper") (thickness 0.05))
    (layer "B.Mask" (type "Bottom Solder Mask") (thickness 0))))"#;

/// The text of a board with four copper layers, a square outline of 20 mm and these items.
fn text(setup: &str, items: &str) -> String {
    format!(
        r#"(kicad_pcb (version 20241229) (generator "test") (general (thickness 1.6))
        (layers (0 "F.Cu" signal) (4 "In1.Cu" signal) (6 "In2.Cu" signal) (2 "B.Cu" signal) (25 "Edge.Cuts" user))
        {setup} (net 0 "") (net 1 "A") (net 2 "Net{{slash}}B")
        (gr_rect (start 0 0) (end 20 20) (stroke (width 0.1) (type default)) (fill no) (layer "Edge.Cuts"))
        {items})"#
    )
}

fn load(items: &str) -> PcbBoard {
    load_kicad_pcb("a.kicad_pcb", &text(STACKUP, items), None, BadFiles::Reject).unwrap()
}

fn error(text: &str) -> String {
    load_kicad_pcb("a.kicad_pcb", text, None, BadFiles::LeaveOut).unwrap_err().to_string()
}

/// The names of the copper layers with copper at this place, in KiCad's coordinates in mm.
fn copper_at(board: &PcbBoard, [x, y]: [f64; 2]) -> Vec<&str> {
    let has_copper = |features| sample_layer_point(features, [x * 1e-3, -y * 1e-3]).is_some();
    board.layers.iter().filter(|l| has_copper(&l.features)).map(|l| &*l.name).collect()
}

fn is_near(a: [f64; 2], b_mm: [f64; 2]) -> bool {
    (a[0] - b_mm[0] * 1e-3).hypot(a[1] - b_mm[1] * 1e-3) < 1e-9
}

#[test]
fn a_board_is_the_same_as_its_gerber_files() {
    let kicad = load_board_dir(&fixture(), None, BadFiles::Reject).unwrap();
    let gerber = load_gerber_dir(&fixture().join("output"), None, BadFiles::Reject).unwrap();
    assert!(kicad.import_problems.is_empty() && kicad.import_warnings.is_empty());
    assert_eq!(kicad.name, gerber.name);
    assert_eq!(kicad.net_names(), gerber.net_names());

    let rows = |b: &PcbBoard| -> Vec<_> {
        let layers = b.stackup.layers.iter();
        layers.map(|l| ((l.thickness_m * 1e9).round(), l.epsilon_r(), l.loss_tangent(), l.copper_content())).collect()
    };
    assert_eq!(rows(&kicad), rows(&gerber));
    assert!(gerber.stackup.layers.iter().any(|l| l.loss_tangent() == Some(0.02)));

    assert_eq!(kicad.drills.len(), gerber.drills.len());
    for hole in &gerber.drills {
        let is_same = |d: &DrillHole| {
            (d.center[0] - hole.center[0]).hypot(d.center[1] - hole.center[1]) < 1e-6
                && (d.drill_diameter_m - hole.drill_diameter_m).abs() < 1e-6
                && (d.plated, &d.net, d.start_layer, d.end_layer)
                    == (hole.plated, &hole.net, hole.start_layer, hole.end_layer)
        };
        assert!(kicad.drills.iter().any(is_same), "{hole:?}");
    }

    let ((min, max), other) = (kicad.bounds_m().unwrap(), gerber.bounds_m().unwrap());
    assert!((0..2).all(|k| (min[k] - other.0[k]).abs() < 1e-6 && (max[k] - other.1[k]).abs() < 1e-6));
    const STEPS: usize = 150;
    for (a, b) in kicad.layers.iter().zip(&gerber.layers) {
        let mut on_copper = 0;
        for i in 0..STEPS * STEPS {
            let at = [i % STEPS, i / STEPS];
            let p = [0, 1].map(|k| min[k] + (max[k] - min[k]) * (at[k] as f64 + 0.37) / STEPS as f64);
            let [x, y] = [a, b].map(|l| sample_layer_point(&l.features, p).map(|(net, _)| net));
            assert_eq!(x, y, "{} at {p:?}", a.name);
            on_copper += usize::from(x.is_some());
        }
        assert!(on_copper > STEPS * STEPS / 4, "{on_copper}");
    }
}

#[test]
fn a_kicad_board_is_used_before_other_files_but_not_two() {
    let file = |name: &str| (name.to_owned(), Ok(text(STACKUP, "").into_bytes()));
    let gerber = ("a-F_Cu.gbr".to_owned(), Ok(b"%FSLAX46Y46*%".to_vec()));
    let board = load_board_files(&[gerber, file("a.kicad_pcb")], None, BadFiles::Reject).unwrap();
    let files: Vec<_> = board.source_files.iter().map(|f| (&*f.filename, &*f.role)).collect();
    let expected = [
        ("a.kicad_pcb", "KiCad Board (version 20241229)"),
        ("a-F_Cu.gbr", "Skipped, as there is a KiCad board"),
    ];
    assert_eq!(files, expected);

    let two = load_board_files(&[file("a.kicad_pcb"), file("b.kicad_pcb")], None, BadFiles::LeaveOut);
    assert!(two.unwrap_err().to_string().contains("a.kicad_pcb and b.kicad_pcb: open one of them"));
}

#[test]
fn the_stackup_has_every_sheet_and_its_dielectric_constant() {
    let board = load("");
    let rows: Vec<_> =
        board.stackup.layers.iter().map(|l| ((l.thickness_m * 1e7).round() / 10.0, l.epsilon_r())).collect();
    let copper = [50.0, 17.5].map(|um| (um, None));
    let expected = [
        (15.0, Some(3.8)),
        copper[0],
        (100.0, Some(4.1)),
        (200.0, Some(3.9)),
        copper[1],
        (800.0, Some(4.6)),
        copper[1],
        (100.0, Some(4.1)),
        copper[0],
    ];
    assert_eq!(rows, expected);
    let losses: Vec<_> = board.stackup.layers.iter().filter_map(|l| l.loss_tangent()).collect();
    assert_eq!(losses, [0.02, 0.004]);
    assert_eq!(PcbBoard::from_json(&board.to_json().unwrap()).unwrap().stackup, board.stackup);
    let negative = text(&STACKUP.replace("(loss_tangent 0.02)", "(loss_tangent -1)"), "");
    assert!(error(&negative).contains("loss tangent"), "{}", error(&negative));
    assert_eq!(board.layers.iter().map(|l| l.stackup_row).collect::<Vec<_>>(), [1, 4, 6, 8]);
}

#[test]
fn a_board_without_a_stackup_gets_a_guess_of_its_thickness() {
    let board = load_kicad_pcb("a.kicad_pcb", &text("", ""), None, BadFiles::Reject).unwrap();
    assert_eq!(board.import_problems.iter().map(|p| p.missing).collect::<Vec<_>>(), [MissingPart::Stackup]);
    let thickness_m: f64 = board.stackup.layers.iter().map(|l| l.thickness_m).sum();
    assert!((thickness_m - 1.6e-3).abs() < 1e-9, "{thickness_m}");
}

#[test]
fn pads_turn_with_their_part_and_have_slots() {
    // KiCad turns counter-clockwise, and gives a pad its angle with that of the part
    let board = load(
        r#"(footprint "x" (layer "F.Cu") (at 10 10 90) (property "Reference" "U1" (at 0 0))
            (pad "7" smd rect (at 2 0 90) (size 1 0.4) (layers "F.Cu" "F.Mask") (net 2 "Net{slash}B"))
            (pad "8" thru_hole oval (at 0 3 90) (size 2 1) (drill oval 1.5 0.5) (layers "*.Cu") (net 1 "A"))
            (pad "" np_thru_hole circle (at -4 0) (size 1 1) (drill 1) (layers "*.Cu" "*.Mask")))"#,
    );
    let [pad, slot] = board.layers[0].features.as_slice() else { panic!("{:?}", board.layers[0].features) };
    let CopperShape::RoundedRect { center, width_m, height_m, rotation_rad, .. } = pad.shape else { panic!("{pad:?}") };
    assert!(is_near(center, [10.0, -8.0]), "{center:?}");
    assert!((width_m, height_m) == (1e-3, 0.4e-3) && (rotation_rad.to_degrees() - 90.0).abs() < 1e-9);
    let names = |f: &CopperFeature| [&f.net, &f.refdes, &f.pin].map(|n| n.clone().unwrap());
    assert_eq!(names(pad), ["Net/B", "U1", "7"]);
    assert_eq!(names(slot), ["A", "U1", "8"]);
    assert_eq!(copper_at(&board, [13.0, 9.2]).len(), 4);

    let [slot, hole] = board.drills.as_slice() else { panic!("{:?}", board.drills) };
    assert!(is_near(slot.center, [13.0, -10.0]) && slot.plated && (slot.drill_diameter_m - 0.5e-3).abs() < 1e-12);
    let half = slot.slot_half_m.unwrap();
    assert!(half[0].abs() < 1e-9 && (half[1].abs() - 0.5e-3).abs() < 1e-9, "{half:?}");
    assert!(is_near(hole.center, [10.0, -14.0]) && !hole.plated && hole.slot_half_m.is_none());
}

#[test]
fn arcs_bend_to_their_middle() {
    let board = load(
        r#"(arc (start 5 5) (mid 7 3) (end 9 5) (width 0.2) (layer "F.Cu") (net 1))
        (arc (start 5 15) (mid 7 17) (end 9 15) (width 0.2) (layer "F.Cu") (net 1))
        (segment (start 1 1) (end 2 1) (width 0.2) (layer "In2.Cu") (net 1))"#,
    );
    for (point, layers) in [
        ([7.0, 3.0], vec!["F.Cu"]),
        ([7.0, 7.0], vec![]),
        ([7.0, 17.0], vec!["F.Cu"]),
        ([7.0, 13.0], vec![]),
        ([1.5, 1.0], vec!["In2.Cu"]),
    ] {
        assert_eq!(copper_at(&board, point), layers, "{point:?}");
    }
}

#[test]
fn vias_have_their_layers_and_pads() {
    let board = load(
        r#"(via blind (at 2 2) (size 0.6) (drill 0.3) (layers "F.Cu" "In1.Cu") (net 1))
        (via (at 4 2) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (remove_unused_layers yes) (keep_end_layers yes) (net 1))
        (segment (start 4 2) (end 5 2) (width 0.2) (layer "In2.Cu") (net 1))
        (via (at 6 2) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1)
            (padstack (mode front_inner_back) (layer "Inner" (size 0.4)) (layer "B.Cu" (size 1))))"#,
    );
    let top = &board.stackup.layers;
    let spans: Vec<_> =
        board.drills.iter().map(|d| (&*top[d.start_layer].name, &*top[d.end_layer].name)).collect();
    assert_eq!(spans, [("F.Cu", "In1.Cu"), ("F.Cu", "B.Cu"), ("F.Cu", "B.Cu")]);
    assert_eq!(copper_at(&board, [2.0, 2.0]), ["F.Cu", "In1.Cu"]);
    // In1 has no pad, as nothing connects there
    assert_eq!(copper_at(&board, [4.0, 2.2]), ["F.Cu", "In2.Cu", "B.Cu"]);
    assert_eq!(copper_at(&board, [6.0, 2.25]), ["F.Cu", "B.Cu"]);
    assert_eq!(copper_at(&board, [6.0, 2.45]), ["B.Cu"]);
}

#[test]
fn rings_inside_the_outline_are_cut_out() {
    let edge = r#"(stroke (width 0.1) (type default)) (fill no) (layer "Edge.Cuts")"#;
    // The hole of a part that is turned has its place on the board
    let board = load(&format!(
        r#"(gr_circle (center 5 5) (end 7 5) {edge})
        (footprint "slot" (layer "F.Cu") (at 14 10 90) (fp_rect (start -2 -1) (end 2 1) {edge}))"#
    ));
    assert!(board.import_warnings.is_empty(), "{:?}", board.import_warnings);
    let mut bounds: Vec<_> = board
        .cutouts
        .iter()
        .map(|ring| {
            let (min, max) = CopperShape::Polygon { outer: ring.clone(), holes: Vec::new() }.aabb();
            [min[0], -max[1], max[0], -min[1]].map(|v| (v * 1e5).round() / 100.0)
        })
        .collect();
    bounds.sort_by(|a, b| a[0].total_cmp(&b[0]));
    assert_eq!(bounds, [[3.0, 3.0, 7.0, 7.0], [13.0, 8.0, 15.0, 12.0]]);
}

#[test]
fn a_backdrilled_barrel_ends_before_the_layers_that_are_cut() {
    // Written by KiCad 10.0.9, which counts In2 and In1 as cut here
    let via = |drills: &str| {
        let via = format!(r#"(via (at 2 2) (size 0.5) (drill 0.3) {drills} (layers "F.Cu" "B.Cu") (net 1))"#);
        let board = load(&via);
        let hole = &board.drills[0];
        let name = |row: usize| board.stackup.layers[row].name.clone();
        (name(hole.start_layer), name(hole.end_layer), hole.backdrill_to_layer.map(name))
    };
    let bottom = r#"(tertiary_drill (size 0.5) (layers "B.Cu" "In2.Cu"))"#;
    let top = r#"(backdrill (size 0.6) (layers "F.Cu" "In1.Cu"))"#;
    let expect = |start: &str, stop: Option<&str>| (start.to_owned(), "B.Cu".to_owned(), stop.map(str::to_owned));
    assert_eq!(via(""), expect("F.Cu", None));
    assert_eq!(via(bottom), expect("F.Cu", Some("In1.Cu")));
    assert_eq!(via(top), expect("F.Cu", Some("In2.Cu")));
}

/// As in the Gerber files that KiCad makes of them. Ground needs no way, so its teardrops are a part of the pour.
#[test]
fn a_teardrop_is_a_part_of_its_trace() {
    let zone = |net: &str, attr: &str| {
        let points = "(pts (xy 1 1) (xy 2 1) (xy 1.5 2))";
        format!(
            r#"(zone (net "{net}") (layer "F.Cu") (hatch none 0.1) {attr} (connect_pads yes (clearance 0)) (min_thickness 0.0254)
            (fill yes) (polygon {points}) (filled_polygon (layer "F.Cu") {points}))"#
        )
    };
    let teardrop = "(attr (teardrop (type padvia)))";
    let board = load(&[zone("A", teardrop), zone("GND", teardrop), zone("A", "")].concat());
    let roles: Vec<FeatureRole> = board.layers[0].features.iter().map(|feat| feat.role).collect();
    assert_eq!(roles, [FeatureRole::Trace, FeatureRole::Pour, FeatureRole::Pour]);
}

#[test]
fn what_is_missing_is_listed() {
    let zone = |fill: &str| {
        format!(
            r#"(zone (net 1) (net_name "A") (layer "F.Cu") (hatch edge 0.5) (connect_pads (clearance 0.5))
            (min_thickness 0.25) (fill {fill} (thermal_gap 0.5)) (polygon (pts (xy 1 1) (xy 5 1) (xy 5 5))))"#
        )
    };
    let items = format!(
        r#"{} {} (via (at 9 9) (size 0.5) (drill 0.00001) (layers "F.Cu" "B.Cu") (net 1))
        (gr_text "x" (at 3 3) (layer "F.Cu") (effects (font (size 1 1))))"#,
        zone(""),
        zone("yes")
    );
    let board = load_kicad_pcb("a.kicad_pcb", &text(STACKUP, &items), None, BadFiles::LeaveOut).unwrap();
    let problems: Vec<String> = board.import_problems.iter().map(|p| p.to_string()).collect();
    let expected = [
        "a.kicad_pcb: holes without a valid diameter are left out: 1",
        "a.kicad_pcb: zones that are not filled: 1",
    ];
    assert_eq!(problems, expected);
    assert!(board.import_problems.iter().all(|p| p.affects_results()));
    assert_eq!(board.import_warnings, ["a.kicad_pcb: text on copper layers is left out: 1"]);
    let strict = load_kicad_pcb("a.kicad_pcb", &text(STACKUP, &items), None, BadFiles::Reject);
    assert!(strict.unwrap_err().to_string().contains("without a valid diameter"));
}

#[test]
fn drawings_on_copper_are_copper() {
    let board = load(
        r#"(gr_poly (pts (xy 1 1) (xy 5 1) (xy 5 5) (xy 1 5)) (stroke (width 0.2) (type solid)) (fill yes) (layer "F.Cu"))
        (gr_circle (center 10 10) (end 12 10) (stroke (width 0.2) (type solid)) (fill no) (layer "B.Cu"))"#,
    );
    assert_eq!(copper_at(&board, [3.0, 3.0]), ["F.Cu"]);
    assert_eq!(copper_at(&board, [0.95, 3.0]), ["F.Cu"]);
    assert_eq!(copper_at(&board, [10.0, 10.0]), Vec::<&str>::new());
    assert_eq!(copper_at(&board, [10.0, 12.0]), ["B.Cu"]);
    assert!(board.layers[0].features.iter().any(|f| f.role == FeatureRole::Pour));
}

#[test]
fn damaged_boards_give_an_error_and_never_panic() {
    for (text, reason) in [
        ("", "this is not a KiCad board"),
        ("(kicad_sch (version 1))", "this is not a KiCad board"),
        ("(kicad_pcb (version 20241229)", "can't be read"),
        ("(kicad_pcb (version 20241229))", "no copper layers"),
        (&"(kicad_pcb ".repeat(100_000), "too many lists"),
        (&text(STACKUP, r#"(segment (start 0 0) (end 99999999 0) (width 0.2) (layer "F.Cu") (net 1))"#), "too large"),
        (&text(STACKUP, r#"(segment (start 0 0) (end 9 0) (width -1) (layer "F.Cu") (net 1))"#), "negative"),
    ] {
        let message = error(text);
        assert!(message.starts_with("a.kicad_pcb: ") && message.contains(reason), "expected {reason}, got {message}");
    }

    let whole = std::fs::read(fixture().join("via_2_layer_differential.kicad_pcb")).unwrap();
    // A fixed sequence of numbers, so that a failure happens again
    let mut state = 0x2545_f491_4f6c_dd1d_u64;
    let mut next = |below: usize| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % below as u64) as usize
    };
    for round in 0..300 {
        let mut bytes = whole.clone();
        for _ in 0..1 + next(8) {
            let at = next(bytes.len());
            match round % 4 {
                0 => bytes[at] = b"0-9().\" e\n"[next(10)],
                1 => drop(bytes.drain(at..(at + 1 + next(200)).min(whole.len() / 2).max(at))),
                2 => bytes.splice(at..at, b"99999999999999999999".iter().copied()).for_each(drop),
                _ => bytes.truncate(at.max(1)),
            }
        }
        let _ = load_kicad_pcb("a.kicad_pcb", &String::from_utf8_lossy(&bytes), None, BadFiles::LeaveOut);
    }
}
