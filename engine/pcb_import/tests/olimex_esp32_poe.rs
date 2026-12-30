//! A real board with branches, through-hole pins, and vias far from ground: see the fixture's README.
//! What is expected comes from its KiCad file.

use std::{fs, path::PathBuf};

use pcb_import::{
    BadFiles, CopperShape, PcbBoard, load_gerber_dir,
    triangulate::{polygon_signed_area, triangulate_polygon},
};

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2")
}

fn board() -> PcbBoard {
    load_gerber_dir(&fixture().join("gerbers"), None, BadFiles::Reject).unwrap()
}

/// Olimex's files are used read-only. The hash is FNV-1a over their names and contents.
#[test]
fn the_files_are_as_published() {
    let mut files: Vec<PathBuf> =
        fs::read_dir(fixture().join("gerbers")).unwrap().map(|entry| entry.unwrap().path()).collect();
    files.retain(|file| file.extension().is_some_and(|ext| ext == "gbr" || ext == "drl"));
    files.sort();
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for file in &files {
        let name = file.file_name().unwrap().to_str().unwrap();
        for byte in name.bytes().chain(fs::read(file).unwrap()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }
    assert_eq!((files.len(), hash), (9, 0x782d_c108_b8df_a468), "{hash:#x}");
}

/// R26 is turned by 45°, and is 0.50 × 0.55 mm in the KiCad file.
#[test]
fn a_turned_part_has_turned_pads() {
    let board = board();
    let pads = board.layers.iter().flat_map(|l| &l.features).filter(|f| f.refdes.as_deref() == Some("R26"));
    let shapes: Vec<_> = pads.map(|pad| &pad.shape).collect();
    assert_eq!(shapes.len(), 2);
    for shape in shapes {
        let &CopperShape::RoundedRect { width_m, height_m, rotation_rad, .. } = shape else { panic!("{shape:?}") };
        let sides = [width_m.min(height_m), width_m.max(height_m)].map(|v| (v * 1e6).round());
        assert_eq!((sides, rotation_rad.to_degrees().abs().round()), ([500.0, 550.0], 45.0));
    }
}

/// The planes are one ring each, where cuts of no width go to every hole. Triangles that cover a hole make them larger.
#[test]
fn every_pour_is_filled_up_to_its_holes() {
    let mut most_corners = 0;
    for layer in &board().layers {
        for feature in &layer.features {
            let CopperShape::Polygon { outer, holes } = &feature.shape else { continue };
            let (corners, triangles) = triangulate_polygon(outer, holes);
            let filled: f64 = triangles.iter().map(|t| polygon_signed_area(&t.map(|i| corners[i])).abs()).sum();
            let holes: f64 = holes.iter().map(|hole| polygon_signed_area(hole).abs()).sum();
            let area = polygon_signed_area(outer).abs() - holes;
            assert!((filled / area - 1.0).abs() < 1e-5, "{}, {} corners: {filled} {area}", layer.name, outer.len());
            most_corners = most_corners.max(outer.len());
        }
    }
    assert!(most_corners > 5000);
}
