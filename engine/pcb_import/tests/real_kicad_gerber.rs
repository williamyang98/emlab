//! A real Gerber, drill and `.gbrjob` export of KiCad 10.0.9.

use std::path::PathBuf;

use pcb_import::{
    BadFiles, CopperShape, load_gerber_dir,
    triangulate::{polygon_signed_area, triangulate_ring},
};

#[test]
fn triangulates_real_kicad_keyhole_ground_pours_with_exact_area() {
    let fixture_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../data/boards/via_2_layer_differential/output");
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
