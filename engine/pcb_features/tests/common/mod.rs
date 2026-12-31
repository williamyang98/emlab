//! Boards for the tests of each level, and the comparison with what was saved of them.
#![allow(dead_code, reason = "each test file uses some of it")]

use std::{
    fs,
    path::{Path, PathBuf},
    sync::LazyLock,
};

use pcb_import::{BadFiles, CopperShape, PcbBoard, PortSpec, load_gerber_dir, load_kicad_pcb};

/// The saved text has 4 digits after the point (mm and mm²), and the last one may be rounded either way.
pub const TOLERANCE: f64 = 1.5e-4;

pub static OLIMEX: LazyLock<PcbBoard> =
    LazyLock::new(|| load_gerber_dir(&data("olimex_esp32_poe_m2/gerbers"), None, BadFiles::Reject).unwrap());

pub fn data(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards").join(path)
}

pub fn two_layers_from_gerber() -> PcbBoard {
    load_gerber_dir(&data("via_2_layer_differential/output"), None, BadFiles::LeaveOut).unwrap()
}

pub fn two_layers_from_kicad() -> PcbBoard {
    let name = "via_2_layer_differential.kicad_pcb";
    let text = fs::read_to_string(data("via_2_layer_differential").join(name)).unwrap();
    load_kicad_pcb(name, &text, None, BadFiles::LeaveOut).unwrap()
}

pub fn mm(at: [f64; 2]) -> [f64; 2] {
    at.map(|v| v * 1e-3)
}

/// Turned by `angle_rad`, then mirrored at the x axis or not, and moved (metres).
pub fn moved(board: &PcbBoard, angle_rad: f64, mirrored: bool, by: [f64; 2]) -> PcbBoard {
    let sign = if mirrored { -1.0 } else { 1.0 };
    let (sin, cos) = angle_rad.sin_cos();
    let place = |[x, y]: [f64; 2]| [x * cos - y * sin + by[0], sign * (x * sin + y * cos) + by[1]];
    let mut board = board.clone();
    for feat in board.layers.iter_mut().flat_map(|layer| &mut layer.features) {
        match &mut feat.shape {
            CopperShape::Segment { a, b, .. } => [*a, *b] = [*a, *b].map(place),
            CopperShape::Circle { center, .. } => *center = place(*center),
            CopperShape::Arc { center, start_rad, sweep_rad, .. } => {
                *center = place(*center);
                *start_rad = sign * (*start_rad + angle_rad);
                *sweep_rad *= sign;
            }
            CopperShape::RoundedRect { center, rotation_rad, .. } => {
                *center = place(*center);
                *rotation_rad = sign * (*rotation_rad + angle_rad);
            }
            CopperShape::Polygon { outer, holes } => {
                outer.iter_mut().chain(holes.iter_mut().flatten()).for_each(|p| *p = place(*p));
            }
        }
    }
    for drill in &mut board.drills {
        drill.center = place(drill.center);
    }
    for port in &mut board.ports {
        match port {
            PortSpec::SingleEnded { pos, .. } => *pos = place(*pos),
            PortSpec::Differential { pos_p, pos_n, .. } => [*pos_p, *pos_n] = [*pos_p, *pos_n].map(place),
        }
    }
    board
}

/// Whether two lines have the same words, and numbers within [`TOLERANCE`].
pub fn is_same(a: &str, b: &str) -> bool {
    let words = |line: &str| -> Vec<String> { line.split([' ', '=', ',', ':', 'x']).map(str::to_owned).collect() };
    let (a, b) = (words(a), words(b));
    a.len() == b.len()
        && a.iter().zip(&b).all(|(a, b)| match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(x), Ok(y)) => (x - y).abs() <= TOLERANCE,
            _ => a == b,
        })
}

/// Compares the text `now` of a board with `tests/<saved>.txt`, or saves it there if `SAVE_RESULTS` is set.
pub fn compare(saved: &str, now: &str) {
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(format!("{saved}.txt"));
    if std::env::var_os("SAVE_RESULTS").is_some() {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, now).unwrap();
        return;
    }
    let before = fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    let (old, new): (Vec<&str>, Vec<&str>) = (before.lines().collect(), now.lines().collect());
    for i in 0..old.len().max(new.len()) {
        let [old, new] = [&old, &new].map(|lines| lines.get(i).copied().unwrap_or("nothing"));
        assert!(
            is_same(old, new),
            "{saved}, line {}\n  saved: {old}\n  now:   {new}\nIf that is meant to be, see the top of this file",
            i + 1
        );
    }
}
