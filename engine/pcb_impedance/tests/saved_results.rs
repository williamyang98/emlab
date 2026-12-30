//! The results of ten traces, compared with those that are saved in `tests/saved_results`, to notice a change by
//! mistake. Whether they are right is for other tests.
//!
//! If a change is meant to be, save the new ones, and say in the commit what changed and why:
//!
//! ```bash
//! SAVE_RESULTS=1 cargo test --release -p pcb_impedance --test saved_results
//! ```

use std::{
    fmt::{Display, Write as _},
    fs,
    path::{Path, PathBuf},
    sync::LazyLock,
};

use pcb_features::TraceConfig;
use pcb_impedance::{ProfileConfig, TraceProfileResults, analyze_trace_differential, analyze_trace_single_ended};
use pcb_import::{BadFiles, CopperShape, PcbBoard, Polarity, load_gerber_dir, load_kicad_pcb};

/// How much a number may differ, relative to it or to 1, whichever is larger. The last digits depend on the computer
/// and on the order in which numbers are added up.
const TOLERANCE: f64 = 1.0e-8;
/// Points of the TDR curve that are saved.
const CURVE_POINTS: usize = 60;

static OLIMEX: LazyLock<PcbBoard> =
    LazyLock::new(|| load_gerber_dir(&data("olimex_esp32_poe_m2/gerbers"), None, BadFiles::Reject).unwrap());

fn data(path: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/boards").join(path)
}

/// `12.5` instead of `12.5000000000`, and no `-0`.
fn number(value: f64) -> String {
    let text = format!("{value:.10}");
    let text = text.trim_end_matches('0').trim_end_matches('.');
    if text == "-0" { "0".to_owned() } else { text.to_owned() }
}

fn mm(value_m: f64) -> String {
    number(value_m * 1e3)
}

fn place(at_m: [f64; 2]) -> String {
    at_m.map(mm).join(",")
}

fn or_none<T: Display>(value: Option<T>) -> String {
    value.map_or_else(|| "none".to_owned(), |value| value.to_string())
}

/// One line for each thing, in the order of the signal, so that a changed file shows what changed first.
fn describe(results: &TraceProfileResults) -> String {
    let mut out = String::new();
    let mut line = |text: String| writeln!(out, "{text}").unwrap();
    line(format!("trace {} length={}", results.net_names.join(" "), mm(results.total_length_m)));
    for path in &results.coverage {
        let [from, to] = path.ends.clone().map(or_none);
        let (branches, across) = (mm(path.branch_length_m), mm(path.across_copper_m));
        line(format!("path from={from} to={to} branches={branches} across_copper={across}"));
    }
    for cut in &results.samples {
        line(format!(
            "cut at={} length={} place={} layer={} width={} gap={} reach={} ohms={} common_ohms={} eps_eff={} borrowed={}",
            mm(cut.distance_m),
            mm(cut.length_m),
            place(cut.pos),
            cut.layer,
            mm(cut.trace_width_m),
            or_none(cut.pair_gap_m.map(mm)),
            mm(cut.half_width_m),
            number(cut.primary_z_ohms()),
            or_none(cut.z_common_ohms.map(number)),
            number(cut.eps_eff),
            or_none(cut.borrowed_ground.as_deref()),
        ));
    }
    for via in &results.via_jumps {
        let pads: Vec<String> = via.pads.iter().map(|&(layer, pad_m)| format!("{layer}:{}", mm(pad_m))).collect();
        let return_vias: Vec<String> = via.return_vias.iter().copied().map(place).collect();
        line(format!(
            "via at={} place={} layers={},{} drill={} pads={} antipad={} zone={} parts={} ohms={} core_ohms={} coupling_ff={},{} \
             return_vias={}",
            mm(via.distance_m),
            place(via.center),
            via.entry_layer,
            via.exit_layer,
            mm(via.drill_diameter_m),
            pads.join(","),
            mm(via.antipad_diameter_m),
            mm(via.zone_radius_m),
            via.parts.len(),
            number(via.z0_ohms),
            number(via.core_z_ohms),
            number(via.pair_coupling_f[0] * 1e15),
            number(via.pair_coupling_f[1] * 1e15),
            return_vias.join(";"),
        ));
    }
    for gap in &results.plane_gaps {
        line(format!(
            "gap from={} to={} layer={} cells={} ground_vias={} ohms={} nh={}",
            mm(gap.range_m[0]),
            mm(gap.range_m[1]),
            gap.layer,
            gap.cells.len(),
            gap.ground_vias.len(),
            number(gap.z0_ohms),
            number(gap.inductance_h * 1e9),
        ));
    }
    for stub in &results.stubs {
        line(format!(
            "stub at={} net={} place={} layer={} length={} ff={}",
            mm(stub.distance_m),
            stub.net,
            place(stub.at),
            stub.layer,
            mm(stub.length_m),
            number(stub.capacitance_f * 1e15),
        ));
    }
    let curve = &results.tdr_by_distance_mm;
    for [at_mm, ohms] in curve.iter().step_by(curve.len().div_ceil(CURVE_POINTS).max(1)) {
        line(format!("pulse at={} ohms={}", number(*at_mm), number(*ohms)));
    }
    let last = results.freqs_hz.len() - 1;
    for i in (1..=4).map(|quarter| quarter * last / 4) {
        let [s11, s21] = [results.s11[i], results.s21[i]];
        let parts = [s11.re, s11.im, s21.re, s21.im].map(number);
        line(format!("wave ghz={} s11={},{} s21={},{}", number(results.freqs_hz[i] / 1e9), parts[0], parts[1], parts[2], parts[3]));
    }
    for caveat in &results.caveats {
        line(format!("caveat {caveat}"));
    }
    out
}

/// Whether two lines have the same words, and numbers within [`TOLERANCE`].
fn is_same(a: &str, b: &str) -> bool {
    let words = |line: &str| -> Vec<String> {
        line.split([' ', '=', ',', ';', ':']).map(str::to_owned).collect()
    };
    let (a, b) = (words(a), words(b));
    a.len() == b.len()
        && a.iter().zip(&b).all(|(a, b)| match (a.parse::<f64>(), b.parse::<f64>()) {
            (Ok(x), Ok(y)) => (x - y).abs() <= TOLERANCE * x.abs().max(1.0),
            _ => a == b,
        })
}

/// The first few lines that differ, or `None`.
fn difference(saved: &str, now: &str) -> Option<String> {
    let (saved, now): (Vec<&str>, Vec<&str>) = (saved.lines().collect(), now.lines().collect());
    let line = |lines: &[&str], i: usize| lines.get(i).copied().unwrap_or("nothing").to_owned();
    let differ: Vec<usize> =
        (0..saved.len().max(now.len())).filter(|&i| !is_same(&line(&saved, i), &line(&now, i))).collect();
    let first = differ.iter().take(3).map(|&i| {
        format!("line {}\n  saved: {}\n  now:   {}\n", i + 1, line(&saved, i), line(&now, i))
    });
    (!differ.is_empty()).then(|| format!("{} lines differ, first\n{}", differ.len(), first.collect::<String>()))
}

fn compare(name: &str, board: &PcbBoard, nets: &[&str], config: &ProfileConfig) {
    let results = match *nets {
        [net] => analyze_trace_single_ended(board, net, config),
        [p, n] => analyze_trace_differential(board, p, n, config),
        _ => panic!("one or two nets"),
    };
    let now = describe(&results.unwrap());
    let file = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/saved_results").join(format!("{name}.txt"));
    if std::env::var_os("SAVE_RESULTS").is_some() {
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(&file, now).unwrap();
        return;
    }
    let saved = fs::read_to_string(&file).unwrap_or_else(|e| panic!("{}: {e}", file.display()));
    if let Some(why) = difference(&saved, &now) {
        panic!("{name}: {why}If that is meant to be, see the top of this file");
    }
}

fn traces(trace: TraceConfig, sample_step_m: f64) -> ProfileConfig {
    ProfileConfig { trace, ..ProfileConfig::with_step(sample_step_m) }
}

/// A trace over a gap in its plane, and through a via.
#[test]
fn demo() {
    compare("demo", &PcbBoard::demo_4layer_single_ended(), &["SIG1"], &ProfileConfig::default());
}

/// Its planes stay so far from the via that there is no ground around it, and the antipad is a guess.
#[test]
fn demo_with_an_open_via() {
    let mut board = PcbBoard::demo_4layer_single_ended();
    let mut antipads = 0;
    for feat in board.layers.iter_mut().flat_map(|layer| &mut layer.features) {
        if let (Polarity::Clear, CopperShape::Circle { radius_m, .. }) = (feat.polarity, &mut feat.shape) {
            *radius_m = 3.0e-3;
            antipads += 1;
        }
    }
    assert_eq!(antipads, 2);
    compare("demo_open_via", &board, &["SIG1"], &ProfileConfig::with_step(1.0e-3));
}

#[test]
fn part_of_the_demo_without_branches() {
    let trace = TraceConfig { branches: false, range_m: Some([0.3e-3, 10.0e-3]), ..Default::default() };
    compare("demo_part", &PcbBoard::demo_4layer_single_ended(), &["SIG1"], &traces(trace, 1.0e-3));
}

#[test]
fn demo_pair() {
    let config = ProfileConfig::with_step(1.0e-3);
    compare("demo_pair", &PcbBoard::demo_4layer_differential(), &["USB_DP", "USB_DN"], &config);
}

/// A pair with pads and branches, from Gerber files.
#[test]
fn olimex_pair() {
    compare("olimex_pair", &OLIMEX, &["/TD+", "/TD-"], &ProfileConfig::with_step(2.0e-3));
}

/// One trace of a pair, with the other one beside it.
#[test]
fn olimex_single() {
    compare("olimex_single", &OLIMEX, &["/RD+"], &ProfileConfig::with_step(2.0e-3));
}

/// The plane of the supply floats.
#[test]
fn olimex_single_with_chosen_ground() {
    let trace = TraceConfig { reference_nets: Some(vec!["GND".into()]), ..Default::default() };
    compare("olimex_chosen_ground", &OLIMEX, &["/RD+"], &traces(trace, 4.0e-3));
}

#[test]
fn olimex_with_three_vias() {
    compare("olimex_vias", &OLIMEX, &["/GPIO5\\SPI_CS"], &ProfileConfig::with_step(4.0e-3));
}

/// A pair with vias on a board with two layers, from Gerber files.
#[test]
fn two_layers_pair() {
    let board = load_gerber_dir(&data("via_2_layer_differential/output"), None, BadFiles::LeaveOut).unwrap();
    compare("two_layers_pair", &board, &["/D+", "/D-"], &ProfileConfig::with_step(2.0e-3));
}

/// The same board from its KiCad file.
#[test]
fn two_layers_single() {
    let name = "via_2_layer_differential.kicad_pcb";
    let text = fs::read_to_string(data("via_2_layer_differential").join(name)).unwrap();
    let board = load_kicad_pcb(name, &text, None, BadFiles::LeaveOut).unwrap();
    compare("two_layers_single", &board, &["/D+"], &ProfileConfig::with_step(2.0e-3));
}

#[test]
fn only_real_differences_count() {
    let saved = "cut at=1.5 ohms=50\nvia at=2 net=A";
    assert_eq!(difference(saved, "cut at=1.500000001 ohms=50\nvia at=2 net=A"), None);
    assert!(difference(saved, "cut at=1.5 ohms=50.00001\nvia at=2 net=A").unwrap().contains("line 1\n"));
    assert!(difference(saved, "cut at=1.5 ohms=50\nvia at=2 net=B").unwrap().contains("line 2\n"));
    assert!(difference(saved, "cut at=1.5 ohms=50").unwrap().contains("now:   nothing"));
}
