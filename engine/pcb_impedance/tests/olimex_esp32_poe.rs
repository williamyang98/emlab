//! A real board with branches, through-hole pins, and vias far from ground: see the fixture's README.
//! What is expected comes from its KiCad file.

use std::{collections::BTreeMap, fs, path::PathBuf, sync::Arc};

use pcb_features::{
    CopperPart, TraceConfig, TracePath, TracePathItem, extract_trace_path, via::MAX_RETURN_VIA_DISTANCE_M,
};
use pcb_impedance::{
    ProfileConfig, TraceAnalysis, TracePlan, TraceProfileResults, TraceSegment,
    analyze_trace_differential, analyze_trace_single_ended,
};
use pcb_import::{BadFiles, PcbBoard, load_gerber_dir};
use serde::Deserialize;

#[derive(Deserialize)]
struct KicadNet {
    trace_mm: BTreeMap<String, f64>,
    pins: Vec<String>,
}

impl KicadNet {
    fn total_mm(&self) -> f64 {
        self.trace_mm.values().sum()
    }
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2")
}

fn board() -> PcbBoard {
    load_gerber_dir(&fixture().join("gerbers"), None, BadFiles::Reject).unwrap()
}

/// The nets with traces between pins.
fn kicad_nets() -> BTreeMap<String, KicadNet> {
    let text = fs::read_to_string(fixture().join("kicad_nets.json")).unwrap();
    let mut nets: BTreeMap<String, KicadNet> = serde_json::from_str(&text).unwrap();
    nets.retain(|_, net| net.pins.len() > 1 && net.total_mm() > 0.0);
    nets
}

fn vias(path: &TracePath) -> usize {
    path.items.iter().filter(|item| matches!(item, TracePathItem::ViaJump(_))).count()
}

/// The cuts and vias of every signal, without solving them: they follow each other on the same layers, the cuts are
/// straight across the trace and in its middle, and the vias have the ground vias of the board around them.
#[test]
fn the_plan_of_every_signal_fits_the_board() {
    let board = Arc::new(board());
    let nets: Vec<String> = kicad_nets().into_keys().filter(|net| net.starts_with('/')).collect();
    let config = ProfileConfig::with_step(2.0e-3);
    std::thread::scope(|scope| {
        for nets in nets.chunks(nets.len().div_ceil(6)) {
            let (board, config) = (&board, &config);
            scope.spawn(move || nets.iter().for_each(|net| check_plan(board, net, config)));
        }
    });
}

fn check_plan(board: &Arc<PcbBoard>, net: &str, config: &ProfileConfig) {
    let plan = TracePlan::single_ended(board.clone(), net, config).unwrap_or_else(|e| panic!("{net}: {e}"));
    let path = extract_trace_path(board, net, None, None).unwrap();
    assert_eq!(plan.via_jumps().count(), vias(&path), "{net}");
    let ends = |s: &TraceSegment| match s {
        TraceSegment::CrossSection(cut) => [cut.layer; 2],
        TraceSegment::ViaJump(via) => [via.entry_layer, via.exit_layer],
    };
    for pair in plan.segments.windows(2) {
        assert_eq!(ends(&pair[0])[1], ends(&pair[1])[0], "{net} changes layers without a via");
        assert!((pair[0].range_m()[1] - pair[1].range_m()[0]).abs() < 1e-9, "{net}: {pair:?}");
    }
    for cut in plan.cross_sections() {
        let at = format!("{net} at {:.2} mm", cut.distance_m * 1e3);
        let signal: Vec<_> = cut.copper.iter().filter(|c| c.part == CopperPart::Signal).collect();
        let [trace] = signal[..] else { panic!("{at}: {signal:?}") };
        assert_eq!((trace.layer, trace.net.as_deref()), (cut.layer, Some(net)), "{at}");
        assert!(trace.across_m[0] < 0.0 && trace.across_m[1] > 0.0, "{at}: {trace:?}");
        let middle = 0.5 * (trace.across_m[0] + trace.across_m[1]);
        let is_ground = |row: usize| {
            let mut copper = cut.copper.iter().filter(|c| c.layer == row && c.part == CopperPart::Ground);
            copper.any(|c| c.across_m[0] <= middle && c.across_m[1] >= middle)
        };
        assert!(cut.ground_above.is_none_or(|row| row < cut.layer && is_ground(row)), "{at}: {cut:?}");
        assert!(cut.ground_below.is_none_or(|row| row > cut.layer && is_ground(row)), "{at}: {cut:?}");
    }
    for via in plan.via_jumps() {
        let is_hole = |at: &[f64; 2], is_ground: bool| {
            board.drills.iter().any(|d| {
                d.center == *at && d.net.as_deref().is_some_and(|n| if is_ground { n == "GND" || n == "+3.3V" } else { n == net })
            })
        };
        assert!(via.barrels.len() == 1 && is_hole(&via.barrels[0], false), "{net}: {via:?}");
        assert!(via.return_vias.iter().all(|at| is_hole(at, true)), "{net}: {via:?}");
        let to_via = |at: &[f64; 2]| (at[0] - via.center[0]).hypot(at[1] - via.center[1]);
        assert!(via.return_vias.iter().map(to_via).is_sorted_by(|a, b| a <= b && *b <= MAX_RETURN_VIA_DISTANCE_M + 1e-9), "{net}");
        assert_eq!(via.layers.len(), 4, "{net}");
    }
}

#[test]
fn the_ends_of_a_pair_can_be_chosen() {
    let board = board();
    let config = ProfileConfig {
        trace: TraceConfig { ends: Some(["U4".into(), "LAN_CON1".into()]), ..Default::default() },
        ..ProfileConfig::with_step(5.0e-3)
    };
    let pair = analyze_trace_differential(&board, "/TD+", "/TD-", &config).unwrap();
    let ends = |i: usize| pair.coverage[i].ends.clone().map(Option::unwrap);
    assert_eq!([ends(0), ends(1)], [["U4.29", "LAN_CON1.1"], ["U4.28", "LAN_CON1.2"]]);
    assert!((22.0e-3..27.0e-3).contains(&pair.total_length_m), "{}", pair.total_length_m);
}

#[test]
fn vias_beside_traces_and_ground_vias_have_a_result() {
    let board = board();
    let config = ProfileConfig::with_step(20.0e-3);
    // The ground vias of these are close to each other, to a trace, or on one side only
    std::thread::scope(|scope| {
        for (net, return_vias) in [
            ("/D+", vec![3]),
            // The ground via beside the first joins the ground on both sides, but not the supply under the trace
            ("/GPI36\\U1RXD", vec![0, 1]),
            // The first has only a 3.3 V via near it
            ("/GPIO5\\SPI_CS", vec![1, 0, 2]),
            ("/GPIO26\\EMAC_RXD1(RMII)", vec![2, 0]),
        ] {
            let (board, config) = (&board, &config);
            scope.spawn(move || {
                let res = analyze_trace_single_ended(board, net, config).unwrap_or_else(|e| panic!("{net}: {e}"));
                let counts: Vec<usize> = res.via_jumps.iter().map(|via| via.return_via_count).collect();
                assert_eq!(counts, return_vias, "{net}");
                assert!(res.via_jumps.iter().all(|via| (60.0..200.0).contains(&via.core_z_ohms)), "{net}");
            });
        }
    });
}

#[test]
fn the_supply_plane_can_be_taken_out_of_the_ground() {
    let board = board();
    let solve = |net: &str, reference_nets: Option<Vec<String>>| {
        let config = ProfileConfig {
            trace: TraceConfig { reference_nets, ..Default::default() },
            ..ProfileConfig::with_step(1.0e-3)
        };
        analyze_trace_single_ended(&board, net, &config)
    };
    let ground_only = || Some(vec!["GND".to_owned()]);
    let has_caveat = |res: &TraceProfileResults, text: &str| res.caveats.iter().any(|c| c.contains(text));

    // On the bottom layer, next to the 3.3 V plane
    let (grounded, floating) = (solve("/RD+", None).unwrap(), solve("/RD+", ground_only()).unwrap());
    assert!(has_caveat(&grounded, "+3.3V counts as ground"), "{:?}", grounded.caveats);
    let is_named = floating.caveats.iter().any(|c| c.contains("+3.3V") && c.contains("doesn't count as ground"));
    assert!(is_named, "{:?}", floating.caveats);
    // Copper that carries no net charge adds less capacitance than grounded copper, never more
    let pairs: Vec<(f64, f64)> =
        grounded.samples.iter().zip(&floating.samples).map(|(g, f)| (g.primary_z_ohms(), f.primary_z_ohms())).collect();
    assert!(pairs.iter().all(|(g, f)| *f > g - 0.1), "{pairs:?}");
    assert!(pairs.iter().any(|(g, f)| *f > 1.01 * g), "{pairs:?}");

    // Both inner layers have traces elsewhere, but are planes where these vias go through
    let with_vias = solve("/TD+", None).unwrap();
    assert!(!has_caveat(&with_vias, "without internal ground planes"), "{:?}", with_vias.caveats);

    let counts = |res: TraceProfileResults| res.via_jumps.iter().map(|v| v.return_via_count).collect::<Vec<_>>();
    assert_eq!(counts(solve("/GPIO5\\SPI_CS", ground_only()).unwrap()), [0, 1, 2]);

    let why = solve("/RD+", Some(vec!["+3V3".into()])).unwrap_err().to_string();
    assert!(why.contains("'+3V3'") && why.contains("+3.3V"), "it names the planes there are: {why}");
}

/// The planes are cleared around the pins of the Ethernet jack, so the first 7 mm run beside `/TD-` alone.
#[test]
fn a_trace_that_starts_without_a_plane_says_so() {
    let board = Arc::new(board());
    let config = ProfileConfig::with_step(1.0e-3);
    let single = TraceAnalysis::single_ended(board.clone(), "/TD+", &config).unwrap().run().unwrap();
    let [stretch] = &single.borrowed_grounds()[..] else { panic!("{:?}", single.borrowed_grounds()) };
    assert!(stretch.range_m[0] == 0.0 && (6.5e-3..7.5e-3).contains(&stretch.range_m[1]), "{stretch:?}");
    assert_eq!(stretch.nets, ["/TD-"]);
    let says_so = |results: &TraceProfileResults| results.caveats.iter().any(|c| c.contains("no ground above or below"));
    assert!(says_so(&single), "{:?}", single.caveats);

    let pair = TraceAnalysis::differential(board, "/TD+", "/TD-", &config).unwrap().run().unwrap();
    assert!(pair.borrowed_grounds().is_empty() && !says_so(&pair), "{:?}", pair.caveats);
}
