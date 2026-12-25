//! A real board with branches, through-hole pins, and vias far from ground: see the fixture's README.
//! What is expected comes from its KiCad file.

use std::{collections::BTreeMap, fs, path::PathBuf, sync::Arc};

use pcb_import::{
    BadFiles, CopperPart, CopperShape, CrossSectionConfig, PcbBoard, TraceAnalysis, TracePath, TracePlan, TraceSegment, TracePathItem, TraceProfileResults, analyze_trace_differential,
    analyze_trace_single_ended, extract_path_between, extract_trace_path, load_gerber_dir, net_pins,
    triangulate::{polygon_signed_area, triangulate_polygon},
};
use serde::Deserialize;

#[derive(Deserialize)]
struct KicadNet {
    trace_mm: BTreeMap<String, f64>,
    vias: usize,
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

#[test]
fn has_the_copper_of_the_kicad_board() {
    let board = board();
    assert!(board.import_problems.is_empty() && board.import_warnings.is_empty());
    for (name, net) in kicad_nets() {
        let mut pins = net_pins(&board, &name);
        pins.sort();
        // The one part that the board file has and the older Gerbers don't
        let expected: Vec<String> = net.pins.iter().filter(|pin| !pin.starts_with("R23.")).cloned().collect();
        assert_eq!(pins, expected, "{name}");
        for layer in &board.layers {
            let length_m: f64 = layer
                .features
                .iter()
                .filter(|feat| feat.net.as_deref() == Some(&name))
                .map(|feat| match feat.shape {
                    CopperShape::Segment { a, b, .. } => (a[0] - b[0]).hypot(a[1] - b[1]),
                    _ => 0.0,
                })
                .sum();
            let layer = &board.stackup.layers[layer.stackup_row].name;
            let expected = net.trace_mm.get(layer).copied().unwrap_or(0.0);
            assert!((length_m * 1e3 - expected).abs() < 0.01, "{name} on {layer}: {length_m} {expected}");
        }
    }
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

/// A path and its branches together are all traces of the net, so nothing is left out in silence.
#[test]
fn every_net_has_a_path_that_accounts_for_all_its_traces() {
    let board = board();
    for (name, net) in kicad_nets() {
        let path = extract_trace_path(&board, &name, None, None).unwrap_or_else(|e| panic!("{name}: {e}"));
        let found = &path.coverage;
        assert!(found.unconnected_pins.is_empty(), "{name}: {:?}", found.unconnected_pins);
        assert_eq!(found.other_pins.len() + 2, net_pins(&board, &name).len(), "{name}");
        let along = path.total_planar_length_m - found.across_copper_m;
        let missing = net.total_mm() - (along + found.branch_length_m) * 1e3;
        // Traces that are drawn over each other count once
        assert!(missing > -0.1 && missing < 0.12 * net.total_mm(), "{name}: {missing} mm missing");
        if name.starts_with('/') {
            assert!(missing < 0.6, "{name}: {missing} mm missing");
        }
    }
}

/// The cuts and vias of every signal, without solving them: they follow each other on the same layers, the cuts are
/// straight across the trace and in its middle, and the vias have the ground vias of the board around them.
#[test]
fn the_plan_of_every_signal_fits_the_board() {
    let board = Arc::new(board());
    let nets: Vec<String> = kicad_nets().into_keys().filter(|net| net.starts_with('/')).collect();
    let config = CrossSectionConfig { sample_step_m: 2.0e-3, ..Default::default() };
    std::thread::scope(|scope| {
        for nets in nets.chunks(nets.len().div_ceil(6)) {
            let (board, config) = (&board, &config);
            scope.spawn(move || nets.iter().for_each(|net| check_plan(board, net, config)));
        }
    });
}

fn check_plan(board: &Arc<PcbBoard>, net: &str, config: &CrossSectionConfig) {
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
        assert!(via.return_vias.iter().map(to_via).is_sorted_by(|a, b| a <= b && *b <= 2.5e-3 + 1e-9), "{net}");
        assert_eq!(via.layers.len(), 4, "{net}");
    }
}

#[test]
fn signals_go_from_chip_to_connector() {
    let board = board();
    let nets = kicad_nets();
    for (net, ends) in [
        ("/TD+", ["LAN_CON1.1", "U4.29"]),
        ("/TD-", ["LAN_CON1.2", "U4.28"]),
        ("/RD+", ["LAN_CON1.3", "U4.31"]),
        ("/RD-", ["LAN_CON1.6", "U4.30"]),
        ("/D+", ["U1.1", "USB-UART1.3"]),
        ("/D-", ["U1.2", "USB-UART1.2"]),
        ("/GPIO25\\EMAC_RXD0(RMII)", ["U6.10", "U4.11"]),
        ("/GPIO19\\EMAC_TXD0(RMII)", ["U6.31", "U4.22"]),
    ] {
        let path = extract_trace_path(&board, net, None, None).unwrap();
        assert_eq!(path.coverage.ends.clone().map(Option::unwrap), ends, "{net}");
        // The one via of /RD+ and /RD- is on a branch: the pins of the jack reach every layer
        let expected = if net.starts_with("/RD") { 0 } else { nets[net].vias };
        assert_eq!(vias(&path), expected, "{net}");
    }
}

#[test]
fn the_ends_can_be_chosen() {
    let board = board();
    let clock = "/GPIO17\\EMAC_CLK_OUT_180";
    let path = extract_path_between(&board, clock, "U6", "U4.5").unwrap();
    assert_eq!(path.coverage.ends.clone().map(Option::unwrap), ["U6.28", "U4.5"]);
    assert_eq!(path.coverage.other_pins, ["U8.4"]);
    let why = extract_path_between(&board, clock, "U6", "U1").unwrap_err().to_string();
    assert!(why.contains("U8.4"), "it names the pins there are: {why}");

    let config = CrossSectionConfig {
        sample_step_m: 5.0e-3,
        ends: Some(["U4".into(), "LAN_CON1".into()]),
        ..Default::default()
    };
    let pair = analyze_trace_differential(&board, "/TD+", "/TD-", &config).unwrap();
    let ends = |i: usize| pair.coverage[i].ends.clone().map(Option::unwrap);
    assert_eq!([ends(0), ends(1)], [["U4.29", "LAN_CON1.1"], ["U4.28", "LAN_CON1.2"]]);
    assert!((22.0e-3..27.0e-3).contains(&pair.total_length_m), "{}", pair.total_length_m);
}

#[test]
fn vias_beside_traces_and_ground_vias_have_a_result() {
    let board = board();
    let config = CrossSectionConfig { sample_step_m: 20.0e-3, ..Default::default() };
    // The ground vias of these are close to each other, to a trace, or on one side only
    std::thread::scope(|scope| {
        for (net, return_vias) in [
            ("/D+", vec![1]),
            ("/GPI36\\U1RXD", vec![1, 0]),
            // The first has only a 3.3 V via near it
            ("/GPIO5\\SPI_CS", vec![1, 1, 2]),
            ("/GPIO26\\EMAC_RXD1(RMII)", vec![1, 0]),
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
    assert_eq!(board.reference_nets(), ["+3.3V", "GND"]);
    let solve = |net: &str, reference_nets: Option<Vec<String>>| {
        let config = CrossSectionConfig { sample_step_m: 1.0e-3, reference_nets, ..Default::default() };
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

/// The planes are cleared around the pins of the Ethernet jack, so the first 7 mm run beside `/TD-` alone.
#[test]
fn a_trace_that_starts_without_a_plane_says_so() {
    let board = Arc::new(board());
    let config = CrossSectionConfig { sample_step_m: 1.0e-3, ..Default::default() };
    let single = TraceAnalysis::single_ended(board.clone(), "/TD+", &config).unwrap().run().unwrap();
    let [stretch] = &single.borrowed_grounds()[..] else { panic!("{:?}", single.borrowed_grounds()) };
    assert!(stretch.range_m[0] == 0.0 && (6.5e-3..7.5e-3).contains(&stretch.range_m[1]), "{stretch:?}");
    assert_eq!(stretch.nets, ["/TD-"]);
    let says_so = |results: &TraceProfileResults| results.caveats.iter().any(|c| c.contains("no ground above or below"));
    assert!(says_so(&single), "{:?}", single.caveats);

    let pair = TraceAnalysis::differential(board, "/TD+", "/TD-", &config).unwrap().run().unwrap();
    assert!(pair.borrowed_grounds().is_empty() && !says_so(&pair), "{:?}", pair.caveats);
}
