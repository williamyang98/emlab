//! A real board with branches, through-hole pins, and vias far from ground: see the fixture's README.
//! What is expected comes from its KiCad file.

use std::{collections::BTreeMap, fs, path::PathBuf};

use pcb_features::{TracePath, TracePathItem, extract_path_between, extract_trace_path, net_pins, reference_nets};
use pcb_import::{BadFiles, CopperShape, PcbBoard, load_gerber_dir};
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
}

/// The 3.3 V plane has as much copper as the ground.
#[test]
fn a_supply_with_a_plane_counts_as_ground() {
    assert_eq!(reference_nets(&board()), ["+3.3V", "GND"]);
}
