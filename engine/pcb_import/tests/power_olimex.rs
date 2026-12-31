//! A real board: the 3.3 V supply of the Olimex ESP32-PoE, from the inductor of its regulator to the pin header, and back
//! through ground. See the README of the fixture.

use std::{path::PathBuf, time::Instant};

use pcb_import::power::{Place, PowerConfig, PowerResults, Terminal, analyze};
use pcb_import::{BadFiles, PcbBoard, load_gerber_dir};

fn board() -> PcbBoard {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    load_gerber_dir(&fixture, None, BadFiles::Reject).unwrap()
}

fn supply(board: &PcbBoard, cell_m: f64) -> PowerResults {
    let config = PowerConfig {
        terminals: vec![
            Terminal::voltage(Place::pin("L2.2"), 3.3),
            Terminal::current(Place::pin("EXT1.2"), -1.0),
            Terminal::current(Place::pin("EXT1.3"), 1.0),
            Terminal::voltage(Place::pin("C1.2"), 0.0),
        ],
        cell_m,
        ..PowerConfig::default()
    };
    let start = Instant::now();
    let results = analyze(board, &config).unwrap();
    println!("cells of {:.0} um: {:.2} s", cell_m * 1e6, start.elapsed().as_secs_f64());
    let drop_mv = [1e3 * (3.3 - results.terminals[1].voltage_v), 1e3 * results.terminals[2].voltage_v];
    let heat = results.heat.as_ref().unwrap();
    println!("  drop {drop_mv:.2?} mV, {:.1} mW, {:?}, {} rounds", 1e3 * results.total_w(), heat.hottest, heat.rounds);
    println!("  headroom {:.2?}, {} vias, first {:?}", results.headroom, results.vias.len(), results.vias[0]);
    for problem in &results.problems {
        println!("  {problem}");
    }
    results
}

#[test]
fn a_supply_on_a_real_board() {
    let board = board();
    let coarse = supply(&board, 0.1e-3);
    let fine = supply(&board, 0.05e-3);
    let into_board: f64 = coarse.terminals.iter().map(|t| t.voltage_v * t.current_a).sum();
    assert!((coarse.total_w() / into_board - 1.0).abs() < 1e-5);
    let to_air: f64 = coarse.heat.as_ref().unwrap().to_air_w.iter().sum();
    assert!((to_air / into_board - 1.0).abs() < 1e-3);
    // The cells hardly change what comes out
    for (coarse, fine) in coarse.terminals.iter().zip(&fine.terminals).skip(1).take(2) {
        let drop = |v: f64| (v - v.round()).abs().min((3.3 - v).abs());
        let (a, b) = (drop(coarse.voltage_v), drop(fine.voltage_v));
        assert!((a / b - 1.0).abs() < 0.03, "{}: {a} and {b} V", coarse.label);
    }
}
