//! A real board: the 3.3 V supply of the Olimex ESP32-PoE, from the inductor of its regulator to the pin header, and back
//! through ground. See the README of the fixture.

use std::{path::PathBuf, time::Instant};

use board_power::{Feed, Place, Port, PowerConfig, PowerResults, analyze, mesh};
use pcb_import::{BadFiles, PcbBoard, load_gerber_dir};

fn board() -> PcbBoard {
    let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    load_gerber_dir(&fixture, None, BadFiles::Reject).unwrap()
}

fn supply(board: &PcbBoard, cell_m: f64) -> PowerResults {
    let config = PowerConfig {
        ports: vec![
            Port::supply(3.3, [Place::pin("L2.2")], [Place::pin("C1.2")]),
            Port::load(1.0, [Place::pin("EXT1.2")], [Place::pin("EXT1.3")]),
        ],
        cell_m,
        ..PowerConfig::default()
    };
    let start = Instant::now();
    let results = analyze(board, &config).unwrap();
    println!("cells of {:.0} um: {:.2} s", cell_m * 1e6, start.elapsed().as_secs_f64());
    let drop_mv = lost(&results).map(|volts| 1e3 * volts);
    let heat = results.heat.as_ref().unwrap();
    println!("  drop {drop_mv:.2?} mV, {:.1} mW, {:?}, {} rounds", 1e3 * results.total_w(), heat.hottest, heat.rounds);
    println!("  headroom {:.2?}, {} vias, first {:?}", results.headroom, results.vias.len(), results.vias[0]);
    for problem in &results.problems {
        println!("  {problem}");
    }
    results
}

/// On the way to the load and back (V).
fn lost(results: &PowerResults) -> [f64; 2] {
    let Feed { lost_out_v, lost_back_v, .. } = results.ports[1].feed.unwrap();
    [lost_out_v, lost_back_v]
}

#[test]
fn a_supply_on_a_real_board() {
    let board = board();
    let coarse = supply(&board, 0.1e-3);
    let fine = supply(&board, 0.05e-3);
    let into_board: f64 = coarse.ports.iter().map(|port| port.voltage_v * port.current_a).sum();
    assert!((coarse.total_w() / into_board - 1.0).abs() < 1e-5);
    let to_air: f64 = coarse.heat.as_ref().unwrap().to_air_w.iter().sum();
    assert!((to_air / into_board - 1.0).abs() < 1e-3);
    // The cells hardly change what comes out
    for (a, b) in lost(&coarse).into_iter().zip(lost(&fine)) {
        assert!((a / b - 1.0).abs() < 0.03, "{a} and {b} V");
    }
}

#[test]
fn the_mesh_of_a_real_board() {
    let board = board();
    let config = PowerConfig {
        ports: vec![Port::supply(3.3, [Place::pin("L2.2")], [Place::pin("C1.2")])],
        ..PowerConfig::default()
    };
    let start = Instant::now();
    let mesh = mesh(&board, &config).unwrap();
    println!("{:.2} s, {:?}, {:?}", start.elapsed().as_secs_f64(), mesh.network_size(), mesh.gaps);
    // Of ground and +3.3V on all four layers that have them
    assert!(mesh.network_size()[0] > 200_000);
    assert!(mesh.gaps.iter().all(|gap| gap.length_m > 0.2e-3));
}
