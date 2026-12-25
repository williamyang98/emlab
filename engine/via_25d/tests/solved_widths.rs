//! A via takes its solved trace widths along, so it doesn't matter when the store of solved traces is emptied. This has
//! a file of its own, as the store is for the whole program.

use via_25d::{Via25dConfig, Via25dResults, ViaPreset, run_sync};
use via_design::{TraceWidth, forget_solutions};

/// Solves in the background, and forgets all traces after each step.
fn run_forgetting(config: &Via25dConfig) -> Via25dResults {
    let mut running = config.start(|| ()).unwrap();
    loop {
        forget_solutions();
        if let Some(results) = running.poll() {
            return results.unwrap();
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

#[test]
fn a_via_keeps_its_solved_widths_when_the_store_is_emptied() {
    for preset in ViaPreset::ALL {
        for exit_width in [None, Some(TraceWidth::SameAsEntry)] {
            let mut config = Via25dConfig::from_preset(preset);
            config.via.exit_trace_width = exit_width;
            forget_solutions();
            let expected = run_sync(&config).unwrap();
            let results = run_forgetting(&config);
            let what = format!("{preset:?} with an exit width of {exit_width:?}");
            assert_eq!(results.entry_feed, expected.entry_feed, "{what}");
            assert_eq!(results.exit_feed, expected.exit_feed, "{what}");
            assert_eq!(results.network, expected.network, "{what}");
            assert!(results.tdr == expected.tdr, "{what}: another TDR result");
        }
    }
}
