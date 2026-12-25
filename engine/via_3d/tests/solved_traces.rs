//! A 3D via takes its solved traces along, so it doesn't matter when the store of solved traces is emptied. This has a
//! file of its own, as the store is for the whole program.

use std::{
    sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use gpu_common::tests::get_test_context;
use via_3d::{FeedEnd, ViaConfig, ViaOptimiseSpec, ViaOptimiser, ViaPreset, ViaSimulation, ViaSolver, simulate_via};
use via_design::{TraceWidth, forget_solutions};

/// Held by a test that compares with an undisturbed run.
static STORE: Mutex<()> = Mutex::new(());

/// Runs `f` while another thread empties the store all the time.
fn while_forgetting<R>(f: impl FnOnce() -> R) -> R {
    /// Also after a panic, or the scope would wait forever.
    struct Stop<'a>(&'a AtomicBool);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Relaxed);
        }
    }
    let is_done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            while !is_done.load(Ordering::Relaxed) {
                forget_solutions();
                std::thread::sleep(Duration::from_micros(100));
            }
        });
        let _stop = Stop(&is_done);
        f()
    })
}

/// With each kind of width at the exit, in large cells, and a pulse that only just reaches port 2.
fn small_vias(presets: &[ViaPreset]) -> Vec<(String, ViaConfig)> {
    let widths = [None, Some(TraceWidth::SameAsEntry)];
    let with_widths = presets.iter().flat_map(|preset| widths.map(|width| (*preset, width)));
    with_widths
        .map(|(preset, exit_trace_width)| {
            let config = ViaConfig {
                exit_trace_width,
                resolution_m: ViaConfig::SWEEP_M[0],
                duration_s: 0.05e-9,
                ..ViaConfig::from_preset(preset)
            };
            (format!("{preset:?} with an exit width of {exit_trace_width:?}"), config)
        })
        .collect()
}

#[test]
fn gpu_a_via_keeps_its_solved_traces_when_the_store_is_emptied() {
    let _alone = STORE.lock().unwrap_or_else(PoisonError::into_inner);
    let ctx = pollster::block_on(get_test_context());
    let presets = [ViaPreset::TwoLayer, ViaPreset::FourLayer, ViaPreset::FourLayerToInnerDifferential];
    for (what, config) in small_vias(&presets) {
        let expected = pollster::block_on(simulate_via(&ctx, &config)).unwrap();
        let results = while_forgetting(|| pollster::block_on(simulate_via(&ctx, &config))).unwrap();
        assert!(expected.tdr.is_some(), "{what}");
        assert_eq!(results.mesh, expected.mesh, "{what}");
        assert_eq!(results.microstrip_z0_ohms, expected.microstrip_z0_ohms, "{what}");
        assert!(results.port_voltages.v1 == expected.port_voltages.v1, "{what}: other voltages");
        assert!(results.tdr == expected.tdr, "{what}: another TDR result");
    }
}

/// Python meshes a via and simulates it in two calls.
#[test]
fn gpu_a_via_that_was_meshed_before_has_the_same_results() {
    let _alone = STORE.lock().unwrap_or_else(PoisonError::into_inner);
    let ctx = pollster::block_on(get_test_context());
    let [(what, config), ..] = &small_vias(&[ViaPreset::FourLayer])[..] else { unreachable!() };
    let expected = pollster::block_on(simulate_via(&ctx, config)).unwrap();
    let (scene, discrete, report) = config.mesh().unwrap();
    forget_solutions();
    let stream = ctx.stream(Some("via_3d"));
    let mut via = ViaSimulation::from_meshed(stream, config.clone(), &scene, discrete, &report).unwrap();
    forget_solutions();
    let results = pollster::block_on(via.run_to_completion()).unwrap();
    assert!(results.tdr == expected.tdr, "{what}: another TDR result");
}

#[test]
fn the_optimiser_starts_from_the_solved_traces_when_the_store_is_emptied() {
    let _alone = STORE.lock().unwrap_or_else(PoisonError::into_inner);
    for (what, config) in small_vias(&[ViaPreset::FourLayer]) {
        let first = || {
            let spec = ViaOptimiseSpec::default_for(ViaSolver::Fdtd3d, &config);
            let optimiser: ViaOptimiser = via_25d::start_optimiser(&config, spec).unwrap();
            optimiser.next_candidate().unwrap().1.clone()
        };
        let expected = first();
        config.solve_auto_widths_2d().unwrap();
        assert_eq!(expected.trace_width_at(FeedEnd::Entry), config.trace_width_at(FeedEnd::Entry), "{what}");
        assert_eq!(while_forgetting(first), expected, "{what}");
    }
}
