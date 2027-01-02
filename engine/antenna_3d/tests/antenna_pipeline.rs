//! The patch from its config to its results: the mesh on the CPU, and the run on the GPU. What the results should be is
//! checked by the scenario `antenna/patch_10ghz`.

use antenna_3d::{AntennaResults, AntennaSimulation, PatchConfig, simulate_antenna};
use ec_fdtd_3d::{PulsedRun as _, pulsed_run::run_to_completion};
use gpu_common::tests::get_test_context;

/// Coarse, and with a short run.
fn small() -> PatchConfig {
    PatchConfig { resolution_m: 0.45e-3, run_duration_s: 0.4e-9, ..PatchConfig::rogers_10ghz() }
}

#[test]
fn impossible_sizes_are_refused() {
    let good = PatchConfig::rogers_10ghz();
    good.validate().unwrap();
    for bad in [
        PatchConfig { patch_length_m: 0.0, ..good.clone() },
        PatchConfig { run_duration_s: f64::NAN, ..good.clone() },
        PatchConfig { inset_length_m: good.patch_length_m, ..good.clone() },
        PatchConfig { feed_width_m: 1.1 * good.patch_width_m, ..good.clone() },
        PatchConfig { epsilon_r: 0.9, ..good.clone() },
        PatchConfig { epsilon_r: f64::NAN, ..good.clone() },
    ] {
        assert!(bad.validate().is_err() && bad.build().is_err(), "{bad:?}");
    }
}

#[test]
fn the_patch_meshes_without_a_violation_with_and_without_notches() {
    let good = PatchConfig::rogers_10ghz();
    for (config, sheets) in [(good.clone(), 5), (PatchConfig { inset_length_m: 0.0, ..good }, 3)] {
        let (scene, _, report) = config.mesh().unwrap();
        // With the ground and the feed, and without the substrate
        assert_eq!(scene.shape_ids().count() - 1, sheets);
        assert!(report.violations.is_empty(), "{:?}", report.violations);
    }
}

fn assert_same(a: &AntennaResults, b: &AntennaResults) {
    assert_eq!(a.port_voltage_v, b.port_voltage_v);
    assert_eq!(a.s11, b.s11);
    let directivity = |r: &AntennaResults| r.far_field.as_ref().unwrap().sphere.directivity_dbi.clone();
    assert_eq!(directivity(a), directivity(b));
}

#[pollster::test]
async fn gpu_the_steps_by_hand_give_what_the_shortcut_gives_also_after_a_reset() {
    let ctx = get_test_context().await;
    let config = small();
    let shortcut = simulate_antenna(&ctx, &config).await.unwrap();
    assert!(shortcut.complete && shortcut.resonance().is_some());
    assert!(shortcut.far_field.as_ref().unwrap().radiated_power() > 0.0);

    let scene = config.build().unwrap();
    let (discrete, report) = config.mesher().mesh(&scene).unwrap();
    let antenna = AntennaSimulation::from_meshed(ctx.stream(None), config, &scene, discrete, &report).unwrap();
    let (mut sim, run) = antenna.into_parts();
    let at_start = run.results(0);
    assert!(!at_start.complete && at_start.freqs_hz.is_empty() && at_start.resonance().is_none());
    assert!(run.eval_far_field(&mut sim).unwrap().is_empty(), "nothing was recorded yet");

    // In two parts
    run.step(&mut sim, run.total_steps() / 3).unwrap();
    run_to_completion(&run, &mut sim).await.unwrap();
    assert_same(&run.results(sim.current_step()), &shortcut);

    run.reset(&mut sim);
    assert!(run.far_field().is_none() && run.results(0).freqs_hz.is_empty());
    run_to_completion(&run, &mut sim).await.unwrap();
    assert_same(&run.results(sim.current_step()), &shortcut);
}

/// With 0.71 ns, the band was half again too wide.
#[pollster::test]
async fn gpu_the_default_run_is_long_enough() {
    let ctx = get_test_context().await;
    let config = PatchConfig::rogers_10ghz();
    let longer = PatchConfig { run_duration_s: 1.5 * config.run_duration_s, ..config.clone() };
    let mut bands = Vec::new();
    for config in [config, longer] {
        let results = simulate_antenna(&ctx, &config).await.unwrap();
        bands.push(results.resonance().unwrap().bandwidth_hz.unwrap());
    }
    assert!((bands[0] / bands[1] - 1.0).abs() < 0.06, "{bands:?}");
}
