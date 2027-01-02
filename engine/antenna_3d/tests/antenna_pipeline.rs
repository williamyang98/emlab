//! The antennas from their config to their results: the meshes on the CPU, and the runs on the GPU. What the results should
//! be is checked by the scenarios `antenna/patch_10ghz` and `antenna/inverted_f_2_4ghz`.

use antenna_3d::{
    AntennaConfig, AntennaResults, AntennaSimulation, InvertedFConfig, InvertedFShape, PatchConfig, StraightArm,
    simulate_antenna,
};
use ec_fdtd_3d::{MeshReport, PulsedRun as _, pulsed_run::run_to_completion};
use gpu_common::tests::get_test_context;

/// Both, coarse and with a short run.
fn small() -> [AntennaConfig; 2] {
    let patch = PatchConfig { resolution_m: 0.45e-3, run_duration_s: 0.4e-9, ..PatchConfig::rogers_10ghz() };
    let inverted_f = InvertedFConfig { resolution_m: 1.5e-3, run_duration_s: 1.5e-9, ..InvertedFConfig::bluetooth() };
    [patch.into(), inverted_f.into()]
}

#[test]
fn impossible_patches_are_refused() {
    let good = PatchConfig::rogers_10ghz();
    good.validate().unwrap();
    for bad in [
        PatchConfig { patch_length_m: 0.0, ..good.clone() },
        PatchConfig { run_duration_s: f64::NAN, ..good.clone() },
        PatchConfig { inset_length_m: good.patch_length_m, ..good.clone() },
        PatchConfig { feed_width_m: 1.1 * good.patch_width_m, ..good.clone() },
        PatchConfig { epsilon_r: 0.9, ..good.clone() },
        PatchConfig { epsilon_r: f64::NAN, ..good.clone() },
        PatchConfig { f_max_hz: good.target_hz, ..good.clone() },
    ] {
        assert!(bad.validate().is_err() && bad.build().is_err(), "{bad:?}");
    }
}

#[test]
fn impossible_inverted_fs_are_refused() {
    let good = InvertedFConfig::bluetooth();
    good.validate().unwrap();
    InvertedFConfig::ti_cc2430db().validate().unwrap();
    let arm = StraightArm::bluetooth();
    let with = |arm| InvertedFConfig { shape: InvertedFShape::Straight(arm), ..good.clone() };
    for bad in [
        with(StraightArm { arm_length_m: 5.0e-3, ..arm }),
        with(StraightArm { arm_length_m: f64::NAN, ..arm }),
        with(StraightArm { arm_width_m: arm.height_m, ..arm }),
        with(StraightArm { feed_clearance_m: 1.1 * arm.leg_gap_m, ..arm }),
        InvertedFConfig { board_width_m: arm.arm_length_m, ..good.clone() },
        InvertedFConfig { ground_length_m: 1.0e-3, ..good.clone() },
        InvertedFConfig { loss_tangent: -0.01, ..good.clone() },
        InvertedFConfig { f_max_hz: good.target_hz, ..good.clone() },
    ] {
        assert!(bad.validate().is_err() && bad.build().is_err(), "{bad:?}");
    }
    let mut other = good;
    other.set_target_hz(5.5e9);
    other.validate().unwrap();
}

#[test]
fn only_the_target_of_a_patch_changes_no_results() {
    let patch = PatchConfig::rogers_10ghz();
    let config = AntennaConfig::from(patch.clone());
    assert!(config.gives_the_same(&PatchConfig { target_hz: 9.0e9, ..patch.clone() }.into()));
    assert!(!config.gives_the_same(&PatchConfig { patch_length_m: 9.1e-3, ..patch }.into()));
    let inverted_f = InvertedFConfig::bluetooth();
    let other = InvertedFConfig { target_hz: 2.5e9, ..inverted_f.clone() };
    assert!(!AntennaConfig::from(inverted_f).gives_the_same(&other.into()), "its S11 is given around the target");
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

/// Every piece of TI's antenna touches the next one, and only its leg reaches the ground.
#[test]
fn the_copper_of_ti_is_in_one_piece_with_one_leg_to_the_ground() {
    let shape = InvertedFShape::TiSwru120;
    let copper = shape.copper();
    let touch = |a: (f64, f64), b: (f64, f64)| a.0 <= b.1 + 1e-9 && b.0 <= a.1 + 1e-9;
    let mut reached = vec![0];
    let mut next = 0;
    while next < reached.len() {
        let from = copper[reached[next]];
        for (i, to) in copper.iter().enumerate() {
            if !reached.contains(&i) && touch(from.along_m, to.along_m) && touch(from.away_m, to.away_m) {
                reached.push(i);
            }
        }
        next += 1;
    }
    assert_eq!(reached.len(), copper.len());

    let over_ground: Vec<_> = copper.iter().filter(|rect| rect.away_m.0 < 0.0).map(|rect| rect.label).collect();
    assert_eq!(over_ground, ["feed", "ground_leg"]);
    let (left, right) = shape.ground_gap_m();
    for rect in copper.iter().filter(|rect| rect.label.starts_with("ground_leg")) {
        assert!(rect.along_m.1 <= left + 1e-9 || rect.along_m.0 >= right, "{rect:?} ends in the gap");
    }
    let end = copper.iter().map(|rect| rect.along_m.1).fold(0.0, f64::max);
    let top = copper.iter().map(|rect| rect.away_m.1).fold(0.0, f64::max);
    assert!((end - shape.length_m()).abs() < 1e-9 && (top - shape.height_m()).abs() < 1e-9);
}

/// A result only stops depending on the cells if every edge of the copper gets the cells it needs.
#[test]
fn inverted_fs_mesh_without_a_violation_and_keep_all_their_copper() {
    let narrow = StraightArm { feed_width_m: 0.3e-3, leg_gap_m: 0.4e-3, feed_clearance_m: 0.15e-3, ..StraightArm::bluetooth() };
    let narrow = InvertedFConfig { shape: InvertedFShape::Straight(narrow), ..InvertedFConfig::bluetooth() };
    for config in [InvertedFConfig::bluetooth(), InvertedFConfig::ti_cc2430db(), narrow] {
        let (scene, discrete, report): (_, _, MeshReport) = config.mesh().unwrap();
        let board = scene.find_shape("substrate").unwrap();
        for id in scene.shape_ids() {
            let is_drawn = report.pec_sheet_sources.iter().any(|sources| sources.contains(&id));
            assert!(is_drawn || id == board, "{id:?} is not in the mesh");
        }
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        assert_eq!(discrete.ports.len(), 1);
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
    for config in small() {
        let shortcut = simulate_antenna(&ctx, config.clone()).await.unwrap();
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
}

/// With 0.71 ns, the band of the patch is half again too wide.
#[pollster::test]
async fn gpu_a_run_says_if_it_was_too_short() {
    let ctx = get_test_context().await;
    let (patch, inverted_f) = (PatchConfig::rogers_10ghz(), InvertedFConfig::bluetooth());
    for config in [
        AntennaConfig::from(PatchConfig { run_duration_s: 0.71e-9, ..patch }),
        InvertedFConfig { run_duration_s: 1.5e-9, ..inverted_f }.into(),
    ] {
        let results = simulate_antenna(&ctx, config).await.unwrap();
        println!("drift {:?}", results.s11_drift);
        assert_eq!(results.was_long_enough(), Some(false));
    }
}

#[pollster::test]
async fn gpu_the_default_runs_are_long_enough() {
    let ctx = get_test_context().await;
    let (patch, inverted_f) = (PatchConfig::rogers_10ghz(), InvertedFConfig::bluetooth());
    let longer: [AntennaConfig; 2] = [
        PatchConfig { run_duration_s: 1.5 * patch.run_duration_s, ..patch.clone() }.into(),
        InvertedFConfig { run_duration_s: 1.5 * inverted_f.run_duration_s, ..inverted_f.clone() }.into(),
    ];
    for (config, longer) in [patch.into(), inverted_f.into()].into_iter().zip(longer) {
        let mut bands = Vec::new();
        for config in [config, longer] {
            let results = simulate_antenna(&ctx, config).await.unwrap();
            println!("drift {:?}", results.s11_drift);
            assert_eq!(results.was_long_enough(), Some(true));
            bands.push(results.resonance().unwrap().bandwidth_hz().unwrap());
        }
        println!("{bands:?}");
        assert!((bands[0] / bands[1] - 1.0).abs() < 0.06, "{bands:?}");
    }
}

#[pollster::test]
async fn gpu_the_default_inverted_f_covers_bluetooth_and_a_longer_arm_resonates_lower() {
    let ctx = get_test_context().await;
    let config = InvertedFConfig::bluetooth();
    let results = simulate_antenna(&ctx, config.clone()).await.unwrap();
    let worst = results.worst_s11_db(2.4e9, 2.4835e9).unwrap();
    println!("{:?}, {worst} dB", results.resonance());
    assert!(worst < -12.0, "{worst} dB");

    let arm = StraightArm::bluetooth();
    let longer = StraightArm { arm_length_m: arm.arm_length_m + 2.0e-3, ..arm };
    let longer = InvertedFConfig { shape: InvertedFShape::Straight(longer), ..config };
    let longer = simulate_antenna(&ctx, longer).await.unwrap();
    let moved = longer.resonance().unwrap().freq_hz / results.resonance().unwrap().freq_hz;
    assert!((0.85..0.97).contains(&moved), "{moved}");
}
