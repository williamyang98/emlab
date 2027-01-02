//! The antennas from their config to their results: the meshes on the CPU, and the runs on the GPU. What the results should
//! be is checked by the scenarios `antenna/patch_10ghz`, `antenna/inverted_f_2_4ghz`,
//! `antenna/meandered_inverted_f_2_4ghz` and `antenna/slot_10ghz`. Only what
//! needs several runs is checked here.

use antenna_3d::{
    AntennaConfig, AntennaDesign, AntennaParam, AntennaResults, AntennaSimulation, AntennaTuning, InvertedFConfig, InvertedFShape, MAX_FOLDS, MeanderedArm, PatchConfig, SlotConfig, SlotFeed, SlotMicrostrip,
    StraightArm,
    simulate_antenna, tune_antenna,
};
use ec_fdtd_3d::{MeshReport, PulsedRun as _, pulsed_run::run_to_completion};
use gpu_common::tests::get_test_context;
use rf_math::{Complex64, SearchDesign as _, SearchStatus};

/// One of each, coarse and with a short run.
fn small() -> [AntennaConfig; 4] {
    let patch = PatchConfig { resolution_m: 0.45e-3, run_duration_s: 0.4e-9, ..PatchConfig::rogers_10ghz() };
    let inverted_f = InvertedFConfig { resolution_m: 1.5e-3, run_duration_s: 1.5e-9, ..InvertedFConfig::bluetooth() };
    let slot = SlotConfig { resolution_m: 1.6e-3, run_duration_s: 1.5e-9, ..SlotConfig::bluetooth() };
    let plate = SlotConfig { resolution_m: 0.7e-3, run_duration_s: 0.4e-9, ..SlotConfig::bare_plate_10ghz() };
    [patch.into(), inverted_f.into(), slot.into(), plate.into()]
}

fn with_trace(slot: &SlotConfig, line: SlotMicrostrip) -> SlotConfig {
    SlotConfig { feed: SlotFeed::Microstrip(line), ..slot.clone() }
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
        PatchConfig { epsilon_r: 1.0, ..good.clone() },
        PatchConfig { loss_tangent: f64::NAN, ..good.clone() },
        PatchConfig { copper_roughness_m: Some(1.0e-3), ..good.clone() },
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
        InvertedFConfig { copper_roughness_m: Some(-1.0e-6), ..good.clone() },
        InvertedFConfig { f_max_hz: good.target_hz, ..good.clone() },
    ] {
        assert!(bad.validate().is_err() && bad.build().is_err(), "{bad:?}");
    }
    let mut other = good;
    other.set_target_hz(5.5e9);
    other.validate().unwrap();
}

#[test]
fn impossible_meanders_are_refused() {
    let arm = MeanderedArm::bluetooth();
    let with = |arm| InvertedFConfig { shape: InvertedFShape::Meandered(arm), ..InvertedFConfig::meandered_bluetooth() };
    with(arm).validate().unwrap();
    InvertedFConfig::ti_cc2511_dongle().validate().unwrap();
    for bad in [
        MeanderedArm { folds: 0, ..arm },
        MeanderedArm { folds: MAX_FOLDS + 1, ..arm },
        MeanderedArm { folds: 7, ..arm },
        MeanderedArm { fold_depth_m: f64::NAN, ..arm },
        MeanderedArm { fold_depth_m: arm.arm_width_m, ..arm },
        MeanderedArm { fold_depth_m: arm.height_m - arm.arm_width_m, ..arm },
        MeanderedArm { tip_length_m: arm.height_m, ..arm },
        MeanderedArm { top_run_m: 2.0 * arm.arm_width_m, ..arm },
        MeanderedArm { first_run_m: 3.0e-3, ..arm },
        MeanderedArm { feed_clearance_m: 1.1 * arm.leg_gap_m, ..arm },
    ] {
        assert!(with(bad).validate().is_err() && with(bad).build().is_err(), "{bad:?}");
    }
}

#[test]
fn impossible_slots_are_refused() {
    SlotConfig::bare_plate_10ghz().validate().unwrap();
    let good = SlotConfig::bluetooth();
    good.validate().unwrap();
    let line = SlotMicrostrip::bluetooth();
    with_trace(&good, SlotMicrostrip { feed_offset_m: -line.feed_offset_m, ..line }).validate().unwrap();
    for bad in [
        SlotConfig { slot_width_m: good.slot_length_m, ..good.clone() },
        SlotConfig { slot_length_m: f64::NAN, ..good.clone() },
        SlotConfig { copper_roughness_m: Some(f64::NAN), ..good.clone() },
        SlotConfig { ground_beside_m: 2.5e-3, ..good.clone() },
        SlotConfig { f_max_hz: good.target_hz, ..good.clone() },
        with_trace(&good, SlotMicrostrip { feed_offset_m: 0.5 * good.slot_length_m, ..line }),
        with_trace(&good, SlotMicrostrip { feed_offset_m: f64::NAN, ..line }),
        with_trace(&good, SlotMicrostrip { stub_length_m: 0.4 * good.slot_width_m, ..line }),
        with_trace(&good, SlotMicrostrip { stub_length_m: 1.1 * good.ground_beside_m, ..line }),
        with_trace(&good, SlotMicrostrip { epsilon_r: 0.9, ..line }),
        with_trace(&good, SlotMicrostrip { loss_tangent: -0.01, ..line }),
    ] {
        assert!(bad.validate().is_err() && bad.build().is_err(), "{bad:?}");
    }
    let mut other = good;
    other.set_target_hz(5.5e9);
    other.validate().unwrap();
}

#[test]
fn slots_mesh_without_a_violation() {
    for config in [SlotConfig::bluetooth(), SlotConfig::bare_plate_10ghz()] {
        let (_, discrete, report) = config.mesh().unwrap();
        assert!(report.violations.is_empty(), "{:?}", report.violations);
        // The source is a port too
        let on_line = usize::from(config.feed != SlotFeed::Direct);
        assert_eq!((discrete.ports.len(), discrete.line_ports.len()), (1, on_line));
    }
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

/// Every piece of a folded antenna touches the next one, and only its leg reaches the ground.
#[test]
fn folded_copper_is_in_one_piece_with_one_leg_to_the_ground() {
    let many = MeanderedArm { folds: 5, ..MeanderedArm::bluetooth() };
    for shape in [InvertedFShape::TiSwru120, InvertedFShape::Meandered(MeanderedArm::ti_an043()), InvertedFShape::Meandered(many)] {
        is_in_one_piece_with_one_leg_to_the_ground(shape);
    }
    let ti = InvertedFConfig::ti_cc2511_dongle();
    assert!((ti.shape.length_m() - 14.4e-3).abs() < 1e-9);
    assert!((ti.side_gap_m + ti.shape.length_m() + 0.3e-3 - ti.board_width_m).abs() < 1e-9, "TI leaves 0.3 mm at the tip");
}

/// Only the sides of a trace are in the length, so a fold adds the way down and up.
#[test]
fn the_arm_is_as_long_as_its_copper_is_unfolded() {
    let arm = MeanderedArm::bluetooth();
    let deeper = MeanderedArm { fold_depth_m: arm.fold_depth_m + 0.5e-3, ..arm };
    let length_m = |arm| InvertedFShape::Meandered(arm).arm_length_m();
    assert!((length_m(deeper) - length_m(arm) - 2.0e-3).abs() < 1e-9, "two folds, 0.5 mm down and up again");

    // The copper has one width, except for the legs
    let is_arm = |label: &str| !["feed", "ground_leg"].contains(&label);
    let copper = InvertedFShape::Meandered(arm).copper();
    let area: f64 = copper.iter().filter(|rect| is_arm(rect.label))
        .map(|rect| (rect.along_m.1 - rect.along_m.0) * (rect.away_m.1 - rect.away_m.0))
        .sum();
    assert!((area / arm.arm_width_m - length_m(arm)).abs() < 1e-9, "{} {}", area / arm.arm_width_m, length_m(arm));
}

fn is_in_one_piece_with_one_leg_to_the_ground(shape: InvertedFShape) {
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
    assert!(over_ground.len() == 2 && over_ground.contains(&"feed") && over_ground.contains(&"ground_leg"), "{over_ground:?}");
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
    for config in [InvertedFConfig::bluetooth(), InvertedFConfig::ti_cc2430db(), narrow, InvertedFConfig::meandered_bluetooth(), InvertedFConfig::ti_cc2511_dongle()] {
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
    let power = |r: &AntennaResults| r.far_field.as_ref().unwrap().power;
    assert_eq!(power(a), power(b));
}

#[pollster::test]
async fn gpu_the_steps_by_hand_give_what_the_shortcut_gives_also_after_a_reset() {
    let ctx = get_test_context().await;
    for config in small() {
        let shortcut = simulate_antenna(&ctx, &config).await.unwrap();
        assert!(shortcut.complete && shortcut.resonance().is_some());
        assert!(shortcut.far_field.as_ref().unwrap().radiated_power() > 0.0);

        let scene = config.build().unwrap();
        let (discrete, report) = config.mesher().mesh(&scene).unwrap();
        let antenna = AntennaSimulation::from_meshed(ctx.stream(None), config.run_settings(), &scene, discrete, &report).unwrap();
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
        SlotConfig { run_duration_s: 1.5e-9, ..SlotConfig::bluetooth() }.into(),
    ] {
        let results = simulate_antenna(&ctx, &config).await.unwrap();
        println!("drift {:?}, {:.3} radiated", results.s11_drift, results.far_field.as_ref().unwrap().efficiency());
        assert_eq!(results.was_long_enough(), Some(false));
    }
}

#[pollster::test]
async fn gpu_the_default_runs_are_long_enough() {
    let ctx = get_test_context().await;
    let (patch, inverted_f) = (PatchConfig::rogers_10ghz(), InvertedFConfig::bluetooth());
    let (slot, plate) = (SlotConfig::bluetooth(), SlotConfig::bare_plate_10ghz());
    let longer: [AntennaConfig; 4] = [
        PatchConfig { run_duration_s: 1.5 * patch.run_duration_s, ..patch.clone() }.into(),
        InvertedFConfig { run_duration_s: 1.5 * inverted_f.run_duration_s, ..inverted_f.clone() }.into(),
        SlotConfig { run_duration_s: 1.5 * slot.run_duration_s, ..slot.clone() }.into(),
        SlotConfig { run_duration_s: 1.5 * plate.run_duration_s, ..plate.clone() }.into(),
    ];
    for (config, longer) in [patch.into(), inverted_f.into(), slot.into(), plate.into()].into_iter().zip(longer) {
        let mut bands = Vec::new();
        for config in [config, longer] {
            let results = simulate_antenna(&ctx, &config).await.unwrap();
            println!("drift {:?}, {:.3} radiated", results.s11_drift, results.far_field.as_ref().unwrap().efficiency());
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
    let results = simulate_antenna(&ctx, &config).await.unwrap();
    let worst = results.worst_s11_db(2.4e9, 2.4835e9).unwrap();
    println!("{:?}, {worst} dB", results.resonance());
    assert!(worst < -12.0, "{worst} dB");

    let arm = StraightArm::bluetooth();
    let longer = StraightArm { arm_length_m: arm.arm_length_m + 2.0e-3, ..arm };
    let longer = InvertedFConfig { shape: InvertedFShape::Straight(longer), ..config };
    let longer = simulate_antenna(&ctx, &longer).await.unwrap();
    let moved = longer.resonance().unwrap().freq_hz / results.resonance().unwrap().freq_hz;
    assert!((0.85..0.97).contains(&moved), "{moved}");
}

#[pollster::test]
async fn gpu_the_default_meander_covers_bluetooth_and_deeper_folds_resonate_lower() {
    let ctx = get_test_context().await;
    let config = InvertedFConfig::meandered_bluetooth();
    let results = simulate_antenna(&ctx, &config).await.unwrap();
    let worst = results.worst_s11_db(2.4e9, 2.4835e9).unwrap();
    let efficiency = results.far_field.as_ref().unwrap().efficiency();
    println!("{:?}, {worst} dB, {efficiency} radiated, drift {:?}", results.resonance(), results.s11_drift);
    assert_eq!(results.was_long_enough(), Some(true));
    assert!(worst < -12.0, "{worst} dB");
    assert!((0.75..0.9).contains(&efficiency), "{efficiency}");

    let arm = MeanderedArm::bluetooth();
    let deeper = MeanderedArm { fold_depth_m: arm.fold_depth_m + 0.5e-3, ..arm };
    let deeper = InvertedFConfig { shape: InvertedFShape::Meandered(deeper), ..config };
    let deeper = simulate_antenna(&ctx, &deeper).await.unwrap();
    let moved = deeper.resonance().unwrap().freq_hz / results.resonance().unwrap().freq_hz;
    assert!((0.85..0.97).contains(&moved), "{moved}");
}

/// The field of a slot is partly in the board and partly in air, so its resonance lies between that in air and that with a
/// board that fills all of one side.
#[pollster::test]
async fn gpu_the_default_slot_covers_bluetooth_and_a_longer_one_resonates_lower() {
    let ctx = get_test_context().await;
    let config = SlotConfig::bluetooth();
    let results = simulate_antenna(&ctx, &config).await.unwrap();
    let worst = results.worst_s11_db(2.4e9, 2.4835e9).unwrap();
    let far_field = results.far_field.as_ref().unwrap();
    println!("{:?}, {worst} dB, {} dBi, {} dB", results.resonance(), far_field.peak_dbi(), far_field.front_to_back_db());
    assert!(worst < -12.0, "{worst} dB");
    assert!(far_field.front_to_back_db().abs() < 1.5, "it radiates to both sides");

    let resonance_hz = results.resonance().unwrap().freq_hz;
    let in_air = config.half_wave_hz();
    let half_full = in_air / (0.5 * (SlotMicrostrip::bluetooth().epsilon_r + 1.0)).sqrt();
    assert!((half_full..in_air).contains(&resonance_hz), "{resonance_hz} is not in {half_full}..{in_air}");

    let longer = SlotConfig { slot_length_m: 1.1 * config.slot_length_m, ..config };
    let longer = simulate_antenna(&ctx, &longer).await.unwrap();
    let moved = longer.resonance().unwrap().freq_hz / resonance_hz;
    assert!((0.85..0.97).contains(&moved), "{moved}");
}

/// For the trace, the slot and the stub behind it are in series. So another stub must change only the reactance, by as
/// much as the formula of a line with an open end says, and leave the resistance alone.
#[pollster::test]
async fn gpu_the_stub_of_a_slot_adds_the_reactance_of_an_open_line() {
    let ctx = get_test_context().await;
    let line = SlotMicrostrip { loss_tangent: 0.0, ..SlotMicrostrip::bluetooth() };
    let feed = line.feed_line().unwrap();
    let z0 = Complex64::from(feed.z0_ohms);
    let beta = |f: f64| std::f64::consts::TAU * f / feed.phase_velocity_m_s;
    let (lengths, freqs) = ([10.0e-3, 17.0e-3, 22.0e-3], [2.2e9, 2.44e9, 2.7e9]);

    // What the trace sees where it crosses the middle of the slot, for each stub and frequency
    let mut seen = Vec::new();
    for stub_length_m in lengths {
        let slot = SlotConfig { copper_roughness_m: None, ..SlotConfig::bluetooth() };
        let config = with_trace(&slot, SlotMicrostrip { stub_length_m, ..line });
        let from_port = config.slot_center_m()[1] - config.port_center_m()[1];
        let results = simulate_antenna(&ctx, &config).await.unwrap();
        seen.push(freqs.map(|f| {
            let z = results.match_at(f).unwrap().1;
            let gamma = (z - z0) / (z + z0) * Complex64::from_polar(1.0, 2.0 * beta(f) * from_port);
            z0 * (1.0 + gamma) / (1.0 - gamma)
        }));
    }
    for (i, f) in freqs.into_iter().enumerate() {
        let stub_ohms = |length: f64| -feed.z0_ohms / (beta(f) * length).tan();
        let reference = seen[1][i];
        for k in [0, 2] {
            let changed = seen[k][i] - reference;
            let expected = stub_ohms(lengths[k]) - stub_ohms(lengths[1]);
            println!(
                "{:.2} GHz, {:.0} mm: {changed:.1} Ω, by formula {expected:.1}j Ω (the slot has {:.0} Ω)",
                f * 1e-9, lengths[k] * 1e3, reference.re
            );
            assert!((changed.im - expected).abs() < 0.2 * expected.abs(), "{changed} instead of {expected}j");
            assert!(changed.re.abs() < 0.05 * reference.re, "{changed} changes the resistance of {reference}");
        }
    }
}

#[test]
fn every_length_that_is_tried_gives_an_antenna_and_all_else_stays() {
    for config in small().into_iter().chain([InvertedFConfig::meandered_bluetooth().into()]) {
        let length_m = config.length_m().unwrap();
        let (shortest, longest) = config.param_bounds(AntennaParam::Length);
        assert!(shortest < 0.96 * length_m && longest > 1.1 * length_m, "{shortest}..{longest} around {length_m}");
        for end in [shortest, longest] {
            let mut other = config.clone();
            other.set_param(AntennaParam::Length, end);
            other.validate().unwrap();
            assert!((other.length_m().unwrap() - end).abs() < 1e-9, "the ends are whole steps");
            other.set_param(AntennaParam::Length, length_m);
            assert!((other.length_m().unwrap() - length_m).abs() < 1e-9);
        }
        assert_eq!(config.tuning().unwrap().next_config(), Some(config), "it starts with the antenna as it is");
    }
    // The board ends 2 mm past the arm
    let board = InvertedFConfig { board_width_m: 25.0e-3, ..InvertedFConfig::bluetooth() };
    assert!((AntennaConfig::from(board).param_bounds(AntennaParam::Length).1 - 23.0e-3).abs() < 1e-9);
    assert!(AntennaConfig::from(InvertedFConfig::ti_cc2430db()).tuning().is_err(), "its sizes are given");
    let impossible = PatchConfig { epsilon_r: 0.5, ..PatchConfig::rogers_10ghz() };
    assert!(AntennaConfig::from(impossible).tuning().is_err());
}

fn print_runs(tuning: &AntennaTuning) {
    let runs = tuning.points().iter().map(|run| (run.config.length_m().unwrap() * 1e3, run.measured_value * 1e-9));
    println!("{:?}: {:.3?} mm and GHz", tuning.status(), runs.collect::<Vec<_>>());
}

/// The short patch is matched better by a mode across its width than by the one along its length, which is the right one.
#[pollster::test]
async fn gpu_a_length_is_found_for_the_target() {
    let ctx = get_test_context().await;
    let arm = StraightArm::bluetooth();
    let arm = StraightArm { arm_length_m: 1.15 * arm.arm_length_m, ..arm };
    let too_long = InvertedFConfig {
        shape: InvertedFShape::Straight(arm),
        resolution_m: 1.2e-3,
        edge_cell_m: 0.4e-3,
        ..InvertedFConfig::bluetooth()
    };
    let patch = PatchConfig { target_hz: 11.5e9, resolution_m: 0.45e-3, ..PatchConfig::rogers_10ghz() };
    let mut slot = SlotConfig { resolution_m: 1.6e-3, ..SlotConfig::bluetooth() };
    slot.set_target_hz(2.2e9);
    let shallow = MeanderedArm { fold_depth_m: 2.2e-3, ..MeanderedArm::bluetooth() };
    let meander = InvertedFConfig {
        shape: InvertedFShape::Meandered(shallow),
        resolution_m: 1.2e-3,
        edge_cell_m: 0.3e-3,
        ..InvertedFConfig::meandered_bluetooth()
    };
    for config in [AntennaConfig::from(too_long), patch.into(), slot.into(), meander.into()] {
        let tuning = tune_antenna(&ctx, config.clone()).await.unwrap();
        print_runs(&tuning);
        let (first, best, target_hz) = (&tuning.points()[0], tuning.best().unwrap(), config.target_hz());
        let off = first.target_error.abs() / target_hz;
        assert!((0.05..0.15).contains(&off), "it starts {off} off");
        assert!(best.target_error.abs() < 0.005 * target_hz, "{} Hz off", best.target_error);
        assert!(tuning.points().len() <= 4);
        let resonance_hz = best.results.resonance().unwrap().freq_hz;
        assert_eq!(resonance_hz - target_hz, best.target_error);
    }
}

/// The feed of the slot is so far out that the slot can't get much shorter.
#[pollster::test]
async fn gpu_a_target_out_of_reach_gives_the_length_that_comes_closest() {
    let ctx = get_test_context().await;
    let mut slot = SlotConfig { resolution_m: 1.6e-3, ..SlotConfig::bluetooth() };
    slot.set_target_hz(3.4e9);
    let tuning = tune_antenna(&ctx, slot).await.unwrap();
    print_runs(&tuning);
    assert!(matches!(tuning.status(), SearchStatus::OutOfBounds { .. }));
    let best = tuning.best().unwrap();
    assert!((best.config.length_m().unwrap() - 37.0e-3).abs() < 1e-9 && best.target_error < 0.0);
}

/// All power that goes in has to come out again, whatever the antenna and its feed are like.
#[pollster::test]
async fn gpu_without_losses_all_power_is_radiated() {
    let ctx = get_test_context().await;
    let perfect = None;
    let patch = PatchConfig { loss_tangent: 0.0, copper_roughness_m: perfect, resolution_m: 0.45e-3, ..PatchConfig::rogers_10ghz() };
    let inverted_f = InvertedFConfig {
        loss_tangent: 0.0,
        copper_roughness_m: perfect,
        resolution_m: 1.2e-3,
        edge_cell_m: 0.4e-3,
        ..InvertedFConfig::bluetooth()
    };
    let slot = SlotConfig { copper_roughness_m: perfect, resolution_m: 1.2e-3, ..SlotConfig::bluetooth() };
    let slot = with_trace(&slot, SlotMicrostrip { loss_tangent: 0.0, ..SlotMicrostrip::bluetooth() });
    for config in [AntennaConfig::from(patch), inverted_f.into(), slot.into(), SlotConfig::bare_plate_10ghz().into()] {
        let far_field = simulate_antenna(&ctx, &config).await.unwrap().far_field.unwrap();
        let (directivity, gain, realized) = (far_field.peak_dbi(), far_field.gain_dbi(), far_field.realized_gain_dbi());
        println!("{:.2} %, {directivity:.2} {gain:.2} {realized:.2} dBi", 100.0 * far_field.efficiency());
        assert!((far_field.efficiency() - 1.0).abs() < 0.01);
        assert!((gain - directivity).abs() < 0.05 && realized < gain);
        // The same number from the solver's own function, in the best of the directions on the sphere
        let all = far_field.sphere.realized_gain_dbi(&[far_field.power.available]);
        let highest = all.into_iter().fold(f64::NEG_INFINITY, f64::max);
        assert!((highest - realized).abs() < 0.05, "{highest} {realized}");
    }
}

#[pollster::test]
async fn gpu_the_losses_of_a_patch_cost_what_its_formula_says() {
    let ctx = get_test_context().await;
    let perfect = PatchConfig {
        loss_tangent: 0.0,
        copper_roughness_m: None,
        resolution_m: 0.45e-3,
        ..PatchConfig::rogers_10ghz()
    };
    for (loss_tangent, copper_roughness_m, most_off) in [(0.01, None, 0.07), (0.02, None, 0.09), (0.0, Some(0.0), 0.02)] {
        let config = PatchConfig { loss_tangent, copper_roughness_m, ..perfect.clone() };
        let expected = config.estimated_efficiency();
        let results = simulate_antenna(&ctx, &config).await.unwrap();
        let efficiency = results.far_field.unwrap().efficiency();
        println!("tan {loss_tangent}, copper {copper_roughness_m:?}: {efficiency:.3}, by formula {expected:.3}");
        // The feed loses some too, which the formula leaves out
        assert!(efficiency < expected && expected - efficiency < most_off);
    }
}
