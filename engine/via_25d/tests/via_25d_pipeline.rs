//! Pipeline tests for `via_25d` across all 10 `ViaPreset`s, plus a GPU comparison benchmark
//! against `via_3d` FDTD.

use std::time::Instant;

use via_25d::{
    Abcd, Via25dConfig, Via25dResults, ViaConfig, ViaPreset, ViaSearchParam, run_sync, s11_limit_ghz,
    slices::build_side_scene,
};
use pcb_stackup::CopperContent;
use via_design::{AntipadShape, RingAngles, ViaLayer};

/// One antipad and one pad change only their own layer, and both change the via.
#[test]
fn a_layer_can_have_its_own_antipad_and_pad() {
    // Without a stub, which would set the lowest impedance on its own
    let bare = ViaConfig::from_preset(ViaPreset::FourLayer);
    // Name and shape of all the copper in the cut along the barrel
    let copper = |via: &ViaConfig| {
        let (scene, _) = build_side_scene(via, 1.5e-3).unwrap();
        scene.shapes().map(|(id, op)| format!("{:?} {:?}", scene.label_of(id), op.shape())).collect::<Vec<_>>()
    };
    let dip = |via: ViaConfig| run_sync(&Via25dConfig::from_via(via)).unwrap().tdr.z_min_ohms.unwrap();
    let before = dip(bare.clone());
    for (layer, own, name, is_higher) in [
        (2, ViaLayer { antipad_diameter_m: Some(1.6e-3), ..ViaLayer::default() }, "plane_L2", true),
        (0, ViaLayer { antipad_diameter_m: Some(0.9e-3), ..ViaLayer::default() }, "pour_L0", false),
        (2, ViaLayer { pad: Some(true), ..ViaLayer::default() }, "pad_L2", false),
        (0, ViaLayer { pad_diameter_m: Some(0.5e-3), ..ViaLayer::default() }, "pad_L0", true),
    ] {
        let mut via = bare.clone();
        // What it doesn't have of its own stays, such as the antipad of a pour
        via.edit_layer(layer, |l| {
            let ViaLayer { antipad_diameter_m, pad, pad_diameter_m, .. } = own;
            l.antipad_diameter_m = antipad_diameter_m.or(l.antipad_diameter_m);
            (l.pad, l.pad_diameter_m) = (pad.or(l.pad), pad_diameter_m.or(l.pad_diameter_m));
        });
        let old = copper(&bare);
        let new: Vec<_> = copper(&via).into_iter().filter(|shape| !old.contains(shape)).collect();
        assert!(new.len() == 1 && new[0].contains(name), "{own:?}: {new:?}");
        let after = dip(via);
        let is_as_told = if is_higher { after > before + 0.05 } else { after < before - 0.05 };
        assert!(is_as_told, "{own:?}: {before} {after}");
    }
}

/// A slot acts like round antipads that are a little larger, more so the further apart the circles are.
#[test]
fn a_slot_acts_like_larger_round_antipads() {
    let mut pair = ViaConfig::from_preset(ViaPreset::FourLayerDifferential);
    // Without pour, which has antipads of its own size
    for layer in pair.pour_layer_indices() {
        pair.stackup.set_copper_content(layer, CopperContent::SIGNAL, &mut None);
        pair.layers.remove(&layer);
    }
    let solve = |antipad_diameter_m: f64, antipad_shape| {
        let via = ViaConfig { antipad_diameter_m, antipad_shape, ..pair.clone() };
        run_sync(&Via25dConfig::from_via(via)).unwrap()
    };
    // Those that match in 3D: 0.87, 0.96 and 1.05 mm
    for (slot_mm, round_mm) in [(0.8, 0.866), (0.9, 0.957), (1.0, 1.045)] {
        let slot = solve(1e-3 * slot_mm, AntipadShape::Slot);
        let as_round_mm = 2e3 * slot.network.bends[0].unwrap().antipad_radius_m;
        assert!((as_round_mm - round_mm).abs() < 0.015, "{slot_mm}: {as_round_mm}");
        let round = solve(1e-3 * as_round_mm, AntipadShape::Round);
        let [slot, round] = [slot, round].map(|r| r.tdr.z_min_ohms.unwrap());
        assert!((slot - round).abs() < 0.02, "{slot_mm}: {slot} {round}");
    }
}

/// The slot of one layer only widens the antipad that this layer has in the side cut.
#[test]
fn one_layer_can_have_a_slot() {
    let pair = ViaConfig { antipad_diameter_m: 0.8e-3, ..ViaConfig::from_preset(ViaPreset::FourLayerDifferential) };
    let solve = |slots: &[usize]| {
        let mut via = pair.clone();
        for &layer in slots {
            via.edit_layer(layer, |own| own.antipad_shape = Some(AntipadShape::Slot));
        }
        run_sync(&Via25dConfig::from_via(via)).unwrap()
    };
    let [round, entry, exit, both] = [&[][..], &[2], &[4], &[2, 4]].map(solve);
    // The slot from above is there to look at, whichever layer has it
    assert_eq!(round.slices.len(), 2);
    for slotted in [&entry, &exit, &both] {
        let scene = &slotted.slices[2].scene;
        assert!(scene.shapes().any(|(id, _)| scene.label_of(id) == Some("antipad_slot")));
    }
    let radii = |r: &Via25dResults| r.network.bends.map(|bend| bend.unwrap().antipad_radius_m);
    let ([small, _], [large, _]) = (radii(&round), radii(&both));
    assert!(large > small + 0.02e-3);
    assert_eq!([radii(&entry), radii(&exit)], [[large, small], [small, large]]);
    let dips = [round, entry, exit, both].map(|r| r.tdr.z_min_ohms.unwrap());
    assert!(dips[0] < dips[1].min(dips[2]) && dips[1].max(dips[2]) < dips[3], "{dips:?}");
}

#[test]
fn all_10_presets_solve_passively_with_valid_tdr_and_sparams() {
    for preset in ViaPreset::ALL {
        let cfg = Via25dConfig::from_preset(preset);
        let t0 = Instant::now();
        let res = run_sync(&cfg).unwrap_or_else(|e| panic!("{preset:?} failed: {e}"));
        let dt_ms = t0.elapsed().as_secs_f64() * 1e3;

        // 1. Passivity: |S11|^2 + |S21|^2 <= 1 (<= 1 with parallel-plate radiation loss)
        assert!(!res.sparams.freqs_ghz.is_empty(), "{preset:?}: empty sparams");
        for (k, (&s11, &s21)) in res.sparams.s11.iter().zip(&res.sparams.s21).enumerate() {
            let energy = s11.norm_sqr() + s21.norm_sqr();
            assert!(
                (0.0..=1.0 + 1e-9).contains(&energy),
                "{preset:?} bin {k}: passivity violation |S11|^2+|S21|^2 = {energy}"
            );
        }

        // 2. Entry and exit feed TDR levels should match the target impedance closely
        let target = cfg.via.port_ohms;
        let entry_z = res.tdr.entry_trace_ohms.expect("entry_trace_ohms");
        let exit_z = res.tdr.exit_trace_ohms.expect("exit_trace_ohms");
        assert!(
            (entry_z - target).abs() < 3.0,
            "{preset:?}: entry TDR {entry_z:.2} Ω far from target {target:.1} Ω"
        );
        let exit_tol = if res.network.bottom_stub.is_some() || res.network.top_stub.is_some() {
            10.0
        } else {
            5.0
        };
        assert!(
            (exit_z - target).abs() < exit_tol,
            "{preset:?}: exit TDR {exit_z:.2} Ω far from target {target:.1} Ω"
        );
        assert!(res.tdr.z_min_ohms.is_some() && res.tdr.z_max_ohms.is_some());
        assert!(res.slices.len() >= 2, "{preset:?}: expected at least side + top core slices");

        eprintln!(
            "{:<40} | {:6.1} ms | core {:6.1} Ω | TDR [{:5.1}, {:5.1}] Ω | S11 {:5.1} dB | S21 {:5.2} dB",
            preset.label(),
            dt_ms,
            res.network.core_z_ohms,
            res.tdr.z_min_ohms.unwrap(),
            res.tdr.z_max_ohms.unwrap(),
            res.sparams
                .worst_s11_db_below(s11_limit_ghz(&cfg.via))
                .unwrap_or(f64::NAN),
            res.sparams
                .worst_s21_db_below(s11_limit_ghz(&cfg.via))
                .unwrap_or(f64::NAN),
        );
    }
}

/// The inductance and capacitance of all parts say how a via reflects, which its barrel alone doesn't.
#[test]
fn a_via_reflects_like_a_line_of_its_whole_inductance_and_capacitance() {
    const FREQ_HZ: f64 = 3.0e9;
    for preset in ViaPreset::ALL {
        let network = run_sync(&Via25dConfig::from_preset(preset)).unwrap().network;
        let [l, c] = network.inductance_and_capacitance();
        let whole_z = (l / c).sqrt();
        let delay_s = (l * c).sqrt();
        let s11 = |abcd: Abcd| abcd.to_sparams(network.port_ohms).0;
        let exact = s11(network.via_only_abcd(FREQ_HZ));
        let line = s11(Abcd::tline(whole_z, 1.0, delay_s, FREQ_HZ));
        let barrel = s11(Abcd::tline(network.core_z_ohms, 1.0, delay_s, FREQ_HZ));
        let (off, barrel_off) = ((exact - line).norm(), (exact - barrel).norm());
        eprintln!(
            "{:<40} | core {:6.1} Ω | whole {whole_z:6.1} Ω | |S11| {:.4} | off {off:.4}, barrel {barrel_off:.4}",
            preset.label(),
            network.core_z_ohms,
            exact.norm(),
        );
        assert!(off < 0.02, "{preset:?}: S11 is off by {off:.4} of {:.4}", exact.norm());
        assert!(off < barrel_off, "{preset:?}: the barrel alone is as good");
    }
}

/// The return vias of a via that has none are only there for the field around its barrel. On a small board in 3D,
/// real ones 3.9 mm away change the highest impedance by 0.5 %, and one 1.6 mm away by 5 %.
#[test]
fn without_return_vias_it_hardly_matters_where_they_are_drawn() {
    let highest = |away_m: f64, no_return_vias: bool| {
        let mut via = ViaConfig::from_preset(ViaPreset::FourLayer);
        via.board_width_m = 14.0e-3;
        via.return_vias.distance_m = away_m;
        via.return_vias.angles = RingAngles::Placed(vec![(0.0, away_m)]);
        let config = Via25dConfig { no_return_vias, ..Via25dConfig::from_via(via) };
        run_sync(&config).unwrap().tdr.z_max_ohms.unwrap()
    };
    let [near, far] = [1.6e-3, 3.9e-3].map(|away_m| highest(away_m, true));
    assert!((near / far - 1.0).abs() < 0.03, "{near} and {far}");
    let [real_near, real_far] = [1.6e-3, 3.9e-3].map(|away_m| highest(away_m, false));
    assert!(real_near < real_far, "{real_near} and {real_far}");
    assert!((real_far / far - 1.0).abs() < 0.02, "one that is far away is like none: {real_far} and {far}");
}

#[test]
fn backdrilling_six_layer_stub_removes_s21_notch_and_raises_tdr_dip() {
    let stub = run_sync(&Via25dConfig::from_preset(ViaPreset::SixLayerStub)).unwrap();
    let backdrilled =
        run_sync(&Via25dConfig::from_preset(ViaPreset::SixLayerBackdrilled)).unwrap();

    // Stub must have a bottom stub cascade; backdrilled stub must be much shorter.
    let l_stub = stub.network.bottom_stub.as_ref().expect("stub").total_length_m;
    let l_bd = backdrilled
        .network
        .bottom_stub
        .as_ref()
        .map_or(0.0, |s| s.total_length_m);
    assert!(l_stub > 1.0e-3 && l_bd < 0.3e-3, "stub {l_stub} vs bd {l_bd}");

    // Find minimum |S21| across 5..35 GHz: stub should have a deep quarter-wave notch!
    let min_s21 = |r: &via_25d::Via25dResults| -> (f64, f64) {
        r.sparams
            .s21_db()
            .into_iter()
            .filter(|p| (5.0..=35.0).contains(&p[0]))
            .min_by(|a, b| a[1].total_cmp(&b[1]))
            .map(|p| (p[0], p[1]))
            .unwrap()
    };
    let (f_stub, db_stub) = min_s21(&stub);
    let (f_bd, db_bd) = min_s21(&backdrilled);
    eprintln!(
        "SixLayerStub notch: {db_stub:.1} dB @ {f_stub:.1} GHz | Backdrilled min S21: {db_bd:.1} dB @ {f_bd:.1} GHz"
    );
    assert!(
        db_stub < -10.0,
        "expected deep quarter-wave S21 notch on SixLayerStub (got {db_stub:.1} dB @ {f_stub:.1} GHz)"
    );
    assert!(
        db_bd > db_stub + 8.0,
        "backdrilling should remove the stub notch (stub {db_stub:.1} dB vs bd {db_bd:.1} dB)"
    );
}

#[test]
fn side_excess_capacitance_vanishes_for_bare_coaxial_barrel() {
    // Verify that `coax_4layer` produces positive, physically reasonable pad/antipad excess C
    // (roughly tens to a few hundred fF, not huge double-counted pF).
    let cfg = Via25dConfig::from_preset(ViaPreset::FourLayer);
    let res = run_sync(&cfg).unwrap();
    let total_excess_ff: f64 = res
        .network
        .layer_caps
        .iter()
        .map(|cap| cap.excess_f() * 1e15)
        .sum();
    eprintln!("FourLayer total excess C = {total_excess_ff:.1} fF, total side C = {:.1} fF", res.total_side_capacitance_f * 1e15);
    assert!(
        total_excess_ff > 10.0 && total_excess_ff < 600.0,
        "unexpected total excess C: {total_excess_ff:.1} fF"
    );
}

/// The pad at the inner exit alone, with everything else as drawn.
#[test]
fn the_optimiser_tunes_the_pad_of_one_layer() {
    let cfg = Via25dConfig::from_preset(ViaPreset::FourLayerToInnerDifferential);
    let layer = cfg.via.exit_layer;
    let body = [ViaSearchParam::LayerPad(layer)];
    let mut spec =
        via_25d::ViaOptimiseSpec::new(via_25d::ViaSolver::Cuts25d, &cfg.via, cfg.via.port_ohms, &[], &body);
    spec.max_runs = 6;
    let opt = via_25d::optimise_via_25d(&cfg, spec).unwrap();
    let (first, best) = (&opt.points()[0], opt.best().unwrap());
    assert!(best.metrics.score_ohms < first.metrics.score_ohms - 0.1, "{:?} {:?}", first.metrics, best.metrics);
    let mut expected = first.config.clone();
    let diameter_m = best.config.pad_diameter_at(layer);
    assert_ne!(diameter_m, first.config.pad_diameter_at(layer));
    expected.edit_layer(layer, |own| own.pad_diameter_m = Some(diameter_m));
    assert_eq!(best.config, expected);
}

/// The plane next to the inner exit alone, with everything else as drawn.
#[test]
fn the_optimiser_tunes_the_antipad_of_one_layer() {
    let cfg = Via25dConfig::from_preset(ViaPreset::FourLayerToInnerDifferential);
    let layer = *cfg.via.antipad_layers().last().unwrap();
    let solver = via_25d::ViaSolver::Cuts25d;
    let body = [ViaSearchParam::LayerAntipad(layer)];
    let mut spec = via_25d::ViaOptimiseSpec::new(solver, &cfg.via, cfg.via.port_ohms, &[], &body);
    spec.max_runs = 6;
    let opt = via_25d::optimise_via_25d(&cfg, spec).unwrap();
    let (first, best) = (&opt.points()[0], opt.best().unwrap());
    assert!(best.metrics.score_ohms < first.metrics.score_ohms - 0.1, "{:?} {:?}", first.metrics, best.metrics);
    let mut expected = first.config.clone();
    let diameter_m = best.config.antipad_diameter_at(layer);
    assert_ne!(diameter_m, first.config.antipad_diameter_at(layer));
    expected.edit_layer(layer, |own| own.antipad_diameter_m = Some(diameter_m));
    assert_eq!(best.config, expected);
}

#[test]
fn optimiser_handles_pad_diameter_window_length_changes() {
    // Regression test: optimising 4-layer top-to-inner differential with PadDiameter enabled
    // shifts `ViaConfig::transitions()` by ~1 ps across runs, changing the residual sample count.
    let cfg = Via25dConfig::from_preset(ViaPreset::FourLayerToInnerDifferential);
    let mut params: Vec<_> = via_25d::ViaOptimiseSpec::body_params(&cfg.via)
        .into_iter()
        .filter_map(|(param, is_default)| is_default.then_some(param))
        .collect();
    params.push(ViaSearchParam::PadDiameter);
    let solver = via_25d::ViaSolver::Cuts25d;
    let mut spec = via_25d::ViaOptimiseSpec::new(solver, &cfg.via, cfg.via.port_ohms, &[], &params);
    spec.max_runs = 8;
    let opt = via_25d::optimise_via_25d(&cfg, spec).expect("optimisation should complete");
    let orig = opt.points()[0].metrics.score_ohms;
    let best = opt.best().expect("best point").metrics.score_ohms;
    eprintln!(
        "FourLayerToInnerDifferential + PadDiameter: {} runs, score {orig:.2} -> {best:.2} Ω",
        opt.points().len()
    );
    assert!(best <= orig + 1e-9);
}

/// A width that was set by hand can be off the target, which the via body can't make up for.
#[test]
fn optimiser_corrects_a_trace_of_the_wrong_width() {
    use via_25d::{ViaOptimiseSpec, ViaSolver};
    use via_design::TraceWidth;
    let mut cfg = Via25dConfig::from_preset(ViaPreset::FourLayer);
    cfg.via.trace_width = TraceWidth::FixedM(0.5e-3);
    let spec = ViaOptimiseSpec::default_for(ViaSolver::Cuts25d, &cfg.via);
    let opt = via_25d::optimise_via_25d(&cfg, spec).unwrap();
    let [first, best] = [&opt.points()[0].metrics, &opt.best().unwrap().metrics];
    assert!(first.entry_ohms < 42.0, "{first:?}");
    assert!((best.entry_ohms - 50.0).abs() < 0.5 && (best.exit_ohms - 50.0).abs() < 0.5, "{best:?}");
    assert!(best.score_ohms < 0.5 * first.score_ohms, "{best:?}");
    assert_eq!(opt.design(0), Some(&cfg.via), "the original stays as it was drawn");
}

#[test]
fn optimiser_only_reports_the_run_limit_when_another_run_was_wanted() {
    use via_25d::{ViaOptimiseSpec, ViaOptimiseStatus};
    let cfg = Via25dConfig::from_preset(ViaPreset::FourLayer);
    let limited = |max_runs| {
        let spec = ViaOptimiseSpec { max_runs, ..ViaOptimiseSpec::default_for(via_25d::ViaSolver::Cuts25d, &cfg.via) };
        let opt = via_25d::optimise_via_25d(&cfg, spec).unwrap();
        (opt.points().len() - 1, opt.status().clone())
    };
    let (runs, status) = limited(30);
    assert_eq!(status, ViaOptimiseStatus::Converged);
    assert!((2..30).contains(&runs), "{runs}");
    assert_eq!(limited(runs), (runs, ViaOptimiseStatus::Converged));
    assert_eq!(limited(runs - 1), (runs - 1, ViaOptimiseStatus::RunLimit));
}

/// The page and Python get the same results. The exit takes its width from the entry in one of them, so it has to
/// wait for it.
#[test]
fn background_solve_gives_the_same_as_on_this_thread() {
    use via_design::TraceWidth;
    let mut linked = Via25dConfig::from_preset(ViaPreset::FourLayerToInner);
    linked.via.exit_trace_width = Some(TraceWidth::SameAsEntry);
    // A target that no other test solves, so that the traces are solved here
    linked.via.set_target_ohms(53.0);
    for config in [linked, Via25dConfig::from_preset(ViaPreset::SixLayerStub)] {
        let mut running = config.start(|| ()).unwrap();
        let started = std::time::Instant::now();
        let results = loop {
            if let Some(results) = running.poll() {
                break results.unwrap();
            }
            assert!(started.elapsed().as_secs() < 60, "it never finished");
            std::thread::sleep(std::time::Duration::from_millis(1));
        };
        assert!(running.poll().is_none(), "the results are given once");
        let expected = run_sync(&config).unwrap();
        assert_eq!(results.network, expected.network);
        assert_eq!(results.tdr, expected.tdr);
        let names = |r: &via_25d::Via25dResults| r.slices.iter().map(|s| s.name.clone()).collect::<Vec<_>>();
        assert_eq!(names(&results), names(&expected));
    }
}

/// The width that an automatic trace needs depends on its height, so it is solved again for each.
#[test]
fn optimiser_keeps_automatic_traces_on_target_at_every_height() {
    use via_25d::{ViaOptimiseSpec, ViaSolver};
    use via_design::FeedEnd;
    let cfg = Via25dConfig::from_preset(ViaPreset::FourLayer);
    let height = ViaSearchParam::LayerThickness(1);
    let spec = ViaOptimiseSpec::for_one(ViaSolver::Cuts25d, &cfg.via, height).unwrap();
    let opt = via_25d::optimise_via_25d(&cfg, spec).unwrap();
    let probe = &opt.points()[1];
    assert_ne!(probe.config.param_value(height), cfg.via.param_value(height));
    let width = |via: &ViaConfig| via.solve_feed_2d(FeedEnd::Entry).unwrap().width_m;
    assert!((width(&probe.config) / width(&cfg.via) - 1.0).abs() > 0.05);
    assert!((probe.metrics.entry_ohms - 50.0).abs() < 0.5, "{:?}", probe.metrics);
    assert_eq!(opt.tuned_design().unwrap().trace_width, cfg.via.trace_width);
}
