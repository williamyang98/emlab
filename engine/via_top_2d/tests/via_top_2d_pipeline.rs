use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use via_top_2d::{
    GroundReturn2d, SearchStatus, StitchingCage2d, ViaTop2dConfig, 
    ViaTopAnalytics2d, ViaTopSearchParam, ViaTopSearchSpec, ViaTopSearchTarget, ViaTopTopology,
    parametric_search_sync, run_sync,
};

#[test]
fn single_ended_antipad_matches_exact_coax_formula() {
    let cfg = ViaTop2dConfig::single_ended_antipad_50ohm_fr4();
    let res = run_sync(&cfg).unwrap();

    let z0 = res.modes().single.unwrap().z0_ohms;
    let eps = res.modes().single.unwrap().eps_eff;
    let Some(ViaTopAnalytics2d::SingleEnded { z0_ohms: ref_z0, .. }) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected SingleEnded coax analytics");
    };

    let rel_err = ((z0 - ref_z0) / ref_z0).abs();
    assert!(
        rel_err < 0.05,
        "coax antipad Z0={z0:.2} ohm vs exact {ref_z0:.2} ohm ({:.1}% err)",
        rel_err * 100.0
    );
    assert!((eps - 4.4).abs() < 0.02, "expected eps_eff ~4.4, got {eps}");
    assert!(res.solutions[0].1.max_residual() < 1e-10);
}

#[test]
fn single_ended_stitching_cage_matches_2d_bem() {
    let cfg = ViaTop2dConfig::single_ended_cage_50ohm_fr4();
    let res = run_sync(&cfg).unwrap();

    let z0 = res.modes().single.unwrap().z0_ohms;
    let Some(ViaTopAnalytics2d::SingleEnded { z0_ohms: ref_z0, .. }) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected SingleEnded cage analytics");
    };

    let rel_err = ((z0 - ref_z0) / ref_z0).abs();
    assert!(
        rel_err < 0.06,
        "stitched cage Z0={z0:.2} ohm vs 2D BEM {ref_z0:.2} ohm ({:.1}% err)",
        rel_err * 100.0
    );
    assert!((res.modes().single.unwrap().eps_eff - 4.4).abs() < 0.02);
}

#[test]
fn differential_two_arc_cage_matches_2d_bem() {
    let cfg = ViaTop2dConfig::diff_coax_cage_100ohm_fr4();
    let res = run_sync(&cfg).unwrap();

    let z_diff = res.modes().differential().unwrap().z0_ohms;
    let z_odd = res.modes().odd.unwrap().z0_ohms;
    let z_even = res.modes().even.unwrap().z0_ohms;
    let Some(ViaTopAnalytics2d::Differential(ref_d)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected Differential analytics");
    };

    assert!(z_odd < z_even, "expected Z_odd ({z_odd}) < Z_even ({z_even})");
    let rel_err = ((z_diff - ref_d.z_diff_ohms) / ref_d.z_diff_ohms).abs();
    assert!(
        rel_err < 0.07,
        "diff cage Z_diff={z_diff:.2} ohm vs 2D BEM {:.2} ohm ({:.1}% err)",
        ref_d.z_diff_ohms,
        rel_err * 100.0
    );
    assert!((res.modes().odd.unwrap().eps_eff - 4.4).abs() < 0.02);
    assert_eq!(res.solutions.len(), 2);
}

#[test]
fn differential_unstitched_pair_matches_2d_bem() {
    let cfg = ViaTop2dConfig::diff_unstitched_100ohm_fr4();
    let res = run_sync(&cfg).unwrap();

    let z_diff = res.modes().differential().unwrap().z0_ohms;
    let Some(ViaTopAnalytics2d::Differential(ref_d)) = cfg.analytics().and_then(Result::ok) else {
        panic!("expected Differential analytics");
    };

    let rel_err = ((z_diff - ref_d.z_diff_ohms) / ref_d.z_diff_ohms).abs();
    assert!(
        rel_err < 0.08,
        "unstitched diff Z_diff={z_diff:.2} ohm vs 2D BEM {:.2} ohm ({:.1}% err)",
        ref_d.z_diff_ohms,
        rel_err * 100.0
    );
}

#[test]
fn rejects_invalid_configs_and_verifies_horizontal_diff_scene_geometry() {
    // 1. Single-ended with no ground return -> rejected
    let mut bad = ViaTop2dConfig::single_ended_cage_50ohm_fr4();
    bad.ground_return = GroundReturn2d::None;
    assert!(bad.validate().is_err());

    // 2. Overlapping differential barrels -> rejected
    let mut overlap = ViaTop2dConfig::diff_coax_cage_100ohm_fr4();
    overlap.topology = ViaTopTopology::Differential { via_pitch_m: 0.25e-3 };
    assert!(overlap.validate().is_err());

    // 3. Stitching rod overlapping barrel -> rejected
    let mut bad_rod = ViaTop2dConfig::single_ended_cage_50ohm_fr4();
    bad_rod.ground_return = GroundReturn2d::StitchingCage(StitchingCage2d {
        count: 4,
        cage_radius_m: 0.30e-3,
        rod_diameter_m: 0.30e-3,
        angle_offset_rad: 0.0,
    });
    assert!(bad_rod.validate().is_err());

    // 4. Antipad <= barrel -> rejected
    let mut bad_anti = ViaTop2dConfig::single_ended_antipad_50ohm_fr4();
    bad_anti.ground_return = GroundReturn2d::AntipadPlane {
        antipad_diameter_m: 0.25e-3,
    };
    assert!(bad_anti.validate().is_err());

    // 5. ContinuousScene2d geometry probe on horizontal differential antipad
    let cfg = ViaTop2dConfig::diff_antipad_100ohm_fr4();
    let scene = cfg.build().unwrap();
    let gnd = scene.net_by_name("gnd").unwrap();
    let sig_p = scene.net_by_name("sig_p").unwrap();
    let sig_n = scene.net_by_name("sig_n").unwrap();

    // Barrels at (-0.5 mm, 0) and (+0.5 mm, 0)
    assert_eq!(scene.eval_conductor([-0.5e-3, 0.0], 0.0, 0.0), Some(sig_p));
    assert_eq!(scene.eval_conductor([0.5e-3, 0.0], 0.0, 0.0), Some(sig_n));
    // Midpoint (0, 0) lies inside overlapping figure-8 antipad (DA=1.4 mm > P=1.0 mm) -> dielectric
    assert_eq!(scene.eval_conductor([0.0, 0.0], 0.0, 0.0), None);
    let er_mid = scene.material(scene.eval_dielectric([0.0, 0.0])).unwrap().epsilon_r;
    assert!((er_mid - 4.4).abs() < 1e-4);
    // Far outside antipad -> ground plane
    assert_eq!(scene.eval_conductor([0.0, 1.2e-3], 0.0, 0.0), Some(gnd));
}

#[test]
fn parametric_search_and_background_runner_work() {
    let mut cfg = ViaTop2dConfig::diff_coax_cage_100ohm_fr4();
    cfg.resolution_m = 0.04e-3;
    let param = ViaTopSearchParam::CageRadius;
    let spec = ViaTopSearchSpec {
        param,
        target: ViaTopSearchTarget::ZDiff,
        target_value: 100.0,
        tolerance: 0.75,
        bounds: param.default_bounds(&cfg),
        monotonicity: param.default_monotonicity(ViaTopSearchTarget::ZDiff),
        max_iterations: 10,
        min_param_step: 2e-6,
    };
    let (status, pts) = parametric_search_sync(&cfg, &spec).unwrap();
    assert!(
        matches!(status, SearchStatus::Converged { .. }),
        "expected convergence to 100 ohm, got {status:?}"
    );
    let best = &pts[status.best_index().unwrap()];
    assert!((best.measured_value - 100.0).abs() <= 0.75);

    // Non-blocking background runner matches synchronous solve
    let expected = run_sync(&cfg).unwrap();
    let notified = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&notified);
    let mut runner = cfg.prepare().unwrap().start(move || {
        flag.store(true, Ordering::SeqCst);
    });
    let res = loop {
        if let Some(r) = runner.poll() {
            break r.unwrap();
        }
        std::thread::yield_now();
    };
    assert!(notified.load(Ordering::SeqCst));
    assert!((res.modes().differential().unwrap().z0_ohms - expected.modes().differential().unwrap().z0_ohms).abs() < 1e-12);
}
