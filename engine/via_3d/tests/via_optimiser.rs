//! Slow end-to-end tests of the via optimiser on 3D FDTD, one per kind of via in
//! @design(via_3d_optimiser). `gpu_optimiser_matches_the_single_ended_preset_on_fdtd` in
//! `via_pipeline.rs` is the quick one beside them, and the unit tests in `optimiser.rs` cover the
//! rules without a GPU.
//!
//! ```bash
//! cargo test --release -p via_3d --test via_optimiser -- --ignored --nocapture --test-threads=1
//! ```
//!
//! One thread, because the tests share one GPU; all of them take about 45 minutes. With `--nocapture` each prints its runs.

use gpu_common::tests::get_test_context;
use rf_math::SearchDesign as _;
use via_3d::{
    FeedEnd, TraceWidth, ViaConfig, ViaOptimiseSpec, ViaOptimiseStage, ViaOptimiseStatus, ViaOptimiser,
    ViaPreset, ViaSearchParam as Param, optimise_via_fdtd,
};

/// A preset on 0.1 mm cells, the coarsest that resolve these traces and drills.
fn preset(preset: ViaPreset) -> ViaConfig {
    ViaConfig { resolution_m: 0.1e-3, ..ViaConfig::from_preset(preset) }
}

/// The recommended parameters, without the fine-mesh confirmation.
fn default_spec(config: &ViaConfig) -> ViaOptimiseSpec {
    ViaOptimiseSpec { confirm_resolution_m: None, ..ViaOptimiseSpec::default_for(config) }
}

/// What a kind of via should reach. The limits leave room over what was measured when the tests
/// were written: remeshing moves the results a little whenever the geometry code changes.
struct Expect {
    /// Most the best score may be, as a fraction of the original's.
    score_ratio: f64,
    /// Most the via may miss the target by anywhere, as a fraction of it.
    via_peak: f64,
    /// Most either trace may miss the target by, as a fraction of it.
    trace: f64,
}

fn print_runs(opt: &ViaOptimiser) {
    for (i, p) in opt.points().iter().enumerate() {
        let m = &p.metrics;
        println!(
            "{}{i} {:<19} score {:5.2}  traces {:6.2} {:6.2}  via rms {:5.2} peak {:5.2}  S11 {:6.1} dB",
            if opt.best_index() == Some(i) { '*' } else { ' ' },
            p.stage.label(),
            m.score_ohms,
            m.entry_ohms,
            m.exit_ohms,
            m.via_rms_ohms,
            m.via_peak_ohms,
            m.worst_s11_db.unwrap_or(f64::NAN),
        );
    }
    println!("  {:?}, caveats {:?}", opt.status(), opt.caveats());
}

/// Optimises `config` and checks what must hold for every via.
fn optimise(config: &ViaConfig, spec: ViaOptimiseSpec, expect: &Expect) -> ViaOptimiser {
    pollster::block_on(async {
        let ctx = get_test_context().await;
        let opt = optimise_via_fdtd(&ctx, config, spec).await.unwrap();
        print_runs(&opt);
        check(config, &opt, expect);
        opt
    })
}

fn check(config: &ViaConfig, opt: &ViaOptimiser, expect: &Expect) {
    assert_eq!(*opt.status(), ViaOptimiseStatus::Converged);
    let spec = opt.spec();
    let (first, best) = (&opt.points()[0], opt.best().unwrap());
    let target = spec.target_ohms;

    // It is better, where it was asked to be.
    let (before, after) = (&first.metrics, &best.metrics);
    assert!(after.score_ohms < expect.score_ratio * before.score_ohms, "{before:?} -> {after:?}");
    assert!(after.via_peak_ohms < expect.via_peak * target, "{after:?}");
    if !spec.feed.is_empty() {
        for end in FeedEnd::ALL {
            assert!((after.trace_ohms(end) - target).abs() < expect.trace * target, "{after:?}");
        }
    }
    // Matching the TDR may cost return loss, but never without saying so.
    if after.worst_s11_db.unwrap() > before.worst_s11_db.unwrap() + 1.0 {
        assert!(opt.caveats().iter().any(|c| c.contains("S11")), "{:?}", opt.caveats());
    }

    // Every design tried is one the user could have drawn, inside the ranges given.
    for p in &opt.points()[1..] {
        p.config.validate().unwrap();
        for var in spec.feed.iter().chain(&spec.body) {
            let x = p.config.param_value(var.param).unwrap();
            let (lo, hi) = var.bounds;
            assert!((0.9999 * lo..=1.0001 * hi).contains(&x), "{:?} {:?} = {x}", p.stage, var.param);
        }
    }
    // Nothing but the chosen parameters moved.
    let mut undone = best.config.clone();
    for var in spec.feed.iter().chain(&spec.body) {
        undone.set_param(var.param, first.config.param_value(var.param).unwrap());
    }
    assert_eq!(undone, first.config);
    assert_eq!(opt.original(), config);

    // No run was spent on a design already tried.
    for (i, p) in opt.points().iter().enumerate() {
        assert!(opt.points()[..i].iter().all(|q| q.config != p.config), "run {i} repeats another");
    }
}

fn warm_started(opt: &ViaOptimiser) -> bool {
    opt.points().iter().any(|p| p.stage == ViaOptimiseStage::WarmStart)
}

/// Microstrip to microstrip through a core between two planes.
#[test]
#[ignore = "slow: 2 minutes"]
fn gpu_optimiser_single_ended_top_to_bottom() {
    let config = preset(ViaPreset::FourLayer);
    optimise(&config, default_spec(&config), &Expect { score_ratio: 0.6, via_peak: 0.1, trace: 0.02 });
}

/// The same path for a pair: pitch is tuned too, and the 2D core model gives the warm start.
#[test]
#[ignore = "slow: 7 minutes"]
fn gpu_optimiser_differential_top_to_bottom() {
    let config = preset(ViaPreset::FourLayerDifferential);
    let expect = Expect { score_ratio: 0.35, via_peak: 0.06, trace: 0.03 };
    let opt = optimise(&config, default_spec(&config), &expect);
    assert!(warm_started(&opt));
}

/// Microstrip to stripline: two widths of their own, and no core.
#[test]
#[ignore = "slow: 3 minutes"]
fn gpu_optimiser_single_ended_top_to_inner() {
    let config = preset(ViaPreset::FourLayerToInner);
    let expect = Expect { score_ratio: 0.6, via_peak: 0.1, trace: 0.02 };
    let opt = optimise(&config, default_spec(&config), &expect);
    let width = |end| opt.best().unwrap().config.trace_width_at(end).unwrap();
    assert!(width(FeedEnd::Exit) < 0.8 * width(FeedEnd::Entry));
}

/// A pair that changes to a stripline.
#[test]
#[ignore = "slow: 11 minutes"]
fn gpu_optimiser_differential_top_to_inner() {
    let config = preset(ViaPreset::FourLayerToInnerDifferential);
    let expect = Expect { score_ratio: 0.35, via_peak: 0.12, trace: 0.025 };
    let opt = optimise(&config, default_spec(&config), &expect);
    assert!(!warm_started(&opt), "no core for the 2D model to describe");
}

/// Stripline to stripline with no plane between them, and stubs above and below.
#[test]
#[ignore = "slow: 4 minutes"]
fn gpu_optimiser_inner_to_inner() {
    let config = preset(ViaPreset::SixLayerStriplineToStripline);
    optimise(&config, default_spec(&config), &Expect { score_ratio: 0.8, via_peak: 0.1, trace: 0.02 });
}

/// No planes at all: no core and no antipad.
#[test]
#[ignore = "slow: 5 minutes"]
fn gpu_optimiser_two_layer_differential() {
    let config = preset(ViaPreset::TwoLayerDifferential);
    let expect = Expect { score_ratio: 0.3, via_peak: 0.06, trace: 0.025 };
    let opt = optimise(&config, default_spec(&config), &expect);
    assert!(!warm_started(&opt));
    assert!(opt.spec().body.iter().all(|v| v.param != Param::AntipadRadius));
}

/// A stub's resonance is out of reach of every parameter. The optimiser must say so instead of
/// passing off its best as a match.
#[test]
#[ignore = "slow: 6 minutes"]
fn gpu_optimiser_admits_it_cannot_match_a_stub() {
    let config = preset(ViaPreset::SixLayerStub);
    let expect = Expect { score_ratio: 0.8, via_peak: 0.4, trace: 0.05 };
    let opt = optimise(&config, default_spec(&config), &expect);
    let caveats = opt.caveats();
    assert!(caveats.iter().any(|c| c.contains("cannot match it")), "{caveats:?}");
}

/// The gap in place of the widths, and the via left as drawn.
#[test]
#[ignore = "slow: 2 minutes"]
fn gpu_optimiser_tunes_a_pair_by_its_gap_alone() {
    let config = preset(ViaPreset::FourLayerDifferential);
    let spec = ViaOptimiseSpec {
        confirm_resolution_m: None,
        ..ViaOptimiseSpec::new(&config, 100.0, &[Param::TraceGap], &[])
    };
    let opt = optimise(&config, spec, &Expect { score_ratio: 1.0, via_peak: 0.3, trace: 0.025 });
    assert!(opt.best().unwrap().config.trace_gap_m() > config.trace_gap_m());
}

/// Only the antipad is left to tune, and the via loses energy between the planes. That shifts the
/// reading of the trace after it by 10 %, which must not be mistaken for a wrong width.
#[test]
#[ignore = "slow: 1 minute"]
fn gpu_optimiser_without_return_vias() {
    let config = preset(ViaPreset::FourLayerNoReturnVias);
    let spec = default_spec(&config);
    assert_eq!(spec.body.len(), 1);
    let expect = Expect { score_ratio: 0.95, via_peak: 0.25, trace: 0.15 };
    let opt = optimise(&config, spec, &expect);
    let best = opt.best().unwrap();
    assert!((best.metrics.entry_ohms - 50.0).abs() < 1.0, "{:?}", best.metrics);
    let [entry, exit] = FeedEnd::ALL.map(|end| best.config.trace_width_at(end).unwrap());
    assert!((exit / entry - 1.0).abs() < 1e-6, "the traces are the same line: {entry} {exit}");
    let caveats = opt.caveats();
    assert!(caveats.iter().any(|c| c.contains("loses energy")), "{caveats:?}");
}

/// Pad and antipad do nearly the same thing: fitting both must not send them to their limits.
/// The start is a bad guess as well: both traces the wrong width, and a tight antipad.
#[test]
#[ignore = "slow: 4 minutes"]
fn gpu_optimiser_recovers_from_a_poor_start_with_the_pad_tuned_too() {
    let mut config = preset(ViaPreset::FourLayerToInner);
    config.solve_auto_widths_2d().unwrap();
    let width = |end| config.trace_width_at(end).unwrap();
    let (entry, exit) = (1.4 * width(FeedEnd::Entry), 0.7 * width(FeedEnd::Exit));
    config.trace_width = TraceWidth::FixedM(entry);
    config.exit_trace_width = Some(TraceWidth::FixedM(exit));
    config.antipad_radius_m = 0.5 * config.pad_diameter_m + 0.1e-3;
    let body = [Param::RingRadius, Param::AntipadRadius, Param::PadDiameter];
    let spec = ViaOptimiseSpec {
        confirm_resolution_m: None,
        ..ViaOptimiseSpec::new(&config, 50.0, &ViaOptimiseSpec::TRACE_WIDTHS, &body)
    };
    let opt = optimise(&config, spec, &Expect { score_ratio: 0.3, via_peak: 0.1, trace: 0.02 });
    assert!(warm_started(&opt));
}
