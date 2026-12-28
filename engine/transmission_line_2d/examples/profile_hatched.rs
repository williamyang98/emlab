//! Solves lines over hatched planes in 2D and prints how long each part takes, and what the hatches change.
//!
//! ```text
//! cargo run --release -p transmission_line_2d --example profile_hatched -- [runs] [part of a name]
//! ```
//!
//! Defaults: 10 runs of every line. The times are those of the fastest run. The results have all digits, to compare
//! them with those of another version.

use std::collections::BTreeMap;

use line_design::{
    CoplanarGuard, GuardStitchingVias, HatchAngle, LineConfig, LinePreset, LineTopology, PlaneHatch, TraceEtch,
};
use pcb_stackup::PcbStackup;
use scope::timing;
use transmission_line_2d::{HatchEffect, Line2d};

fn lines() -> Vec<(&'static str, LineConfig)> {
    use LinePreset as P;
    let hatch = |bar_mm: f64, gap_mm: f64| PlaneHatch { bar_m: 1e-3 * bar_mm, gap_m: 1e-3 * gap_mm, ..PlaneHatch::default() };
    let over = |preset, hatch| LineConfig { hatch_below: Some(hatch), ..LineConfig::from_preset(preset) };
    let both = |preset, hatch| LineConfig { hatch_above: Some(hatch), ..over(preset, hatch) };
    let fence = CoplanarGuard { gap_m: 0.2e-3, guard_width_m: None, stitching: Some(GuardStitchingVias::fitting(None)) };
    // Thin dielectric, coarse hatch, and guards that each have a current of their own
    let guards = CoplanarGuard {
        gap_m: 0.35e-3,
        guard_width_m: Some(0.35e-3),
        stitching: Some(GuardStitchingVias { pitch_m: 0.8e-3, ..GuardStitchingVias::fitting(Some(0.35e-3)) }),
    };
    let thin_pair_guards = LineConfig {
        stackup: PcbStackup::microstrip_2layer(0.05e-3, 3.4, 0.035e-3, Some((0.025e-3, 3.5))),
        signal_layer_index: 1,
        topology: LineTopology::DifferentialPair { width_m: 0.2e-3, gap_m: 0.25e-3 },
        trace_etch: TraceEtch::AngleDeg(70.0),
        coplanar_guard: Some(guards),
        hatch_below: Some(hatch(0.25, 0.6)),
        copper_roughness_m: Some(0.0),
        ..LineConfig::default()
    };
    vec![
        ("thin_pair_guards", thin_pair_guards),
        ("microstrip", over(P::MicrostripSingle, hatch(0.2, 0.3))),
        ("microstrip_straight", over(P::MicrostripSingle, PlaneHatch { angle: HatchAngle::Straight, ..hatch(0.2, 0.6) })),
        ("microstrip_shifted", over(P::MicrostripSingle, PlaneHatch { shift_m: 0.13e-3, ..hatch(0.2, 0.6) })),
        ("microstrip_fence", LineConfig { coplanar_guard: Some(fence), ..over(P::MicrostripSingle, hatch(0.2, 0.6)) }),
        ("pair", over(P::MicrostripDifferential, hatch(0.2, 0.3))),
        ("stripline_one", over(P::StriplineSingle, hatch(0.2, 0.3))),
        ("stripline_both", both(P::StriplineSingle, hatch(0.2, 0.3))),
        ("stripline_pair_both", both(P::StriplineDifferential, hatch(0.2, 0.6))),
        ("flex_fine", over(P::FlexDifferential, hatch(0.1, 0.1))),
        ("flex_coarse", over(P::FlexDifferential, hatch(0.1, 0.4))),
    ]
}

/// What each scope took by its name, without the scopes inside it (ms), and how often it ran.
fn own_times(scopes: &[timing::ScopeRecord]) -> BTreeMap<&'static str, (f64, usize)> {
    let mut times = BTreeMap::new();
    for scope in scopes {
        let is_inside = |other: &&timing::ScopeRecord| {
            other.lane == scope.lane
                && other.depth == scope.depth + 1
                && other.start_ns >= scope.start_ns
                && other.end_ns <= scope.end_ns
        };
        let took = |scope: &timing::ScopeRecord| (scope.end_ns - scope.start_ns) as f64 * 1e-6;
        let (time, count) = times.entry(scope.name).or_insert((0.0, 0));
        *time += took(scope) - scopes.iter().filter(is_inside).map(took).sum::<f64>();
        *count += 1;
    }
    times
}

fn main() {
    let mut args = std::env::args().skip(1);
    let runs: usize = args.next().map_or(10, |arg| arg.parse().expect("the number of runs"));
    let filter = args.next().unwrap_or_default();
    timing::set_enabled(true);
    let mut total_ms = 0.0;
    for (name, config) in lines().into_iter().filter(|(name, _)| name.contains(&filter)) {
        let line = Line2d(config).planar().expect("a valid line").expect("a hatched line");
        let mut best: Option<(HatchEffect, Vec<timing::ScopeRecord>)> = None;
        for _ in 0..runs.max(1) {
            let _ = timing::collect();
            let effect = line.hatch_effect().expect("it can be solved");
            let scopes = timing::collect().scopes;
            if best.as_ref().is_none_or(|(best, _)| effect.solve_s < best.solve_s) {
                best = Some((effect, scopes));
            }
        }
        let (effect, scopes) = best.expect("at least one run");
        total_ms += 1e3 * effect.solve_s;
        println!("{name}: {:.1} ms", 1e3 * effect.solve_s);
        for (scope, (ms, count)) in own_times(&scopes) {
            println!("    {scope:<24} {ms:>7.2} ms  {count:>4} times");
        }
        let even = effect.even.map_or(String::new(), |even| format!(", even C {} L {}", even.capacitance, even.inductance));
        let signal = effect.signal;
        println!("  = C {} L {}{even}, loss {:?}", signal.capacitance, signal.inductance, effect.copper_loss);
    }
    println!("all: {total_ms:.1} ms");
}
