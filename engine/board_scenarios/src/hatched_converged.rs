//! What 2D adds for hatched planes, against the same solver with a residual of 1e-8, which stops far later.
//!
//! These are for its speed: nothing else is solved, and a change that makes it faster but less exact fails.

use line_design::{
    CoplanarGuard, GuardStitchingVias, HatchAngle, LineConfig, LinePreset, LineTopology, PlaneHatch, TraceEtch,
};
use pcb_stackup::PcbStackup;
use sim_report::{InfoRow, Report};
use transmission_line_2d::Line2d;

use crate::{checks, running::Env};

const MM: f64 = 1e-3;
/// How far each number may be from the converged one. The cells and the edges of the copper matter much more.
const MOST: f64 = 1e-3;

/// A line, and what is left of it over solid planes once the search has converged.
struct Case {
    name: &'static str,
    line: LineConfig,
    /// The capacitance and the inductance of a single trace or the odd mode.
    signal: [f64; 2],
    even: Option<[f64; 2]>,
    copper_loss: f64,
}

fn hatch(bar_mm: f64, gap_mm: f64) -> PlaneHatch {
    PlaneHatch { bar_m: bar_mm * MM, gap_m: gap_mm * MM, ..PlaneHatch::default() }
}

/// The slowest that we know: a dielectric of 50 µm needs fine cells, the coarse hatch a wide board, and each guard has a
/// current of its own.
fn thin_pair_guards() -> Case {
    let vias = GuardStitchingVias { pitch_m: 0.8 * MM, ..GuardStitchingVias::fitting(Some(0.35 * MM)) };
    let guard = CoplanarGuard { gap_m: 0.35 * MM, guard_width_m: Some(0.35 * MM), stitching: Some(vias) };
    Case {
        name: "Pair with guards",
        line: LineConfig {
            stackup: PcbStackup::microstrip_2layer(0.05 * MM, 3.4, 0.035 * MM, Some((0.025 * MM, 3.5))),
            signal_layer_index: 1,
            topology: LineTopology::DifferentialPair { width_m: 0.2 * MM, gap_m: 0.25 * MM },
            trace_etch: TraceEtch::AngleDeg(70.0),
            coplanar_guard: Some(guard),
            hatch_below: Some(hatch(0.25, 0.6)),
            copper_roughness_m: Some(0.0),
            ..LineConfig::default()
        },
        signal: [0.773520, 1.401121],
        even: Some([0.726604, 1.674364]),
        copper_loss: 1.097542,
    }
}

fn presets() -> Vec<Case> {
    use LinePreset as P;
    let below = |preset, hatch| LineConfig { hatch_below: Some(hatch), ..LineConfig::from_preset(preset) };
    let both = |preset, hatch| LineConfig { hatch_above: Some(hatch), ..below(preset, hatch) };
    let straight = PlaneHatch { angle: HatchAngle::Straight, ..hatch(0.2, 0.6) };
    let shifted = PlaneHatch { shift_m: 0.13 * MM, ..hatch(0.2, 0.6) };
    let fence = CoplanarGuard { gap_m: 0.2 * MM, guard_width_m: None, stitching: Some(GuardStitchingVias::fitting(None)) };
    let with_fence = LineConfig { coplanar_guard: Some(fence), ..below(P::MicrostripSingle, hatch(0.2, 0.6)) };
    let case = |name, line, signal, even, copper_loss| Case { name, line, signal, even, copper_loss };
    vec![
        case("Microstrip", below(P::MicrostripSingle, hatch(0.2, 0.3)), [0.943440, 1.077351], None, 1.161263),
        case("Microstrip, 0°", below(P::MicrostripSingle, straight), [0.893196, 1.136899], None, 1.196767),
        case("Microstrip, shifted hatch", below(P::MicrostripSingle, shifted), [0.832919, 1.217410], None, 1.258302),
        case("Microstrip with a fence", with_fence, [0.848014, 1.149107], None, 1.136568),
        case(
            "Microstrip pair",
            below(P::MicrostripDifferential, hatch(0.2, 0.3)),
            [0.971935, 1.032346],
            Some([0.938070, 1.085642]),
            1.040267,
        ),
        case("Stripline, one plane", below(P::StriplineSingle, hatch(0.2, 0.3)), [0.988529, 1.017641], None, 1.047359),
        case("Stripline, both planes", both(P::StriplineSingle, hatch(0.2, 0.3)), [0.975668, 1.035738], None, 1.101269),
        case(
            "Stripline pair, both planes",
            both(P::StriplineDifferential, hatch(0.2, 0.6)),
            [0.985383, 1.017185],
            Some([0.911876, 1.118406]),
            1.015942,
        ),
        case(
            "Flex pair, fine hatch",
            below(P::FlexDifferential, hatch(0.1, 0.1)),
            [0.982106, 1.034734],
            Some([0.968674, 1.066126]),
            1.038562,
        ),
        case(
            "Flex pair, coarse hatch",
            below(P::FlexDifferential, hatch(0.1, 0.4)),
            [0.862262, 1.194421],
            Some([0.706617, 1.662281]),
            0.998243,
        ),
    ]
}

pub(crate) async fn compare_thin_pair(env: Env) -> Result<Report, String> {
    compare(env, vec![thin_pair_guards()]).await
}

pub(crate) async fn compare_presets(env: Env) -> Result<Report, String> {
    compare(env, presets()).await
}

async fn compare(env: Env, cases: Vec<Case>) -> Result<Report, String> {
    let mut report = Report {
        info: vec![InfoRow::new("Compared with", "The same solver with a residual of 1e-8".to_owned())],
        ..Report::default()
    };
    let mut worst: f64 = 0.0;
    for case in cases {
        let line = Line2d(case.line).planar()?.ok_or("the line has no hatched plane")?;
        let effect = env.solve_hatch(line).await?;
        let mut check = |what: &str, ours: f64, converged: f64| {
            worst = worst.max((ours / converged - 1.0).abs());
            let name = format!("{}, {what}", case.name);
            report.metrics.push(checks::ratio(&name, [ours, converged], (100.0, "% of solid"), 1.0 - MOST..=1.0 + MOST));
        };
        let of_odd = if case.even.is_some() { " odd" } else { "" };
        check(&format!("C{of_odd}"), effect.signal.capacitance, case.signal[0]);
        check(&format!("L{of_odd}"), effect.signal.inductance, case.signal[1]);
        if let Some(converged) = case.even {
            let even = effect.even.ok_or("2D has no even mode")?;
            check("C even", even.capacitance, converged[0]);
            check("L even", even.inductance, converged[1]);
        }
        check("loss of the copper", effect.copper_loss.ok_or("2D has no loss of the copper")?, case.copper_loss);
    }
    report.summary = format!("At most {:.4} % from converged", 100.0 * worst);
    Ok(report)
}
