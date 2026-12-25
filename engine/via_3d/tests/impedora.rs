//! 2.5D and 3D vias against the 3D finite elements of someone else, in `data/simulated/impedora_vias`. Its README says how
//! the cases were made, and how uncertain they are.
//!
//! The curves there go from the middle of the barrel on one layer to the middle of the barrel on the other. A 3D run has
//! traces and ports too, so its traces are taken out before the inductance and capacitance are compared.

use std::{collections::BTreeMap, f64::consts::PI, fs, path::PathBuf};

use gpu_common::GpuContext;
use pcb_stackup::{DielectricKind, PcbStackup, StackupLayer};
use rf_math::Complex64;
use serde::Deserialize;
use via_3d::{
    FeedEnd, GroundViaSpec, ReturnViaRing, RingAngles, TraceWidth, ViaConfig, ViaShape, ViaSpan, ViaTopology,
};
use via_25d::{Abcd, FeedSegment, Via25dConfig, ViaNetworkModel};

const CELL_M: f64 = ViaConfig::SWEEP_M[2];

#[derive(Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind")]
enum Layer {
    Signal { thickness_mm: f64 },
    Plane { thickness_mm: f64 },
    Dielectric { thickness_mm: f64, epsilon_r: f32 },
}

#[derive(Deserialize)]
struct Case {
    layers: Vec<Layer>,
    is_through: bool,
    drill_mm: f64,
    pad_mm: f64,
    antipad_mm: f64,
    pitch_mm: Option<f64>,
    return_vias_mm: Vec<[f64; 2]>,
    trace_widths_mm: [f64; 2],
    trace_lengths_mm: [f64; 2],
}

fn folder() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/simulated/impedora_vias")
}

fn cases() -> BTreeMap<String, Case> {
    serde_json::from_str(&fs::read_to_string(folder().join("cases.json")).unwrap()).unwrap()
}

impl Case {
    fn config(&self, cell_m: f64) -> ViaConfig {
        let mm = |v: f64| v * 1e-3;
        let layers = self.layers.iter().map(|layer| match *layer {
            Layer::Signal { thickness_mm } => StackupLayer::signal("Signal", mm(thickness_mm)),
            Layer::Plane { thickness_mm } => StackupLayer::plane("GND", mm(thickness_mm)),
            Layer::Dielectric { thickness_mm, epsilon_r } => {
                StackupLayer::dielectric("Dielectric", "FR-4", mm(thickness_mm), epsilon_r, DielectricKind::Dielectric)
            }
        });
        let copper: Vec<_> = self.layers.iter().filter(|l| !matches!(l, Layer::Dielectric { .. })).collect();
        let exit_layer = copper.iter().rposition(|l| matches!(l, Layer::Signal { .. })).unwrap();
        let last_plane = copper.iter().rposition(|l| matches!(l, Layer::Plane { .. })).unwrap();
        let [entry_width, exit_width] = self.trace_widths_mm.map(mm);
        let [entry_length_m, exit_length_m] = self.trace_lengths_mm.map(mm);
        ViaConfig {
            topology: self.pitch_mm.map_or(ViaTopology::SingleEnded, |pitch| ViaTopology::Differential {
                via_pitch_m: mm(pitch),
                // Each trace runs straight into its pad
                trace_gap_m: mm(pitch) - entry_width,
            }),
            stackup: PcbStackup { layers: layers.collect() },
            entry_layer: 0,
            exit_layer,
            drill: if self.is_through { ViaSpan::Through } else { ViaSpan::Layers { top: 0, bottom: exit_layer } },
            barrel_radius_m: 0.5 * mm(self.drill_mm),
            pad_diameter_m: mm(self.pad_mm),
            antipad_radius_m: 0.5 * mm(self.antipad_mm),
            return_vias: ReturnViaRing {
                radius_m: 1.0e-3,
                via: GroundViaSpec {
                    radius_m: 0.5 * mm(self.drill_mm),
                    shape: ViaShape::Round,
                    span: ViaSpan::Layers { top: 1, bottom: last_plane },
                },
                angles: RingAngles::Placed(self.return_vias_mm.iter().map(|&[x, y]| (mm(x), mm(y))).collect()),
                mirror: false,
            },
            port_ohms: if self.pitch_mm.is_some() { 100.0 } else { 50.0 },
            trace_width: TraceWidth::FixedM(entry_width),
            exit_trace_width: Some(TraceWidth::FixedM(exit_width)),
            entry_length_m,
            exit_length_m,
            port_margin_m: 1.5e-3,
            min_z_step_m: cell_m.min(0.05e-3),
            ..ViaConfig::coax_4layer(cell_m)
        }
    }

    fn solve_25d(&self) -> ViaNetworkModel {
        via_25d::solve_sync(&Via25dConfig::from_via(self.config(CELL_M))).unwrap().network
    }
}

/// `[S11, S21, S22]` at a frequency (Hz).
type Point = (f64, [Complex64; 3]);

/// From a Touchstone file in GHz with real and imaginary parts.
fn reference(name: &str, port_ohms: f64) -> Vec<Point> {
    let text = fs::read_to_string(folder().join(format!("{name}.s2p"))).unwrap();
    assert!(text.lines().any(|line| line == format!("# GHz S RI R {port_ohms}")), "{name}");
    let rows = text.lines().filter(|line| !line.starts_with(['!', '#']));
    rows.map(|line| {
        let row: Vec<f64> = line.split_whitespace().map(|word| word.parse().unwrap()).collect();
        let s = |first: usize| Complex64::new(row[first], row[first + 1]);
        assert_eq!(s(3), s(5), "S12 is S21");
        (row[0] * 1e9, [s(1), s(3), s(7)])
    })
    .collect()
}

fn to_abcd([s11, s21, s22]: [Complex64; 3], port_ohms: f64) -> Abcd {
    let (one, twice) = (Complex64::new(1.0, 0.0), s21 * 2.0);
    Abcd {
        a: ((one + s11) * (one - s22) + s21 * s21) / twice,
        b: ((one + s11) * (one + s22) - s21 * s21) / twice * port_ohms,
        c: ((one - s11) * (one - s22) - s21 * s21) / twice / port_ohms,
        d: ((one - s11) * (one + s22) + s21 * s21) / twice,
    }
}

fn line(feed: &FeedSegment, freq_hz: f64) -> Abcd {
    Abcd::tline(feed.z0_ohms, feed.vp_m_s, feed.length_m, freq_hz)
}

/// Of a 2-port that is the same in both directions.
fn inverse(m: Abcd) -> Abcd {
    Abcd { a: m.d, b: -m.b, c: -m.c, d: m.a }
}

/// Inductance and capacitance (H and F) of a via, from a frequency at which it is short.
fn inductance_and_capacitance(m: Abcd, freq_hz: f64) -> [f64; 2] {
    [m.b, m.c].map(|value| value.im / (2.0 * PI * freq_hz))
}

/// How far a solver is from the reference.
#[derive(Debug)]
struct Difference {
    /// Solver divided by reference.
    inductance: f64,
    capacitance: f64,
    /// Of `sqrt(L / C)`, which is what a slow signal sees.
    impedance: f64,
    /// Largest difference of `|S11|` or `|S21|` up to 10 and 20 GHz.
    size: [f64; 2],
    /// The same with the phase, so a delay counts too.
    s: [f64; 2],
    /// Where the least gets through (Hz): that of the solver and of the reference.
    notch_hz: [f64; 2],
}

/// `ours` are `[S11, S21]` at the frequencies of `reference`, with the traces of `network` at both ends.
fn compare(ours: &[[Complex64; 2]], reference: &[Point], network: &ViaNetworkModel) -> Difference {
    let ohms = network.port_ohms;
    let ends = |f: f64| (line(&network.entry_feed, f), line(&network.exit_feed, f));
    let expected: Vec<[Complex64; 2]> = reference
        .iter()
        .map(|&(f, s)| {
            let (entry, exit) = ends(f);
            (entry * to_abcd(s, ohms) * exit).to_sparams(ohms).into()
        })
        .collect();

    // At 3 GHz these vias are shorter than a tenth of a wave
    const LOW: usize = 2;
    let (low_hz, low) = reference[LOW];
    let [s11, s21] = ours[LOW];
    // Nothing is lost there, so S22 follows from the others
    let (entry, exit) = ends(low_hz);
    let alone = inverse(entry) * to_abcd([s11, s21, -s21 / s21.conj() * s11.conj()], ohms) * inverse(exit);
    let [l, c] = inductance_and_capacitance(alone, low_hz);
    let [l_ref, c_ref] = inductance_and_capacitance(to_abcd(low, ohms), low_hz);

    let largest = |difference: &dyn Fn(Complex64, Complex64) -> f64| {
        [10e9, 20e9].map(|limit_hz| {
            let below = reference.iter().take_while(|(f, _)| *f <= limit_hz).count();
            let pairs = ours[..below].iter().flatten().zip(expected[..below].iter().flatten());
            pairs.map(|(a, b)| difference(*a, *b)).fold(0.0, f64::max)
        })
    };
    let notch = |s: &[[Complex64; 2]]| {
        let lowest = (0..s.len()).min_by(|&a, &b| s[a][1].norm().total_cmp(&s[b][1].norm())).unwrap();
        reference[lowest].0
    };
    Difference {
        inductance: l / l_ref,
        capacitance: c / c_ref,
        impedance: ((l / c) / (l_ref / c_ref)).sqrt(),
        size: largest(&|a, b| (a.norm() - b.norm()).abs()),
        s: largest(&|a, b| (a - b).norm()),
        notch_hz: [notch(ours), notch(&expected)],
    }
}

fn difference_25d(name: &str, case: &Case) -> Difference {
    let network = case.solve_25d();
    let reference = reference(name, network.port_ohms);
    let ours: Vec<[Complex64; 2]> = reference.iter().map(|&(f, _)| network.sparams_at(f).into()).collect();
    compare(&ours, &reference, &network)
}

async fn difference_3d(ctx: &GpuContext, name: &str, case: &Case, cell_m: f64) -> Difference {
    let via = case.config(cell_m);
    let curves = via_3d::simulate_via(ctx, &via).await.unwrap().sparams.unwrap();
    // The voltage at port 2 is measured upwards. Below a plane that is from the trace to the plane, not towards the trace.
    let exit = via.feed(FeedEnd::Exit).unwrap();
    let sign = if exit.ref_z_m > exit.z_m { -1.0 } else { 1.0 };
    let at = |values: &[Complex64], freq_hz: f64| {
        let f = freq_hz * 1e-9;
        // The first one can be above 1 GHz
        let next = curves.freqs_ghz.partition_point(|x| *x < f).max(1);
        let [a, b] = [next - 1, next].map(|i| curves.freqs_ghz[i]);
        values[next - 1] + (values[next] - values[next - 1]) * ((f - a) / (b - a))
    };
    let reference = reference(name, via.port_ohms);
    let ours: Vec<_> = reference.iter().map(|&(f, _)| [at(&curves.s11, f), at(&curves.s21, f) * sign]).collect();
    compare(&ours, &reference, &case.solve_25d())
}

fn print(solver: &str, name: &str, d: &Difference) {
    let percent = [d.inductance, d.capacitance, d.impedance].map(|ratio| 100.0 * (ratio - 1.0));
    println!(
        "{name:12} {solver:14} L {:+4.0} %  C {:+4.0} %  Z {:+4.0} %  size {:.2?}  S {:.2?}",
        percent[0], percent[1], percent[2], d.size, d.s
    );
}

/// 2.5D has the impedance about right, but too much of both inductance and capacitance: its delay is too long.
#[test]
fn vias_in_2_5d_are_close_to_those_of_impedora() {
    let cases = cases();
    assert_eq!(cases.len(), 12);
    for (name, case) in &cases {
        let d = difference_25d(name, case);
        print("2.5D", name, &d);
        // It is worse where the trace crosses much of the hole in the plane
        let is_wide_hole = case.antipad_mm - case.pad_mm > 0.3;
        let limit = if is_wide_hole { 0.25 } else { 0.12 };
        assert!((d.impedance - 1.0).abs() < limit, "{name}: {d:?}");
        assert!((0.95..1.45).contains(&d.inductance), "{name}: {d:?}");
        assert!((1.0..1.7).contains(&d.capacitance), "{name}: {d:?}");
        assert!(d.size[0] < 0.12, "{name}: {d:?}");
    }
    // The end of the barrel that hangs there lets nothing through at one frequency
    let [ours, theirs] = difference_25d("ms2_th2", &cases["ms2_th2"]).notch_hz;
    assert!((ours - theirs).abs() < 1.5e9, "{ours:e} instead of {theirs:e}");
}

async fn check_3d(name: &str) -> Difference {
    let ctx = gpu_common::tests::get_test_context().await;
    let d = difference_3d(&ctx, name, &cases()[name], CELL_M).await;
    print("3D", name, &d);
    assert!((d.inductance - 1.0).abs() < 0.15, "{name}: {d:?}");
    // Finer cells bring it closer
    assert!((1.0..1.35).contains(&d.capacitance), "{name}: {d:?}");
    assert!(d.size[1] < 0.12 && d.s[1] < 0.25, "{name}: {d:?}");
    d
}

#[pollster::test]
async fn gpu_a_via_through_the_board_is_close_to_that_of_impedora() {
    check_3d("ms2_ms2").await;
}

#[pollster::test]
async fn gpu_a_blind_via_is_close_to_that_of_impedora() {
    check_3d("ms2_bl5").await;
}

#[pollster::test]
async fn gpu_a_via_with_a_stub_is_close_to_that_of_impedora() {
    let [ours, theirs] = check_3d("ms2_th2").await.notch_hz;
    assert!((ours - theirs).abs() < 1.5e9, "{ours:e} instead of {theirs:e}");
}

/// Prints the tables of `web_app/docs/validation/vias.md`:
/// `cargo test --release -p via_3d --test impedora -- --ignored --nocapture`
#[pollster::test]
#[ignore = "takes minutes"]
async fn gpu_compare_all() {
    let ctx = gpu_common::tests::get_test_context().await;
    for (name, case) in &cases() {
        print("2.5D", name, &difference_25d(name, case));
        let finer = ["ms1_ms1", "ms1a_ms1a", "ms2_ms2"].contains(&name.as_str());
        for &cell_m in if finer { &ViaConfig::SWEEP_M[2..] } else { &ViaConfig::SWEEP_M[2..3] } {
            let d = difference_3d(&ctx, name, case, cell_m).await;
            print(&format!("3D, {} mm", cell_m * 1e3), name, &d);
        }
    }
}
