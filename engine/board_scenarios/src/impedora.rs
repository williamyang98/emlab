//! 2.5D and 3D vias against the 3D finite elements of someone else, in `data/simulated/impedora_vias`. Its README says
//! how the cases were made, and how uncertain they are.
//!
//! The curves there go from the middle of the barrel on one layer to the middle of the barrel on the other. A 3D run
//! has traces and ports too, so its traces are taken out before the inductance and capacitance are compared.

use std::{collections::BTreeMap, f64::consts::PI};

use pcb_stackup::{DielectricKind, PcbStackup, StackupLayer};
use rf_math::Complex64;
use serde::Deserialize;
use sim_report::{InfoRow, MetricCheck, PlotData, PlotSeries, Report};
use via_3d::{
    GroundViaSpec, ReturnViaRing, RingAngles, TraceWidth, ViaConfig, ViaShape, ViaSimulation, ViaSpan, ViaTopology,
};
use via_25d::{Abcd, FeedSegment, Via25dConfig, ViaNetworkModel};

use crate::{checks, running::Env};

/// The cells in 3D, which also set some sizes of the 2.5D config.
pub const CELL_M: f64 = ViaConfig::SWEEP_M[2];
/// Half of that. Slower by an order of magnitude, and closer.
pub const FINE_CELL_M: f64 = ViaConfig::SWEEP_M[3];

const CREDIT: &str = "Impedora validation data, impedora.com, CC BY 4.0. We joined two halves of a via and took their \
                      ports and traces out.";

macro_rules! vias {
    ($($via:ident $name:literal $about:literal;)*) => {
        /// The vias, with the names of Impedora's two halves.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum ImpedoraVia {
            $(#[doc = concat!("`", $name, "`")] $via,)*
        }

        impl ImpedoraVia {
            pub const ALL: [Self; 12] = [$(Self::$via,)*];

            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$via => $name,)*
                }
            }

            pub(crate) fn slug_25d(self) -> &'static str {
                match self {
                    $(Self::$via => concat!("via_25d_impedora/", $name),)*
                }
            }

            pub(crate) fn slug_3d(self) -> &'static str {
                match self {
                    $(Self::$via => concat!("via_3d_impedora/", $name),)*
                }
            }

            pub(crate) fn slug_3d_fine(self) -> &'static str {
                match self {
                    $(Self::$via => concat!("via_3d_impedora/", $name, "_fine"),)*
                }
            }

            pub(crate) fn title_25d(self) -> &'static str {
                match self {
                    $(Self::$via => concat!("2.5D via, ", $about),)*
                }
            }

            pub(crate) fn title_3d(self) -> &'static str {
                match self {
                    $(Self::$via => concat!("3D via, ", $about),)*
                }
            }

            pub(crate) fn title_3d_fine(self) -> &'static str {
                match self {
                    $(Self::$via => concat!("3D via with fine cells, ", $about),)*
                }
            }

            /// Its Touchstone file.
            fn curves(self) -> &'static str {
                match self {
                    $(Self::$via => {
                        include_str!(concat!("../../../data/simulated/impedora_vias/", $name, ".s2p"))
                    })*
                }
            }
        }
    };
}

vias! {
    Ms1Ms1 "ms1_ms1" "through the board";
    Ms2Ms2 "ms2_ms2" "through a thinner board";
    Ms1aMs1a "ms1a_ms1a" "small holes in the planes";
    Ms2aMs2a "ms2a_ms2a" "thinner board, small holes";
    Ms1Bl1 "ms1_bl1" "blind, to the next layer";
    Ms2Bl2 "ms2_bl2" "blind, thinner board";
    Ms2Bl5 "ms2_bl5" "blind, deeper";
    Ms1Th1 "ms1_th1" "stub of 0.8 mm";
    Ms2Th2 "ms2_th2" "stub of 1.3 mm";
    Md1Md1 "md1_md1" "pair";
    Ms1bMs1b "ms1b_ms1b" "wide holes in the planes";
    Ms2bMs2b "ms2b_ms2b" "thinner board, wide holes";
}

impl ImpedoraVia {
    /// Those that also run with [`FINE_CELL_M`], to see that the capacitance gets closer.
    pub const FINE: [Self; 3] = [Self::Ms1Ms1, Self::Ms1aMs1a, Self::Ms2Ms2];

    /// Whether the stub is so long that its notch is well inside the frequencies of the curves.
    fn has_notch(self) -> bool {
        self == Self::Ms2Th2
    }
}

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

fn cases() -> Result<BTreeMap<String, Case>, String> {
    let text = include_str!("../../../data/simulated/impedora_vias/cases.json");
    serde_json::from_str(text).map_err(|e| format!("cases.json: {e}"))
}

impl Case {
    fn config(&self, cell_m: f64) -> Result<ViaConfig, String> {
        let mm = |v: f64| v * 1e-3;
        let layers = self.layers.iter().map(|layer| match *layer {
            Layer::Signal { thickness_mm } => StackupLayer::signal("Signal", mm(thickness_mm)),
            Layer::Plane { thickness_mm } => StackupLayer::plane("GND", mm(thickness_mm)),
            Layer::Dielectric { thickness_mm, epsilon_r } => {
                StackupLayer::dielectric("Dielectric", "FR-4", mm(thickness_mm), epsilon_r, DielectricKind::Dielectric)
            }
        });
        let copper: Vec<_> = self.layers.iter().filter(|l| !matches!(l, Layer::Dielectric { .. })).collect();
        let exit_layer = copper.iter().rposition(|l| matches!(l, Layer::Signal { .. })).ok_or("no signal layer")?;
        let last_plane = copper.iter().rposition(|l| matches!(l, Layer::Plane { .. })).ok_or("no plane")?;
        let [entry_width, exit_width] = self.trace_widths_mm.map(mm);
        let [entry_length_m, exit_length_m] = self.trace_lengths_mm.map(mm);
        Ok(ViaConfig {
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
        })
    }
}

/// `[S11, S21, S22]` at a frequency (Hz).
type Point = (f64, [Complex64; 3]);

/// From a Touchstone file in GHz with real and imaginary parts.
fn parse_curves(text: &str, port_ohms: f64) -> Result<Vec<Point>, String> {
    if !text.lines().any(|line| line == format!("# GHz S RI R {port_ohms}")) {
        return Err(format!("the curves aren't in GHz with ports of {port_ohms} Ω"));
    }
    let rows = text.lines().filter(|line| !line.starts_with(['!', '#']));
    rows.map(|line| {
        let row: Result<Vec<f64>, _> = line.split_whitespace().map(str::parse).collect();
        let row = row.map_err(|e| format!("'{line}': {e}"))?;
        let &[freq_ghz, a, b, c, d, e, f, g, h] = &row[..] else { return Err(format!("'{line}' isn't a 2-port")) };
        let [s11, s21, s12, s22] = [[a, b], [c, d], [e, f], [g, h]].map(|[re, im]| Complex64::new(re, im));
        if s21 != s12 {
            return Err(format!("S12 isn't S21 at {freq_ghz} GHz"));
        }
        Ok((freq_ghz * 1e9, [s11, s21, s22]))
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

/// How far a solver is from the reference. Pairs are `[ours, theirs]`.
#[derive(Clone, Debug)]
pub struct Difference {
    /// In henries.
    pub inductance: [f64; 2],
    /// In farads.
    pub capacitance: [f64; 2],
    /// Largest difference of `|S11|` or `|S21|` up to 10 and 20 GHz.
    pub size: [f64; 2],
    /// The same with the phase, so a delay counts too.
    pub s: [f64; 2],
    /// Where the least gets through (Hz).
    pub notch_hz: [f64; 2],
    freqs_hz: Vec<f64>,
    /// `[S11, S21]` at each frequency.
    ours: Vec<[Complex64; 2]>,
    theirs: Vec<[Complex64; 2]>,
}

impl Difference {
    /// `ours` are `[S11, S21]` at the frequencies of `reference`, with the traces of `network` at both ends.
    fn new(ours: Vec<[Complex64; 2]>, reference: &[Point], network: &ViaNetworkModel) -> Self {
        let ohms = network.port_ohms;
        let ends = |f: f64| (line(&network.entry_feed, f), line(&network.exit_feed, f));
        let theirs: Vec<[Complex64; 2]> = reference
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
                let pairs = ours[..below].iter().flatten().zip(theirs[..below].iter().flatten());
                pairs.map(|(a, b)| difference(*a, *b)).fold(0.0, f64::max)
            })
        };
        let notch = |s: &[[Complex64; 2]]| {
            let lowest = (0..s.len()).min_by(|&a, &b| s[a][1].norm().total_cmp(&s[b][1].norm()));
            lowest.map_or(f64::NAN, |lowest| reference[lowest].0)
        };
        Self {
            inductance: [l, l_ref],
            capacitance: [c, c_ref],
            size: largest(&|a, b| (a.norm() - b.norm()).abs()),
            s: largest(&|a, b| (a - b).norm()),
            notch_hz: [notch(&ours), notch(&theirs)],
            freqs_hz: reference.iter().map(|(f, _)| *f).collect(),
            ours,
            theirs,
        }
    }

    /// `sqrt(L / C)` of both, which is what a slow signal sees.
    pub fn impedance_ohms(&self) -> [f64; 2] {
        [0, 1].map(|i| (self.inductance[i] / self.capacitance[i]).sqrt())
    }

    fn notch_check(&self) -> MetricCheck {
        let [ours, theirs] = self.notch_hz.map(|f| f * 1e-9);
        MetricCheck::evaluated(
            "Notch of the stub",
            format!("{ours:.0} GHz"),
            format!("{theirs:.0} GHz ± 1.5 GHz"),
            format!("{:+.0} GHz", ours - theirs),
            (ours - theirs).abs() < 1.5,
        )
    }

    /// The checks of `limits`, and the curves.
    fn report(&self, via: ImpedoraVia, limits: &Limits, solver: &str) -> Report {
        const NH: (f64, &str) = (1e9, "nH");
        const PF: (f64, &str) = (1e12, "pF");
        let mut metrics = vec![
            checks::ratio("Inductance", self.inductance, NH, limits.inductance.clone()),
            checks::ratio("Capacitance", self.capacitance, PF, limits.capacitance.clone()),
        ];
        let impedance = self.impedance_ohms();
        metrics.extend(limits.impedance.map(|limit| {
            checks::ratio("Impedance √(L/C)", impedance, (1.0, "Ω"), 1.0 - limit..=1.0 + limit)
        }));
        let upto = ["up to 10 GHz", "up to 20 GHz"];
        for (what, values, limits) in [("|S11| and |S21|", self.size, limits.size), ("S11 and S21", self.s, limits.s)] {
            for ((value, limit), upto) in values.into_iter().zip(limits).zip(upto) {
                metrics.extend(limit.map(|limit| checks::below(&format!("{what} {upto}"), value, limit, "", 3)));
            }
        }
        metrics.extend(via.has_notch().then(|| self.notch_check()));

        let curve = |s: &[[Complex64; 2]], i: usize| {
            self.freqs_hz.iter().zip(s).map(|(f, s)| [f * 1e-9, s[i].norm()]).collect::<Vec<_>>()
        };
        let plot = |i: usize, what: &str| PlotData {
            title: format!("|{what}|"),
            x_label: "Frequency (GHz)".to_owned(),
            y_label: format!("|{what}|"),
            series: vec![
                PlotSeries::solid(solver, curve(&self.ours, i)),
                PlotSeries::dashed("Impedora", curve(&self.theirs, i)),
            ],
        };
        let [z, z_ref] = impedance;
        Report {
            summary: format!("√(L/C) {z:.1} Ω, {} from Impedora's {z_ref:.1} Ω", checks::percent(z / z_ref)),
            info: vec![
                InfoRow::new("Reference", CREDIT),
                InfoRow::new("L and C", "Of the via alone, at 3 GHz"),
                InfoRow::new("S11 and S21", "With the traces at both ends, the largest difference"),
            ],
            metrics,
            plots: vec![plot(1, "S21"), plot(0, "S11")],
            ..Report::default()
        }
    }
}

struct Limits {
    /// Ours divided by theirs.
    inductance: std::ops::RangeInclusive<f64>,
    capacitance: std::ops::RangeInclusive<f64>,
    /// How far the ratio may be from 1.
    impedance: Option<f64>,
    /// Up to 10 and 20 GHz.
    size: [Option<f64>; 2],
    s: [Option<f64>; 2],
}

async fn solve_25d(env: &Env, case: &Case) -> Result<ViaNetworkModel, String> {
    Ok(env.solve_via(&Via25dConfig::from_via(case.config(CELL_M)?)).await?.network)
}

fn case_of(via: ImpedoraVia) -> Result<Case, String> {
    cases()?.remove(via.name()).ok_or_else(|| format!("cases.json has no {}", via.name()))
}

/// 2.5D has the impedance about right, but too much of both inductance and capacitance: its delay is too long.
pub(crate) async fn compare_25d(env: Env, via: ImpedoraVia) -> Result<Report, String> {
    let case = case_of(via)?;
    let network = solve_25d(&env, &case).await?;
    let reference = parse_curves(via.curves(), network.port_ohms)?;
    let ours = reference.iter().map(|&(f, _)| network.sparams_at(f).into()).collect();
    // It is worse where the trace crosses much of the hole in the plane
    let is_wide_hole = case.antipad_mm - case.pad_mm > 0.3;
    let limits = Limits {
        inductance: 0.95..=1.45,
        capacitance: 1.0..=1.7,
        impedance: Some(if is_wide_hole { 0.25 } else { 0.12 }),
        size: [Some(0.12), None],
        s: [None, None],
    };
    Ok(Difference::new(ours, &reference, &network).report(via, &limits, "2.5D"))
}

pub(crate) async fn compare_3d(env: Env, via: ImpedoraVia, cell_m: f64) -> Result<Report, String> {
    let case = case_of(via)?;
    let config = case.config(cell_m)?;
    // For the traces, which the reference doesn't have
    let network = solve_25d(&env, &case).await?;
    let reference = parse_curves(via.curves(), config.port_ohms)?;
    let results = env
        .simulate(|ctx| Ok(ViaSimulation::from_config(ctx.stream(Some("via_3d")), config)?.0.into_parts()))
        .await?;
    let curves = results.sparams.ok_or("the 3D simulation has no S-parameters")?;
    let at = |values: &[Complex64], freq_hz: f64| {
        let f = freq_hz * 1e-9;
        // The first one can be above 1 GHz
        let next = curves.freqs_ghz.partition_point(|x| *x < f).max(1);
        let [a, b] = [next - 1, next].map(|i| curves.freqs_ghz[i]);
        values[next - 1] + (values[next] - values[next - 1]) * ((f - a) / (b - a))
    };
    let ours = reference.iter().map(|&(f, _)| [at(&curves.s11, f), at(&curves.s21, f)]).collect();
    // Coarse cells add the most capacitance to this one (28 %), and with it delay, which only counts with the phase
    let is_late = via == ImpedoraVia::Ms1aMs1a && cell_m >= CELL_M;
    let limits = Limits {
        inductance: 0.85..=1.15,
        // Finer cells bring it closer
        capacitance: 1.0..=1.35,
        impedance: None,
        size: [None, Some(0.12)],
        s: [None, Some(if is_late { 0.35 } else { 0.25 })],
    };
    Ok(Difference::new(ours, &reference, &network).report(via, &limits, "3D"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_via_has_a_case_and_curves() {
        let cases = cases().unwrap();
        assert_eq!(cases.len(), ImpedoraVia::ALL.len());
        for via in ImpedoraVia::ALL {
            let config = cases[via.name()].config(CELL_M).unwrap();
            let curves = parse_curves(via.curves(), config.port_ohms).unwrap();
            assert!(curves.len() >= 20 && curves[2].0 == 3e9, "{}", via.name());
        }
    }
}
