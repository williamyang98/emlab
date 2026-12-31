//! The 2.5D profile of a trace against a 3D simulation of the same [`TraceSetup`].
//!
//! The curves of the 3D simulations are saved in `data/simulated/trace_3d`, so that most scenarios need no GPU. When
//! one says that its curve is out of date, simulate it again:
//!
//! ```sh
//! SAVE_3D=1 cargo test --release -p board_scenarios --test saved_curves -- --ignored --test-threads 1
//! ```
//!
//! A curve can't notice a change of the FDTD solver itself. After one, run the ignored tests without `SAVE_3D`: they
//! simulate again, and compare with the saved curves.
//!
//! # How the two are compared
//!
//! By their TDR curves, from a pulse of the same rise time. A 3D simulation has no impedance at a point, and that of
//! a via or gap in the profile has no equal in it. A slower pulse would hide differences, and another shape of pulse
//! would make some.
//!
//! What has to be the same in both:
//! - A port goes from the trace to its closest ground, and is on bare trace with ground all round
//!   ([`TraceSetup::between_ports`]).
//! - Branches and pads count in both or in neither ([`TraceConfig::branches`]).
//! - Only copper connects the planes in 3D. The profile takes a supply plane as ground, because of the capacitors of
//!   the board, which the simulation doesn't have.
//!
//! What is expected of the real board comes from its KiCad file or from 3D, never from an earlier profile.
//!
//! # When they don't agree, 3D can be wrong too
//!
//! The largest difference that ever showed up, about 30 %, was a mistake in 3D. What to look out for:
//! - A port over the edge of a plane is only half connected. That was the 30 %.
//! - A grid without lines on the edges of a gap under the trace: the bump varied by 7 % with the cell size. Without
//!   lines at its far ends, it was up to 4 ohms too low, as the way round the gap was too short.
//! - Too little board around the traces: the return current then has no way round a gap (`Trace3dConfig::margin_m`).
//! - Edges on grid lines. They make a trace read too low, by 1.6 % with cells of 0.04 mm and a trace of 0.25 mm. A
//!   slanted trace cuts through the cells, and is within 1 %.
//! - Coarse cells at a branch or the pad at its end. An open stub of 8 mm resonated 15 % too low or 80 % too high, as
//!   the pad grew until it touched the ground beside it.
//! - A port on a teardrop: that ties the pad past the port to it, and the pad counts as a part of the trace.
//! - Two ports whose grounds only meet through capacitors, such as ground and a supply plane. The curve doesn't settle, as
//!   nothing joins the two at DC.
//! - It reads about 3 % low for a single trace, so part of each difference is its own.
//!
//! Two checks find most of these: late in the curve, the impedance has to settle at that of the load, and the curve
//! has to stay the same with smaller cells. Do both before saving a curve. Otherwise, taking parts off the board one
//! by one finds the cause sooner than smaller cells do.

use std::path::PathBuf;

use pcb_3d::{Pcb3dError, TdrDifference, Trace3dConfig, Trace3dScene};
use pcb_features::{TraceConfig, TraceSetup};
use pcb_import::{CopperFeature, DrillHole, FeatureRole, PcbBoard};
use pcb_stackup::PcbStackup;
use rf_math::TdrProfile;
use serde::{Deserialize, Serialize};
use sim_report::{InfoRow, MetricCheck, PlotData, PlotSeries, Report};

use crate::{checks, files, running::Env};

/// How far apart the two may be.
const TOLERANCE: f64 = 0.10;

/// A 12 mm line, `degrees` from the x axis, 0.48 mm above a plane.
fn line_board(degrees: f64) -> PcbBoard {
    let mut board = PcbBoard::demo_4layer_single_ended();
    board.stackup = PcbStackup::standard_4layer(0.48e-3, 4.5, 0.48e-3, 4.5, 35e-6);
    let (sin, cos) = degrees.to_radians().sin_cos();
    for layer in &mut board.layers {
        layer.features = match layer.stackup_row {
            0 => vec![CopperFeature::trace_segment([0.0; 2], [12e-3 * cos, 12e-3 * sin], 0.25e-3, "SIG1")],
            2 | 4 => vec![CopperFeature::rect_pour([-9e-3; 2], [22e-3; 2], "GND")],
            _ => Vec::new(),
        };
    }
    board.drills.clear();
    board.ports.clear();
    board
}

/// 14 mm of trace or pair, 0.2 mm above a plane with a gap from 5 to 7 mm that is `across_m` long, and with a
/// plane further down. Ground vias connect the planes 0.5 mm before and behind the gap, or nowhere.
fn board_with_a_gap(nets: &[&str], across_m: f64, has_vias: bool) -> PcbBoard {
    let mut board = PcbBoard::demo_4layer_single_ended();
    let traces = nets.iter().zip([-0.25e-3, 0.25e-3]).map(|(net, y)| {
        let y = if nets.len() == 2 { y } else { 0.0 };
        CopperFeature::trace_segment([0.0, y], [14e-3, y], 0.3e-3, *net)
    });
    let traces: Vec<CopperFeature> = traces.collect();
    let plane = CopperFeature::rect_pour([-9e-3; 2], [23e-3; 2], "GND");
    let gap = CopperFeature::clear_rect([5e-3, -0.5 * across_m], [7e-3, 0.5 * across_m]);
    for layer in &mut board.layers {
        layer.features = match layer.stackup_row {
            0 => traces.clone(),
            2 => vec![plane.clone(), gap.clone()],
            4 => vec![plane.clone()],
            _ => Vec::new(),
        };
    }
    board.ports.clear();
    board.drills.retain(|drill| has_vias && drill.net.as_deref() == Some("GND"));
    let via = board.drills.first().cloned();
    let places = [4.5e-3, 7.5e-3].into_iter().flat_map(|x| [[x, -0.7e-3], [x, 0.7e-3]]);
    let holes = via.map(|via| places.map(move |center| DrillHole { center, ..via.clone() }));
    board.drills = holes.into_iter().flatten().collect();
    board
}

/// The board of [`line_board`] with a branch of 1.2 mm in its middle, to a pad. A corner of the plane below is open under
/// half of the pad.
fn board_with_a_pad() -> PcbBoard {
    let mut board = line_board(0.0);
    let pad = CopperFeature::rect_pour([5.5e-3, 0.8e-3], [6.5e-3, 1.6e-3], "SIG1");
    let branch = [
        CopperFeature::trace_segment([6e-3, 0.0], [6e-3, 1.2e-3], 0.25e-3, "SIG1"),
        CopperFeature { role: FeatureRole::Pad, ..pad },
    ];
    for layer in &mut board.layers {
        match layer.stackup_row {
            0 => layer.features.extend(branch.iter().cloned()),
            2 => layer.features.push(CopperFeature::clear_rect([6.0e-3, 0.6e-3], [7.4e-3, 1.8e-3])),
            _ => {}
        }
    }
    board
}

/// The board of [`line_board`] with a branch in its middle, through a via to a pad on the bottom. The pour there stays
/// further away than the planes inside.
fn board_with_a_branch_via() -> PcbBoard {
    let mut board = line_board(0.0);
    let at = [6e-3, 0.6e-3];
    let net = || Some("SIG1".to_owned());
    let line = |a: [f64; 2], b: [f64; 2]| CopperFeature::trace_segment(a, b, 0.25e-3, "SIG1");
    let pad = CopperFeature::rect_pour([5.7e-3, 1.4e-3], [6.3e-3, 1.9e-3], "SIG1");
    for layer in &mut board.layers {
        match layer.stackup_row {
            0 => layer.features.push(line([6e-3, 0.0], at)),
            2 | 4 => layer.features.push(CopperFeature::clear_circle(at, 0.61e-3)),
            6 => layer.features.extend([
                CopperFeature::rect_pour([-9e-3; 2], [22e-3; 2], "GND"),
                CopperFeature::clear_circle(at, 2.4e-3),
                line(at, [6e-3, 1.6e-3]),
                CopperFeature { role: FeatureRole::Pad, ..pad.clone() },
            ]),
            _ => continue,
        }
        layer.features.push(CopperFeature::round_pad(at, 0.7e-3, net()));
    }
    let via = PcbBoard::demo_4layer_single_ended().drills.into_iter().next();
    board.drills = via.map(|via| DrillHole { center: at, drill_diameter_m: 0.4e-3, net: net(), ..via }).into_iter().collect();
    board
}

/// What a 3D simulation depends on, short enough to save.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fingerprint {
    /// Hash of everything but the numbers.
    text: String,
    numbers: usize,
    /// Sum of all numbers on a logarithmic scale, each with a weight, so that two changes don't cancel.
    checksum: f64,
}

impl Fingerprint {
    pub fn new(scene: &Trace3dScene) -> Self {
        let board = &scene.built.scene;
        let all = format!("{:?}{:?}{:?}{:?}", board.ops(), board.materials(), board.ports, scene.mesher);
        // FNV-1a, which stays the same between versions of Rust
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        let mut add = |text: &str| {
            for byte in text.bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
            }
        };
        let (mut numbers, mut checksum) = (0, 0.0);
        for word in all.split(|c: char| !(c.is_alphanumeric() || ".-_".contains(c))) {
            if let Ok(number) = word.parse::<f64>()
                && number.is_finite()
            {
                numbers += 1;
                checksum += (number / 1e-9).asinh() * (1.0 + (numbers as f64 * 0.618_033_988_749_895).fract());
            } else {
                add(word);
            }
        }
        Self { text: format!("{hash:016x}"), numbers, checksum }
    }

    /// Other platforms round the last digits differently.
    pub fn matches(&self, other: &Self) -> bool {
        let is_near = (self.checksum - other.checksum).abs() < 1e-5;
        self.text == other.text && self.numbers == other.numbers && is_near
    }
}

macro_rules! cases {
    ($($case:ident $name:literal;)*) => {
        /// The traces whose 3D curve is saved.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum TraceCase {
            $(#[doc = concat!("`", $name, "`")] $case,)*
        }

        impl TraceCase {
            pub const ALL: [Self; 12] = [$(Self::$case,)*];

            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$case => $name,)*
                }
            }

            pub(crate) fn slug(self) -> &'static str {
                match self {
                    $(Self::$case => concat!("trace_3d/", $name),)*
                }
            }

            fn saved_text(self) -> &'static str {
                match self {
                    $(Self::$case => include_str!(concat!("../../../data/simulated/trace_3d/", $name, ".json")),)*
                }
            }
        }
    };
}

cases! {
    Line "line";
    PlaneGap "plane_gap";
    GapWithVias "gap_with_vias";
    PairOverGap "pair_over_gap";
    OpenStub "open_stub";
    Usb "usb";
    UsbAsBuilt "usb_as_built";
    Ethernet "ethernet";
    EthernetAsBuilt "ethernet_as_built";
    SupplyVia "supply_via";
    ShortBranch "short_branch";
    BranchVia "branch_via";
}

/// A board, the trace on it, and how it is simulated.
pub struct TraceScene {
    pub board: PcbBoard,
    pub setup: TraceSetup,
    pub config: Trace3dConfig,
}

impl TraceScene {
    pub fn scene(&self) -> Result<Trace3dScene, String> {
        Trace3dScene::new(&self.board, &self.setup, &self.config).map_err(|e| e.to_string())
    }
}

/// The TDR curve of a 3D simulation, as a file.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedCurve {
    /// How it was simulated.
    pub config: String,
    pub range_mm: Option<[f64; 2]>,
    pub port_ohms: f64,
    pub fingerprint: Fingerprint,
    /// Time between two values, from 0 on.
    pub step_ps: f64,
    pub z_ohms: Vec<f64>,
}

impl SavedCurve {
    pub const STEP_PS: f64 = 1.0;

    fn tdr(&self) -> TdrProfile {
        let time_s = (0..self.z_ohms.len()).map(|i| i as f64 * self.step_ps * 1e-12).collect();
        TdrProfile { time_s, z_ohms: self.z_ohms.clone(), ..Default::default() }
    }
}

impl TraceCase {
    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::Line => "Straight line",
            Self::PlaneGap => "Gap in the plane",
            Self::GapWithVias => "Long gap with ground vias beside it",
            Self::PairOverGap => "Pair over a gap",
            Self::OpenStub => "Line with an open stub",
            Self::Usb => "USB pair of a real board",
            Self::UsbAsBuilt => "USB pair with branches and pads",
            Self::Ethernet => "Ethernet pair of a real board",
            Self::EthernetAsBuilt => "Ethernet pair with branches and pads",
            Self::SupplyVia => "Via from ground to a supply plane",
            Self::ShortBranch => "Short branch to a pad",
            Self::BranchVia => "Branch through a via",
        }
    }

    /// What is special about it.
    fn about(self) -> &'static str {
        match self {
            Self::Line => "12 mm without anything beside it.",
            Self::PlaneGap => {
                "The return current goes round the gap, so the bump is higher and lasts longer than the cuts say."
            }
            Self::GapWithVias => {
                "The return current takes the vias to the next plane, not to the ends of the gap 4 mm away."
            }
            Self::PairOverGap => "The traces return each other's current, so no detour is added for a pair.",
            Self::OpenStub => "A branch of 8.35 mm, which halves the impedance until its end reflects the pulse.",
            Self::Usb | Self::UsbAsBuilt => "A via with a ground via, and 3 mm without a plane below.",
            Self::Ethernet => {
                "12 mm with bends all along and a via. Each of its traces passes close by the via pad of the other."
            }
            Self::EthernetAsBuilt => "The path goes over the pads of an ESD protection chip, and teardrops.",
            Self::SupplyVia => {
                "One trace of the Ethernet pair, over ground and then below the 3.3 V plane. No via joins the two, so the \
                 return current crosses between them all around."
            }
            Self::ShortBranch => "A pad of 1 × 0.8 mm, 1.2 mm from the line. Half of it is over an opening in the plane.",
            Self::BranchVia => {
                "The planes are close to the via, and the pour on the bottom isn't. The load comes later than that of a pad, \
                 as it goes through the barrel."
            }
        }
    }

    pub(crate) fn needs_repository(self) -> bool {
        let is_made_up = matches!(self, Self::Line | Self::PlaneGap | Self::GapWithVias | Self::PairOverGap);
        !is_made_up && !matches!(self, Self::ShortBranch | Self::BranchVia)
    }

    fn tolerance(self) -> f64 {
        if self == Self::Line { 0.05 } else { TOLERANCE }
    }

    /// The file of its curve.
    pub fn file(self) -> PathBuf {
        files::data_dir().join("simulated/trace_3d").join(format!("{}.json", self.name()))
    }

    pub fn saved(self) -> Result<SavedCurve, String> {
        serde_json::from_str(self.saved_text()).map_err(|e| format!("{}.json: {e}", self.name()))
    }

    /// Reads or makes the board, and finds the trace.
    pub fn build(self) -> Result<TraceScene, String> {
        let fine = Trace3dConfig { resolution_m: 0.04e-3, ..Default::default() };
        let config = TraceConfig::default();
        let single = |board: PcbBoard, net: &str, config: TraceConfig| {
            let setup = TraceSetup::single_ended(&board, net, &config)?;
            Ok(TraceScene { board, setup, config: fine.clone() })
        };
        // Between the ports, which are on bare trace
        let pair = |[net_p, net_n]: [&str; 2], branches: bool| {
            let board = files::olimex()?;
            let config = TraceConfig { branches, ..Default::default() };
            let setup = TraceSetup::differential(&board, net_p, net_n, &config)?.between_ports(&board)?;
            Ok(TraceScene { board, setup, config: fine.clone() })
        };
        let built: Result<TraceScene, Pcb3dError> = match self {
            Self::Line => {
                single(line_board(0.0), "SIG1", TraceConfig { target_z0_ohms: Some(75.0), ..config })
            }
            Self::PlaneGap => {
                let config = TraceConfig { range_m: Some([0.3e-3, 10.0e-3]), branches: false, ..config };
                single(PcbBoard::demo_4layer_single_ended(), "SIG1", config)
            }
            Self::GapWithVias => single(board_with_a_gap(&["SIG1"], 8.0e-3, true), "SIG1", config).map(|built| {
                // The gap has to end inside
                TraceScene { config: Trace3dConfig { margin_m: 6.0e-3, ..Default::default() }, ..built }
            }),
            Self::PairOverGap => {
                let board = board_with_a_gap(&["P", "N"], 4.0e-3, false);
                let setup = TraceSetup::differential(&board, "P", "N", &config).map_err(Pcb3dError::from);
                setup.map(|setup| TraceScene { board, setup, config: fine.clone() })
            }
            // The board of `crate::measured`
            Self::OpenStub => files::antmicro("stub_short")
                .map_err(Pcb3dError::from)
                .and_then(|board| single(board, "Net-(J10-Pad1)", config))
                .and_then(|built| Ok(TraceScene { setup: built.setup.between_ports(&built.board)?, ..built })),
            Self::Usb => pair(["/D+", "/D-"], false),
            Self::UsbAsBuilt => pair(["/D+", "/D-"], true),
            Self::Ethernet => pair(["/TD+", "/TD-"], false),
            Self::EthernetAsBuilt => pair(["/TD+", "/TD-"], true),
            Self::SupplyVia => files::olimex().map_err(Pcb3dError::from).and_then(|board| {
                let range_m = Some([12.72e-3, 19.07e-3]);
                single(board, "/TD+", TraceConfig { range_m, branches: false, f_max_hz: 40.0e9, ..config })
            }),
            Self::ShortBranch => single(board_with_a_pad(), "SIG1", config),
            Self::BranchVia => single(board_with_a_branch_via(), "SIG1", config),
        };
        built.map_err(|e| e.to_string())
    }
}

/// Whether the two curves are less than `tolerance` apart everywhere.
fn worst_check(name: &str, difference: &TdrDifference, tolerance: f64) -> MetricCheck {
    checks::below(name, 100.0 * difference.worst(), 100.0 * tolerance, "%", 1)
}

fn tdr_plot(title: &str, difference: &TdrDifference) -> PlotData {
    let curve = |ohms: &[f64]| difference.time_s.iter().zip(ohms).map(|(t, z)| [t * 1e12, *z]).collect();
    PlotData {
        title: title.to_owned(),
        x_label: "Time (ps)".to_owned(),
        y_label: "Impedance (Ω)".to_owned(),
        series: vec![
            PlotSeries::solid("2.5D", curve(&difference.profile_ohms)),
            PlotSeries::dashed("3D", curve(&difference.simulated_ohms)),
        ],
    }
}

/// The profile against the saved curve.
pub(crate) async fn compare_saved(env: Env, case: TraceCase) -> Result<Report, String> {
    let saved = case.saved()?;
    let (built, now) = env.build(|| {
        let built = case.build()?;
        let fingerprint = Fingerprint::new(&built.scene()?);
        Ok::<_, String>((built, fingerprint))
    })?;
    let is_same = now.matches(&saved.fingerprint);
    let profile = env.solve_trace(&built.board, &built.setup).await?;
    let difference = TdrDifference::new(&profile.tdr, &saved.tdr(), profile.f_max_hz).map_err(|e| e.to_string())?;
    let up_to_date = MetricCheck::evaluated(
        "Saved 3D curve",
        if is_same { "up to date" } else { "out of date" },
        "of this board and grid",
        if is_same { String::new() } else { format!("{:?} is now {now:?}", saved.fingerprint) },
        is_same,
    );
    Ok(Report {
        summary: format!("At most {:.1} % from 3D", 100.0 * difference.worst()),
        info: vec![
            InfoRow::new("Trace", case.about()),
            InfoRow::new("Length", format!("{:.1} mm", profile.total_length_m * 1e3)),
        ],
        metrics: vec![worst_check("Largest TDR difference", &difference, case.tolerance()), up_to_date],
        plots: vec![tdr_plot("TDR", &difference)],
        ..Report::default()
    })
}

/// A slanted trace cuts through the cells, and a straight one has its edges on grid lines. That mustn't matter much, as
/// most nets have both. The cells are those of the other cases. With them, the slanted line is within 1 % of what both get
/// with ever finer cells, and the straight one 1.6 % below.
pub(crate) async fn compare_directions(env: Env) -> Result<Report, String> {
    let mut report = Report::default();
    let mut levels = Vec::new();
    for degrees in [0.0, 45.0] {
        let config = TraceConfig { target_z0_ohms: Some(75.0), ..Default::default() };
        let (board, setup, scene) = env
            .build(|| {
                let board = line_board(degrees);
                let setup = TraceSetup::single_ended(&board, "SIG1", &config)?;
                let config = Trace3dConfig { resolution_m: 0.04e-3, ..Default::default() };
                let scene = Trace3dScene::new(&board, &setup, &config)?;
                Ok::<_, Pcb3dError>((board, setup, scene))
            })
            .map_err(|e| e.to_string())?;
        let profile = env.solve_trace(&board, &setup).await?;
        let simulated = env
            .simulate(|ctx| Ok(scene.simulation(ctx).map_err(|e| e.to_string())?.into_parts()))
            .await?;
        let difference = simulated.compare(&profile.tdr).map_err(|e| e.to_string())?;
        report.metrics.push(worst_check(&format!("TDR difference at {degrees}°"), &difference, 0.05));
        report.plots.push(tdr_plot(&format!("TDR at {degrees}°"), &difference));
        levels.push(simulated.tdr.median_ohms(50e-12, 90e-12).ok_or("the TDR curve is too short")?);
    }
    let change = (levels[1] / levels[0] - 1.0).abs();
    report.metrics.push(checks::below("45° against 0° in 3D", 100.0 * change, 3.0, "%", 1));
    report.summary = format!("{:.1} Ω at 0°, {:.1} Ω at 45°", levels[0], levels[1]);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saved_curve_belongs_to_one_board_and_one_grid() {
        let fingerprint = |plane_edge_m: f64, resolution_m: f64| {
            let mut case = TraceCase::Line.build().unwrap();
            for layer in case.board.layers.iter_mut().filter(|layer| layer.stackup_row == 2) {
                layer.features = vec![CopperFeature::rect_pour([-9e-3, plane_edge_m], [22e-3; 2], "GND")];
            }
            case.config.resolution_m = resolution_m;
            Fingerprint::new(&case.scene().unwrap())
        };
        let saved = fingerprint(-2.0e-3, 0.04e-3);
        assert!(saved.matches(&fingerprint(-2.0e-3, 0.04e-3)));
        assert!(!saved.matches(&fingerprint(-2.001e-3, 0.04e-3)), "the edge moved by 1 um");
        assert!(!saved.matches(&fingerprint(-2.0e-3, 0.0404e-3)), "the cells grew by 1%");
    }
}
