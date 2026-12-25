//! The 2.5D profile of a trace against a 3D simulation of the same [`TraceSetup`].
//!
//! The curves of the 3D simulations are saved in `data/simulated/trace_3d`, so that most tests need no GPU. When one
//! says that a curve is out of date, simulate it again:
//!
//! ```sh
//! SAVE_3D=1 cargo test --release -p pcb_import --test trace_3d -- --ignored --test-threads 1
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
//! - Branches and pads count in both or in neither ([`CrossSectionConfig::branches`]).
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
//! - Stairs in slanted traces. At cells of 0.05 mm they change the impedance by less than 3 %.
//! - Coarse cells at a branch or the pad at its end. An open stub of 8 mm resonated 15 % too low or 80 % too high, as
//!   the pad grew until it touched the ground beside it.
//! - It reads about 3 % low for a single trace, so part of each difference is its own.
//!
//! Two checks find most of these: late in the curve, the impedance has to settle at that of the load, and the curve
//! has to stay the same with smaller cells. Do both before saving a curve. Otherwise, taking parts off the board one
//! by one finds the cause sooner than smaller cells do.

use std::{path::PathBuf, sync::Arc};

use gpu_common::GpuContext;
use pcb_import::{
    BadFiles, CopperFeature, CrossSectionConfig, DrillHole, PcbBoard, TdrDifference, Trace3dConfig,
    Trace3dScene, TraceAnalysis, TracePlan, TraceProfileResults, TraceSetup, load_gerber_dir,
};
use pcb_stackup::PcbStackup;
use rf_math::TdrProfile;
use serde::{Deserialize, Serialize};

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
    board.drills = via.into_iter().flat_map(|via| places.clone().map(move |center| DrillHole { center, ..via.clone() })).collect();
    board
}

fn olimex() -> PcbBoard {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/boards/olimex_esp32_poe_m2/gerbers");
    load_gerber_dir(&dir, None, BadFiles::Reject).unwrap()
}

fn profile(board: &PcbBoard, setup: &TraceSetup) -> TraceProfileResults {
    TraceAnalysis::new(TracePlan::new(Arc::new(board.clone()), setup).unwrap()).run().unwrap()
}

async fn simulate(scene: &Trace3dScene) -> TdrProfile {
    let context = GpuContext::new_default().await.unwrap();
    scene.simulation(&context).unwrap().run().await.unwrap().tdr
}

/// What a 3D simulation depends on, short enough to save.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct Fingerprint {
    /// Hash of everything but the numbers.
    text: String,
    numbers: usize,
    /// Sum of all numbers on a logarithmic scale, each with a weight, so that two changes don't cancel.
    checksum: f64,
}

impl Fingerprint {
    fn new(scene: &Trace3dScene) -> Self {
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
    fn matches(&self, other: &Self) -> bool {
        let is_near = (self.checksum - other.checksum).abs() < 1e-5;
        self.text == other.text && self.numbers == other.numbers && is_near
    }
}

/// A 3D simulation whose curve is saved.
struct Case {
    name: &'static str,
    board: PcbBoard,
    setup: TraceSetup,
    config: Trace3dConfig,
}

#[derive(Serialize, Deserialize)]
struct SavedCurve {
    /// How it was simulated.
    config: String,
    range_mm: Option<[f64; 2]>,
    port_ohms: f64,
    fingerprint: Fingerprint,
    /// Time between two values, from 0 on.
    step_ps: f64,
    z_ohms: Vec<f64>,
}

impl SavedCurve {
    const STEP_PS: f64 = 1.0;

    fn tdr(&self) -> TdrProfile {
        let time_s = (0..self.z_ohms.len()).map(|i| i as f64 * self.step_ps * 1e-12).collect();
        TdrProfile { time_s, z_ohms: self.z_ohms.clone(), ..Default::default() }
    }
}

impl Case {
    /// A case of the Olimex board, between its ports.
    fn pair(name: &'static str, [net_p, net_n]: [&str; 2], as_built: bool) -> Self {
        let board = olimex();
        let config = CrossSectionConfig { branches: as_built, ..Default::default() };
        let setup = TraceSetup::differential(&board, net_p, net_n, &config).unwrap();
        let setup = setup.between_ports(&board).unwrap();
        Self { name, board, setup, config: Self::fine() }
    }

    fn fine() -> Trace3dConfig {
        Trace3dConfig { resolution_m: 0.04e-3, ..Default::default() }
    }

    fn line() -> Self {
        let board = line_board(0.0);
        let config = CrossSectionConfig { target_z0_ohms: Some(75.0), ..Default::default() };
        let setup = TraceSetup::single_ended(&board, "SIG1", &config).unwrap();
        Self { name: "line", board, setup, config: Self::fine() }
    }

    fn plane_gap() -> Self {
        let board = PcbBoard::demo_4layer_single_ended();
        let config = CrossSectionConfig { range_m: Some([0.3e-3, 10.0e-3]), branches: false, ..Default::default() };
        let setup = TraceSetup::single_ended(&board, "SIG1", &config).unwrap();
        Self { name: "plane_gap", board, setup, config: Self::fine() }
    }

    fn gap_with_vias() -> Self {
        let board = board_with_a_gap(&["SIG1"], 8.0e-3, true);
        let setup = TraceSetup::single_ended(&board, "SIG1", &CrossSectionConfig::default()).unwrap();
        // The gap has to end inside
        let config = Trace3dConfig { margin_m: 6.0e-3, ..Default::default() };
        Self { name: "gap_with_vias", board, setup, config }
    }

    fn pair_over_gap() -> Self {
        let board = board_with_a_gap(&["P", "N"], 4.0e-3, false);
        let setup = TraceSetup::differential(&board, "P", "N", &CrossSectionConfig::default()).unwrap();
        Self { name: "pair_over_gap", board, setup, config: Self::fine() }
    }

    /// The measured board of `measured.rs`.
    fn open_stub() -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let dir = dir.join("../../data/measured/antmicro_si_board/stub_short/gerbers");
        let board = load_gerber_dir(&dir, None, BadFiles::Reject).unwrap();
        let setup = TraceSetup::single_ended(&board, "Net-(J10-Pad1)", &CrossSectionConfig::default()).unwrap();
        let setup = setup.between_ports(&board).unwrap();
        Self { name: "open_stub", board, setup, config: Self::fine() }
    }

    fn usb(as_built: bool) -> Self {
        let name = if as_built { "usb_as_built" } else { "usb" };
        Self::pair(name, ["/D+", "/D-"], as_built)
    }

    fn ethernet(as_built: bool) -> Self {
        let name = if as_built { "ethernet_as_built" } else { "ethernet" };
        Self::pair(name, ["/TD+", "/TD-"], as_built)
    }

    fn scene(&self) -> Trace3dScene {
        Trace3dScene::new(&self.board, &self.setup, &self.config).unwrap()
    }

    fn file(&self) -> PathBuf {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/simulated/trace_3d");
        dir.join(format!("{}.json", self.name))
    }

    /// The profile against the saved curve.
    fn difference(&self) -> TdrDifference {
        let text = std::fs::read_to_string(self.file()).unwrap();
        let saved: SavedCurve = serde_json::from_str(&text).unwrap();
        let now = Fingerprint::new(&self.scene());
        let old = &saved.fingerprint;
        assert!(now.matches(old), "the 3D curve of '{}' is out of date: {old:?} is now {now:?}", self.name);
        TdrDifference::new(&profile(&self.board, &self.setup), &saved.tdr()).unwrap()
    }

    /// Simulates again. Saves the curve if `SAVE_3D` is set, or else compares it with the saved one.
    async fn simulate(&self) {
        let scene = self.scene();
        let tdr = simulate(&scene).await;
        let mut z_ohms = Vec::new();
        for (time_s, z) in tdr.samples() {
            if time_s * 1e12 >= z_ohms.len() as f64 * SavedCurve::STEP_PS {
                z_ohms.push((z * 100.0).round() / 100.0);
            }
        }
        if std::env::var_os("SAVE_3D").is_some() {
            let saved = SavedCurve {
                config: format!("{:?}", self.config),
                range_mm: self.setup.config.range_m.map(|range| range.map(|m| m * 1e3)),
                port_ohms: self.setup.port_ohms,
                fingerprint: Fingerprint::new(&scene),
                step_ps: SavedCurve::STEP_PS,
                z_ohms,
            };
            std::fs::write(self.file(), serde_json::to_string(&saved).unwrap() + "\n").unwrap();
            return;
        }
        let saved: SavedCurve = serde_json::from_str(&std::fs::read_to_string(self.file()).unwrap()).unwrap();
        for (i, (now, old)) in z_ohms.iter().zip(&saved.z_ohms).enumerate() {
            assert!((now / old - 1.0).abs() < 0.01, "'{}' at {i} ps: {now} was {old}", self.name);
        }
    }
}

/// Every 10 ps: the time in ps, then the impedance in 2.5D and 3D.
fn table(difference: &TdrDifference) -> String {
    let mut next = 0.0;
    let mut out = String::new();
    for (i, t) in difference.time_s.iter().enumerate() {
        if *t >= next {
            next = t + 10e-12;
            let (profile, simulated) = (difference.profile_ohms[i], difference.simulated_ohms[i]);
            out += &format!("{:.0}: {profile:.1} {simulated:.1}\n", t * 1e12);
        }
    }
    out
}

/// The grid makes stairs of a slanted trace. That mustn't matter much, as most nets have some.
#[pollster::test]
async fn gpu_a_line_has_the_impedance_of_its_profile_in_any_direction() {
    let mut levels = Vec::new();
    for degrees in [0.0, 45.0] {
        let board = line_board(degrees);
        let config = CrossSectionConfig { target_z0_ohms: Some(75.0), ..Default::default() };
        let setup = TraceSetup::single_ended(&board, "SIG1", &config).unwrap();
        let config = Trace3dConfig { resolution_m: 0.1e-3, ..Default::default() };
        let simulated = simulate(&Trace3dScene::new(&board, &setup, &config).unwrap()).await;
        let difference = TdrDifference::new(&profile(&board, &setup), &simulated).unwrap();
        assert!(difference.worst() < TOLERANCE, "at {degrees} degrees:\n{}", table(&difference));
        levels.push(simulated.median_ohms(50e-12, 90e-12).unwrap());
    }
    assert!((levels[1] / levels[0] - 1.0).abs() < 0.03, "{levels:?}");
}

/// Simulates the cases again whose curves are saved, or saves them, see the top of this file.
macro_rules! simulate_again {
    ($($test:ident: $case:expr;)*) => {$(
        #[pollster::test]
        #[ignore = "slow: up to 5 minutes"]
        async fn $test() {
            $case.simulate().await;
        }
    )*};
}

simulate_again! {
    gpu_line: Case::line();
    gpu_plane_gap: Case::plane_gap();
    gpu_gap_with_vias: Case::gap_with_vias();
    gpu_pair_over_gap: Case::pair_over_gap();
    gpu_open_stub: Case::open_stub();
    gpu_usb: Case::usb(false);
    gpu_usb_as_built: Case::usb(true);
    gpu_ethernet: Case::ethernet(false);
    gpu_ethernet_as_built: Case::ethernet(true);
}

#[test]
fn a_saved_curve_belongs_to_one_board_and_one_grid() {
    let fingerprint = |plane_edge_m: f64, resolution_m: f64| {
        let mut case = Case::line();
        for layer in case.board.layers.iter_mut().filter(|layer| layer.stackup_row == 2) {
            layer.features = vec![CopperFeature::rect_pour([-9e-3, plane_edge_m], [22e-3; 2], "GND")];
        }
        case.config.resolution_m = resolution_m;
        Fingerprint::new(&case.scene())
    };
    let saved = fingerprint(-2.0e-3, 0.04e-3);
    assert!(saved.matches(&fingerprint(-2.0e-3, 0.04e-3)));
    assert!(!saved.matches(&fingerprint(-2.001e-3, 0.04e-3)), "the edge moved by 1 um");
    assert!(!saved.matches(&fingerprint(-2.0e-3, 0.0404e-3)), "the cells grew by 1%");
}

fn assert_near(case: &Case, tolerance: f64) {
    let difference = case.difference();
    println!("{}, worst {:.1}%:\n{}", case.name, 100.0 * difference.worst(), table(&difference));
    assert!(difference.worst() < tolerance, "{} is {:.1}% off", case.name, 100.0 * difference.worst());
}

#[test]
fn a_line_is_as_in_3d() {
    assert_near(&Case::line(), 0.05);
}

/// The return current goes round the gap, so the bump is higher and lasts longer than the cuts say.
#[test]
fn a_gap_in_the_plane_is_as_in_3d() {
    assert_near(&Case::plane_gap(), TOLERANCE);
}

/// The return current takes the vias to the next plane, instead of going to the ends of the gap 4 mm away.
#[test]
fn a_long_gap_with_ground_vias_beside_it_is_as_in_3d() {
    assert_near(&Case::gap_with_vias(), TOLERANCE);
}

/// The traces return each other's current, so no detour is added for a pair.
#[test]
fn a_pair_over_a_gap_is_as_in_3d() {
    assert_near(&Case::pair_over_gap(), TOLERANCE);
}

/// A branch of 8.35 mm, which halves the impedance until its end reflects the pulse.
#[test]
fn an_open_stub_is_as_in_3d() {
    assert_near(&Case::open_stub(), TOLERANCE);
}

/// Most of a USB pair of a real board: a via with a ground via, and 3 mm without a plane below.
#[test]
fn a_usb_pair_is_as_in_3d() {
    assert_near(&Case::usb(false), TOLERANCE);
}

/// 12 mm of an Ethernet pair, with bends all along and a via. Each of its traces passes close by the via pad of
/// the other.
#[test]
fn an_ethernet_pair_is_as_in_3d() {
    assert_near(&Case::ethernet(false), TOLERANCE);
}

#[test]
fn a_usb_pair_is_as_in_3d_with_all_its_copper() {
    assert_near(&Case::usb(true), TOLERANCE);
}

/// The path goes over the pads of an ESD protection chip, and teardrops.
#[test]
fn an_ethernet_pair_is_as_in_3d_with_all_its_copper() {
    assert_near(&Case::ethernet(true), TOLERANCE);
}

#[test]
fn a_port_is_on_bare_trace_beside_ground() {
    let board = olimex();
    let config = CrossSectionConfig::default();
    let setup = TraceSetup::differential(&board, "/TD+", "/TD-", &config).unwrap();
    // It starts at a through-hole pin of the jack, where no plane is
    let why = setup.ports(&board).unwrap_err().to_string();
    assert!(why.contains("no ground") && why.contains("port 1"), "{why}");

    let fitted = setup.clone().between_ports(&board).unwrap();
    let [from, to] = fitted.config.range_m.unwrap();
    let whole_m = setup.paths[0].total_planar_length_m;
    // The planes begin 7.2 mm from the jack, and at the chip the traces run along the edge of one
    assert!((7.3e-3..8.0e-3).contains(&from) && (18.5e-3..whole_m - 1.0e-3).contains(&to), "{from} {to}");
    let length_m = fitted.paths[0].total_planar_length_m;
    assert!((length_m - (to - from)).abs() < 1e-9);
    let ports = fitted.ports(&board).unwrap();
    let names = ports.clone().map(|port| {
        [port.layer, port.reference_layer].map(|row| board.layer_by_row(row).unwrap().name.clone())
    });
    // A via takes it to the top
    assert_eq!(names, [["B.Cu", "L3"], ["F.Cu", "L2"]]);
    for port in &ports {
        let [p, n] = [port.leads[0].position_m, port.leads[1].position_m];
        let across = [p[0] - n[0], p[1] - n[1]];
        let along = across[0] * port.direction[0] + across[1] * port.direction[1];
        // Level about their mean direction, and at port 2 they are 45 degrees apart
        let off_square_deg = (along / across[0].hypot(across[1])).asin().to_degrees().abs();
        assert!(off_square_deg < 23.0, "{off_square_deg} {port:?}");
    }

    // The profile covers the same stretch, except for what is inside the antipad of the via
    let profile = profile(&board, &fitted);
    let traces_m: f64 = profile.samples.iter().map(|cut| cut.length_m).sum();
    assert!((length_m - traces_m - 0.75e-3).abs() < 0.25e-3, "{traces_m} {length_m}");
    assert!(profile.caveats.iter().any(|caveat| caveat.starts_with("Only ")), "{:?}", profile.caveats);

    // The magnetics have no plane below, and what follows is too short
    let short = TraceSetup::differential(&board, "/RD+", "/RD-", &config).unwrap().between_ports(&board);
    assert!(short.unwrap_err().to_string().contains("no place for a port"));
    let outside = CrossSectionConfig { range_m: Some([0.0, 1.0]), ..config };
    let why = TraceSetup::single_ended(&board, "/TD+", &outside).unwrap_err().to_string();
    assert!(why.contains("isn't on the trace"), "{why}");
}

/// The 3D board has the traces of the setup without their branches, and only neighbours that are close.
#[test]
fn the_simulated_board_has_what_the_profile_has() {
    let board = olimex();
    let vias_of_pair = |branches: bool| {
        let config = CrossSectionConfig { branches, ..Default::default() };
        let setup = TraceSetup::differential(&board, "/D+", "/D-", &config).unwrap();
        let setup = setup.between_ports(&board).unwrap();
        let scene = Trace3dScene::new(&board, &setup, &Trace3dConfig::default()).unwrap().built.scene;
        let bounds = scene.bounds().unwrap();
        assert!(bounds.min.x.abs() < 1e-9 && bounds.min.y.abs() < 1e-9, "nothing reaches out of the crop");
        let is_via = |id| {
            scene.meta(id).is_some_and(|meta| {
                meta.role == ec_fdtd_3d::ShapeRole::Via && meta.net.as_deref().is_some_and(|net| net.starts_with("/D"))
            })
        };
        let nets = scene.net_names();
        assert!(nets.iter().any(|net| net == "GND") && nets.len() < board.net_names().len(), "{nets:?}");
        (scene.shape_ids().filter(|&id| is_via(id)).count(), scene.shapes().len())
    };
    let (modelled, as_built) = (vias_of_pair(false), vias_of_pair(true));
    assert_eq!(modelled.0, 2);
    assert!(as_built.0 >= 2 && as_built.1 > modelled.1, "{modelled:?} {as_built:?}");
}

/// Also as built, the path ends at its ports. Else each port would drive a second line behind it.
#[test]
fn no_trace_goes_on_behind_a_port() {
    let board = olimex();
    for branches in [false, true] {
        let config = CrossSectionConfig { branches, ..Default::default() };
        let setup = TraceSetup::differential(&board, "/TD+", "/TD-", &config).unwrap();
        let setup = setup.between_ports(&board).unwrap();
        let [port, _] = setup.ports(&board).unwrap();
        let built = Trace3dScene::new(&board, &setup, &Trace3dConfig::default()).unwrap().built;
        let is_copper = |along_m: f64| {
            let lead = port.leads[0].position_m;
            let [x, y] = [0, 1].map(|i| lead[i] + along_m * port.direction[i] - built.origin_xy_m[i]);
            built.scene.shapes().any(|(id, op)| {
                let is_there = built.scene.meta(id).is_some_and(|meta| {
                    meta.net.as_deref() == Some("/TD+") && meta.layer.as_deref() == Some("B.Cu")
                });
                let bounds = op.shape().aabb();
                let mut p = bounds.min;
                (p.x, p.y, p.z) = (x, y, 0.5 * (bounds.min.z + bounds.max.z));
                is_there && op.shape().contains_volume(p)
            })
        };
        assert!(is_copper(0.2e-3) && !is_copper(-0.2e-3), "with branches: {branches}");
    }
}
