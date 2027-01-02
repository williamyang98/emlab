//! Unified validation scenarios, RF analytical formulas, and benchmark suite for `ec_fdtd_3d`.
//!
//! Each scenario serves as a single source of truth shared between:
//! - Headless automated physics verification (`cargo test -p test_catalog`, and those that compare several meshes here)
//! - Interactive 3D/2D field + live `egui_plot` + error-metric inspection in `visualiser_ui`
//!   (both desktop and WASM).
//!
//! # Scenarios
//!
//! `ScenarioId::ALL` lists the built-in cases, grouped by `ScenarioId::category`: core
//! verification (dipole, microstrips, X/Y/Z CPML decay), microstrip impedance, differential
//! pairs, 2-port S-parameters, lumped elements and loads, phased arrays (1D ULAs and 2D `4×4`
//! planar patch arrays), antennas (inset-fed patch, Babinet slot), mesh convergence and the
//! coaxial via. Each produces a `Report` checked against closed-form references in `rf_math`
//! (Hammerstad-Jensen, Wheeler, Kirschning-Jansen, ABCD cascades, Balanis, the coaxial cage).
//!
//! # Geometry
//!
//! Every geometry scenario declares itself in metres on a `ContinuousScene` through a spec with
//! `geometry()`, `mesher()` and `compile()`, and meshes it on a graded `Mesher::mesh` grid.
//! Transmission lines use `line_mesh::line_mesher`: `resolution_m` cells at the traces, through
//! the substrate and at launches and steps, graded out to 15 cells per wavelength elsewhere.
//!
//! - The mesh-convergence scenarios (`cases::terminated_line`) run one 50 Ω-terminated line on
//!   five meshes; `mesh_convergence_checks` and `tests/mesh_convergence.rs` check that grading
//!   leaves `Z0` unchanged and that refinement converges on Hammerstad-Jensen.
//! - The coaxial-via scenarios (`cases::coax_via`) run one top-to-bottom-layer via, caged by
//!   return vias into a coaxial section, on four meshes; each reads the via's `Z0` against a
//!   2D solve of the cage and draws a TDR trace from port 1 marking every transition, and
//!   `coax_via_checks` and `tests/coax_via.rs` check that refinement converges on the 2D solve.
//! - The stepped line's thru reference is meshed onto the DUT's grid with `Mesher::mesh_onto`.
//! - `tests/microstrip_geometry.rs` checks scene `LinePort`s against hand-indexed
//!   `MicrostripPortSpec`s on the graded grid.

mod antenna_run;
pub mod cases;
#[cfg(feature = "ui")]
mod editors;
pub mod family;
pub mod line_mesh;
pub mod materials;
pub mod report;
pub use rf_math;
pub mod run_to_stop;
pub mod setups;

pub use run_to_stop::RunToStop;

use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, NtffProbeHandle,
    probes::ProbeHandle,
    runner::SourceHandle,
    simulation::Simulation,
};


use crate::{
    cases::{
        basic, coax_line, coax_via, coax_via::CoaxViaPoint, coupled_microstrip, cpml_line, inverted_f_antenna,
        lumped_circuits,
        lumped_load, metal_box, microstrip_z0, patch_antenna, planar_phased_array,
        slot_antenna, stepped_sparams, stripline, terminated_line,
        terminated_line::MeshConvergencePoint,
    },
    report::{PolarPlotData, RadiationPattern3D, Report},
};

/// Computes the step count covering `pulse_duration_s` plus `transits` one-way wave transits
/// across `path_length_m` in a medium with effective permittivity `eps_eff`.
pub fn transit_steps(
    path_length_m: f64,
    eps_eff: f64,
    transits: f64,
    pulse_duration_s: f64,
    dt: f64,
) -> usize {
    let v_phase = rf_math::C0_SI / eps_eff.max(1.0).sqrt();
    let t_total = pulse_duration_s.max(0.0) + transits.max(0.0) * (path_length_m.max(0.0) / v_phase);
    (t_total / dt).ceil().max(1.0) as usize
}

/// Computes the step count covering `pulse_duration_s` plus `reflections` round-trip transits
/// (`2 * reflections` one-way transits) along `line_length_m`.
pub fn reflection_steps(
    line_length_m: f64,
    eps_eff: f64,
    reflections: f64,
    pulse_duration_s: f64,
    dt: f64,
) -> usize {
    transit_steps(line_length_m, eps_eff, 2.0 * reflections, pulse_duration_s, dt)
}

/// Configuration for running a [`BuiltScenario`] until total domain electromagnetic energy decays
/// below a threshold relative to peak energy using a composable 3-axis energy probe.
///
/// Every limit is simulated time in seconds, not steps, so the same configuration means the same
/// thing on any mesh: a finer mesh has a smaller time step and takes more steps for it.
#[derive(Clone, Copy, Debug)]
pub struct DecayRunConfig {
    /// Never stop before this much simulated time (for example the whole pulse).
    pub min_time_s: f64,
    /// Give up after this much simulated time; the result then has `converged: false`.
    pub max_time_s: f64,
    /// Simulated time between energy checks.
    pub check_interval_s: f64,
    /// How far below its peak the domain energy must fall (dB, negative).
    pub decay_db: f64,
    /// How many checks in a row must be below the threshold.
    pub consecutive_checks: usize,
}

impl Default for DecayRunConfig {
    fn default() -> Self {
        Self {
            min_time_s: 0.0,
            max_time_s: 2.0e-9,
            check_interval_s: 25.0e-12,
            decay_db: -45.0,
            consecutive_checks: 3,
        }
    }
}

impl DecayRunConfig {
    /// At least `min_time_s` (the whole pulse), then until the domain energy is `decay_db` below
    /// its peak on 3 checks 25 ps apart, giving up after `max_time_s`.
    pub fn after(min_time_s: f64, decay_db: f64, max_time_s: f64) -> Self {
        Self {
            min_time_s,
            max_time_s,
            decay_db,
            ..Self::default()
        }
    }
}

/// When a scenario run stops. [`ScenarioConfig::stop_rule`] gives every built-in scenario the rule
/// its validation test uses, so the tests and `bench_scenarios` run the same thing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StopRule {
    /// The scenario's [`Scenario::recommended_steps`].
    RecommendedSteps,
    /// Exactly this many steps.
    Steps(usize),
    /// Past the excitation pulse ([`Scenario::pulse_duration_s`]) until the domain energy is
    /// `decay_db` below its peak (see [`DecayRunConfig::after`]), giving up after `max_time_s` of
    /// simulated time.
    EnergyDecay { decay_db: f64, max_time_s: f64 },
}

/// How a [`BuiltScenario::run`] ended.
#[derive(Clone, Copy, Debug)]
pub struct RunOutcome {
    pub steps_run: usize,
    /// `steps_run` in simulated seconds.
    pub time_s: f64,
    /// The energy-decay result, for [`StopRule::EnergyDecay`].
    pub decay: Option<DecayRunResult>,
}

impl RunOutcome {
    /// `false` only if an energy-decay run gave up before the energy decayed.
    pub fn converged(&self) -> bool {
        self.decay.is_none_or(|d| d.converged)
    }
}

/// Outcome returned by [`BuiltScenario::run_until_decayed`].
#[derive(Clone, Copy, Debug)]
pub struct DecayRunResult {
    pub steps_run: usize,
    /// `steps_run` in simulated seconds.
    pub time_s: f64,
    pub peak_energy: f64,
    pub final_energy: f64,
    pub converged: bool,
}

/// Steps of `dt` covering `time_s` (rounded up).
pub fn steps_for(time_s: f64, dt: f64) -> usize {
    (time_s.max(0.0) / dt).ceil() as usize
}

/// Unified interface implemented by every built-in validation / demonstration scenario.
///
/// Each scenario owns its typed [`SourceHandle`]s and [`ProbeHandle`]s directly and reads its own
/// probes' histories in [`Scenario::evaluate`].
pub trait Scenario {
    fn title(&self) -> String;
    fn description(&self) -> &'static str;
    fn suggested_z_slice(&self) -> usize;
    fn recommended_steps(&self) -> usize;
    /// How long the excitation pulse lasts, in simulated seconds, on a grid with time step `dt`.
    /// A run stopped by [`StopRule::EnergyDecay`] never stops before it ends; scenarios without
    /// a pulse (or never stopped that way) leave it `None`.
    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        None
    }
    /// Dynamic source handles attached to the simulation in `source_idx` order.
    fn sources(&self) -> &[SourceHandle];
    /// Scalar probe handles sampled on each cadence step and awaited on evaluation.
    fn probes(&self) -> Vec<&ProbeHandle>;
    /// Optional NTFF Huygens-box probe handles sampled on each cadence step (zero CPU copy).
    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        Vec::new()
    }
    /// Optional hook called on flush/refresh to enqueue GPU far-field reductions.
    fn enqueue_ntff_eval(&self, _sim: &mut Simulation) -> Vec<FarFieldTicket> {
        Vec::new()
    }
    /// Receives completed GPU far-field results from [`Self::enqueue_ntff_eval`].
    fn on_ntff_eval_ready(&self, _results: Vec<FarFieldResult>) {}
    /// Clears any scenario-local cached readback state on [`BuiltScenario::reset`].
    fn on_reset(&self) {}
    /// Temporal sampling cadence in FDTD steps (`1` = sample every step).
    fn sample_stride(&self) -> usize {
        1
    }
    fn source_sample(&self, step: usize, source_idx: usize) -> f32;
    fn evaluate(&self, current_step: usize, dt: f64) -> Report;
    /// Optional 2D polar radiation pattern plots (e.g., full-360° E/H-plane cuts).
    fn polar_plots(&self) -> Vec<PolarPlotData> {
        Vec::new()
    }
    /// Optional full-sphere 3D far-field directivity grid for the dedicated 3D lobe viewer.
    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        None
    }
    /// What this mesh of the terminated line measured, for the mesh-convergence comparison.
    fn mesh_convergence(&self) -> Option<MeshConvergencePoint> {
        None
    }
    /// What this mesh of the coaxial via measured, for the via's mesh comparison.
    fn coax_via(&self) -> Option<CoaxViaPoint> {
        None
    }
    /// The title of the scenario's own workbench tab, if it has one.
    #[cfg(feature = "ui")]
    fn tab_title(&self) -> Option<&'static str> {
        None
    }
    /// Draws the scenario's workbench tab; `draft` is the parameter editor's draft config.
    #[cfg(feature = "ui")]
    fn tab_ui(&self, _ui: &mut egui::Ui, _sim: &Simulation, _draft: &mut ScenarioConfig) {}
}

/// Catalog identifier for every built-in scenario selectable in tests and the visualiser UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScenarioId {
    Dipole,
    SingleEndedMicrostrip,
    DifferentialPair,
    CpmlLineX,
    CpmlLineY,
    CpmlLineZ,
    Microstrip50OhmFr4,
    Microstrip33OhmFr4,
    Microstrip80OhmFr4,
    MicrostripRogers50Ohm,
    MicrostripAir,
    PecSheet50OhmFr4,
    PecSheet85OhmFr4,
    DiffPair100OhmFr4,
    DiffPair85OhmTightFr4,
    DiffPair120OhmLooseFr4,
    DiffPair100OhmOddMode,
    SteppedImpedanceSParams,
    LumpedLoad50Ohm,
    LumpedLoad150Ohm,
    LumpedLoadPecShort,
    LumpedRcStep,
    LumpedLcResonator,
    PhasedArrayBroadside,
    PhasedArraySteered30,
    PhasedArrayBinomial,
    PhasedArrayGratingLobe,
    PlanarArrayBroadside,
    PlanarArraySteered30x45,
    PatchAntenna10Ghz,
    InvertedFAntenna2p4Ghz,
    MeanderedInvertedFAntenna2p4Ghz,
    SlotAntenna10Ghz,
    MeshConvergenceGraded,
    MeshConvergenceFiner,
    MeshConvergenceCoarser,
    MeshConvergenceAggressive,
    MeshConvergenceUniform,
    CoaxVia200um,
    CoaxVia100um,
    CoaxVia50um,
    CoaxVia25um,
    Stripline50OhmFr4,
    StriplinePair100OhmFr4,
    MetalBoxAir,
    MetalBoxAirFine,
    MetalBoxUneven,
    MetalBoxLossy,
    MetalBoxFr4,
    MetalBoxMagnetic,
    CoaxRound8Cells,
    CoaxRound16Cells,
    CoaxRound32Cells,
    CoaxSquare8Cells,
    CoaxSquare16Cells,
    CoaxSquare32Cells,
    CoaxTurned8Cells,
    CoaxTurned16Cells,
    CoaxRoundFr4,
    CoaxRoundSteel,
    CoaxSquareSteel,
    CoaxTurnedSteel,
}

impl ScenarioId {
    pub const ALL: [Self; 62] = [
        Self::Dipole,
        Self::SingleEndedMicrostrip,
        Self::DifferentialPair,
        Self::CpmlLineX,
        Self::CpmlLineY,
        Self::CpmlLineZ,
        Self::Microstrip50OhmFr4,
        Self::Microstrip33OhmFr4,
        Self::Microstrip80OhmFr4,
        Self::MicrostripRogers50Ohm,
        Self::MicrostripAir,
        Self::PecSheet50OhmFr4,
        Self::PecSheet85OhmFr4,
        Self::DiffPair100OhmFr4,
        Self::DiffPair85OhmTightFr4,
        Self::DiffPair120OhmLooseFr4,
        Self::DiffPair100OhmOddMode,
        Self::SteppedImpedanceSParams,
        Self::LumpedLoad50Ohm,
        Self::LumpedLoad150Ohm,
        Self::LumpedLoadPecShort,
        Self::LumpedRcStep,
        Self::LumpedLcResonator,
        Self::PhasedArrayBroadside,
        Self::PhasedArraySteered30,
        Self::PhasedArrayBinomial,
        Self::PhasedArrayGratingLobe,
        Self::PlanarArrayBroadside,
        Self::PlanarArraySteered30x45,
        Self::PatchAntenna10Ghz,
        Self::InvertedFAntenna2p4Ghz,
        Self::MeanderedInvertedFAntenna2p4Ghz,
        Self::SlotAntenna10Ghz,
        Self::MeshConvergenceGraded,
        Self::MeshConvergenceFiner,
        Self::MeshConvergenceCoarser,
        Self::MeshConvergenceAggressive,
        Self::MeshConvergenceUniform,
        Self::CoaxVia200um,
        Self::CoaxVia100um,
        Self::CoaxVia50um,
        Self::CoaxVia25um,
        Self::Stripline50OhmFr4,
        Self::StriplinePair100OhmFr4,
        Self::MetalBoxAir,
        Self::MetalBoxAirFine,
        Self::MetalBoxUneven,
        Self::MetalBoxLossy,
        Self::MetalBoxFr4,
        Self::MetalBoxMagnetic,
        Self::CoaxRound8Cells,
        Self::CoaxRound16Cells,
        Self::CoaxRound32Cells,
        Self::CoaxSquare8Cells,
        Self::CoaxSquare16Cells,
        Self::CoaxSquare32Cells,
        Self::CoaxTurned8Cells,
        Self::CoaxTurned16Cells,
        Self::CoaxRoundFr4,
        Self::CoaxRoundSteel,
        Self::CoaxSquareSteel,
        Self::CoaxTurnedSteel,
    ];

    /// The family [`Variant`](family::Variant) declaring this scenario: its slug, label,
    /// category, spec, checks and bench tier all come from there.
    pub fn variant(self) -> &'static dyn AnyVariant {
        match self {
            Self::Dipole => &basic::DIPOLE,
            Self::SingleEndedMicrostrip => &basic::SINGLE_ENDED,
            Self::DifferentialPair => &basic::DIFFERENTIAL,
            Self::CpmlLineX => &cpml_line::ALONG_X,
            Self::CpmlLineY => &cpml_line::ALONG_Y,
            Self::CpmlLineZ => &cpml_line::ALONG_Z,
            Self::Microstrip50OhmFr4 => &microstrip_z0::FR4_50OHM,
            Self::Microstrip33OhmFr4 => &microstrip_z0::FR4_33OHM,
            Self::Microstrip80OhmFr4 => &microstrip_z0::FR4_80OHM,
            Self::MicrostripRogers50Ohm => &microstrip_z0::ROGERS_50OHM,
            Self::MicrostripAir => &microstrip_z0::AIR,
            Self::PecSheet50OhmFr4 => &microstrip_z0::PEC_SHEET_50OHM,
            Self::PecSheet85OhmFr4 => &microstrip_z0::PEC_SHEET_85OHM,
            Self::DiffPair100OhmFr4 => &coupled_microstrip::FR4_100OHM,
            Self::DiffPair85OhmTightFr4 => &coupled_microstrip::FR4_85OHM_TIGHT,
            Self::DiffPair120OhmLooseFr4 => &coupled_microstrip::FR4_120OHM_LOOSE,
            Self::DiffPair100OhmOddMode => &coupled_microstrip::FR4_100OHM_ODD_MODE,
            Self::SteppedImpedanceSParams => &stepped_sparams::STEPPED_IMPEDANCE,
            Self::LumpedLoad50Ohm => &lumped_load::MATCHED_50OHM,
            Self::LumpedLoad150Ohm => &lumped_load::MISMATCHED_150OHM,
            Self::LumpedLoadPecShort => &lumped_load::PEC_SHORT,
            Self::LumpedRcStep => &lumped_circuits::RC_STEP,
            Self::LumpedLcResonator => &lumped_circuits::LC_RESONATOR,
            Self::PhasedArrayBroadside => &planar_phased_array::LINEAR_BROADSIDE,
            Self::PhasedArraySteered30 => &planar_phased_array::LINEAR_STEERED_30,
            Self::PhasedArrayBinomial => &planar_phased_array::LINEAR_BINOMIAL,
            Self::PhasedArrayGratingLobe => &planar_phased_array::LINEAR_GRATING_LOBE,
            Self::PlanarArrayBroadside => &planar_phased_array::PLANAR_BROADSIDE,
            Self::PlanarArraySteered30x45 => &planar_phased_array::PLANAR_STEERED_30X45,
            Self::PatchAntenna10Ghz => &patch_antenna::PATCH_10GHZ,
            Self::InvertedFAntenna2p4Ghz => &inverted_f_antenna::TI_2_4GHZ,
            Self::MeanderedInvertedFAntenna2p4Ghz => &inverted_f_antenna::TI_MEANDERED_2_4GHZ,
            Self::SlotAntenna10Ghz => &slot_antenna::SLOT_10GHZ,
            Self::MeshConvergenceGraded => &terminated_line::GRADED,
            Self::MeshConvergenceFiner => &terminated_line::FINER,
            Self::MeshConvergenceCoarser => &terminated_line::COARSER,
            Self::MeshConvergenceAggressive => &terminated_line::AGGRESSIVE,
            Self::MeshConvergenceUniform => &terminated_line::UNIFORM,
            Self::CoaxVia200um => &coax_via::CELLS_200UM,
            Self::CoaxVia100um => &coax_via::CELLS_100UM,
            Self::CoaxVia50um => &coax_via::CELLS_50UM,
            Self::CoaxVia25um => &coax_via::CELLS_25UM,
            Self::Stripline50OhmFr4 => &stripline::FR4_50OHM,
            Self::StriplinePair100OhmFr4 => &stripline::FR4_100OHM_PAIR,
            Self::MetalBoxAir => &metal_box::AIR,
            Self::MetalBoxAirFine => &metal_box::AIR_FINE,
            Self::MetalBoxUneven => &metal_box::UNEVEN,
            Self::MetalBoxLossy => &metal_box::LOSSY,
            Self::MetalBoxFr4 => &metal_box::FR4,
            Self::MetalBoxMagnetic => &metal_box::MAGNETIC,
            Self::CoaxRound8Cells => &coax_line::ROUND_8,
            Self::CoaxRound16Cells => &coax_line::ROUND_16,
            Self::CoaxRound32Cells => &coax_line::ROUND_32,
            Self::CoaxSquare8Cells => &coax_line::SQUARE_8,
            Self::CoaxSquare16Cells => &coax_line::SQUARE_16,
            Self::CoaxSquare32Cells => &coax_line::SQUARE_32,
            Self::CoaxTurned8Cells => &coax_line::TURNED_8,
            Self::CoaxTurned16Cells => &coax_line::TURNED_16,
            Self::CoaxRoundFr4 => &coax_line::ROUND_FR4,
            Self::CoaxRoundSteel => &coax_line::ROUND_STEEL,
            Self::CoaxSquareSteel => &coax_line::SQUARE_STEEL,
            Self::CoaxTurnedSteel => &coax_line::TURNED_STEEL,
        }
    }

    pub fn category(self) -> &'static str {
        self.variant().category()
    }

    /// A stable, typeable name: `<namespace>/<case>`, such as `microstrip/fr4_50ohm`. Tools
    /// such as `bench_scenarios` select scenarios by it.
    pub fn slug(self) -> &'static str {
        self.variant().slug()
    }

    /// The slug's namespace: the scenario's [`Self::category`] as one word, such as `microstrip`.
    pub fn namespace(self) -> &'static str {
        self.slug().split_once('/').map_or(self.slug(), |(ns, _)| ns)
    }

    /// The scenario whose [`Self::slug`] is `slug`.
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|id| id.slug() == slug)
    }

    pub fn label(self) -> &'static str {
        self.variant().label()
    }

    /// Default editable [`ScenarioConfig`] for interactive use in the visualiser.
    pub fn default_config(self) -> ScenarioConfig {
        self.variant().config()
    }

    /// What the scenario is and checks, such as `150 Ω lumped mismatched load · Reflection |Γ|
    /// 0.500 (±0.080)`.
    pub fn brief(self) -> String {
        self.variant().brief()
    }

    pub fn tier(self) -> Tier {
        self.variant().tier()
    }

    pub fn compared_with(self) -> ComparedWith {
        self.variant().compared_with()
    }
}

/// A scenario's declared scene with the mesh it bakes: the scene, its discrete form, and the
/// mesher's report.
pub type CompiledScene =
    (ec_fdtd_3d::ContinuousScene, ec_fdtd_3d::DiscreteScene, ec_fdtd_3d::MeshReport);

/// Encodes `steps` FDTD iterations for `scenario` onto `sim`'s [`gpu_common::GpuStream`], updating sources,
/// sampling scenario probes at `scenario.sample_stride()`, and flushing every 64 steps for
/// GPU/CPU pipelining. Does not force a trailing flush so callers can interleave extra probes or
/// operations on the same stream.
pub fn encode_scenario_steps<S: Scenario + ?Sized>(sim: &mut Simulation, scenario: &S, steps: usize) {
    if steps == 0 {
        return;
    }
    let stride = scenario.sample_stride().max(1);
    let sources: Vec<SourceHandle> = scenario.sources().to_vec();
    let probes: Vec<ProbeHandle> = scenario.probes().into_iter().cloned().collect();
    let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
    let ntff_probes: Vec<NtffProbeHandle> = scenario.ntff_probes().into_iter().cloned().collect();
    let mut updates: Vec<(SourceHandle, f32)> = Vec::with_capacity(sources.len());

    for _ in 0..steps {
        let cur_step = sim.current_step();
        if !sources.is_empty() {
            updates.clear();
            for (idx, &handle) in sources.iter().enumerate() {
                updates.push((handle, scenario.source_sample(cur_step, idx)));
            }
            sim.update_sources(&updates)
                .expect("scenario source handles are valid");
        }
        sim.step();
        let after_step = sim.current_step();
        if (after_step - 1).is_multiple_of(stride) {
            if !probe_refs.is_empty() {
                let _ = sim
                    .sample_probes(&probe_refs)
                    .expect("scenario probe handles are valid");
            }
            for ntff in &ntff_probes {
                drop(
                    sim.sample_probe(ntff)
                        .expect("scenario NTFF probe handle is valid"),
                );
            }
        }
        if after_step.is_multiple_of(64) {
            sim.flush();
        }
    }
}

/// Steps `steps` FDTD iterations for `scenario` and flushes the stream.
pub fn step_scenario<S: Scenario + ?Sized>(sim: &mut Simulation, scenario: &S, steps: usize) {
    if steps == 0 {
        return;
    }
    encode_scenario_steps(sim, scenario, steps);
    sim.flush();
}

/// Flushes partial GPU probe batches and awaits all in-flight readbacks for `scenario`'s probes.
pub async fn flush_scenario_probes<S: Scenario + ?Sized>(sim: &mut Simulation, scenario: &S) {
    let probes: Vec<ProbeHandle> = scenario.probes().into_iter().cloned().collect();
    let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
    if !probe_refs.is_empty() {
        let _ = sim
            .flush_probes(&probe_refs)
            .expect("scenario probe handles are valid");
        sim.flush();
        for p in &probes {
            let _ = p.read_history().await;
        }
    }
    let ntff_tickets = scenario.enqueue_ntff_eval(sim);
    if !ntff_tickets.is_empty() {
        sim.flush();
        let mut results = Vec::with_capacity(ntff_tickets.len());
        for ticket in ntff_tickets {
            if let Ok(res) = ticket.await {
                results.push(res);
            }
        }
        scenario.on_ntff_eval_ready(results);
    }
}

/// Runs `scenario` until a dynamically attached 3-axis domain energy probe (`batch_size = 1`)
/// decays `cfg.decay_db` below peak energy for `cfg.consecutive_checks` consecutive checks (or
/// until `cfg.max_time_s` of simulated time has run), then flushes all scenario probes.
pub async fn run_scenario_until_decayed<S: Scenario + ?Sized>(
    sim: &mut Simulation,
    scenario: &S,
    cfg: DecayRunConfig,
) -> DecayRunResult {
    let _scope = gpu_common::profiler::CpuScope::enter("run_scenario_until_decayed");
    let mut run = RunToStop::until_decayed(sim, cfg);
    run_to_end(sim, scenario, &mut run).await;
    run.decay_result(sim).expect("a run until the energy has decayed")
}

/// Runs `scenario` as far as `run` goes, then flushes and awaits its probes.
async fn run_to_end<S: Scenario + ?Sized>(sim: &mut Simulation, scenario: &S, run: &mut RunToStop) {
    loop {
        // The next steps go to the GPU before the last check is awaited, so it never waits for the CPU
        loop {
            let steps = run.steps_allowed(sim.current_step());
            if steps == 0 {
                break;
            }
            encode_scenario_steps(sim, scenario, steps);
            run.sample(sim);
        }
        if !run.wait().await {
            break;
        }
    }
    sim.flush();
    flush_scenario_probes(sim, scenario).await;
}

/// Built live scenario pairing its GPU [`Simulation`] with its [`Scenario`] waveform/evaluator.
pub struct BuiltScenario {
    pub sim: Simulation,
    pub scenario: Box<dyn Scenario>,
    /// Its config's [`ScenarioConfig::stop_rule`], which [`Self::run_to_stop`] runs to.
    pub stop_rule: StopRule,
}

impl BuiltScenario {
    /// Encodes `steps` FDTD iterations onto the stream without forcing a trailing flush.
    pub fn encode_steps(&mut self, steps: usize) {
        encode_scenario_steps(&mut self.sim, self.scenario.as_ref(), steps);
    }

    /// Steps `steps` FDTD iterations while updating sources and sampling scenario probes onto the
    /// shared [`gpu_common::GpuStream`], flushing the stream when done.
    pub fn step(&mut self, steps: usize) {
        step_scenario(&mut self.sim, self.scenario.as_ref(), steps);
    }

    /// Non-blocking, backpressure-aware step for interactive / `wasm32` frame loops.
    ///
    /// Caps the number of FDTD steps encoded this frame so no scenario probe overflows its
    /// circular GPU-to-CPU readback ring (`GpuError::RingFull` on `wasm32`), returning the actual
    /// number of steps executed (`0` when waiting for an in-flight probe readback to drain).
    pub fn step_nonblocking(&mut self, max_steps: usize) -> usize {
        if max_steps == 0 {
            return 0;
        }
        let probes: Vec<ProbeHandle> = self.scenario.probes().into_iter().cloned().collect();
        let probe_refs: Vec<&ProbeHandle> = probes.iter().collect();
        let allowed_steps = if probe_refs.is_empty() {
            max_steps
        } else {
            let safe_samples = self.sim.max_probe_samples_before_ring_full(&probe_refs);
            let stride = self.scenario.sample_stride().max(1);
            let cur = self.sim.current_step();
            let rem_before_sample = (stride - (cur % stride)) % stride;
            let cap = rem_before_sample.saturating_add(safe_samples.saturating_mul(stride));
            max_steps.min(cap)
        };
        if allowed_steps == 0 {
            self.sim.flush();
            return 0;
        }
        step_scenario(&mut self.sim, self.scenario.as_ref(), allowed_steps);
        allowed_steps
    }

    pub fn reset(&mut self) {
        self.sim.reset_fields();
        self.scenario.on_reset();
        let sources: Vec<SourceHandle> = self.scenario.sources().to_vec();
        if !sources.is_empty() {
            let updates: Vec<(SourceHandle, f32)> = sources
                .iter()
                .enumerate()
                .map(|(idx, &h)| (h, self.scenario.source_sample(0, idx)))
                .collect();
            let _ = self.sim.update_sources(&updates);
            self.sim.flush();
        }
    }

    /// Non-blocking snapshot evaluation using whatever probe batches have already drained to CPU.
    pub fn evaluate(&self) -> Report {
        self.scenario.evaluate(self.sim.current_step(), self.sim.dt())
    }

    /// Returns any 2D polar radiation pattern plots produced by the scenario.
    pub fn polar_plots(&self) -> Vec<PolarPlotData> {
        self.scenario.polar_plots()
    }

    /// Returns the latest full-sphere 3D far-field radiation pattern, if available.
    pub fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        self.scenario.radiation_pattern_3d()
    }

    /// What this mesh of the terminated line measured, if it is one.
    pub fn mesh_convergence(&self) -> Option<MeshConvergencePoint> {
        self.scenario.mesh_convergence()
    }

    /// What this mesh of the coaxial via measured, if it is one.
    pub fn coax_via(&self) -> Option<CoaxViaPoint> {
        self.scenario.coax_via()
    }

    /// Flushes partial GPU probe batches, awaits all in-flight readbacks for the scenario's
    /// probes, and evaluates the complete [`Report`].
    pub async fn flush_and_evaluate(&mut self) -> Report {
        flush_scenario_probes(&mut self.sim, self.scenario.as_ref()).await;
        self.evaluate()
    }

    /// Returns the scenario's recommended step count.
    pub fn target_steps(&self) -> usize {
        self.scenario.recommended_steps()
    }

    /// Runs `steps` headlessly, flushes and awaits all probes, and returns the [`Report`].
    pub async fn run_and_evaluate(&mut self, steps: usize) -> Report {
        self.step(steps);
        self.flush_and_evaluate().await
    }

    /// Runs to [`Self::stop_rule`], the rule the scenario's validation test uses, and evaluates the
    /// report.
    pub async fn run_to_stop(&mut self) -> (RunOutcome, Report) {
        let outcome = self.run(self.stop_rule).await;
        (outcome, self.evaluate())
    }

    /// Runs until `rule` says stop, then flushes and awaits the scenario's probes. Call
    /// [`Self::evaluate`] for the report.
    pub async fn run(&mut self, rule: StopRule) -> RunOutcome {
        let mut run = self.start(rule);
        run_to_end(&mut self.sim, self.scenario.as_ref(), &mut run).await;
        let steps_run = self.sim.current_step();
        RunOutcome { steps_run, time_s: steps_run as f64 * self.sim.dt(), decay: run.decay_result(&self.sim) }
    }

    /// A run to `rule` for [`Self::step_run`] and [`Self::step_run_nonblocking`].
    pub fn start(&mut self, rule: StopRule) -> RunToStop {
        RunToStop::new(&mut self.sim, self.scenario.as_ref(), rule)
    }

    /// Runs `steps`, also past the end of `run`, which still sees the energy.
    pub fn step_run(&mut self, run: &mut RunToStop, steps: usize) {
        let end = self.sim.current_step() + steps;
        while self.sim.current_step() < end {
            let step = self.sim.current_step();
            self.step(run.steps_to_check(step).min(end - step));
            run.sample(&mut self.sim);
        }
    }

    /// Runs up to `max_steps` of `run` without waiting (see [`Self::step_nonblocking`]), and returns how many it did.
    /// `is_endless` goes on past its end.
    pub fn step_run_nonblocking(&mut self, run: &mut RunToStop, max_steps: usize, is_endless: bool) -> usize {
        let mut stepped = 0;
        while stepped < max_steps {
            let step = self.sim.current_step();
            let allowed = if is_endless { run.steps_to_check(step) } else { run.steps_allowed(step) };
            let steps = self.step_nonblocking(allowed.min(max_steps - stepped));
            if steps == 0 {
                break;
            }
            run.sample(&mut self.sim);
            stepped += steps;
        }
        stepped
    }

    /// Runs until a dynamically attached 3-axis domain energy probe (`batch_size = 1`) decays
    /// `cfg.decay_db` below peak energy for `cfg.consecutive_checks` consecutive checks (or until
    /// `cfg.max_time_s` of simulated time has run).
    pub async fn run_until_decayed(&mut self, cfg: DecayRunConfig) -> DecayRunResult {
        run_scenario_until_decayed(&mut self.sim, self.scenario.as_ref(), cfg).await
    }
}

pub use cases::lumped_load::LumpedLoadKind as LoadTerminationKind;
pub use family::{AnyVariant, ScenarioConfig};
pub use sim_report::{ComparedWith, Tier};

#[cfg(test)]
mod registry_tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn slugs_are_unique_round_trip_and_follow_categories() {
        let slugs: HashSet<_> = ScenarioId::ALL.iter().map(|id| id.slug()).collect();
        assert_eq!(slugs.len(), ScenarioId::ALL.len());
        // One namespace per category, in the same order.
        let mut seen: Vec<(&str, &str)> = Vec::new();
        for id in ScenarioId::ALL {
            assert_eq!(ScenarioId::from_slug(id.slug()), Some(id));
            let slug = id.slug();
            assert!(
                slug.chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' || c == '/'),
                "{slug}"
            );
            let pair = (id.namespace(), id.category());
            if seen.last() != Some(&pair) {
                assert!(!seen.contains(&pair), "{slug} splits its category");
                seen.push(pair);
            }
        }
        let namespaces: HashSet<_> = seen.iter().map(|(ns, _)| ns).collect();
        assert_eq!(namespaces.len(), seen.len(), "two categories share a namespace");
    }

    #[test]
    fn pulse_driven_lines_and_antennas_stop_on_energy_decay() {
        let decays = |id: ScenarioId| {
            matches!(
                id.default_config().stop_rule(),
                StopRule::EnergyDecay { .. }
            )
        };
        for id in [
            ScenarioId::Microstrip50OhmFr4,
            ScenarioId::PecSheet85OhmFr4,
            ScenarioId::SteppedImpedanceSParams,
            ScenarioId::PatchAntenna10Ghz,
            ScenarioId::InvertedFAntenna2p4Ghz,
            ScenarioId::MeanderedInvertedFAntenna2p4Ghz,
            ScenarioId::SlotAntenna10Ghz,
        ] {
            assert!(decays(id), "{id:?}");
        }
        assert!(!decays(ScenarioId::CoaxVia50um));
        assert!(!decays(ScenarioId::LumpedRcStep));
    }

    /// Every scenario, as its family declares it, in catalogue order.
    fn family_variants() -> Vec<&'static dyn AnyVariant> {
        use family::entries;
        entries::<basic::Dipole>()
            .chain(entries::<basic::SingleEndedMicrostrip>())
            .chain(entries::<basic::DifferentialPair>())
            .chain(entries::<cpml_line::CpmlLine>())
            .chain(entries::<microstrip_z0::MicrostripZ0>())
            .chain(entries::<coupled_microstrip::CoupledMicrostrip>())
            .chain(entries::<stepped_sparams::SteppedMicrostrip>())
            .chain(entries::<lumped_load::LumpedLoad>())
            .chain(entries::<lumped_circuits::LumpedRc>())
            .chain(entries::<lumped_circuits::LumpedLc>())
            .chain(entries::<planar_phased_array::PlanarPhasedArray>())
            .chain(entries::<patch_antenna::PatchAntenna>())
            .chain(entries::<inverted_f_antenna::InvertedFAntenna>())
            .chain(entries::<slot_antenna::SlotAntenna>())
            .chain(entries::<terminated_line::MeshConvergence>())
            .chain(entries::<coax_via::CoaxVia>())
            .chain(entries::<stripline::Stripline>())
            .chain(entries::<metal_box::MetalBox>())
            .chain(entries::<coax_line::CoaxLine>())
            .collect()
    }

    #[test]
    fn family_variants_are_catalogued_under_their_namespace() {
        for v in family_variants() {
            let id = ScenarioId::from_slug(v.slug())
                .unwrap_or_else(|| panic!("{} has no ScenarioId", v.slug()));
            assert_eq!(id.variant().slug(), v.slug());
            assert!(!v.brief().is_empty(), "{} declares no expectations", v.slug());
        }
        let order: Vec<_> = family_variants().iter().map(|v| v.slug()).collect();
        let ids: Vec<_> = ScenarioId::ALL.iter().map(|id| id.slug()).collect();
        assert_eq!(order, ids, "family_variants() is out of catalogue order");
    }
}
