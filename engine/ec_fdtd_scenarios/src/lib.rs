//! Unified validation scenarios, RF analytical formulas, and benchmark suite for `ec_fdtd_3d`.
//!
//! Each scenario serves as a single source of truth shared between:
//! - Headless automated physics verification (`cargo test -p ec_fdtd_scenarios`)
//! - Interactive 3D/2D field + live `egui_plot` + error-metric inspection in `visualiser_ui`
//!   (both desktop and WASM).
//!
//! # Scenarios
//!
//! `ScenarioId::ALL` lists the 41 built-in cases, grouped by `ScenarioId::category`: core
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
//!   stitching vias into a coaxial section, on four meshes; each reads the via's `Z0` against a
//!   2D solve of the cage and draws a TDR trace from port 1 marking every transition, and
//!   `coax_via_checks` and `tests/coax_via.rs` check that refinement converges on the 2D solve.
//! - The stepped line's thru reference is meshed onto the DUT's grid with `Mesher::mesh_onto`.
//! - `tests/microstrip_geometry.rs` checks scene `LinePort`s against hand-indexed
//!   `MicrostripPortSpec`s on the graded grid.

pub mod cases;
pub mod family;
pub mod line_mesh;
pub mod materials;
pub mod report;
pub mod rf_math;
pub mod setups;

use cgmath::Vector3;
use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, NtffProbeHandle,
    cpml::PmlConfig,
    field_component::FieldVector,
    probes::{ProbeHandle, VectorProbeSpec},
    runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuContext, GpuStream, primitives::Axis3D};

use crate::{
    cases::{
        basic::{DifferentialPairScenario, DipoleScenario, SingleEndedMicrostripScenario},
        coax_via::{CoaxViaPoint, CoaxViaScenario, CoaxViaSpec},
        coupled_microstrip::{CoupledMicrostripScenario, CoupledMicrostripSpec},
        cpml_line::{CpmlLineScenario, CpmlLineSpec},
        lumped_circuits::{LumpedLcScenario, LumpedLcSpec, LumpedRcScenario, LumpedRcSpec},
        lumped_load,
        microstrip_z0::{MicrostripSpec, MicrostripZ0Scenario},
        patch_antenna::{PatchAntennaScenario, PatchAntennaSpec},
        phased_array::{PhasedArrayScenario, PhasedArraySpec},
        planar_phased_array::{PlanarPhasedArrayScenario, PlanarPhasedArraySpec},
        slot_antenna::{SlotAntennaScenario, SlotAntennaSpec},
        stepped_sparams::{SteppedMicrostripScenario, SteppedMicrostripSpec},
        terminated_line::{MeshConvergencePoint, TerminatedLineScenario, TerminatedLineSpec},
    },
    report::{PolarPlotData, RadiationPattern3D, Report},
    setups::{DifferentialPairConfig, DipoleConfig, MicrostripBoard, SingleEndedPairConfig},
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
    PhasedArrayEndFire,
    PhasedArrayBinomial,
    PhasedArrayGratingLobe,
    PlanarArrayBroadside,
    PlanarArraySteered30x45,
    PatchAntenna10Ghz,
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
}

impl ScenarioId {
    pub const ALL: [Self; 41] = [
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
        Self::PhasedArrayEndFire,
        Self::PhasedArrayBinomial,
        Self::PhasedArrayGratingLobe,
        Self::PlanarArrayBroadside,
        Self::PlanarArraySteered30x45,
        Self::PatchAntenna10Ghz,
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
    ];

    pub fn category(self) -> &'static str {
        if let Some(v) = self.variant() {
            return v.category();
        }
        match self {
            Self::Dipole
            | Self::SingleEndedMicrostrip
            | Self::DifferentialPair
            | Self::CpmlLineX
            | Self::CpmlLineY
            | Self::CpmlLineZ => "1. Core Verification",
            Self::Microstrip50OhmFr4
            | Self::Microstrip33OhmFr4
            | Self::Microstrip80OhmFr4
            | Self::MicrostripRogers50Ohm
            | Self::MicrostripAir
            | Self::PecSheet50OhmFr4
            | Self::PecSheet85OhmFr4 => "2. Microstrip Impedance",
            Self::DiffPair100OhmFr4
            | Self::DiffPair85OhmTightFr4
            | Self::DiffPair120OhmLooseFr4
            | Self::DiffPair100OhmOddMode => "3. Differential Pairs",
            Self::SteppedImpedanceSParams => "4. 2-Port S-Parameters",
            Self::LumpedRcStep | Self::LumpedLcResonator => "5. Lumped Elements & Loads",
            Self::PhasedArrayBroadside
            | Self::PhasedArraySteered30
            | Self::PhasedArrayEndFire
            | Self::PhasedArrayBinomial
            | Self::PhasedArrayGratingLobe
            | Self::PlanarArrayBroadside
            | Self::PlanarArraySteered30x45 => "6. Phased Array Antennas",
            Self::PatchAntenna10Ghz | Self::SlotAntenna10Ghz => "7. Antennas (NTFF)",
            Self::MeshConvergenceGraded
            | Self::MeshConvergenceFiner
            | Self::MeshConvergenceCoarser
            | Self::MeshConvergenceAggressive
            | Self::MeshConvergenceUniform => "8. Mesh Convergence",
            Self::CoaxVia200um | Self::CoaxVia100um | Self::CoaxVia50um | Self::CoaxVia25um => {
                "9. Coaxial Via"
            }
            Self::LumpedLoad50Ohm | Self::LumpedLoad150Ohm | Self::LumpedLoadPecShort => {
                unreachable!("declared by its family")
            }
        }
    }

    /// A stable, typeable name: `<namespace>/<case>`, such as `microstrip/fr4_50ohm`. Tools
    /// such as `bench_scenarios` select scenarios by it.
    pub fn slug(self) -> &'static str {
        if let Some(v) = self.variant() {
            return v.slug();
        }
        match self {
            Self::Dipole => "core/dipole",
            Self::SingleEndedMicrostrip => "core/single_ended_microstrip",
            Self::DifferentialPair => "core/differential_pair",
            Self::CpmlLineX => "core/cpml_line_x",
            Self::CpmlLineY => "core/cpml_line_y",
            Self::CpmlLineZ => "core/cpml_line_z",
            Self::Microstrip50OhmFr4 => "microstrip/fr4_50ohm",
            Self::Microstrip33OhmFr4 => "microstrip/fr4_33ohm",
            Self::Microstrip80OhmFr4 => "microstrip/fr4_80ohm",
            Self::MicrostripRogers50Ohm => "microstrip/rogers_50ohm",
            Self::MicrostripAir => "microstrip/air",
            Self::PecSheet50OhmFr4 => "microstrip/pec_sheet_50ohm",
            Self::PecSheet85OhmFr4 => "microstrip/pec_sheet_85ohm",
            Self::DiffPair100OhmFr4 => "diff_pair/fr4_100ohm",
            Self::DiffPair85OhmTightFr4 => "diff_pair/fr4_85ohm_tight",
            Self::DiffPair120OhmLooseFr4 => "diff_pair/fr4_120ohm_loose",
            Self::DiffPair100OhmOddMode => "diff_pair/fr4_100ohm_odd_mode",
            Self::SteppedImpedanceSParams => "sparams/stepped_impedance",
            Self::LumpedRcStep => "lumped/rc_step",
            Self::LumpedLcResonator => "lumped/lc_resonator",
            Self::PhasedArrayBroadside => "phased_array/broadside",
            Self::PhasedArraySteered30 => "phased_array/steered_30",
            Self::PhasedArrayEndFire => "phased_array/end_fire",
            Self::PhasedArrayBinomial => "phased_array/binomial",
            Self::PhasedArrayGratingLobe => "phased_array/grating_lobe",
            Self::PlanarArrayBroadside => "phased_array/planar_broadside",
            Self::PlanarArraySteered30x45 => "phased_array/planar_steered_30x45",
            Self::PatchAntenna10Ghz => "antenna/patch_10ghz",
            Self::SlotAntenna10Ghz => "antenna/slot_10ghz",
            Self::MeshConvergenceGraded => "mesh_convergence/graded",
            Self::MeshConvergenceFiner => "mesh_convergence/finer",
            Self::MeshConvergenceCoarser => "mesh_convergence/coarser",
            Self::MeshConvergenceAggressive => "mesh_convergence/aggressive",
            Self::MeshConvergenceUniform => "mesh_convergence/uniform",
            Self::CoaxVia200um => "coax_via/cells_200um",
            Self::CoaxVia100um => "coax_via/cells_100um",
            Self::CoaxVia50um => "coax_via/cells_50um",
            Self::CoaxVia25um => "coax_via/cells_25um",
            Self::LumpedLoad50Ohm | Self::LumpedLoad150Ohm | Self::LumpedLoadPecShort => {
                unreachable!("declared by its family")
            }
        }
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
        if let Some(v) = self.variant() {
            return v.label();
        }
        match self {
            Self::Dipole => "Free-Space Dipole (CPML)",
            Self::SingleEndedMicrostrip => "Single-Ended Microstrip",
            Self::DifferentialPair => "Differential Microstrip Pair",
            Self::CpmlLineX => "CPML Decay: X-Axis Line",
            Self::CpmlLineY => "CPML Decay: Y-Axis Line",
            Self::CpmlLineZ => "CPML Decay: Z-Axis Line",
            Self::Microstrip50OhmFr4 => "Microstrip Z0: 50 Ω FR-4",
            Self::Microstrip33OhmFr4 => "Microstrip Z0: 33 Ω FR-4",
            Self::Microstrip80OhmFr4 => "Microstrip Z0: 80 Ω FR-4",
            Self::MicrostripRogers50Ohm => "Microstrip Z0: 50 Ω Rogers",
            Self::MicrostripAir => "Microstrip Z0: Air Line",
            Self::PecSheet50OhmFr4 => "2D PEC Sheet: 50 Ω FR-4",
            Self::PecSheet85OhmFr4 => "2D PEC Sheet: 85 Ω FR-4",
            Self::DiffPair100OhmFr4 => "Diff Pair: 100 Ω FR-4 (Even/Odd)",
            Self::DiffPair85OhmTightFr4 => "Diff Pair: 85 Ω Tight Coupled",
            Self::DiffPair120OhmLooseFr4 => "Diff Pair: 120 Ω Loose Coupled",
            Self::DiffPair100OhmOddMode => "Diff Pair: 100 Ω Pure Odd Mode",
            Self::SteppedImpedanceSParams => "Stepped-Impedance S11/S21",
            Self::LumpedRcStep => "Lumped RC Step (Ohm's Law)",
            Self::LumpedLcResonator => "Lumped LC Resonator",
            Self::PhasedArrayBroadside => "Phased Array: Broadside (4-Elem, λ/2)",
            Self::PhasedArraySteered30 => "Phased Array: Steered +30° (4-Elem, λ/2)",
            Self::PhasedArrayEndFire => "Phased Array: End-Fire +90° (4-Elem, λ/4)",
            Self::PhasedArrayBinomial => "Phased Array: Binomial [1,3,3,1]",
            Self::PhasedArrayGratingLobe => "Phased Array: Grating Lobe (3-Elem, λ)",
            Self::PlanarArrayBroadside => "2D Planar Patch Array: Broadside (4×4)",
            Self::PlanarArraySteered30x45 => "2D Planar Patch Array: Steered (30°, 45°)",
            Self::PatchAntenna10Ghz => "Patch Antenna: 10 GHz Inset-Fed (NTFF)",
            Self::SlotAntenna10Ghz => "Slot Antenna: 10 GHz Half-Wave (NTFF)",
            Self::MeshConvergenceGraded => "Mesh Convergence: Graded 0.2 mm (scenarios)",
            Self::MeshConvergenceFiner => "Mesh Convergence: Graded 0.1 mm (finer)",
            Self::MeshConvergenceCoarser => "Mesh Convergence: Graded 0.4 mm (coarser)",
            Self::MeshConvergenceAggressive => "Mesh Convergence: Aggressive grading 0.2 mm",
            Self::MeshConvergenceUniform => "Mesh Convergence: Uniform 0.2 mm",
            Self::CoaxVia200um => "Coaxial Via: 0.2 mm cells (2 across the barrel)",
            Self::CoaxVia100um => "Coaxial Via: 0.1 mm cells (4 across the barrel)",
            Self::CoaxVia50um => "Coaxial Via: 0.05 mm cells (8 across the barrel)",
            Self::CoaxVia25um => "Coaxial Via: 0.025 mm cells (16 across the barrel)",
            Self::LumpedLoad50Ohm | Self::LumpedLoad150Ohm | Self::LumpedLoadPecShort => {
                unreachable!("declared by its family")
            }
        }
    }

    /// Default editable [`ScenarioConfig`] for interactive use in the visualiser.
    pub fn default_config(self) -> ScenarioConfig {
        if let Some(v) = self.variant() {
            return v.config();
        }
        match self {
            Self::Dipole => ScenarioConfig::Dipole(DipoleConfig {
                size: Vector3::new(64, 64, 32),
                cell_spacing: Vector3::new(1.0, 1.0, 1.0),
                pml: PmlConfig::uniform(8),
                source_length: 8,
                ..DipoleConfig::default()
            }),
            Self::SingleEndedMicrostrip => ScenarioConfig::SingleEnded(SingleEndedPairConfig {
                board: MicrostripBoard {
                    length_m: 12.8e-3,
                    width_m: 6.4e-3,
                    air_above_m: 0.8e-3,
                    pml_cells: [8; 3],
                    ..MicrostripBoard::default()
                },
                ..SingleEndedPairConfig::default()
            }),
            Self::DifferentialPair => ScenarioConfig::Differential(DifferentialPairConfig {
                board: MicrostripBoard {
                    length_m: 12.8e-3,
                    width_m: 8.0e-3,
                    air_above_m: 0.8e-3,
                    pml_cells: [8; 3],
                    ..MicrostripBoard::default()
                },
                ..DifferentialPairConfig::default()
            }),
            Self::CpmlLineX => ScenarioConfig::CpmlLine(CpmlLineSpec::along_axis(Axis3D::X)),
            Self::CpmlLineY => ScenarioConfig::CpmlLine(CpmlLineSpec::along_axis(Axis3D::Y)),
            Self::CpmlLineZ => ScenarioConfig::CpmlLine(CpmlLineSpec::along_axis(Axis3D::Z)),
            Self::Microstrip50OhmFr4 => {
                ScenarioConfig::MicrostripZ0(MicrostripSpec::fr4_standard_50ohm())
            }
            Self::Microstrip33OhmFr4 => {
                ScenarioConfig::MicrostripZ0(MicrostripSpec::fr4_low_z_33ohm())
            }
            Self::Microstrip80OhmFr4 => {
                ScenarioConfig::MicrostripZ0(MicrostripSpec::fr4_high_z_80ohm())
            }
            Self::MicrostripRogers50Ohm => {
                ScenarioConfig::MicrostripZ0(MicrostripSpec::rogers_50ohm_fine_scale())
            }
            Self::MicrostripAir => {
                ScenarioConfig::MicrostripZ0(MicrostripSpec::air_microstrip_coarse_scale())
            }
            Self::PecSheet50OhmFr4 => {
                ScenarioConfig::MicrostripZ0(MicrostripSpec::pec_sheet_50ohm_fr4())
            }
            Self::PecSheet85OhmFr4 => {
                ScenarioConfig::MicrostripZ0(MicrostripSpec::pec_sheet_high_z_85ohm_fr4())
            }
            Self::DiffPair100OhmFr4 => {
                ScenarioConfig::CoupledMicrostrip(CoupledMicrostripSpec::fr4_100ohm_modal())
            }
            Self::DiffPair85OhmTightFr4 => {
                ScenarioConfig::CoupledMicrostrip(CoupledMicrostripSpec::fr4_85ohm_tight_modal())
            }
            Self::DiffPair120OhmLooseFr4 => {
                ScenarioConfig::CoupledMicrostrip(CoupledMicrostripSpec::fr4_120ohm_loose_modal())
            }
            Self::DiffPair100OhmOddMode => {
                ScenarioConfig::CoupledMicrostrip(CoupledMicrostripSpec::fr4_100ohm_odd_mode())
            }
            Self::SteppedImpedanceSParams => {
                ScenarioConfig::SteppedImpedance(SteppedMicrostripSpec::default())
            }
            Self::LumpedRcStep => ScenarioConfig::LumpedRc(LumpedRcSpec::default()),
            Self::LumpedLcResonator => ScenarioConfig::LumpedLc(LumpedLcSpec::default()),
            Self::PhasedArrayBroadside => ScenarioConfig::PhasedArray(PhasedArraySpec::broadside()),
            Self::PhasedArraySteered30 => ScenarioConfig::PhasedArray(PhasedArraySpec::steered30()),
            Self::PhasedArrayEndFire => ScenarioConfig::PhasedArray(PhasedArraySpec::endfire()),
            Self::PhasedArrayBinomial => ScenarioConfig::PhasedArray(PhasedArraySpec::binomial()),
            Self::PhasedArrayGratingLobe => {
                ScenarioConfig::PhasedArray(PhasedArraySpec::grating_lobe())
            }
            Self::PlanarArrayBroadside => {
                ScenarioConfig::PlanarPhasedArray(PlanarPhasedArraySpec::broadside_4x4())
            }
            Self::PlanarArraySteered30x45 => {
                ScenarioConfig::PlanarPhasedArray(PlanarPhasedArraySpec::steered_30_45_4x4())
            }
            Self::PatchAntenna10Ghz => {
                ScenarioConfig::PatchAntenna(PatchAntennaSpec::rogers_10ghz())
            }
            Self::SlotAntenna10Ghz => {
                ScenarioConfig::SlotAntenna(SlotAntennaSpec::free_space_10ghz())
            }
            Self::MeshConvergenceGraded => {
                ScenarioConfig::TerminatedLine(TerminatedLineSpec::scenarios_mesh())
            }
            Self::MeshConvergenceFiner => ScenarioConfig::TerminatedLine(TerminatedLineSpec::finer()),
            Self::MeshConvergenceCoarser => {
                ScenarioConfig::TerminatedLine(TerminatedLineSpec::coarser())
            }
            Self::MeshConvergenceAggressive => {
                ScenarioConfig::TerminatedLine(TerminatedLineSpec::aggressive())
            }
            Self::MeshConvergenceUniform => {
                ScenarioConfig::TerminatedLine(TerminatedLineSpec::uniform())
            }
            Self::CoaxVia200um => ScenarioConfig::CoaxVia(CoaxViaSpec::new(CoaxViaSpec::SWEEP_M[0])),
            Self::CoaxVia100um => ScenarioConfig::CoaxVia(CoaxViaSpec::new(CoaxViaSpec::SWEEP_M[1])),
            Self::CoaxVia50um => ScenarioConfig::CoaxVia(CoaxViaSpec::new(CoaxViaSpec::SWEEP_M[2])),
            Self::CoaxVia25um => ScenarioConfig::CoaxVia(CoaxViaSpec::new(CoaxViaSpec::SWEEP_M[3])),
            Self::LumpedLoad50Ohm | Self::LumpedLoad150Ohm | Self::LumpedLoadPecShort => {
                unreachable!("declared by its family")
            }
        }
    }

    /// The family [`Variant`](family::Variant) declaring this scenario, once its family is
    /// declared through [`family::ScenarioFamily`].
    pub fn variant(self) -> Option<&'static dyn AnyVariant> {
        use lumped_load as ll;
        Some(match self {
            Self::LumpedLoad50Ohm => &ll::MATCHED_50OHM,
            Self::LumpedLoad150Ohm => &ll::MISMATCHED_150OHM,
            Self::LumpedLoadPecShort => &ll::PEC_SHORT,
            _ => return None,
        })
    }

    /// What the scenario checks, such as `Reflection |Γ| < 0.150`, for declared families.
    pub fn brief(self) -> Option<String> {
        self.variant().map(|v| v.brief())
    }

    /// How `bench_scenarios` treats it.
    pub fn bench(self) -> BenchDecl {
        self.variant().map_or_else(BenchDecl::default, |v| v.bench())
    }
}

/// Every scenario declared through a [`family::ScenarioFamily`], in catalogue order.
pub fn family_variants() -> Vec<&'static dyn AnyVariant> {
    family::entries::<lumped_load::LumpedLoad>().collect()
}

/// Editable configuration enum covering every built-in scenario family.
#[derive(Clone, Debug, PartialEq)]
pub enum ScenarioConfig {
    Dipole(DipoleConfig),
    SingleEnded(SingleEndedPairConfig),
    Differential(DifferentialPairConfig),
    CpmlLine(CpmlLineSpec),
    MicrostripZ0(MicrostripSpec),
    CoupledMicrostrip(CoupledMicrostripSpec),
    SteppedImpedance(SteppedMicrostripSpec),
    /// A scenario declared through a [`family::ScenarioFamily`].
    Family(AnySpec),
    LumpedRc(LumpedRcSpec),
    LumpedLc(LumpedLcSpec),
    PhasedArray(PhasedArraySpec),
    PlanarPhasedArray(PlanarPhasedArraySpec),
    PatchAntenna(PatchAntennaSpec),
    SlotAntenna(SlotAntennaSpec),
    TerminatedLine(TerminatedLineSpec),
    CoaxVia(CoaxViaSpec),
}

/// A scenario's declared scene with the mesh it bakes: the scene, its discrete form, and the
/// mesher's report.
pub type CompiledScene =
    (ec_fdtd_3d::ContinuousScene, ec_fdtd_3d::DiscreteScene, ec_fdtd_3d::MeshReport);

impl ScenarioConfig {
    /// When a run of this scenario stops: the rule its validation test uses. Lines and antennas
    /// driven by a pulse stop once their energy has decayed (in simulated time, so the same on any
    /// mesh); the rest run their recommended steps.
    pub fn stop_rule(&self) -> StopRule {
        match self {
            Self::MicrostripZ0(_) => StopRule::EnergyDecay {
                decay_db: -50.0,
                max_time_s: 2.0e-9,
            },
            // The DC-coupled pulse's low-frequency tail lingers in the CPML well below -50 dB.
            Self::SteppedImpedance(_) => StopRule::EnergyDecay {
                decay_db: -40.0,
                max_time_s: 2.0e-9,
            },
            Self::Family(spec) => spec.stop_rule(),
            Self::PatchAntenna(_) | Self::SlotAntenna(_) => StopRule::EnergyDecay {
                decay_db: -40.0,
                max_time_s: 3.0e-9,
            },
            _ => StopRule::RecommendedSteps,
        }
    }

    /// The declared scene and its meshing, compiled on the CPU exactly as [`Self::build`] bakes
    /// it. `None` for the scenarios built cell by cell (dipole, CPML line, lumped RC and LC, the
    /// 2D phased array).
    pub fn compile_scene(&self) -> Option<Result<CompiledScene, String>> {
        macro_rules! scene {
            ($compiled:expr) => {
                $compiled.map(|(geom, discrete, report)| (geom.scene, discrete, report))
            };
        }
        Some(match self {
            Self::SingleEnded(c) => scene!(c.compile()),
            Self::Differential(c) => scene!(c.compile()),
            Self::MicrostripZ0(c) => scene!(c.compile()),
            Self::CoupledMicrostrip(c) => scene!(c.compile()),
            Self::SteppedImpedance(c) => scene!(c.compile()),
            Self::Family(spec) => return spec.compile_scene(),
            Self::PlanarPhasedArray(c) => scene!(c.compile()),
            Self::PatchAntenna(c) => scene!(c.compile()),
            Self::SlotAntenna(c) => scene!(c.compile()),
            Self::TerminatedLine(c) => scene!(c.compile()),
            Self::CoaxVia(c) => scene!(c.compile()),
            Self::Dipole(_)
            | Self::CpmlLine(_)
            | Self::LumpedRc(_)
            | Self::LumpedLc(_)
            | Self::PhasedArray(_) => return None,
        })
    }

    pub fn build(&self, ctx: GpuContext) -> Result<BuiltScenario, String> {
        let stream = ctx.stream(Some("scenario"));
        self.build_on_stream(stream)
    }

    pub fn build_on_stream(&self, stream: GpuStream) -> Result<BuiltScenario, String> {
        let (sim, scenario): (Simulation, Box<dyn Scenario>) = match self.clone() {
            Self::Dipole(c) => {
                let (s, sc) = DipoleScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::SingleEnded(c) => {
                let (s, sc) = SingleEndedMicrostripScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::Differential(c) => {
                let (s, sc) = DifferentialPairScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::CpmlLine(c) => {
                let (s, sc) = CpmlLineScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::MicrostripZ0(c) => {
                let (s, sc) = MicrostripZ0Scenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::CoupledMicrostrip(c) => {
                let (s, sc) = CoupledMicrostripScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::SteppedImpedance(c) => {
                let (s, sc) = SteppedMicrostripScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::Family(spec) => spec.build_on_stream(stream)?,
            Self::LumpedRc(c) => {
                let (s, sc) = LumpedRcScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::LumpedLc(c) => {
                let (s, sc) = LumpedLcScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::PhasedArray(c) => {
                let (s, sc) = PhasedArrayScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::PlanarPhasedArray(c) => {
                let (s, sc) = PlanarPhasedArrayScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::PatchAntenna(c) => {
                let (s, sc) = PatchAntennaScenario::build(c, stream)?;
                (s, Box::new(sc))
            }
            Self::SlotAntenna(c) => {
                let (s, sc) = SlotAntennaScenario::build(c, stream)?;
                (s, Box::new(sc))
            }
            Self::TerminatedLine(c) => {
                let (s, sc) = TerminatedLineScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
            Self::CoaxVia(c) => {
                let (s, sc) = CoaxViaScenario::build(stream, c)?;
                (s, Box::new(sc))
            }
        };
        Ok(BuiltScenario {
            sim,
            scenario,
            stop_rule: self.stop_rule(),
        })
    }
}

/// Encodes `steps` FDTD iterations for `scenario` onto `sim`'s [`GpuStream`], updating sources,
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
    let energy_probe = sim
        .add_probe(
            VectorProbeSpec::domain_energy("decay_energy", FieldVector::Voltage)
                .with_batch_size(1)
                .with_retain_history(false),
        )
        .expect("valid domain energy probe");

    let dt = sim.dt();
    let check_interval = steps_for(cfg.check_interval_s, dt).max(1);
    let min_steps = steps_for(cfg.min_time_s, dt);
    let max_steps = steps_for(cfg.max_time_s, dt);
    let decay_ratio = 10.0_f64.powf(cfg.decay_db / 10.0);
    let mut steps_run = 0usize;
    let mut peak_energy = 0.0f64;
    let mut final_energy = 0.0f64;
    let mut quiet_streak = 0usize;
    let mut converged = false;

    let _scope = gpu_common::profiler::CpuScope::new("run_scenario_until_decayed");
    while steps_run < max_steps {
        let chunk = check_interval.min(max_steps - steps_run);
        encode_scenario_steps(sim, scenario, chunk);
        steps_run += chunk;

        let ticket = sim
            .sample_probe(&energy_probe)
            .expect("valid energy probe sample");
        sim.flush();
        let _check = gpu_common::profiler::CpuScope::new("energy decay check");
        if let Ok(Some(batch)) = ticket.await
            && let Some(sample) = batch.last()
        {
            let v = sample.value;
            final_energy = (v.x as f64) + (v.y as f64) + (v.z as f64);
            peak_energy = peak_energy.max(final_energy);
            if steps_run >= min_steps
                && peak_energy > 0.0
                && final_energy <= peak_energy * decay_ratio
            {
                quiet_streak += 1;
                if quiet_streak >= cfg.consecutive_checks {
                    converged = true;
                    break;
                }
            } else {
                quiet_streak = 0;
            }
        }
    }

    flush_scenario_probes(sim, scenario).await;

    DecayRunResult {
        steps_run,
        time_s: steps_run as f64 * dt,
        peak_energy,
        final_energy,
        converged,
    }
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
    /// shared [`GpuStream`], flushing the stream when done.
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
        let dt = self.sim.dt();
        let steps = match rule {
            StopRule::RecommendedSteps => self.target_steps(),
            StopRule::Steps(steps) => steps,
            StopRule::EnergyDecay {
                decay_db,
                max_time_s,
            } => {
                let pulse_s = self.scenario.pulse_duration_s(dt).unwrap_or(0.0);
                let decay = self
                    .run_until_decayed(DecayRunConfig::after(pulse_s, decay_db, max_time_s))
                    .await;
                return RunOutcome {
                    steps_run: decay.steps_run,
                    time_s: decay.time_s,
                    decay: Some(decay),
                };
            }
        };
        self.step(steps);
        flush_scenario_probes(&mut self.sim, self.scenario.as_ref()).await;
        RunOutcome {
            steps_run: steps,
            time_s: steps as f64 * dt,
            decay: None,
        }
    }

    /// Runs until a dynamically attached 3-axis domain energy probe (`batch_size = 1`) decays
    /// `cfg.decay_db` below peak energy for `cfg.consecutive_checks` consecutive checks (or until
    /// `cfg.max_time_s` of simulated time has run).
    pub async fn run_until_decayed(&mut self, cfg: DecayRunConfig) -> DecayRunResult {
        run_scenario_until_decayed(&mut self.sim, self.scenario.as_ref(), cfg).await
    }
}

pub use cases::lumped_load::LumpedLoadKind as LoadTerminationKind;
pub use family::{AnySpec, AnyVariant, BenchDecl, Tier};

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
            ScenarioId::SlotAntenna10Ghz,
        ] {
            assert!(decays(id), "{id:?}");
        }
        assert!(!decays(ScenarioId::CoaxVia50um));
        assert!(!decays(ScenarioId::LumpedRcStep));
    }

    #[test]
    fn family_variants_are_catalogued_under_their_namespace() {
        for v in family_variants() {
            let id = ScenarioId::from_slug(v.slug())
                .unwrap_or_else(|| panic!("{} has no ScenarioId", v.slug()));
            assert_eq!(id.variant().map(|w| w.slug()), Some(v.slug()));
            assert!(!v.brief().is_empty(), "{} declares no expectations", v.slug());
        }
        for id in ScenarioId::ALL {
            if let Some(v) = id.variant() {
                assert!(family_variants().iter().any(|w| w.slug() == v.slug()));
            }
        }
    }
}
