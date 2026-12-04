//! Unified validation scenarios, RF analytical formulas, and benchmark suite for `ec_fdtd_3d`.
//!
//! Each scenario serves as a single source of truth shared between:
//! - Headless automated physics verification (`cargo test -p ec_fdtd_scenarios`)
//! - Interactive 3D/2D field + live `egui_plot` + error-metric inspection in `visualiser_ui`
//!   (both desktop and WASM).

pub mod cases;
pub mod report;
pub mod rf_math;
pub mod setups;

use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    simulation::{Simulation, StopCondition},
};
use gpu_common::{GpuContext, primitives::Axis3D};
use ndarray::Array2;

use crate::{
    cases::{
        basic::{DifferentialPairScenario, DipoleScenario, SingleEndedMicrostripScenario},
        coupled_microstrip::{CoupledMicrostripScenario, CoupledMicrostripSpec},
        cpml_line::{CpmlLineScenario, CpmlLineSpec},
        lumped_circuits::{LumpedLcScenario, LumpedLcSpec, LumpedRcScenario, LumpedRcSpec},
        lumped_load::{LumpedLoadScenario, LumpedLoadSpec},
        microstrip_z0::{MicrostripSpec, MicrostripZ0Scenario},
        phased_array::{PhasedArrayScenario, PhasedArraySpec},
        stepped_sparams::{SteppedMicrostripScenario, SteppedMicrostripSpec},
    },
    report::ScenarioReport,
    setups::{DifferentialPairConfig, DipoleConfig, SingleEndedPairConfig},
};

/// Unified interface implemented by every built-in validation / demonstration scenario.
pub trait Scenario {
    fn title(&self) -> String;
    fn description(&self) -> &'static str;
    fn suggested_z_slice(&self) -> usize;
    fn recommended_steps(&self) -> usize;
    /// Physics-driven stop condition for this scenario (defaults to `FixedSteps(recommended_steps())`).
    fn stop_condition(&self, _dt: f64) -> StopCondition {
        StopCondition::FixedSteps(self.recommended_steps())
    }
    fn source_sample(&self, step: usize, source_idx: usize) -> f32;
    fn evaluate(&self, raw_probes: &Array2<f32>, dt: f64) -> ScenarioReport;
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
}

impl ScenarioId {
    pub const ALL: [Self; 28] = [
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
    ];

    pub fn category(self) -> &'static str {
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
            Self::LumpedLoad50Ohm
            | Self::LumpedLoad150Ohm
            | Self::LumpedLoadPecShort
            | Self::LumpedRcStep
            | Self::LumpedLcResonator => "5. Lumped Elements & Loads",
            Self::PhasedArrayBroadside
            | Self::PhasedArraySteered30
            | Self::PhasedArrayEndFire
            | Self::PhasedArrayBinomial
            | Self::PhasedArrayGratingLobe => "6. Phased Array Antennas",
        }
    }

    pub fn label(self) -> &'static str {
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
            Self::LumpedLoad50Ohm => "Lumped Load: 50 Ω Matched",
            Self::LumpedLoad150Ohm => "Lumped Load: 150 Ω Mismatched",
            Self::LumpedLoadPecShort => "Lumped Load: PEC Short",
            Self::LumpedRcStep => "Lumped RC Step (Ohm's Law)",
            Self::LumpedLcResonator => "Lumped LC Resonator",
            Self::PhasedArrayBroadside => "Phased Array: Broadside (4-Elem, λ/2)",
            Self::PhasedArraySteered30 => "Phased Array: Steered +30° (4-Elem, λ/2)",
            Self::PhasedArrayEndFire => "Phased Array: End-Fire +90° (4-Elem, λ/4)",
            Self::PhasedArrayBinomial => "Phased Array: Binomial [1,3,3,1]",
            Self::PhasedArrayGratingLobe => "Phased Array: Grating Lobe (3-Elem, λ)",
        }
    }

    /// Default editable [`ScenarioConfig`] for interactive use in the visualiser.
    pub fn default_config(self) -> ScenarioConfig {
        match self {
            Self::Dipole => ScenarioConfig::Dipole(DipoleConfig {
                size: Vector3::new(64, 64, 32),
                cell_spacing: Vector3::new(1.0, 1.0, 1.0),
                pml: PmlConfig::uniform(8),
                source_length: 8,
                ..DipoleConfig::default()
            }),
            Self::SingleEndedMicrostrip => {
                let mut pml = PmlConfig::uniform(8);
                pml.epsilon_r_eff = 0.5 * (setups::FR4_EPSILON_R + 1.0);
                ScenarioConfig::SingleEnded(SingleEndedPairConfig {
                    size: Vector3::new(80, 48, 28),
                    pml,
                    bottom_air_cells: 2,
                    metal_thickness: 1,
                    substrate_thickness: 4,
                    trace_width: 4,
                    port_margin_x: 4,
                    ..SingleEndedPairConfig::default()
                })
            }
            Self::DifferentialPair => {
                let mut pml = PmlConfig::uniform(8);
                pml.epsilon_r_eff = 0.5 * (setups::FR4_EPSILON_R + 1.0);
                ScenarioConfig::Differential(DifferentialPairConfig {
                    size: Vector3::new(80, 56, 28),
                    pml,
                    bottom_air_cells: 2,
                    metal_thickness: 1,
                    substrate_thickness: 4,
                    trace_width: 4,
                    trace_gap: 4,
                    port_margin_x: 4,
                    ..DifferentialPairConfig::default()
                })
            }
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
            Self::LumpedLoad50Ohm => ScenarioConfig::LumpedLoad(LumpedLoadSpec::matched_50ohm()),
            Self::LumpedLoad150Ohm => {
                ScenarioConfig::LumpedLoad(LumpedLoadSpec::mismatched_150ohm())
            }
            Self::LumpedLoadPecShort => ScenarioConfig::LumpedLoad(LumpedLoadSpec::pec_short()),
            Self::LumpedRcStep => ScenarioConfig::LumpedRc(LumpedRcSpec::default()),
            Self::LumpedLcResonator => ScenarioConfig::LumpedLc(LumpedLcSpec::default()),
            Self::PhasedArrayBroadside => ScenarioConfig::PhasedArray(PhasedArraySpec::broadside()),
            Self::PhasedArraySteered30 => ScenarioConfig::PhasedArray(PhasedArraySpec::steered30()),
            Self::PhasedArrayEndFire => ScenarioConfig::PhasedArray(PhasedArraySpec::endfire()),
            Self::PhasedArrayBinomial => ScenarioConfig::PhasedArray(PhasedArraySpec::binomial()),
            Self::PhasedArrayGratingLobe => {
                ScenarioConfig::PhasedArray(PhasedArraySpec::grating_lobe())
            }
        }
    }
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
    LumpedLoad(LumpedLoadSpec),
    LumpedRc(LumpedRcSpec),
    LumpedLc(LumpedLcSpec),
    PhasedArray(PhasedArraySpec),
}

impl ScenarioConfig {
    pub fn build(&self, ctx: GpuContext) -> Result<BuiltScenario, String> {
        let (sim, scenario): (Simulation, Box<dyn Scenario>) = match self.clone() {
            Self::Dipole(c) => {
                let (s, sc) = DipoleScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::SingleEnded(c) => {
                let (s, sc) = SingleEndedMicrostripScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::Differential(c) => {
                let (s, sc) = DifferentialPairScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::CpmlLine(c) => {
                let (s, sc) = CpmlLineScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::MicrostripZ0(c) => {
                let (s, sc) = MicrostripZ0Scenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::CoupledMicrostrip(c) => {
                let (s, sc) = CoupledMicrostripScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::SteppedImpedance(c) => {
                let (s, sc) = SteppedMicrostripScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::LumpedLoad(c) => {
                let (s, sc) = LumpedLoadScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::LumpedRc(c) => {
                let (s, sc) = LumpedRcScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::LumpedLc(c) => {
                let (s, sc) = LumpedLcScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
            Self::PhasedArray(c) => {
                let (s, sc) = PhasedArrayScenario::build(ctx, c)?;
                (s, Box::new(sc))
            }
        };
        Ok(BuiltScenario { sim, scenario })
    }
}

/// Built live scenario pairing its GPU [`Simulation`] with its [`Scenario`] waveform/evaluator.
pub struct BuiltScenario {
    pub sim: Simulation,
    pub scenario: Box<dyn Scenario>,
}

impl BuiltScenario {
    /// Steps `steps` FDTD iterations while recording all scenario probes on GPU.
    pub fn step(&mut self, steps: usize) {
        if steps == 0 {
            return;
        }
        let scenario = self.scenario.as_ref();
        self.sim
            .run_with_generator(steps, steps.min(64), Some(1), |step, src_idx| {
                scenario.source_sample(step, src_idx)
            });
    }

    pub fn reset(&mut self) {
        self.sim.reset_fields();
        let num_sources = self.sim.setup().sources.len();
        if num_sources > 0 {
            let init: Vec<f32> = (0..num_sources)
                .map(|s| self.scenario.source_sample(0, s))
                .collect();
            let _ = self.sim.set_source_values(&init);
        }
    }

    /// Evaluates a raw `[samples, num_probes]` array into a [`ScenarioReport`].
    pub fn evaluate_probes(&self, raw_probes: &Array2<f32>) -> ScenarioReport {
        self.scenario
            .evaluate(raw_probes, self.sim.setup().grid.dt as f64)
    }

    /// Returns the scenario's resolved [`StopCondition`] for the built grid's timestep `dt`.
    pub fn stop_condition(&self) -> StopCondition {
        self.scenario.stop_condition(self.sim.setup().grid.dt as f64)
    }

    /// Returns the maximum step target implied by [`Self::stop_condition`].
    pub fn target_steps(&self) -> usize {
        self.stop_condition().max_steps(self.sim.setup().grid.dt as f64)
    }

    /// Runs `steps` headlessly and returns the evaluated [`ScenarioReport`].
    pub async fn run_and_evaluate(&mut self, steps: usize) -> ScenarioReport {
        self.step(steps);
        let raw = self.sim.read_probes().await;
        self.evaluate_probes(&raw)
    }
}

pub use cases::lumped_load::LumpedLoadKind as LoadTerminationKind;
