//! Validation scenarios for vias and for traces on boards: our 2.5D solvers against 3D, both against the solver of
//! someone else, and the 2.5D profile against a measurement. Also for straight lines, in 2D and 3D.
//!
//! [`BoardScenarioId`] lists them, and `test_catalog` runs them with all others, for `cargo test`, `bench_scenarios`
//! and the app. How close they are is in `web_app/docs/validation/`:
//! `vias.md`, `traces.md` and `lines.md`.
//!
//! Nothing here draws or waits: [`BoardScenarioId::start`] returns something to poll.

mod checks;
mod files;
mod hatched;
mod hatched_converged;
mod hatched_published;
pub mod impedora;
mod lines;
mod measured;
mod presets;
mod running;
pub mod traces;

use std::sync::{Arc, LazyLock};

use gpu_common::GpuContext;
use line_design::LinePreset;
use sim_report::{ComparedWith, Tier};
use via_25d::ViaPreset;

pub use hatched::HatchedLine;
use impedora::ImpedoraVia;
pub use running::{RunningBoardScenario, Work};
use traces::TraceCase;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoardScenarioId {
    /// A 2.5D via against that of Impedora.
    Via25dImpedora(ImpedoraVia),
    /// A 3D via against that of Impedora.
    Via3dImpedora(ImpedoraVia),
    /// The same with cells of half the size.
    Via3dImpedoraFine(ImpedoraVia),
    /// A built-in via in 2.5D and 3D.
    Via25dAnd3d(ViaPreset),
    /// A via with another antipad or pad on each layer, and the same one with all layers alike, in 2.5D and 3D.
    Via25dAnd3dLayers,
    Via25dAnd3dSlot,
    /// What the loss of FR-4 takes from a built-in via, in 2.5D and 3D.
    Via25dAnd3dLoss(ViaPreset),
    /// What rough copper takes from a via with long traces, in 2.5D and 3D.
    Via25dAnd3dCopper,
    /// A 2.5D profile against the saved curve of a 3D simulation.
    Trace(TraceCase),
    /// The same line along the grid and at 45 degrees, in 2.5D and 3D.
    TraceDirections,
    /// A line with an open stub, which Antmicro measured.
    MeasuredStub,
    /// A built-in line in 2D and 3D.
    Line2dAnd3d(LinePreset),
    /// A line over a hatched plane: in 2D and 3D, or 2D alone against finite differences, its own converged result or
    /// what others published.
    Hatched(HatchedLine),
}

static ALL: LazyLock<Vec<BoardScenarioId>> = LazyLock::new(|| {
    use BoardScenarioId as Id;
    let vias_3d = ImpedoraVia::ALL.into_iter().map(Id::Via3dImpedora);
    let fine = ImpedoraVia::FINE.into_iter().map(Id::Via3dImpedoraFine);
    let presets = ViaPreset::ALL.into_iter().map(Id::Via25dAnd3d);
    let vias = ImpedoraVia::ALL.into_iter().map(Id::Via25dImpedora).chain(vias_3d).chain(fine).chain(presets);
    let with_loss = presets::WITH_LOSS.into_iter().map(Id::Via25dAnd3dLoss);
    let vias = vias.chain([Id::Via25dAnd3dLayers, Id::Via25dAnd3dSlot]).chain(with_loss).chain([Id::Via25dAnd3dCopper]);
    let traces = TraceCase::ALL.into_iter().map(Id::Trace).chain([Id::TraceDirections, Id::MeasuredStub]);
    let lines = lines::PRESETS.into_iter().map(Id::Line2dAnd3d).chain(HatchedLine::ALL.into_iter().map(Id::Hatched));
    vias.chain(traces).chain(lines).collect()
});

impl BoardScenarioId {
    /// Every scenario, in the order to show them.
    pub fn all() -> impl ExactSizeIterator<Item = Self> {
        ALL.iter().copied()
    }

    /// `<namespace>/<case>`.
    pub fn slug(self) -> &'static str {
        match self {
            Self::Via25dImpedora(via) => via.slug_25d(),
            Self::Via3dImpedora(via) => via.slug_3d(),
            Self::Via3dImpedoraFine(via) => via.slug_3d_fine(),
            Self::Via25dAnd3d(preset) => presets::slug(preset),
            Self::Via25dAnd3dLayers => "via_25d_3d/six_layer_own_layers",
            Self::Via25dAnd3dSlot => "via_25d_3d/four_layer_pair_slot",
            Self::Via25dAnd3dLoss(preset) => presets::slug_with_loss(preset),
            Self::Via25dAnd3dCopper => "via_25d_3d/four_layer_copper_loss",
            Self::Trace(case) => case.slug(),
            Self::TraceDirections => "trace_3d/line_directions",
            Self::MeasuredStub => "trace_measured/antmicro_stub_short",
            Self::Line2dAnd3d(preset) => lines::slug(preset),
            Self::Hatched(line) => line.slug(),
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Self::Via25dImpedora(via) => via.title_25d(),
            Self::Via3dImpedora(via) => via.title_3d(),
            Self::Via3dImpedoraFine(via) => via.title_3d_fine(),
            Self::Via25dAnd3d(preset) => presets::title(preset),
            Self::Via25dAnd3dLayers => "Via in 2.5D and 3D, 6 layers, each layer different",
            Self::Via25dAnd3dSlot => "Via in 2.5D and 3D, 4 layers, pair with slots",
            Self::Via25dAnd3dLoss(preset) => presets::title_with_loss(preset),
            Self::Via25dAnd3dCopper => "Via in 2.5D and 3D, 4 layers, rough copper",
            Self::Trace(case) => case.title(),
            Self::TraceDirections => "Straight line at 0° and 45°",
            Self::MeasuredStub => "Line with an open stub, measured",
            Self::Line2dAnd3d(preset) => lines::title(preset),
            Self::Hatched(line) => line.title(),
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::Via25dImpedora(_) => "Vias in 2.5D and Impedora's",
            Self::Via3dImpedora(_) | Self::Via3dImpedoraFine(_) => "Vias in 3D and Impedora's",
            Self::Via25dAnd3d(_)
            | Self::Via25dAnd3dLayers
            | Self::Via25dAnd3dSlot
            | Self::Via25dAnd3dLoss(_)
            | Self::Via25dAnd3dCopper => "Vias in 2.5D and 3D",
            Self::Trace(_) | Self::TraceDirections => "Traces in 2.5D and 3D",
            Self::MeasuredStub => "Measured traces",
            Self::Line2dAnd3d(_) => "Lines in 2D and 3D",
            Self::Hatched(_) => "Hatched planes",
        }
    }

    pub fn tier(self) -> Tier {
        match self {
            Self::Via25dImpedora(_) | Self::Trace(_) | Self::MeasuredStub => Tier::Quick,
            Self::Hatched(line) if !line.is_3d() => Tier::Quick,
            Self::TraceDirections | Self::Line2dAnd3d(_) | Self::Hatched(_) => Tier::Standard,
            // One through the board, one blind and one with a stub, as each takes 10 to 20 seconds
            Self::Via3dImpedora(ImpedoraVia::Ms2Ms2 | ImpedoraVia::Ms2Bl5 | ImpedoraVia::Ms2Th2) => Tier::Standard,
            Self::Via3dImpedora(_)
            | Self::Via3dImpedoraFine(_)
            | Self::Via25dAnd3d(_)
            | Self::Via25dAnd3dLayers
            | Self::Via25dAnd3dSlot
            | Self::Via25dAnd3dLoss(_)
            | Self::Via25dAnd3dCopper => Tier::Long,
        }
    }

    pub fn compared_with(self) -> ComparedWith {
        match self {
            Self::Hatched(line) if line.is_converged() => ComparedWith::Limits,
            Self::Hatched(HatchedLine::PublishedCst) => ComparedWith::OtherProgram,
            Self::Hatched(HatchedLine::MeasuredFlexPair) => ComparedWith::Measurement,
            Self::Via25dImpedora(_) | Self::Via3dImpedora(_) | Self::Via3dImpedoraFine(_) => ComparedWith::OtherProgram,
            Self::Via25dAnd3d(_)
            | Self::Via25dAnd3dLayers
            | Self::Via25dAnd3dSlot
            | Self::Via25dAnd3dLoss(_)
            | Self::Via25dAnd3dCopper
            | Self::Trace(_)
            | Self::TraceDirections
            | Self::Line2dAnd3d(_)
            | Self::Hatched(_) => ComparedWith::OtherSolver,
            Self::MeasuredStub => ComparedWith::Measurement,
        }
    }

    /// Whether the 3D solver is what it tests, and not 2.5D.
    pub fn is_3d(self) -> bool {
        match self {
            Self::Via3dImpedora(_) | Self::Via3dImpedoraFine(_) | Self::Line2dAnd3d(_) => true,
            Self::Hatched(line) => line.is_3d(),
            _ => false,
        }
    }

    /// Whether only a cross-section and its hatched planes are solved.
    pub fn is_2d(self) -> bool {
        matches!(self, Self::Hatched(line) if !line.is_3d())
    }

    pub fn needs_gpu(self) -> bool {
        let is_both = matches!(
            self,
            Self::Via25dAnd3d(_)
                | Self::Via25dAnd3dLayers
                | Self::Via25dAnd3dSlot
                | Self::Via25dAnd3dLoss(_)
                | Self::Via25dAnd3dCopper
                | Self::TraceDirections
        );
        self.is_3d() || is_both
    }

    /// Whether it reads a board from the repository.
    pub fn needs_repository(self) -> bool {
        match self {
            Self::Trace(case) => case.needs_repository(),
            Self::MeasuredStub => true,
            _ => false,
        }
    }

    /// Whether the files that it needs are there.
    pub fn is_available(self) -> bool {
        !self.needs_repository() || files::is_available()
    }

    /// Those with [`Self::needs_gpu`] need `ctx`. `on_progress` is called when it is worth polling again, on any
    /// thread, but not while something runs on the GPU: poll those each frame.
    pub fn start(self, ctx: Option<&GpuContext>, on_progress: Arc<dyn Fn() + Send + Sync>) -> RunningBoardScenario {
        let ctx = ctx.filter(|_| self.needs_gpu()).cloned();
        match self {
            Self::Via25dImpedora(via) => {
                RunningBoardScenario::new(ctx, on_progress, |env| impedora::compare_25d(env, via))
            }
            Self::Via3dImpedora(via) => {
                RunningBoardScenario::new(ctx, on_progress, |env| impedora::compare_3d(env, via, impedora::CELL_M))
            }
            Self::Via3dImpedoraFine(via) => {
                RunningBoardScenario::new(ctx, on_progress, |env| impedora::compare_3d(env, via, impedora::FINE_CELL_M))
            }
            Self::Via25dAnd3d(preset) => {
                RunningBoardScenario::new(ctx, on_progress, |env| presets::compare(env, preset))
            }
            Self::Via25dAnd3dLayers => RunningBoardScenario::new(ctx, on_progress, presets::compare_layers),
            Self::Via25dAnd3dSlot => RunningBoardScenario::new(ctx, on_progress, presets::compare_slot),
            Self::Via25dAnd3dLoss(preset) => {
                RunningBoardScenario::new(ctx, on_progress, move |env| presets::compare_loss(env, preset))
            }
            Self::Via25dAnd3dCopper => RunningBoardScenario::new(ctx, on_progress, presets::compare_copper),
            Self::Trace(case) => RunningBoardScenario::new(ctx, on_progress, |env| traces::compare_saved(env, case)),
            Self::TraceDirections => RunningBoardScenario::new(ctx, on_progress, traces::compare_directions),
            Self::MeasuredStub => RunningBoardScenario::new(ctx, on_progress, measured::compare_short_stub),
            Self::Line2dAnd3d(preset) => {
                RunningBoardScenario::new(ctx, on_progress, move |env| lines::compare(env, preset))
            }
            Self::Hatched(line) => {
                RunningBoardScenario::new(ctx, on_progress, move |env| hatched::compare(env, line))
            }
        }
    }
}
