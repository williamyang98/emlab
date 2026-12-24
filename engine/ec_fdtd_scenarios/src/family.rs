//! Declaring a family of scenarios in one place.
//!
//! A [`ScenarioFamily`] is one kind of scenario (one `Spec` type) and its named [`Variant`]s. Its
//! module declares everything about it: how it builds, when a run stops, what it measures, which
//! [`Expect`]ations those measurements must meet, its plots, how it is benchmarked and, with the
//! `ui` feature, its parameter editor and an optional workbench tab. Tests, the workbench and
//! `bench_scenarios` read those declarations; none of them holds per-scenario code.
//!
//! Evaluation is split in three: [`ScenarioFamily::measure`] reads the probes into typed numbers,
//! [`ScenarioFamily::expectations`] says what those numbers must be (as data, so it can also be
//! described before anything runs), and [`ScenarioFamily::plots`] draws them. [`FamilyScenario`]
//! assembles the [`Report`] from the three.

use std::{
    any::Any,
    cell::{Ref, RefCell},
    fmt,
};

use ec_fdtd_3d::{
    FarFieldResult, FarFieldTicket, NtffProbeHandle, probes::ProbeHandle, runner::SourceHandle,
    simulation::Simulation,
};
use gpu_common::{GpuContext, GpuStream, profiler::CpuScope};

use crate::{
    BuiltScenario, CompiledScene, Scenario, StopRule,
    cases::{coax_via::CoaxViaPoint, terminated_line::MeshConvergencePoint},
    report::{InfoRow, MetricCheck, PlotData, PolarPlotData, RadiationPattern3D, Report},
};

/// What a built scenario does while it runs: its sources, probes and run length. Evaluation is
/// the [`ScenarioFamily`]'s job.
pub trait LiveRun {
    /// Dynamic source handles, in `source_idx` order.
    fn sources(&self) -> &[SourceHandle];
    /// Probes sampled every [`Self::sample_stride`] steps and awaited before evaluation.
    fn probes(&self) -> Vec<&ProbeHandle>;
    fn source_sample(&self, step: usize, source_idx: usize) -> f32;
    fn recommended_steps(&self) -> usize;
    fn suggested_z_slice(&self) -> usize;
    /// How long the excitation pulse lasts (s), on a grid with time step `dt`.
    fn pulse_duration_s(&self, _dt: f64) -> Option<f64> {
        None
    }
    fn sample_stride(&self) -> usize {
        1
    }
    /// Clears what the run has cached from its readbacks.
    fn on_reset(&self) {}
    /// NTFF Huygens-box probes, sampled with the others.
    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        Vec::new()
    }
    /// Enqueues the far-field reductions to run on a flush.
    fn enqueue_ntff_eval(&self, _sim: &mut Simulation) -> Vec<FarFieldTicket> {
        Vec::new()
    }
    /// Receives what [`Self::enqueue_ntff_eval`] enqueued.
    fn on_ntff_eval_ready(&self, _results: Vec<FarFieldResult>) {}
    /// What this mesh of the terminated line measured, for the mesh comparison.
    fn mesh_convergence(&self) -> Option<MeshConvergencePoint> {
        None
    }
    /// What this mesh of the coaxial via measured, for the via's mesh comparison.
    fn coax_via(&self) -> Option<CoaxViaPoint> {
        None
    }
}

/// A measurement that can't be made yet, with the summary to show meanwhile.
#[derive(Clone, Debug)]
pub struct Pending(pub String);

/// The range an [`Expect`]ed value must fall in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bound {
    Below(f64),
    Above(f64),
    Near { target: f64, tol: f64 },
    Within { lo: f64, hi: f64 },
}

impl Bound {
    pub fn contains(self, v: f64) -> bool {
        v.is_finite()
            && match self {
                Self::Below(max) => v < max,
                Self::Above(min) => v > min,
                Self::Near { target, tol } => (v - target).abs() < tol,
                Self::Within { lo, hi } => (lo..=hi).contains(&v),
            }
    }

    /// Such as `< 0.150`, `0.500 (±0.080)` or `< -50.0 dB`, each number written by `num`.
    pub fn describe(self, num: impl Fn(f64) -> String, unit: &str) -> String {
        let text = match self {
            Self::Below(max) => format!("< {}", num(max)),
            Self::Above(min) => format!("> {}", num(min)),
            Self::Near { target, tol } => format!("{} (±{})", num(target), num(tol)),
            Self::Within { lo, hi } => format!("{} – {}", num(lo), num(hi)),
        };
        with_unit(text, unit)
    }

    /// How far inside the bound `v` is (negative outside), for one-sided bounds.
    fn margin(self, v: f64) -> Option<f64> {
        match self {
            Self::Below(max) => Some(max - v),
            Self::Above(min) => Some(v - min),
            Self::Near { .. } | Self::Within { .. } => None,
        }
    }
}

fn with_unit(text: String, unit: &str) -> String {
    if unit.is_empty() {
        text
    } else {
        format!("{text} {unit}")
    }
}

/// What an [`Expect`] reads from the measurements.
pub enum Value<M> {
    Number(fn(&M) -> f64, Bound),
    /// Passes when `true`, such as "every field is finite".
    Flag(fn(&M) -> bool),
}

/// One declared check: a value read from the family's measurements and what it must be. It
/// becomes one [`MetricCheck`] in the report.
pub struct Expect<M> {
    pub name: String,
    pub value: Value<M>,
    /// What a number is compared to in the error column (`Δ = value - reference`); a one-sided
    /// bound without one shows its margin.
    pub reference: Option<f64>,
    pub digits: usize,
    /// Writes numbers as `1.00e-4` rather than to `digits` decimals.
    pub scientific: bool,
    pub unit: &'static str,
    /// Checked even while the run is not [`settled`](ScenarioFamily::settled) yet.
    pub live: bool,
}

impl<M> Expect<M> {
    pub fn new(name: impl Into<String>, value: fn(&M) -> f64, bound: Bound) -> Self {
        let reference = match bound {
            Bound::Near { target, .. } => Some(target),
            _ => None,
        };
        Self {
            name: name.into(),
            value: Value::Number(value, bound),
            reference,
            digits: 3,
            scientific: false,
            unit: "",
            live: false,
        }
    }

    pub fn below(name: impl Into<String>, value: fn(&M) -> f64, max: f64) -> Self {
        Self::new(name, value, Bound::Below(max))
    }

    pub fn above(name: impl Into<String>, value: fn(&M) -> f64, min: f64) -> Self {
        Self::new(name, value, Bound::Above(min))
    }

    pub fn near(name: impl Into<String>, value: fn(&M) -> f64, target: f64, tol: f64) -> Self {
        Self::new(name, value, Bound::Near { target, tol })
    }

    pub fn within(name: impl Into<String>, value: fn(&M) -> f64, lo: f64, hi: f64) -> Self {
        Self::new(name, value, Bound::Within { lo, hi })
    }

    /// Passes when `holds` is true.
    pub fn holds(name: impl Into<String>, holds: fn(&M) -> bool) -> Self {
        Self {
            name: name.into(),
            value: Value::Flag(holds),
            reference: None,
            digits: 0,
            scientific: false,
            unit: "",
            live: false,
        }
    }

    /// Shows `Δ` against `reference` in the error column.
    pub fn reference(mut self, reference: f64) -> Self {
        self.reference = Some(reference);
        self
    }

    pub fn digits(mut self, digits: usize) -> Self {
        self.digits = digits;
        self
    }

    /// Writes numbers in scientific notation with `digits` decimals, such as `1.00e-4`.
    pub fn scientific(mut self, digits: usize) -> Self {
        self.scientific = true;
        self.digits = digits;
        self
    }

    pub fn unit(mut self, unit: &'static str) -> Self {
        self.unit = unit;
        self
    }

    /// Checks it as soon as it can be measured, before the run settles.
    pub fn live(mut self) -> Self {
        self.live = true;
        self
    }

    fn expected(&self) -> String {
        match self.value {
            Value::Number(_, bound) => bound.describe(|v| self.num(v), self.unit),
            Value::Flag(_) => "yes".to_owned(),
        }
    }

    /// Such as `Reflection |Γ| < 0.150`, or the name alone for a flag.
    pub fn describe(&self) -> String {
        match self.value {
            Value::Number(..) => format!("{} {}", self.name, self.expected()),
            Value::Flag(_) => self.name.clone(),
        }
    }

    pub fn pending(&self) -> MetricCheck {
        MetricCheck::pending(self.name.clone(), self.expected())
    }

    /// Pending, showing what it reads now.
    pub fn pending_at(&self, m: &M) -> MetricCheck {
        let now = match self.value {
            Value::Number(value, _) => self.number(value(m)),
            Value::Flag(holds) => (if holds(m) { "yes" } else { "no" }).to_owned(),
        };
        MetricCheck::pending(self.name.clone(), format!("{} (now {now})", self.expected()))
    }

    fn num(&self, v: f64) -> String {
        let d = self.digits;
        if self.scientific {
            format!("{v:.d$e}")
        } else {
            format!("{v:.d$}")
        }
    }

    fn number(&self, v: f64) -> String {
        with_unit(self.num(v), self.unit)
    }

    pub fn check(&self, m: &M) -> MetricCheck {
        match self.value {
            Value::Number(value, bound) => {
                let v = value(m);
                let signed = |x: f64| {
                    let text = self.num(x);
                    if x >= 0.0 { format!("+{text}") } else { text }
                };
                let error = match (self.reference, bound.margin(v)) {
                    (Some(r), _) => with_unit(format!("Δ = {}", signed(v - r)), self.unit),
                    (None, Some(margin)) => {
                        format!("{} margin", with_unit(signed(margin), self.unit))
                    }
                    (None, None) => String::new(),
                };
                MetricCheck::evaluated(
                    self.name.clone(),
                    self.number(v),
                    self.expected(),
                    error,
                    bound.contains(v),
                )
            }
            Value::Flag(holds) => {
                let ok = holds(m);
                MetricCheck::evaluated(
                    self.name.clone(),
                    if ok { "yes" } else { "no" },
                    "yes",
                    "",
                    ok,
                )
            }
        }
    }
}

/// How long a scenario takes to run, so a bench can leave out the long ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Tier {
    /// Seconds.
    Quick,
    #[default]
    Standard,
    /// Minutes: fine meshes and large domains.
    Long,
}

impl Tier {
    pub const ALL: [Self; 3] = [Self::Quick, Self::Standard, Self::Long];

    pub fn name(self) -> &'static str {
        match self {
            Self::Quick => "quick",
            Self::Standard => "standard",
            Self::Long => "long",
        }
    }
}

/// How `bench_scenarios` treats a scenario.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BenchDecl {
    pub tier: Tier,
}

impl BenchDecl {
    pub const fn tier(tier: Tier) -> Self {
        Self { tier }
    }
}

/// Everything about one kind of scenario. See the [module docs](self).
pub trait ScenarioFamily: Sized + 'static {
    type Spec: Clone + fmt::Debug + PartialEq + 'static;
    type Run: LiveRun + 'static;
    type Measured: 'static;

    /// The slugs' namespace, such as `lumped`.
    const NAMESPACE: &'static str;
    /// The workbench's grouping, such as `5. Lumped Elements & Loads`.
    const CATEGORY: &'static str;
    const DESCRIPTION: &'static str;

    /// The family's named presets, in catalogue order.
    fn variants() -> &'static [&'static Variant<Self>];

    fn title(spec: &Self::Spec) -> String;

    fn stop_rule(_spec: &Self::Spec) -> StopRule {
        StopRule::RecommendedSteps
    }

    /// The declared scene and its meshing, compiled on the CPU as [`Self::build`] bakes it.
    fn compile_scene(_spec: &Self::Spec) -> Option<Result<CompiledScene, String>> {
        None
    }

    fn build(spec: &Self::Spec, stream: GpuStream) -> Result<(Simulation, Self::Run), String>;

    /// Setup rows shown beside the metrics.
    fn info(_cx: Cx<'_, Self>) -> Vec<InfoRow> {
        Vec::new()
    }

    /// What `spec`'s measurements must be. Data, so it is also shown before anything runs.
    fn expectations(spec: &Self::Spec) -> Vec<Expect<Self::Measured>>;

    /// Reads the probes recorded so far, or says why it can't yet.
    fn measure(cx: Cx<'_, Self>) -> Result<Self::Measured, Pending>;

    /// Whether the run has gone far enough for its checks to count. Until then each check that
    /// is not [`Expect::live`] stays pending, showing what it reads now.
    fn settled(_cx: Cx<'_, Self>, _measured: &Self::Measured) -> bool {
        true
    }

    /// Plots of the run, with `measured` once [`Self::measure`] succeeds.
    fn plots(_cx: Cx<'_, Self>, _measured: Option<&Self::Measured>) -> Vec<PlotData> {
        Vec::new()
    }

    /// Polar radiation-pattern cuts.
    fn polar_plots(_cx: Cx<'_, Self>) -> Vec<PolarPlotData> {
        Vec::new()
    }

    /// The full-sphere far-field pattern, for the 3D lobe.
    fn radiation_pattern_3d(_cx: Cx<'_, Self>) -> Option<RadiationPattern3D> {
        None
    }

    /// The report's one-line summary once measured; empty for the default.
    fn summary(_cx: Cx<'_, Self>, _measured: &Self::Measured) -> String {
        String::new()
    }

    fn bench() -> BenchDecl {
        BenchDecl::default()
    }

    /// Edits a draft of the spec, applied by rebuilding the scenario.
    #[cfg(feature = "ui")]
    fn edit(_spec: &mut Self::Spec, ui: &mut egui::Ui) {
        ui.weak("No editable parameters.");
    }

    /// The title of the family's own workbench tab, if it has one ([`Self::tab_ui`]).
    #[cfg(feature = "ui")]
    const TAB: Option<&'static str> = None;

    /// Draws the family's workbench tab.
    #[cfg(feature = "ui")]
    fn tab_ui(_cx: TabCx<'_, Self>, _ui: &mut egui::Ui) {}
}

/// What a built scenario of family `F` is, and how far it has run.
pub struct Cx<'a, F: ScenarioFamily> {
    pub spec: &'a F::Spec,
    pub run: &'a F::Run,
    /// The time step (s).
    pub dt: f64,
    /// Steps run so far.
    pub step: usize,
}

impl<F: ScenarioFamily> Clone for Cx<'_, F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F: ScenarioFamily> Copy for Cx<'_, F> {}

/// What a family's workbench tab sees.
#[cfg(feature = "ui")]
pub struct TabCx<'a, F: ScenarioFamily> {
    /// The spec the scenario was built from.
    pub spec: &'a F::Spec,
    /// The editor's draft, if it is of this family; applied by "Bake & Apply".
    pub draft: Option<&'a mut F::Spec>,
    pub run: &'a F::Run,
    pub sim: &'a Simulation,
    /// The latest measurements, once there are any.
    pub measured: Option<&'a F::Measured>,
}

/// A named preset of a family.
pub struct Variant<F: ScenarioFamily> {
    /// `<namespace>/<case>`, such as `lumped/load_pec_short`. Bench history is keyed by it.
    pub slug: &'static str,
    pub label: &'static str,
    /// What it is, in a few words; the suite adds its checks after it.
    pub brief: &'static str,
    pub spec: fn() -> F::Spec,
}

impl<F: ScenarioFamily> Variant<F> {
    pub fn config(&self) -> ScenarioConfig {
        ScenarioConfig::new::<F>((self.spec)())
    }

    pub fn build(&self, ctx: GpuContext) -> Result<BuiltScenario, String> {
        self.config().build(ctx)
    }
}

/// A [`Variant`] of any family, as the catalogue holds it.
pub trait AnyVariant: Sync {
    fn slug(&self) -> &'static str;
    fn label(&self) -> &'static str;
    fn category(&self) -> &'static str;
    fn config(&self) -> ScenarioConfig;
    /// Its [`Variant::brief`] and then its spec's expectations, such as
    /// `150 Ω lumped mismatched load · Reflection |Γ| 0.500 (±0.080)`.
    fn brief(&self) -> String;
    fn bench(&self) -> BenchDecl;
}

impl<F: ScenarioFamily> AnyVariant for Variant<F> {
    fn slug(&self) -> &'static str {
        self.slug
    }

    fn label(&self) -> &'static str {
        self.label
    }

    fn category(&self) -> &'static str {
        F::CATEGORY
    }

    fn config(&self) -> ScenarioConfig {
        Variant::config(self)
    }

    fn brief(&self) -> String {
        let checks: Vec<String> = F::expectations(&(self.spec)())
            .iter()
            .map(Expect::describe)
            .collect();
        match (self.brief.is_empty(), checks.is_empty()) {
            (_, true) => self.brief.to_owned(),
            (true, false) => checks.join(", "),
            (false, false) => format!("{} · {}", self.brief, checks.join(", ")),
        }
    }

    fn bench(&self) -> BenchDecl {
        F::bench()
    }
}

/// Every variant of `F`, as catalogue entries.
pub fn entries<F: ScenarioFamily>() -> impl Iterator<Item = &'static dyn AnyVariant> {
    F::variants().iter().map(|&v| v as &'static dyn AnyVariant)
}

/// A built scenario of family `F`: its spec and run, and its latest measurements.
pub struct FamilyScenario<F: ScenarioFamily> {
    spec: F::Spec,
    run: F::Run,
    measured: RefCell<Option<F::Measured>>,
}

impl<F: ScenarioFamily> FamilyScenario<F> {
    pub fn build(spec: F::Spec, stream: GpuStream) -> Result<(Simulation, Self), String> {
        let (sim, run) = {
            let _scope = CpuScope::enter("scenario build");
            F::build(&spec, stream)?
        };
        Ok((sim, Self::from_run(spec, run)))
    }

    /// A run built some other way, such as the stepped line's thru reference, driven and
    /// evaluated as this family's.
    pub fn from_run(spec: F::Spec, run: F::Run) -> Self {
        Self {
            spec,
            run,
            measured: RefCell::new(None),
        }
    }

    pub fn spec(&self) -> &F::Spec {
        &self.spec
    }

    pub fn run(&self) -> &F::Run {
        &self.run
    }

    /// A context for the hooks. `step` and `dt` are only known to [`Scenario::evaluate`]; the
    /// plot hooks it does not call get zeros.
    fn cx(&self, step: usize, dt: f64) -> Cx<'_, F> {
        Cx {
            spec: &self.spec,
            run: &self.run,
            dt,
            step,
        }
    }

    /// The measurements of the latest [`Scenario::evaluate`], if it could measure.
    pub fn measured(&self) -> Ref<'_, Option<F::Measured>> {
        self.measured.borrow()
    }
}

impl<F: ScenarioFamily> Scenario for FamilyScenario<F> {
    fn title(&self) -> String {
        F::title(&self.spec)
    }

    fn description(&self) -> &'static str {
        F::DESCRIPTION
    }

    fn suggested_z_slice(&self) -> usize {
        self.run.suggested_z_slice()
    }

    fn recommended_steps(&self) -> usize {
        self.run.recommended_steps()
    }

    fn pulse_duration_s(&self, dt: f64) -> Option<f64> {
        self.run.pulse_duration_s(dt)
    }

    fn sources(&self) -> &[SourceHandle] {
        self.run.sources()
    }

    fn probes(&self) -> Vec<&ProbeHandle> {
        self.run.probes()
    }

    fn on_reset(&self) {
        self.measured.replace(None);
        self.run.on_reset();
    }

    fn sample_stride(&self) -> usize {
        self.run.sample_stride()
    }

    fn source_sample(&self, step: usize, source_idx: usize) -> f32 {
        self.run.source_sample(step, source_idx)
    }

    fn ntff_probes(&self) -> Vec<&NtffProbeHandle> {
        self.run.ntff_probes()
    }

    fn enqueue_ntff_eval(&self, sim: &mut Simulation) -> Vec<FarFieldTicket> {
        self.run.enqueue_ntff_eval(sim)
    }

    fn on_ntff_eval_ready(&self, results: Vec<FarFieldResult>) {
        self.run.on_ntff_eval_ready(results);
    }

    fn mesh_convergence(&self) -> Option<MeshConvergencePoint> {
        self.run.mesh_convergence()
    }

    fn coax_via(&self) -> Option<CoaxViaPoint> {
        self.run.coax_via()
    }

    fn polar_plots(&self) -> Vec<PolarPlotData> {
        F::polar_plots(self.cx(0, 0.0))
    }

    fn radiation_pattern_3d(&self) -> Option<RadiationPattern3D> {
        F::radiation_pattern_3d(self.cx(0, 0.0))
    }

    fn evaluate(&self, current_step: usize, dt: f64) -> Report {
        let _scope = CpuScope::enter("scenario evaluate");
        let cx = self.cx(current_step, dt);
        let info = F::info(cx);
        let expectations = F::expectations(&self.spec);
        match F::measure(cx) {
            Ok(m) => {
                let settled = F::settled(cx, &m);
                let metrics: Vec<MetricCheck> = expectations
                    .iter()
                    .map(|e| {
                        if settled || e.live {
                            e.check(&m)
                        } else {
                            e.pending_at(&m)
                        }
                    })
                    .collect();
                let mut summary = F::summary(cx, &m);
                if summary.is_empty() {
                    let passed = metrics
                        .iter()
                        .filter(|c| c.status == crate::report::MetricStatus::Pass)
                        .count();
                    summary = format!(
                        "{}: {passed}/{} checks pass",
                        F::title(&self.spec),
                        metrics.len()
                    );
                }
                let plots = F::plots(cx, Some(&m));
                self.measured.replace(Some(m));
                Report {
                    summary,
                    info,
                    metrics,
                    plots,
                    ..Report::default()
                }
            }
            Err(Pending(summary)) => {
                self.measured.replace(None);
                Report {
                    summary,
                    info,
                    metrics: expectations.iter().map(Expect::pending).collect(),
                    plots: F::plots(cx, None),
                    ..Report::default()
                }
            }
        }
    }

    #[cfg(feature = "ui")]
    fn tab_title(&self) -> Option<&'static str> {
        F::TAB
    }

    #[cfg(feature = "ui")]
    fn tab_ui(&self, ui: &mut egui::Ui, sim: &Simulation, draft: &mut ScenarioConfig) {
        let measured = self.measured.borrow();
        let draft = draft.downcast_mut::<F>();
        F::tab_ui(
            TabCx {
                spec: &self.spec,
                draft,
                run: &self.run,
                sim,
                measured: measured.as_ref(),
            },
            ui,
        );
    }
}

/// The editable spec of a scenario, of any family: what the workbench edits and bakes, and
/// what tests and the bench build.
pub struct ScenarioConfig(Box<dyn ErasedSpec>);

impl ScenarioConfig {
    pub fn new<F: ScenarioFamily>(spec: F::Spec) -> Self {
        Self(Box::new(Erased::<F>(spec)))
    }

    pub fn downcast_ref<F: ScenarioFamily>(&self) -> Option<&F::Spec> {
        self.0.as_any().downcast_ref::<Erased<F>>().map(|e| &e.0)
    }

    pub fn downcast_mut<F: ScenarioFamily>(&mut self) -> Option<&mut F::Spec> {
        self.0.as_any_mut().downcast_mut::<Erased<F>>().map(|e| &mut e.0)
    }

    /// When a run of this scenario stops: the rule its validation test uses. Lines and antennas
    /// driven by a pulse stop once their energy has decayed (in simulated time, so the same on
    /// any mesh); the rest run their recommended steps.
    pub fn stop_rule(&self) -> StopRule {
        self.0.stop_rule()
    }

    /// The declared scene and its meshing, compiled on the CPU exactly as [`Self::build`] bakes
    /// it. `None` for the scenarios built cell by cell.
    pub fn compile_scene(&self) -> Option<Result<CompiledScene, String>> {
        self.0.compile_scene()
    }

    pub fn build(&self, ctx: GpuContext) -> Result<BuiltScenario, String> {
        self.build_on_stream(ctx.stream(Some("scenario")))
    }

    pub fn build_on_stream(&self, stream: GpuStream) -> Result<BuiltScenario, String> {
        let (sim, scenario) = self.0.build(stream)?;
        Ok(BuiltScenario {
            sim,
            scenario,
            stop_rule: self.stop_rule(),
        })
    }

    /// The family's editor for this spec.
    #[cfg(feature = "ui")]
    pub fn edit(&mut self, ui: &mut egui::Ui) {
        self.0.edit(ui);
    }
}

impl Clone for ScenarioConfig {
    fn clone(&self) -> Self {
        Self(self.0.clone_box())
    }
}

impl PartialEq for ScenarioConfig {
    fn eq(&self, other: &Self) -> bool {
        self.0.eq_dyn(other.0.as_any())
    }
}

impl fmt::Debug for ScenarioConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.debug(f)
    }
}

trait ErasedSpec {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
    fn clone_box(&self) -> Box<dyn ErasedSpec>;
    fn eq_dyn(&self, other: &dyn Any) -> bool;
    fn debug(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    fn stop_rule(&self) -> StopRule;
    fn compile_scene(&self) -> Option<Result<CompiledScene, String>>;
    fn build(&self, stream: GpuStream) -> Result<(Simulation, Box<dyn Scenario>), String>;
    #[cfg(feature = "ui")]
    fn edit(&mut self, ui: &mut egui::Ui);
}

struct Erased<F: ScenarioFamily>(F::Spec);

impl<F: ScenarioFamily> ErasedSpec for Erased<F> {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }

    fn clone_box(&self) -> Box<dyn ErasedSpec> {
        Box::new(Self(self.0.clone()))
    }

    fn eq_dyn(&self, other: &dyn Any) -> bool {
        other.downcast_ref::<Self>().is_some_and(|o| o.0 == self.0)
    }

    fn debug(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, f)
    }

    fn stop_rule(&self) -> StopRule {
        F::stop_rule(&self.0)
    }

    fn compile_scene(&self) -> Option<Result<CompiledScene, String>> {
        F::compile_scene(&self.0)
    }

    fn build(&self, stream: GpuStream) -> Result<(Simulation, Box<dyn Scenario>), String> {
        let (sim, sc) = FamilyScenario::<F>::build(self.0.clone(), stream)?;
        Ok((sim, Box::new(sc)))
    }

    #[cfg(feature = "ui")]
    fn edit(&mut self, ui: &mut egui::Ui) {
        F::edit(&mut self.0, ui);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct M(f64);

    #[test]
    fn bounds_check_and_describe() {
        let e = Expect::<M>::near("x", |m| m.0, 0.5, 0.08);
        assert_eq!(e.describe(), "x 0.500 (±0.080)");
        assert_eq!(e.check(&M(0.55)).status, crate::report::MetricStatus::Pass);
        assert_eq!(e.check(&M(0.6)).status, crate::report::MetricStatus::Fail);
        assert_eq!(e.check(&M(0.55)).error, "Δ = +0.050");
        let b = Expect::<M>::below("y", |m| m.0, 0.15);
        assert_eq!(b.check(&M(f64::NAN)).status, crate::report::MetricStatus::Fail);
        assert_eq!(b.check(&M(0.1)).error, "+0.050 margin");
        assert!(Bound::Above(0.9).contains(0.95));
        let db = Expect::<M>::below("e", |m| m.0, -50.0).digits(1).unit("dB");
        let c = db.check(&M(-55.04));
        assert_eq!((c.measured.as_str(), c.expected.as_str()), ("-55.0 dB", "< -50.0 dB"));
        assert_eq!(c.error, "+5.0 dB margin");
        assert_eq!(db.pending_at(&M(-30.0)).expected, "< -50.0 dB (now -30.0 dB)");
        let flag = Expect::<M>::holds("finite", |m| m.0.is_finite());
        assert_eq!(flag.check(&M(f64::NAN)).status, crate::report::MetricStatus::Fail);
        assert_eq!(flag.describe(), "finite");
        let sci = Expect::<M>::below("rel", |m| m.0, 1e-4).scientific(2);
        assert_eq!(sci.describe(), "rel < 1.00e-4");
        assert_eq!(sci.check(&M(2.5e-6)).measured, "2.50e-6");
        assert!(Bound::Within { lo: 1.0, hi: 2.0 }.contains(2.0));
    }
}
