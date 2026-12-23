//! Non-blocking background execution for 2D electrostatic solves on both native (`std::thread`)
//! and browser `wasm32` (persistent Dedicated Web Worker via `postMessage`), with built-in
//! per-phase worker profiling spans.

use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::{
    CapacitanceMatrix, DiscreteScene2d, NetId, SceneSolver, Solution2d, TemParameters,
    results::solve_tem_with_solver,
};

/// Named phase timed inside a 2D electrostatic worker solve.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum WorkerSpanKind {
    SolveNetsJob,
    CapacitanceJob,
    SolveTemJob,
    FactoriseDielectric,
    SolveExcitations,
    ExtractCapacitance,
    SolveTemParams,
    SolveFieldPlots,
}

impl WorkerSpanKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SolveNetsJob => "es2d::solve_nets",
            Self::CapacitanceJob => "es2d::capacitance_matrix",
            Self::SolveTemJob => "es2d::solve_tem",
            Self::FactoriseDielectric => "es2d::factorise",
            Self::SolveExcitations => "es2d::solve_excitations",
            Self::ExtractCapacitance => "es2d::extract_capacitance",
            Self::SolveTemParams => "es2d::solve_tem_c_c0_l",
            Self::SolveFieldPlots => "es2d::solve_field_plots",
        }
    }
}

/// One timed phase recorded inside the background worker (native thread or WASM Web Worker),
/// with nanosecond offsets relative to the start of the job.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct WorkerSpan {
    pub kind: WorkerSpanKind,
    pub depth: u16,
    pub start_offset_ns: u64,
    pub end_offset_ns: u64,
}

/// Complete timing breakdown of one worker solve.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SolveProfile {
    pub total_ns: u64,
    pub spans: Vec<WorkerSpan>,
    /// Memory of the browser's Web Worker, which has a heap of its own. `None` on native, where the
    /// worker thread shares the program's.
    #[serde(default)]
    pub memory: Option<WorkerMemory>,
}

/// CPU memory of a Web Worker after a solve, counted by its own `mem_track`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerMemory {
    /// Size of the worker's WebAssembly memory, which never shrinks.
    pub heap_bytes: u64,
    /// Most bytes allocated at once during the solve.
    pub peak_bytes: u64,
    pub scopes: Vec<WorkerScopeMemory>,
}

/// What one scope of a Web Worker has allocated, not counting the scopes inside it.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerScopeMemory {
    /// See [`scope::path`].
    pub path: String,
    pub live_bytes: u64,
    pub peak_bytes: u64,
}

#[cfg(target_arch = "wasm32")]
impl WorkerMemory {
    fn now() -> Self {
        let peak_bytes = mem_track::peak_bytes();
        Self {
            heap_bytes: mem_track::wasm_heap_bytes(),
            peak_bytes,
            scopes: mem_track::snapshot()
                .into_iter()
                .filter(|u| u.peak_bytes > 0)
                .map(|u| WorkerScopeMemory {
                    path: scope::path(u.scope),
                    live_bytes: u.live_bytes,
                    peak_bytes: u.peak_bytes,
                })
                .collect(),
        }
    }
}

struct SpanRecorder {
    #[cfg(not(target_arch = "wasm32"))]
    origin: std::time::Instant,
    #[cfg(target_arch = "wasm32")]
    origin_ms: f64,
    spans: Vec<WorkerSpan>,
}

impl SpanRecorder {
    fn new() -> Self {
        Self {
            #[cfg(not(target_arch = "wasm32"))]
            origin: std::time::Instant::now(),
            #[cfg(target_arch = "wasm32")]
            origin_ms: js_sys::Date::now(),
            spans: Vec::with_capacity(8),
        }
    }

    fn elapsed_ns(&self) -> u64 {
        #[cfg(not(target_arch = "wasm32"))]
        {
            self.origin.elapsed().as_nanos().min(u64::MAX as u128) as u64
        }
        #[cfg(target_arch = "wasm32")]
        {
            ((js_sys::Date::now() - self.origin_ms).max(0.0) * 1_000_000.0) as u64
        }
    }

    /// Runs `f` as a [`scope`] named after `kind`, and times it.
    #[track_caller]
    fn record<T>(&mut self, kind: WorkerSpanKind, depth: u16, f: impl FnOnce() -> T) -> T {
        let _scope = scope::Scope::enter(kind.as_str());
        let start = self.elapsed_ns();
        let out = f();
        let end = self.elapsed_ns();
        self.spans.push(WorkerSpan {
            kind,
            depth,
            start_offset_ns: start,
            end_offset_ns: end.max(start),
        });
        out
    }

    fn finish(self) -> SolveProfile {
        SolveProfile {
            total_ns: self.elapsed_ns(),
            spans: self.spans,
            memory: None,
        }
    }
}

/// A self-contained, serialisable 2D electrostatic compute job.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SolveJob {
    /// Factorise `scene` once and solve for each net-voltage excitation list.
    SolveNets {
        scene: DiscreteScene2d,
        excitations: Vec<Vec<(NetId, f64)>>,
    },
    /// Like [`Self::SolveNets`], with the nets of `floating` at the voltage at which they have no net charge.
    /// See [`SceneSolver::solve_nets_with_floating`].
    SolveNetsWithFloating {
        scene: DiscreteScene2d,
        reference: NetId,
        floating: Vec<NetId>,
        excitations: Vec<Vec<(NetId, f64)>>,
    },
    /// Factorise `scene` and its vacuum ($\varepsilon_r = 1$) copy sharing the symbolic Cholesky
    /// ordering, and solve `excitations` on both. Returns `[dielectric..., vacuum...]`.
    SolveNetsAndVacuum {
        scene: DiscreteScene2d,
        excitations: Vec<Vec<(NetId, f64)>>,
    },
    /// Factorise `scene` once and compute its Maxwell capacitance matrix.
    CapacitanceMatrix {
        scene: DiscreteScene2d,
        reference: Option<NetId>,
    },
    /// Compute quasi-TEM parameters (`C`, `C0`, `L`, `Z0`/`Z_diff`, `eps_eff`) and also solve
    /// any requested `field_excitations` for 2D voltage / E-field visualisation.
    SolveTem {
        scene: DiscreteScene2d,
        reference: NetId,
        field_excitations: Vec<Vec<(NetId, f64)>>,
    },
}

/// Output produced by [`SolveJob::execute`].
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SolveOutput {
    Solutions(Vec<Solution2d>),
    Capacitance(CapacitanceMatrix),
    Tem {
        tem: TemParameters,
        solutions: Vec<Solution2d>,
    },
}

/// Output paired with its worker-side timing breakdown.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProfiledSolveOutput {
    pub output: SolveOutput,
    pub profile: SolveProfile,
}

impl SolveJob {
    /// Executes the job synchronously on the current thread.
    pub fn execute(self) -> Result<SolveOutput, String> {
        self.execute_profiled().map(|p| p.output)
    }

    /// Executes the job synchronously and returns both the output and worker-side timing spans.
    pub fn execute_profiled(self) -> Result<ProfiledSolveOutput, String> {
        scope::scope!("SolveJob");
        let mut rec = SpanRecorder::new();
        let job_start = rec.elapsed_ns();
        let (job_kind, output) = match self {
            Self::SolveNetsWithFloating { scene, reference, floating, excitations } => {
                let solver = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || SceneSolver::new(scene))
                    .map_err(|e| e.to_string())?;
                let solve = |voltages: &Vec<_>| solver.solve_nets_with_floating(reference, voltages, &floating);
                let solutions = rec
                    .record(WorkerSpanKind::SolveExcitations, 1, || excitations.iter().map(solve).collect::<Result<_, _>>())
                    .map_err(|e| e.to_string())?;
                (WorkerSpanKind::SolveNetsJob, SolveOutput::Solutions(solutions))
            }
            Self::SolveNets { scene, excitations } => {
                let solver = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new(scene)
                    })
                    .map_err(|e| e.to_string())?;
                let solutions = rec.record(WorkerSpanKind::SolveExcitations, 1, || {
                    let mut sols = Vec::with_capacity(excitations.len());
                    for exc in &excitations {
                        sols.push(solver.solve_nets(exc).map_err(|e| e.to_string())?);
                    }
                    Ok::<_, String>(sols)
                })?;
                (WorkerSpanKind::SolveNetsJob, SolveOutput::Solutions(solutions))
            }
            Self::SolveNetsAndVacuum { scene, excitations } => {
                let vacuum_scene = scene.with_vacuum_dielectric();
                let solver_diel = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new(scene)
                    })
                    .map_err(|e| e.to_string())?;
                let mut solutions = rec.record(WorkerSpanKind::SolveExcitations, 1, || {
                    let mut sols = Vec::with_capacity(2 * excitations.len());
                    for exc in &excitations {
                        sols.push(solver_diel.solve_nets(exc).map_err(|e| e.to_string())?);
                    }
                    Ok::<_, String>(sols)
                })?;
                let solver_vac = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new_with_symbolic_from(vacuum_scene, &solver_diel)
                    })
                    .map_err(|e| e.to_string())?;
                rec.record(WorkerSpanKind::SolveExcitations, 1, || {
                    for exc in &excitations {
                        solutions.push(solver_vac.solve_nets(exc).map_err(|e| e.to_string())?);
                    }
                    Ok::<_, String>(())
                })?;
                (WorkerSpanKind::SolveNetsJob, SolveOutput::Solutions(solutions))
            }
            Self::CapacitanceMatrix { scene, reference } => {
                let solver = rec
                    .record(WorkerSpanKind::FactoriseDielectric, 1, || {
                        SceneSolver::new(scene)
                    })
                    .map_err(|e| e.to_string())?;
                let cap = rec
                    .record(WorkerSpanKind::ExtractCapacitance, 1, || {
                        solver.capacitance_matrix(reference)
                    })
                    .map_err(|e| e.to_string())?;
                (WorkerSpanKind::CapacitanceJob, SolveOutput::Capacitance(cap))
            }
            Self::SolveTem {
                scene,
                reference,
                field_excitations,
            } => {
                let (tem, solver) = rec
                    .record(WorkerSpanKind::SolveTemParams, 1, || {
                        solve_tem_with_solver(&scene, reference)
                    })
                    .map_err(|e| e.to_string())?;
                let mut solutions = Vec::with_capacity(field_excitations.len());
                if !field_excitations.is_empty() {
                    solutions = rec.record(WorkerSpanKind::SolveFieldPlots, 1, || {
                        let mut sols = Vec::with_capacity(field_excitations.len());
                        for exc in &field_excitations {
                            sols.push(solver.solve_nets(exc).map_err(|e| e.to_string())?);
                        }
                        Ok::<_, String>(sols)
                    })?;
                }
                (
                    WorkerSpanKind::SolveTemJob,
                    SolveOutput::Tem { tem, solutions },
                )
            }
        };
        let job_end = rec.elapsed_ns();
        rec.spans.insert(
            0,
            WorkerSpan {
                kind: job_kind,
                depth: 0,
                start_offset_ns: job_start,
                end_offset_ns: job_end.max(job_start),
            },
        );
        Ok(ProfiledSolveOutput {
            output,
            profile: rec.finish(),
        })
    }
}

/// Handle to an in-flight background solve. Poll non-blockingly via [`try_take`](Self::try_take)
/// or [`try_take_profiled`](Self::try_take_profiled).
pub struct BackgroundSolve {
    slot: Arc<Mutex<Option<Result<ProfiledSolveOutput, String>>>>,
}

impl BackgroundSolve {
    /// Spawns `job` off the UI thread (`std::thread` on native, Dedicated Web Worker on `wasm32`)
    /// and invokes `on_done` once the result is ready (e.g. `ctx.request_repaint()`).
    pub fn spawn<F>(job: SolveJob, on_done: F) -> Self
    where
        F: FnOnce() + Send + 'static,
    {
        let slot: Arc<Mutex<Option<Result<ProfiledSolveOutput, String>>>> =
            Arc::new(Mutex::new(None));

        #[cfg(not(target_arch = "wasm32"))]
        {
            let slot_tx = Arc::clone(&slot);
            let _ = std::thread::Builder::new()
                .name("electrostatic_2d".to_owned())
                .spawn(move || {
                    let res = job.execute_profiled();
                    if let Ok(mut guard) = slot_tx.lock() {
                        *guard = Some(res);
                    }
                    on_done();
                });
        }

        #[cfg(target_arch = "wasm32")]
        {
            wasm_worker::dispatch(job, Arc::clone(&slot), Box::new(on_done));
        }

        Self { slot }
    }

    /// Returns `true` if the background solve has finished and its result is ready to take.
    pub fn is_finished(&self) -> bool {
        self.slot.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    /// Takes the finished output if ready, discarding the worker profile.
    pub fn try_take(&mut self) -> Option<Result<SolveOutput, String>> {
        self.try_take_profiled().map(|r| r.map(|p| p.output))
    }

    /// Takes the finished output together with its worker-side [`SolveProfile`].
    pub fn try_take_profiled(&mut self) -> Option<Result<ProfiledSolveOutput, String>> {
        self.slot.lock().ok().and_then(|mut g| g.take())
    }
}

/// Entry point invoked inside the browser Dedicated Web Worker (`electrostatic_worker.js`).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn run_electrostatic_job(input: &[u8]) -> Vec<u8> {
    mem_track::reset_peaks();
    let mut result: Result<ProfiledSolveOutput, String> =
        match serde_json::from_slice::<SolveJob>(input) {
            Ok(job) => job.execute_profiled(),
            Err(err) => Err(format!("failed to decode SolveJob: {err}")),
        };
    if let Ok(solved) = &mut result {
        solved.profile.memory = Some(WorkerMemory::now());
    }
    serde_json::to_vec(&result).unwrap_or_else(|err| {
        let fallback: Result<ProfiledSolveOutput, String> =
            Err(format!("failed to encode ProfiledSolveOutput: {err}"));
        serde_json::to_vec(&fallback).unwrap_or_default()
    })
}

#[cfg(target_arch = "wasm32")]
mod wasm_worker {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use js_sys::{Array, Object, Reflect, Uint8Array};
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::JsValue;
    use wasm_bindgen::closure::Closure;
    use web_sys::{ErrorEvent, MessageEvent, Worker, WorkerOptions, WorkerType, console};

    use super::{ProfiledSolveOutput, SolveJob};

    type Slot = Arc<Mutex<Option<Result<ProfiledSolveOutput, String>>>>;
    type OnDone = Box<dyn FnOnce() + Send + 'static>;

    struct PendingJob {
        bytes: Vec<u8>,
        slot: Slot,
        on_done: OnDone,
    }

    struct WorkerState {
        worker: Worker,
        ready: bool,
        next_id: u64,
        queued: Vec<u64>,
        pending: HashMap<u64, PendingJob>,
    }

    thread_local! {
        static WORKER_STATE: RefCell<Option<WorkerState>> = const { RefCell::new(None) };
        static WORKER_DISABLED: Cell<bool> = const { Cell::new(false) };
    }

    fn log_warn(msg: &str) {
        console::warn_1(&JsValue::from_str(msg));
    }

    fn log_error(msg: &str) {
        console::error_1(&JsValue::from_str(msg));
    }

    fn discover_module_url() -> Option<String> {
        let window = web_sys::window()?;
        let document = window.document()?;
        let base = window.location().href().ok()?;

        // Primary: Trunk emits `<link rel="modulepreload" href="...workbench_app-xxxx.js">`
        if let Some(link) = document
            .query_selector("link[rel='modulepreload'][href*='workbench_app']")
            .ok()
            .flatten()
            && let Some(href) = link.get_attribute("href")
            && let Ok(url) = web_sys::Url::new_with_base(&href, &base)
        {
            return Some(url.href());
        }

        // Fallback: any `<script src="...workbench_app...">`
        if let Some(script) = document
            .query_selector("script[src*='workbench_app']")
            .ok()
            .flatten()
            && let Some(src) = script.get_attribute("src")
            && let Ok(url) = web_sys::Url::new_with_base(&src, &base)
        {
            return Some(url.href());
        }

        None
    }

    fn discover_wasm_url() -> Option<String> {
        let window = web_sys::window()?;
        let document = window.document()?;
        let base = window.location().href().ok()?;

        // Trunk emits `<link rel="preload" href="./workbench_app-<hash>_bg.wasm" as="fetch" type="application/wasm">`
        for selector in [
            "link[rel='preload'][href$='.wasm']",
            "link[href*='_bg.wasm']",
            "link[href$='.wasm']",
        ] {
            if let Some(link) = document.query_selector(selector).ok().flatten()
                && let Some(href) = link.get_attribute("href")
                && let Ok(url) = web_sys::Url::new_with_base(&href, &base)
            {
                return Some(url.href());
            }
        }
        None
    }

    fn post_job_to_worker(worker: &Worker, id: u64, bytes: &[u8]) -> Result<(), JsValue> {
        let msg = Object::new();
        let arr = Uint8Array::from(bytes);
        let buf = arr.buffer();
        Reflect::set(&msg, &JsValue::from_str("type"), &JsValue::from_str("job"))?;
        Reflect::set(&msg, &JsValue::from_str("id"), &JsValue::from_f64(id as f64))?;
        Reflect::set(&msg, &JsValue::from_str("bytes"), &buf)?;
        let transfer = Array::of1(&buf);
        worker.post_message_with_transfer(&msg, &transfer)
    }

    /// Disables the broken worker, logs `reason` to the browser console, and drains all pending
    /// jobs onto `wasm_bindgen_futures::spawn_local` so the UI never hangs indefinitely.
    fn fail_worker_and_fallback(reason: &str) {
        log_error(&format!(
            "[electrostatic_2d] Dedicated Web Worker failed ({reason}); falling back to main-thread async solve."
        ));
        WORKER_DISABLED.with(|d| d.set(true));

        let drained: Vec<PendingJob> = WORKER_STATE.with(|c| {
            let Some(state) = c.borrow_mut().take() else {
                return Vec::new();
            };
            state.worker.terminate();
            state.pending.into_values().collect()
        });

        for job in drained {
            wasm_bindgen_futures::spawn_local(async move {
                let res = match serde_json::from_slice::<SolveJob>(&job.bytes) {
                    Ok(decoded) => decoded.execute_profiled(),
                    Err(e) => Err(format!("fallback decode error: {e}")),
                };
                if let Ok(mut guard) = job.slot.lock() {
                    *guard = Some(res);
                }
                (job.on_done)();
            });
        }
    }

    fn ensure_worker() -> bool {
        if WORKER_DISABLED.with(Cell::get) {
            return false;
        }
        WORKER_STATE.with(|cell| {
            if cell.borrow().is_some() {
                return true;
            }
            let Some(module_url) = discover_module_url() else {
                log_warn(
                    "[electrostatic_2d] Could not locate workbench_app JS module URL in DOM; running 2D solves on main thread.",
                );
                WORKER_DISABLED.with(|d| d.set(true));
                return false;
            };
            // @pitfall(PIT-008)
            let cache_tag = module_url
                .rsplit('/')
                .next()
                .unwrap_or("v1");
            let worker_rel = format!("electrostatic_worker.js?v={cache_tag}");
            let worker_url = web_sys::Url::new_with_base(&worker_rel, &module_url)
                .map(|u| u.href())
                .unwrap_or_else(|_| format!("./{worker_rel}"));

            let opts = WorkerOptions::new();
            opts.set_type(WorkerType::Module);
            let worker = match Worker::new_with_options(&worker_url, &opts) {
                Ok(w) => w,
                Err(err) => {
                    log_warn(&format!(
                        "[electrostatic_2d] Worker::new({worker_url}) failed: {err:?}; running 2D solves on main thread."
                    ));
                    WORKER_DISABLED.with(|d| d.set(true));
                    return false;
                }
            };

            let err_worker_url = worker_url.clone();
            let err_module_url = module_url.clone();
            let on_error = Closure::<dyn FnMut(ErrorEvent)>::new(move |ev: ErrorEvent| {
                let detail = ev.message();
                let filename = ev.filename();
                fail_worker_and_fallback(&format!(
                    "worker error event (worker_url={err_worker_url}, module_url={err_module_url}, file={filename}, msg={detail})"
                ));
            });
            worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));
            on_error.forget();

            let msg_err_url = worker_url.clone();
            let on_message_error = Closure::<dyn FnMut(MessageEvent)>::new(move |_ev: MessageEvent| {
                fail_worker_and_fallback(&format!(
                    "worker messageerror event (worker_url={msg_err_url})"
                ));
            });
            worker.set_onmessageerror(Some(on_message_error.as_ref().unchecked_ref()));
            on_message_error.forget();

            let on_message = Closure::<dyn FnMut(MessageEvent)>::new(move |ev: MessageEvent| {
                let data = ev.data();
                let msg_type = Reflect::get(&data, &JsValue::from_str("type"))
                    .ok()
                    .and_then(|v| v.as_string());
                match msg_type.as_deref() {
                    Some("ready") => {
                        let send_err = WORKER_STATE.with(|c| {
                            if let Some(state) = c.borrow_mut().as_mut() {
                                state.ready = true;
                                let queued = std::mem::take(&mut state.queued);
                                for id in queued {
                                    if let Some(job) = state.pending.get(&id)
                                        && let Err(e) =
                                            post_job_to_worker(&state.worker, id, &job.bytes)
                                    {
                                        return Some(format!("postMessage failed: {e:?}"));
                                    }
                                }
                            }
                            None
                        });
                        if let Some(err) = send_err {
                            fail_worker_and_fallback(&err);
                        }
                    }
                    Some("result") => {
                        let id = Reflect::get(&data, &JsValue::from_str("id"))
                            .ok()
                            .and_then(|v| v.as_f64())
                            .map(|f| f as u64);
                        let bytes = Reflect::get(&data, &JsValue::from_str("bytes"))
                            .ok()
                            .map(|v| Uint8Array::new(&v).to_vec());
                        if let (Some(id), Some(bytes)) = (id, bytes) {
                            let res: Result<ProfiledSolveOutput, String> =
                                serde_json::from_slice(&bytes)
                                    .unwrap_or_else(|e| Err(format!("decode error: {e}")));
                            complete_job(id, res);
                        }
                    }
                    Some("error") => {
                        let id = Reflect::get(&data, &JsValue::from_str("id"))
                            .ok()
                            .and_then(|v| v.as_f64())
                            .map(|f| f as u64);
                        let message = Reflect::get(&data, &JsValue::from_str("message"))
                            .ok()
                            .and_then(|v| v.as_string())
                            .unwrap_or_else(|| "unknown worker error".to_owned());
                        match id {
                            Some(0) | None => {
                                fail_worker_and_fallback(&message);
                            }
                            Some(job_id) => {
                                log_error(&format!(
                                    "[electrostatic_2d] Worker job #{job_id} error: {message}"
                                ));
                                complete_job(job_id, Err(message));
                            }
                        }
                    }
                    _ => {}
                }
            });
            worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
            on_message.forget();

            let init_msg = Object::new();
            let _ = Reflect::set(
                &init_msg,
                &JsValue::from_str("type"),
                &JsValue::from_str("init"),
            );
            let _ = Reflect::set(
                &init_msg,
                &JsValue::from_str("moduleUrl"),
                &JsValue::from_str(&module_url),
            );
            if let Some(wasm_url) = discover_wasm_url() {
                let _ = Reflect::set(
                    &init_msg,
                    &JsValue::from_str("wasmUrl"),
                    &JsValue::from_str(&wasm_url),
                );
            }
            if let Err(err) = worker.post_message(&init_msg) {
                log_warn(&format!(
                    "[electrostatic_2d] Failed to post init to worker ({worker_url}): {err:?}; running 2D solves on main thread."
                ));
                worker.terminate();
                WORKER_DISABLED.with(|d| d.set(true));
                return false;
            }

            *cell.borrow_mut() = Some(WorkerState {
                worker,
                ready: false,
                next_id: 1,
                queued: Vec::new(),
                pending: HashMap::new(),
            });
            true
        })
    }

    fn complete_job(id: u64, res: Result<ProfiledSolveOutput, String>) {
        let pending = WORKER_STATE.with(|c| {
            c.borrow_mut()
                .as_mut()
                .and_then(|state| state.pending.remove(&id))
        });
        if let Some(job) = pending {
            if let Ok(mut guard) = job.slot.lock() {
                *guard = Some(res);
            }
            (job.on_done)();
        }
    }

    pub(super) fn dispatch(job: SolveJob, slot: Slot, on_done: OnDone) {
        let mut on_done = Some(on_done);
        if ensure_worker()
            && let Ok(bytes) = serde_json::to_vec(&job)
        {
            let mut post_err: Option<String> = None;
            let dispatched = WORKER_STATE.with(|c| {
                if let Some(state) = c.borrow_mut().as_mut() {
                    let id = state.next_id;
                    state.next_id += 1;
                    let is_ready = state.ready;
                    if let Some(cb) = on_done.take() {
                        state.pending.insert(
                            id,
                            PendingJob {
                                bytes,
                                slot: Arc::clone(&slot),
                                on_done: cb,
                            },
                        );
                    }
                    if is_ready {
                        if let Some(p) = state.pending.get(&id)
                            && let Err(e) = post_job_to_worker(&state.worker, id, &p.bytes)
                        {
                            post_err = Some(format!("postMessage failed: {e:?}"));
                        }
                    } else {
                        state.queued.push(id);
                    }
                    return true;
                }
                false
            });
            if let Some(err) = post_err {
                fail_worker_and_fallback(&err);
                return;
            }
            if dispatched {
                return;
            }
        }

        wasm_bindgen_futures::spawn_local(async move {
            let res = job.execute_profiled();
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(res);
            }
            if let Some(cb) = on_done {
                cb();
            }
        });
    }
}
