//! Non-blocking background execution for 2D electrostatic solves on both native (`std::thread`)
//! and browser `wasm32` (persistent Dedicated Web Worker via `postMessage`).

use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};

use crate::{
    CapacitanceMatrix, DiscreteScene2d, NetId, SceneSolver, Solution2d, TemParameters, solve_tem,
};

/// A self-contained, serialisable 2D electrostatic compute job.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SolveJob {
    /// Factorise `scene` once and solve for each net-voltage excitation list.
    SolveNets {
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

impl SolveJob {
    /// Executes the job synchronously on the current thread.
    pub fn execute(self) -> Result<SolveOutput, String> {
        match self {
            Self::SolveNets { scene, excitations } => {
                let solver = SceneSolver::new(scene).map_err(|e| e.to_string())?;
                let mut solutions = Vec::with_capacity(excitations.len());
                for exc in &excitations {
                    solutions.push(solver.solve_nets(exc).map_err(|e| e.to_string())?);
                }
                Ok(SolveOutput::Solutions(solutions))
            }
            Self::CapacitanceMatrix { scene, reference } => {
                let solver = SceneSolver::new(scene).map_err(|e| e.to_string())?;
                let cap = solver
                    .capacitance_matrix(reference)
                    .map_err(|e| e.to_string())?;
                Ok(SolveOutput::Capacitance(cap))
            }
            Self::SolveTem {
                scene,
                reference,
                field_excitations,
            } => {
                let tem = solve_tem(&scene, reference).map_err(|e| e.to_string())?;
                let mut solutions = Vec::with_capacity(field_excitations.len());
                if !field_excitations.is_empty() {
                    let solver = SceneSolver::new(scene).map_err(|e| e.to_string())?;
                    for exc in &field_excitations {
                        solutions.push(solver.solve_nets(exc).map_err(|e| e.to_string())?);
                    }
                }
                Ok(SolveOutput::Tem { tem, solutions })
            }
        }
    }
}

/// Handle to an in-flight background solve. Poll non-blockingly via [`try_take`](Self::try_take).
pub struct BackgroundSolve {
    slot: Arc<Mutex<Option<Result<SolveOutput, String>>>>,
}

impl BackgroundSolve {
    /// Spawns `job` off the UI thread (`std::thread` on native, Dedicated Web Worker on `wasm32`)
    /// and invokes `on_done` once the result is ready (e.g. `ctx.request_repaint()`).
    pub fn spawn<F>(job: SolveJob, on_done: F) -> Self
    where
        F: FnOnce() + Send + 'static,
    {
        let slot: Arc<Mutex<Option<Result<SolveOutput, String>>>> = Arc::new(Mutex::new(None));

        #[cfg(not(target_arch = "wasm32"))]
        {
            let slot_tx = Arc::clone(&slot);
            std::thread::spawn(move || {
                let res = job.execute();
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

    /// Takes the finished result if ready, returning `None` while the solve is still running.
    pub fn try_take(&mut self) -> Option<Result<SolveOutput, String>> {
        self.slot.lock().ok().and_then(|mut g| g.take())
    }
}

/// Entry point invoked inside the browser Dedicated Web Worker (`electrostatic_worker.js`).
#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen]
pub fn run_electrostatic_job(input: &[u8]) -> Vec<u8> {
    let result: Result<SolveOutput, String> = match serde_json::from_slice::<SolveJob>(input) {
        Ok(job) => job.execute(),
        Err(err) => Err(format!("failed to decode SolveJob: {err}")),
    };
    serde_json::to_vec(&result).unwrap_or_else(|err| {
        let fallback: Result<SolveOutput, String> =
            Err(format!("failed to encode SolveOutput: {err}"));
        serde_json::to_vec(&fallback).unwrap_or_default()
    })
}

#[cfg(target_arch = "wasm32")]
mod wasm_worker {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::sync::{Arc, Mutex};

    use js_sys::{Array, Object, Reflect, Uint8Array};
    use wasm_bindgen::JsCast as _;
    use wasm_bindgen::JsValue;
    use wasm_bindgen::closure::Closure;
    use web_sys::{MessageEvent, Worker, WorkerOptions, WorkerType};

    use super::{SolveJob, SolveOutput};

    type Slot = Arc<Mutex<Option<Result<SolveOutput, String>>>>;
    type OnDone = Box<dyn FnOnce() + Send + 'static>;

    struct PendingJob {
        slot: Slot,
        on_done: OnDone,
    }

    struct WorkerState {
        worker: Worker,
        ready: bool,
        next_id: u64,
        queued: Vec<(u64, Vec<u8>)>,
        pending: HashMap<u64, PendingJob>,
    }

    thread_local! {
        static WORKER_STATE: RefCell<Option<WorkerState>> = const { RefCell::new(None) };
    }

    fn discover_module_url() -> Option<String> {
        let window = web_sys::window()?;
        let document = window.document()?;
        let link = document
            .query_selector("link[rel='modulepreload'][href*='workbench_app']")
            .ok()
            .flatten()?;
        let href = link.get_attribute("href")?;
        let base = window.location().href().ok()?;
        let url = web_sys::Url::new_with_base(&href, &base).ok()?;
        Some(url.href())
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

    fn ensure_worker() -> bool {
        WORKER_STATE.with(|cell| {
            if cell.borrow().is_some() {
                return true;
            }
            let Some(module_url) = discover_module_url() else {
                return false;
            };
            let opts = WorkerOptions::new();
            opts.set_type(WorkerType::Module);
            let Ok(worker) = Worker::new_with_options("./electrostatic_worker.js", &opts) else {
                return false;
            };

            let on_message = Closure::<dyn FnMut(MessageEvent)>::new(move |ev: MessageEvent| {
                let data = ev.data();
                let msg_type = Reflect::get(&data, &JsValue::from_str("type"))
                    .ok()
                    .and_then(|v| v.as_string());
                match msg_type.as_deref() {
                    Some("ready") => {
                        WORKER_STATE.with(|c| {
                            if let Some(state) = c.borrow_mut().as_mut() {
                                state.ready = true;
                                let queued = std::mem::take(&mut state.queued);
                                for (id, bytes) in queued {
                                    let _ = post_job_to_worker(&state.worker, id, &bytes);
                                }
                            }
                        });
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
                            let res: Result<SolveOutput, String> =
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
                        if let Some(id) = id {
                            complete_job(id, Err(message));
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
            if worker.post_message(&init_msg).is_err() {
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

    fn complete_job(id: u64, res: Result<SolveOutput, String>) {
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
            let dispatched = WORKER_STATE.with(|c| {
                if let Some(state) = c.borrow_mut().as_mut() {
                    let id = state.next_id;
                    state.next_id += 1;
                    if let Some(cb) = on_done.take() {
                        state.pending.insert(
                            id,
                            PendingJob {
                                slot: Arc::clone(&slot),
                                on_done: cb,
                            },
                        );
                    }
                    if state.ready {
                        let _ = post_job_to_worker(&state.worker, id, &bytes);
                    } else {
                        state.queued.push((id, bytes));
                    }
                    return true;
                }
                false
            });
            if dispatched {
                return;
            }
        }

        // Graceful fallback if Worker cannot be created (e.g. non-browser WASM harness):
        wasm_bindgen_futures::spawn_local(async move {
            let res = job.execute();
            if let Ok(mut guard) = slot.lock() {
                *guard = Some(res);
            }
            if let Some(cb) = on_done {
                cb();
            }
        });
    }
}
