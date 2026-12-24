//! The pool in the browser: Web Workers that run the same program as the page. Each has its own memory, and takes one
//! job at a time.
//!
//! The page keeps the queue. `job_worker.ts` is the worker's side of the messages, and calls the functions at the end.

use std::{
    cell::RefCell,
    collections::{BTreeSet, VecDeque},
    sync::Arc,
};

use scope::timing::{self, now_ns};
use js_sys::{Array, Object, Reflect, Uint8Array};
use wasm_bindgen::{JsCast as _, JsValue, closure::Closure, prelude::wasm_bindgen};
use web_sys::{ErrorEvent, MessageEvent, Url, Worker, WorkerOptions, WorkerType, console};

use crate::{
    Job, JobContext, JobError, JobHandle, JobStats, PoolStatus, Priority, WorkerMemory, WorkerState, WorkerStatus,
    shared::{self, AnyShared},
    times::JobTimes,
    wire,
};

/// More need too much memory: each can take about 100 MB.
const MAX_WORKERS: usize = 4;
/// A stopped job may still run this long before its worker is ended (milliseconds). Most jobs are done by then, and the
/// worker keeps its shared data.
const GRACE_MS: i32 = 500;
/// A worker without a job is ended after this long (milliseconds), which frees its memory.
const IDLE_MS: i32 = 30_000;
/// A worker that isn't ready by then counts as failed to start (milliseconds). It has to load the whole program.
const START_MS: i32 = 60_000;
/// Workers that failed to start in a row, before the pool makes do with those it has.
const MAX_FAILED_STARTS: u32 = 2;
/// Shared data of a worker is numbered from here, and that of the page from 1.
const FIRST_ID_OF_WORKER: u64 = 1 << 50;

/// The bytes of the result, or why it crashed.
type Finish = Box<dyn FnOnce(Result<Vec<u8>, String>)>;

struct Task {
    id: u64,
    name: &'static str,
    bytes: Vec<u8>,
    shared: Vec<Arc<dyn AnyShared>>,
    submitted_ns: u64,
    finish: Finish,
}

struct Running {
    id: u64,
    name: &'static str,
    finish: Finish,
    submitted_ns: u64,
    sent_ns: u64,
    stopped_ms: Option<f64>,
}

struct PoolWorker {
    id: u64,
    /// The lowest number that no other worker has, from 1. The profiler has a lane for each.
    lane: usize,
    worker: Worker,
    is_ready: bool,
    running: Option<Running>,
    since_ms: f64,
    jobs_done: u64,
    /// The shared data that it has.
    has: BTreeSet<u64>,
    memory: Option<WorkerMemory>,
    /// What the worker calls. Dropped with it.
    _callbacks: Callbacks,
}

struct Pool {
    workers: Vec<PoolWorker>,
    max_workers: usize,
    first: VecDeque<Task>,
    normal: VecDeque<Task>,
    next_task: u64,
    next_worker: u64,
    failed_starts: u32,
    crashed: u64,
    replaced: u64,
    jobs: Vec<JobStats>,
    trouble: Option<String>,
    /// Something is about to run on the page's thread.
    runs_here: bool,
}

thread_local! {
    static POOL: RefCell<Pool> = RefCell::new(Pool {
        workers: Vec::new(),
        max_workers: max_workers(),
        first: VecDeque::new(),
        normal: VecDeque::new(),
        next_task: 0,
        next_worker: 0,
        failed_starts: 0,
        crashed: 0,
        replaced: 0,
        jobs: Vec::new(),
        trouble: None,
        runs_here: false,
    });
    /// Shared data that the page doesn't have any more. Apart from the pool, as it can be dropped while that is in use.
    static FORGOTTEN: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
    static IS_WORKER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn max_workers() -> usize {
    let n = web_sys::window().map_or(2.0, |window| window.navigator().hardware_concurrency());
    (n as usize).saturating_sub(1).clamp(1, MAX_WORKERS)
}

fn now_ms() -> f64 {
    web_sys::window().and_then(|window| window.performance()).map_or(0.0, |performance| performance.now())
}

/// When `now_ns` was 0 here, on a clock that is the same for the page and all workers (milliseconds).
fn origin_ms() -> f64 {
    let performance = Reflect::get(&js_sys::global(), &"performance".into());
    performance.map_or(0.0, |performance| performance.unchecked_into::<web_sys::Performance>().time_origin())
}

/// Calls `f` on the page's thread, after it had time to draw.
fn after(ms: i32, f: impl FnOnce() + 'static) {
    if let Some(window) = web_sys::window() {
        let f = Closure::once_into_js(f);
        let _ = window.set_timeout_with_callback_and_timeout_and_arguments_0(f.unchecked_ref(), ms);
    }
}

pub(crate) fn submit<J: Job>(priority: Priority, job: J) -> JobHandle<J> {
    if IS_WORKER.get() {
        let (handle, completer) = JobHandle::new(JobContext::default(), || ());
        completer.complete(Err(JobError::Crashed("a job can't submit another one".to_owned())));
        return handle;
    }
    let id = POOL.with_borrow_mut(|pool| {
        pool.next_task += 1;
        pool.next_task
    });
    let (handle, completer) = JobHandle::new(JobContext::default(), move || cancel(id));
    match wire::encode(&job) {
        Ok(encoded) => {
            let finish = Box::new(move |bytes| completer.complete(wire::decode_result::<J>(bytes)));
            let task = Task { id, name: J::NAME, bytes: encoded.bytes, shared: encoded.shared, submitted_ns: now_ns(), finish };
            POOL.with_borrow_mut(|pool| match priority {
                Priority::First => pool.first.push_back(task),
                Priority::Normal => pool.normal.push_back(task),
            });
            dispatch();
        }
        Err(why) => completer.complete(Err(JobError::Crashed(why))),
    }
    handle
}

fn cancel(id: u64) {
    let _task = POOL.with_borrow_mut(|pool| {
        for queue in [&mut pool.first, &mut pool.normal] {
            if let Some(at) = queue.iter().position(|task| task.id == id) {
                return queue.remove(at);
            }
        }
        for running in pool.workers.iter_mut().filter_map(|worker| worker.running.as_mut()) {
            if running.id == id {
                running.stopped_ms = Some(now_ms());
                after(GRACE_MS, tidy);
            }
        }
        None
    });
}

pub(crate) fn forget(id: u64) {
    if !IS_WORKER.get() {
        let _ = FORGOTTEN.try_with(|ids| ids.borrow_mut().push(id));
    }
}

/// Gives each worker without a job the next one, and starts another worker if there are more.
fn dispatch() {
    let forgotten = FORGOTTEN.take();
    let failed = POOL.with_borrow_mut(|pool| {
        for worker in &mut pool.workers {
            for id in forgotten.iter().filter(|id| worker.has.remove(id)) {
                let _ = worker.worker.post_message(&message("forget", &[("id", (*id as f64).into())]));
            }
        }
        for i in 0..pool.workers.len() {
            if !pool.workers[i].is_ready || pool.workers[i].running.is_some() {
                continue;
            }
            let Some(task) = pool.next() else { break };
            if let Err(why) = pool.workers[i].start(task) {
                return Some((pool.workers[i].id, why));
            }
        }
        let n_starting = pool.workers.iter().filter(|worker| !worker.is_ready).count();
        let n_waiting = pool.first.len() + pool.normal.len();
        for _ in n_starting..n_waiting.min(pool.max_workers.saturating_sub(pool.workers.len()) + n_starting) {
            pool.start_worker();
        }
        if pool.workers.is_empty() && n_waiting > 0 && !pool.runs_here {
            pool.runs_here = true;
            after(0, run_here);
        }
        None
    });
    if let Some((id, why)) = failed {
        lost(id, why);
    }
}

/// Runs one job on the page's thread, as no worker could start.
fn run_here() {
    let task = POOL.with_borrow_mut(|pool| {
        pool.runs_here = false;
        pool.next()
    });
    if let Some(task) = task {
        let started_ns = now_ns();
        let result = wire::run_named(task.name, &task.bytes);
        let (waited_s, ran_s) = (seconds(task.submitted_ns, started_ns), seconds(started_ns, now_ns()));
        POOL.with_borrow_mut(|pool| JobStats::add(&mut pool.jobs, task.name, waited_s, ran_s));
        (task.finish)(result);
    }
    dispatch();
}

fn seconds(from_ns: u64, to_ns: u64) -> f64 {
    1e-9 * to_ns.saturating_sub(from_ns) as f64
}

/// Ends workers that nobody needs, or whose job was stopped and still runs.
fn tidy() {
    let mut ended = Vec::new();
    POOL.with_borrow_mut(|pool| {
        let now = now_ms();
        let (keep, end): (Vec<_>, Vec<_>) = pool.workers.drain(..).partition(|worker| {
            let since_ms = match &worker.running {
                Some(running) => running.stopped_ms.map(|at| (at, GRACE_MS)),
                None => worker.is_ready.then_some((worker.since_ms, IDLE_MS)),
            };
            // Timers may be a little early
            since_ms.is_none_or(|(since, limit)| now - since < f64::from(limit) - 5.0)
        });
        pool.workers = keep;
        pool.replaced += end.iter().filter(|worker| worker.running.is_some()).count() as u64;
        ended = end;
    });
    for worker in ended {
        worker.worker.terminate();
    }
    dispatch();
}

fn check_started(id: u64) {
    let is_starting = POOL.with_borrow(|pool| pool.workers.iter().any(|worker| worker.id == id && !worker.is_ready));
    if is_starting {
        lost(id, "it took too long".to_owned());
    }
}

/// A worker that can't be used any more. Its job gets the reason.
fn lost(id: u64, why: String) {
    let worker = POOL.with_borrow_mut(|pool| {
        let at = pool.workers.iter().position(|worker| worker.id == id)?;
        let worker = pool.workers.remove(at);
        if worker.is_ready {
            pool.replaced += 1;
        } else {
            pool.failed_starts += 1;
            pool.trouble = Some(format!("a worker didn't start: {why}"));
            if pool.failed_starts >= MAX_FAILED_STARTS {
                pool.max_workers = pool.workers.len();
            }
        }
        pool.crashed += u64::from(worker.running.is_some());
        Some(worker)
    });
    if let Some(worker) = worker {
        console::error_1(&format!("[job_pool] worker {id} was lost: {why}").into());
        worker.worker.terminate();
        if let Some(running) = worker.running {
            (running.finish)(Err(why));
        }
        // Called from one of its callbacks, which must live until that returns
        after(0, move || drop(worker._callbacks));
    }
    dispatch();
}

fn done(id: u64, bytes: Vec<u8>, memory: &[u8], times: &[u8]) {
    let received_ns = now_ns();
    let running = POOL.with_borrow_mut(|pool| {
        let worker = pool.workers.iter_mut().find(|worker| worker.id == id)?;
        worker.memory = wire::decode(memory).ok().or(worker.memory.take());
        worker.jobs_done += 1;
        worker.since_ms = now_ms();
        after(IDLE_MS, tidy);
        let running = worker.running.take()?;
        let times: JobTimes = wire::decode(times).unwrap_or_default();
        times.record(&format!("job_pool_{}", worker.lane), origin_ms(), [running.sent_ns, received_ns]);
        let waited_s = seconds(running.submitted_ns, running.sent_ns);
        JobStats::add(&mut pool.jobs, running.name, waited_s, times.ran_s());
        Some(running)
    });
    // The next job first: reading a result can take a while
    dispatch();
    if let Some(running) = running {
        (running.finish)(Ok(bytes));
    }
}

fn message(kind: &str, fields: &[(&str, JsValue)]) -> Object {
    let message = Object::new();
    for (name, value) in std::iter::once(("type", JsValue::from_str(kind))).chain(fields.iter().cloned()) {
        let _ = Reflect::set(&message, &name.into(), &value);
    }
    message
}

fn post_bytes(worker: &Worker, kind: &str, fields: &[(&str, JsValue)], bytes: &[u8]) -> Result<(), String> {
    let bytes = Uint8Array::from(bytes).buffer();
    let message = message(kind, fields);
    let _ = Reflect::set(&message, &"bytes".into(), &bytes);
    let sent = worker.post_message_with_transfer(&message, &Array::of1(&bytes));
    sent.map_err(|e| format!("it can't be sent to a worker: {e:?}"))
}

impl PoolWorker {
    fn start(&mut self, task: Task) -> Result<(), String> {
        let sent_ns = now_ns();
        let sent = self.share(&task.shared).and_then(|()| {
            let fields = [("name", task.name.into()), ("isRecording", timing::is_enabled().into())];
            post_bytes(&self.worker, "job", &fields, &task.bytes)
        });
        self.running = Some(Running {
            id: task.id,
            name: task.name,
            finish: task.finish,
            submitted_ns: task.submitted_ns,
            sent_ns,
            stopped_ms: None,
        });
        self.since_ms = now_ms();
        sent
    }

    /// Sends what it doesn't have yet, and before each what that needs.
    fn share(&mut self, shared: &[Arc<dyn AnyShared>]) -> Result<(), String> {
        for data in shared {
            if self.has.contains(&data.id()) {
                continue;
            }
            let encoded = data.encoded()?;
            self.share(&encoded.shared)?;
            let fields = [("id", (data.id() as f64).into()), ("kind", data.kind().into())];
            post_bytes(&self.worker, "share", &fields, &encoded.bytes)?;
            self.has.insert(data.id());
        }
        Ok(())
    }
}

impl Pool {
    fn next(&mut self) -> Option<Task> {
        self.first.pop_front().or_else(|| self.normal.pop_front())
    }

    fn start_worker(&mut self) {
        self.next_worker += 1;
        let id = self.next_worker;
        let is_free = |lane: &usize| self.workers.iter().all(|worker| worker.lane != *lane);
        let lane = (1..).find(is_free).unwrap_or(1);
        match new_worker(id) {
            Ok((worker, callbacks)) => {
                self.workers.push(PoolWorker {
                    id,
                    lane,
                    worker,
                    is_ready: false,
                    running: None,
                    since_ms: now_ms(),
                    jobs_done: 0,
                    has: BTreeSet::new(),
                    memory: None,
                    _callbacks: callbacks,
                });
                after(START_MS, move || check_started(id));
            }
            Err(why) => {
                console::error_1(&format!("[job_pool] no worker: {why}").into());
                self.trouble = Some(format!("a worker didn't start: {why}"));
                self.max_workers = self.workers.len();
            }
        }
    }
}

type Callbacks = (Closure<dyn FnMut(MessageEvent)>, Closure<dyn FnMut(ErrorEvent)>);

fn new_worker(id: u64) -> Result<(Worker, Callbacks), String> {
    let text = |e: JsValue| format!("{e:?}");
    let module_url = find_url(&["link[rel='modulepreload'][href*='workbench_app']", "script[src*='workbench_app']"])
        .ok_or("the page has no link to the program")?;
    let wasm_url = find_url(&["link[rel='preload'][href$='.wasm']", "link[href*='_bg.wasm']", "link[href$='.wasm']"]);
    // @pitfall(PIT-008)
    let tag = module_url.rsplit('/').next().unwrap_or("v1");
    let url = Url::new_with_base(&format!("job_worker.js?v={tag}"), &module_url).map_err(text)?.href();
    let options = WorkerOptions::new();
    options.set_type(WorkerType::Module);
    options.set_name("job_pool");
    let worker = Worker::new_with_options(&url, &options).map_err(text)?;

    let on_message = Closure::<dyn FnMut(MessageEvent)>::new(move |event: MessageEvent| receive(id, &event.data()));
    worker.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
    worker.set_onmessageerror(Some(on_message.as_ref().unchecked_ref()));
    let on_error = Closure::<dyn FnMut(ErrorEvent)>::new(move |event: ErrorEvent| {
        event.prevent_default();
        // Without a message if the script can't be loaded, and then `event.message()` would throw
        let why = Reflect::get(&event, &"message".into()).ok().and_then(|why| why.as_string());
        lost(id, why.filter(|why| !why.is_empty()).unwrap_or_else(|| format!("{url} can't be loaded")));
    });
    worker.set_onerror(Some(on_error.as_ref().unchecked_ref()));

    let fields = [("moduleUrl", module_url.into()), ("wasmUrl", wasm_url.map_or(JsValue::UNDEFINED, JsValue::from))];
    worker.post_message(&message("init", &fields)).map_err(text)?;
    Ok((worker, (on_message, on_error)))
}

/// What the first of these elements that the page has links to.
fn find_url(selectors: &[&str]) -> Option<String> {
    let window = web_sys::window()?;
    let (document, base) = (window.document()?, window.location().href().ok()?);
    selectors.iter().find_map(|selector| {
        let element = document.query_selector(selector).ok().flatten()?;
        let link = element.get_attribute("href").or_else(|| element.get_attribute("src"))?;
        Some(Url::new_with_base(&link, &base).ok()?.href())
    })
}

/// A message of worker `id`.
fn receive(id: u64, data: &JsValue) {
    let field = |name: &str| Reflect::get(data, &name.into()).unwrap_or(JsValue::UNDEFINED);
    let bytes = |name: &str| Uint8Array::new(&field(name)).to_vec();
    match field("type").as_string().as_deref() {
        Some("ready") => {
            POOL.with_borrow_mut(|pool| {
                pool.failed_starts = 0;
                if let Some(worker) = pool.workers.iter_mut().find(|worker| worker.id == id) {
                    worker.is_ready = true;
                    worker.since_ms = now_ms();
                    after(IDLE_MS, tidy);
                }
            });
            dispatch();
        }
        Some("result") => done(id, bytes("bytes"), &bytes("memory"), &bytes("times")),
        Some("lost") => lost(id, field("message").as_string().unwrap_or_default()),
        _ => lost(id, "it sent something that can't be read".to_owned()),
    }
}

pub(crate) fn status() -> PoolStatus {
    POOL.with_borrow(|pool| {
        let now = now_ms();
        let workers = pool.workers.iter().map(|worker| WorkerStatus {
            id: worker.id,
            state: match &worker.running {
                Some(running) => WorkerState::Running(running.name),
                None if worker.is_ready => WorkerState::Idle,
                None => WorkerState::Starting,
            },
            since_s: 1e-3 * (now - worker.since_ms),
            jobs_done: worker.jobs_done,
            memory: worker.memory.clone(),
        });
        PoolStatus {
            workers: workers.collect(),
            max_workers: pool.max_workers,
            waiting: pool.first.len() + pool.normal.len(),
            crashed: pool.crashed,
            replaced: pool.replaced,
            trouble: pool.trouble.clone(),
            jobs: pool.jobs.clone(),
        }
    })
}

// ---- In the worker ----

thread_local! {
    static KEPT: RefCell<std::collections::BTreeMap<u64, Arc<dyn AnyShared>>> = RefCell::default();
    static TIMES: RefCell<JobTimes> = RefCell::default();
}

/// Call this in the program's `main` when there is no window, after registering all jobs. The program does nothing
/// else in a worker: the page sends it jobs.
pub fn start_worker() {
    IS_WORKER.set(true);
    shared::count_from(FIRST_ID_OF_WORKER);
    // After a panic nothing here can be trusted, so the message goes where `job_worker.ts` finds it
    std::panic::set_hook(Box::new(|info| {
        let message = info.to_string();
        console::error_1(&JsValue::from_str(&message));
        let _ = Reflect::set(&js_sys::global(), &"jobPoolPanic".into(), &message.into());
    }));
}

/// Runs a job. An error is a mistake of the program, and ends the worker.
#[wasm_bindgen]
pub fn job_pool_run(name: &str, bytes: &[u8], is_recording: bool) -> Result<Vec<u8>, String> {
    mem_track::reset_peaks();
    let (result, times) = JobTimes::of(origin_ms(), is_recording, || wire::run_named(name, bytes));
    TIMES.set(times);
    result
}

/// When the last job ran, as a [`JobTimes`].
#[wasm_bindgen]
pub fn job_pool_times() -> Result<Vec<u8>, String> {
    Ok(wire::encode(&TIMES.take())?.bytes)
}

/// The memory of this worker, as a [`WorkerMemory`].
#[wasm_bindgen]
pub fn job_pool_memory() -> Result<Vec<u8>, String> {
    Ok(wire::encode(&WorkerMemory::now())?.bytes)
}

/// Keeps shared data for the jobs that come.
#[wasm_bindgen]
pub fn job_pool_share(id: f64, kind: &str, bytes: &[u8]) -> Result<(), String> {
    let data = shared::receive(id as u64, kind, bytes)?;
    KEPT.with_borrow_mut(|kept| kept.insert(id as u64, data));
    Ok(())
}

#[wasm_bindgen]
pub fn job_pool_forget(id: f64) {
    // Dropped after the borrow, as it can hold other shared data
    let _data = KEPT.with_borrow_mut(|kept| kept.remove(&(id as u64)));
}
