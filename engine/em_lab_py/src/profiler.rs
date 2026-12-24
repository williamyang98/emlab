//! `em_lab.profiler`: recording runs with the process-wide CPU/GPU profiler.

use std::{
    collections::HashSet,
    fs::File,
    io::{BufWriter, Write},
    path::PathBuf,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

use gpu_common::{
    memory::{MemoryChange, MemoryRow, MemorySnapshot, byte_change_label, byte_label},
    profiler::{
        self, CpuScope, IdleCause, ProfileBatch, ProfileSession, ProfileSummary, Recorder,
        ScopeStats,
    },
};
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyAny};

/// RAII profiler session guard exposed to Python as a context manager (`with em_lab.profiler.session("run"):`).
///
/// Marks a named stretch of work in the process-wide profiler. While a `Window` is open with its
/// profiler in "Only during runs" mode (the default), the window records just the open sessions.
#[pyclass(name = "ProfileSession", module = "em_lab.profiler")]
pub struct PyProfileSession {
    name: String,
    session: Option<ProfileSession>,
}

#[pymethods]
impl PyProfileSession {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn active(&self) -> bool {
        self.session.is_some()
    }

    /// Ends the profiler session immediately. Idempotent.
    fn stop(&mut self) {
        self.session = None;
    }

    /// Alias for [`Self::stop`].
    fn close(&mut self) {
        self.stop();
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.stop();
    }
}

/// Starts a named profiler session and returns a context manager that stops it on exit.
///
/// Sessions mark runs in a `Window`'s profiler tab, and in a recording's Chrome trace. To record
/// without a window, use `record` instead.
#[pyfunction]
#[pyo3(signature = (name = "python"))]
fn session(name: &str) -> PyProfileSession {
    PyProfileSession {
        name: name.to_owned(),
        session: Some(profiler::session(name.to_owned())),
    }
}

/// `name` as a `&'static str`, which the profiler's scopes need. Each distinct name is leaked once.
fn intern(name: &str) -> &'static str {
    static NAMES: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut names = NAMES.lock().unwrap_or_else(|e| e.into_inner());
    let names = names.get_or_insert_default();
    if let Some(known) = names.get(name) {
        return known;
    }
    let leaked: &'static str = Box::leak(name.to_owned().into_boxed_str());
    names.insert(leaked);
    leaked
}

/// A named CPU scope around Python code, recorded from `__enter__` to `__exit__`.
#[pyclass(name = "ProfileScope", module = "em_lab.profiler")]
pub struct PyProfileScope {
    name: &'static str,
    open: Vec<CpuScope>,
}

#[pymethods]
impl PyProfileScope {
    #[getter]
    fn name(&self) -> &str {
        self.name
    }

    fn __enter__(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        let scope = CpuScope::enter(slf.name);
        slf.open.push(scope);
        slf
    }

    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) {
        self.open.pop();
    }
}

/// Times a `with` block as a CPU scope of the current thread. Nearly free while nothing records.
///
/// Use fixed names: every distinct one is kept for the life of the process.
#[pyfunction]
fn scope(name: &str) -> PyProfileScope {
    PyProfileScope {
        name: intern(name),
        open: Vec::new(),
    }
}

/// Statistics of every occurrence of one scope or GPU pass, in nanoseconds.
#[pyclass(name = "ScopeStats", module = "em_lab.profiler", frozen, get_all)]
#[derive(Clone)]
pub struct PyScopeStats {
    /// The `GpuStream` a GPU pass ran on; `""` for CPU scopes.
    stream: String,
    name: String,
    count: usize,
    total_ns: f64,
    mean_ns: f64,
    p50_ns: f64,
    p95_ns: f64,
    max_ns: f64,
}

impl From<ScopeStats> for PyScopeStats {
    fn from(s: ScopeStats) -> Self {
        Self {
            stream: s.stream,
            name: s.name,
            count: s.count,
            total_ns: s.total_ns,
            mean_ns: s.mean_ns,
            p50_ns: s.p50_ns,
            p95_ns: s.p95_ns,
            max_ns: s.max_ns,
        }
    }
}

#[pymethods]
impl PyScopeStats {
    fn __repr__(&self) -> String {
        format!(
            "ScopeStats(name={:?}, count={}, total_ns={:.0}, mean_ns={:.0})",
            self.name, self.count, self.total_ns, self.mean_ns
        )
    }
}

/// How one GPU spent a recording, from its first work to its last, in nanoseconds.
#[pyclass(name = "GpuUsage", module = "em_lab.profiler", frozen, get_all)]
#[derive(Clone)]
pub struct PyGpuUsage {
    device: u32,
    /// First work starting to last work ending: `busy_ns` plus the three idle times.
    measured_ns: f64,
    busy_ns: f64,
    /// The part of `busy_ns` inside timed passes; the rest is barriers, copies and other overhead.
    pass_ns: f64,
    /// Idle because the CPU was waiting for a result instead of submitting more work.
    sync_stall_ns: f64,
    /// Idle although the next submission was already queued.
    queued_ns: f64,
    /// Idle with nothing submitted and nothing waiting.
    starved_ns: f64,
}

#[pymethods]
impl PyGpuUsage {
    /// `busy_ns / measured_ns`.
    #[getter]
    fn busy_fraction(&self) -> f64 {
        if self.measured_ns > 0.0 {
            self.busy_ns / self.measured_ns
        } else {
            0.0
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "GpuUsage(device={}, busy_fraction={:.3}, sync_stall_ns={:.0}, queued_ns={:.0}, starved_ns={:.0})",
            self.device,
            self.busy_fraction(),
            self.sync_stall_ns,
            self.queued_ns,
            self.starved_ns
        )
    }
}

/// A finished recording. `print(profile)` shows it as tables.
#[pyclass(name = "Profile", module = "em_lab.profiler", frozen)]
pub struct PyProfile {
    name: String,
    duration_ns: u64,
    batch: ProfileBatch,
    summary: ProfileSummary,
}

fn rows(stats: &[ScopeStats]) -> Vec<PyScopeStats> {
    stats.iter().cloned().map(Into::into).collect()
}

#[pymethods]
impl PyProfile {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// How long the recording was open.
    #[getter]
    fn duration_ns(&self) -> u64 {
        self.duration_ns
    }

    /// CPU scopes by total time, largest first. Nested scopes include their children.
    #[getter]
    fn cpu(&self) -> Vec<PyScopeStats> {
        rows(&self.summary.cpu)
    }

    /// GPU passes by total time, largest first. Empty on adapters without timestamp queries.
    #[getter]
    fn gpu(&self) -> Vec<PyScopeStats> {
        rows(&self.summary.gpu)
    }

    /// How busy each GPU device was, and why it was idle.
    #[getter]
    fn gpu_usage(&self) -> Vec<PyGpuUsage> {
        self.summary
            .utilisation
            .devices
            .iter()
            .map(|d| PyGpuUsage {
                device: d.device,
                measured_ns: d.measured_ns(),
                busy_ns: d.busy_ns,
                pass_ns: d.pass_ns,
                sync_stall_ns: d.idle(IdleCause::SyncStall).total_ns,
                queued_ns: d.idle(IdleCause::Queued).total_ns,
                starved_ns: d.idle(IdleCause::Starved).total_ns,
            })
            .collect()
    }

    /// Scopes, passes and submissions that were lost, so the numbers above leave them out.
    #[getter]
    fn dropped(&self) -> u64 {
        let d = &self.summary.dropped;
        d.cpu_scopes + d.gpu_passes + d.submissions + d.failed_readbacks
    }

    /// Writes a Chrome trace (JSON) to open in <https://ui.perfetto.dev> or `chrome://tracing`.
    fn write_chrome_trace(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
        py.detach(|| {
            let mut out = BufWriter::new(File::create(path)?);
            profiler::write_chrome_trace(&self.batch, &mut out)?;
            out.flush()
        })?;
        Ok(())
    }

    fn __str__(&self) -> String {
        self.summary.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "Profile(name={:?}, duration_ns={}, cpu_scopes={}, gpu_passes={})",
            self.name,
            self.duration_ns,
            self.batch.cpu_scopes.len(),
            self.batch.gpu_scopes.len()
        )
    }
}

/// Whether a [`PyRecording`] is open: two would take each other's records.
static RECORDING: AtomicBool = AtomicBool::new(false);

/// What an open recording holds. Dropping it abandons the recording.
struct Open {
    session: Option<ProfileSession>,
    recorder: Option<Recorder>,
    /// Recording was off before, so closing turns it off again.
    turned_on: bool,
    start_ns: u64,
}

impl Open {
    fn start(name: &str) -> PyResult<Self> {
        if RECORDING.swap(true, Ordering::AcqRel) {
            return Err(PyRuntimeError::new_err(
                "another profiler recording is still open; stop it first",
            ));
        }
        let recorder = Recorder::start();
        let turned_on = !profiler::is_requested();
        if turned_on {
            profiler::set_enabled(true);
        }
        Ok(Self {
            session: Some(profiler::session(name.to_owned())),
            recorder: Some(recorder),
            turned_on,
            start_ns: profiler::now_ns(),
        })
    }

    fn stop_recording(&mut self) {
        self.session = None;
        if std::mem::take(&mut self.turned_on) {
            profiler::set_enabled(false);
        }
    }

    fn finish(mut self, name: String) -> PyProfile {
        let duration_ns = profiler::now_ns().saturating_sub(self.start_ns);
        self.stop_recording();
        let batch = self.recorder.take().map(Recorder::finish).unwrap_or_default();
        PyProfile {
            name,
            duration_ns,
            summary: batch.summary(),
            batch,
        }
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        self.stop_recording();
        self.recorder = None;
        RECORDING.store(false, Ordering::Release);
    }
}

/// A recording in progress, from `em_lab.profiler.record`. Stops when its `with` block ends.
#[pyclass(name = "Recording", module = "em_lab.profiler")]
pub struct PyRecording {
    name: String,
    open: Option<Open>,
    profile: Option<Py<PyProfile>>,
}

#[pymethods]
impl PyRecording {
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn active(&self) -> bool {
        self.open.is_some()
    }

    /// Stops recording, waits for the GPU to finish what was submitted, and returns the profile.
    /// Later calls return the same one.
    fn stop(&mut self, py: Python<'_>) -> PyResult<Py<PyProfile>> {
        if let Some(open) = self.open.take() {
            let name = self.name.clone();
            let profile = py.detach(move || open.finish(name));
            self.profile = Some(Py::new(py, profile)?);
        }
        self.profile(py)
    }

    /// What was recorded, once stopped.
    #[getter]
    fn profile(&self, py: Python<'_>) -> PyResult<Py<PyProfile>> {
        self.profile
            .as_ref()
            .map(|p| p.clone_ref(py))
            .ok_or_else(|| PyRuntimeError::new_err("the recording is still open; stop it first"))
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &mut self,
        py: Python<'_>,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_val: Option<&Bound<'_, PyAny>>,
        _exc_tb: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.stop(py).map(|_| ())
    }
}

/// Starts recording CPU scopes and GPU passes, until `.stop()` or the end of its `with` block.
///
/// Only one recording can be open at a time. Don't record while a `Window` is open: its profiler
/// tab takes the records it sees first, so each would hold only part of the run.
#[pyfunction]
#[pyo3(signature = (name = "python"))]
fn record(py: Python<'_>, name: &str) -> PyResult<PyRecording> {
    let open = py.detach(|| Open::start(name))?;
    Ok(PyRecording {
        name: name.to_owned(),
        open: Some(open),
        profile: None,
    })
}

/// What one scope holds on the CPU, or one allocation site on the GPU.
#[pyclass(name = "MemoryUsage", module = "em_lab.profiler", frozen)]
#[derive(Clone)]
pub struct PyMemoryUsage {
    row: MemoryRow,
}

#[pymethods]
impl PyMemoryUsage {
    #[getter]
    fn kind(&self) -> String {
        self.row.kind.as_str().to_lowercase()
    }

    #[getter]
    fn scope(&self) -> &str {
        &self.row.scope
    }

    #[getter]
    fn label(&self) -> &str {
        &self.row.label
    }

    #[getter]
    fn location(&self) -> Option<&str> {
        self.row.location.as_deref()
    }

    #[getter]
    fn bytes(&self) -> u64 {
        self.row.bytes
    }

    #[getter]
    fn allocations(&self) -> u64 {
        self.row.allocations
    }

    #[getter]
    fn peak_bytes(&self) -> Option<u64> {
        self.row.peak_bytes
    }

    #[getter]
    fn stack(&self) -> Option<&str> {
        self.row.stack.as_deref()
    }

    fn __repr__(&self) -> String {
        let r = &self.row;
        format!(
            "MemoryUsage(kind='{}', scope={:?}, label={:?}, bytes={} ({}))",
            self.kind(),
            r.scope,
            r.label,
            r.bytes,
            byte_label(r.bytes)
        )
    }
}

/// How one row differs between two `Memory` snapshots.
#[pyclass(name = "MemoryChange", module = "em_lab.profiler", frozen)]
#[derive(Clone)]
pub struct PyMemoryChange {
    change: MemoryChange,
}

#[pymethods]
impl PyMemoryChange {
    #[getter]
    fn usage(&self) -> PyMemoryUsage {
        PyMemoryUsage {
            row: self.change.row.clone(),
        }
    }

    #[getter]
    fn bytes_before(&self) -> u64 {
        self.change.bytes_before
    }

    #[getter]
    fn change(&self) -> i64 {
        self.change.change()
    }

    fn __repr__(&self) -> String {
        let c = &self.change;
        format!(
            "MemoryChange({}, scope={:?}, label={:?})",
            byte_change_label(c.change()),
            c.row.scope,
            c.row.label
        )
    }
}

/// CPU and GPU memory at one moment, by scope and source line.
#[pyclass(name = "Memory", module = "em_lab.profiler", frozen)]
pub struct PyMemory {
    snapshot: MemorySnapshot,
}

#[pymethods]
impl PyMemory {
    #[getter]
    fn cpu_bytes(&self) -> u64 {
        self.snapshot.cpu_bytes
    }

    #[getter]
    fn cpu_peak_bytes(&self) -> u64 {
        self.snapshot.cpu_peak_bytes
    }

    #[getter]
    fn gpu_bytes(&self) -> Option<u64> {
        self.snapshot.gpu_bytes
    }

    #[getter]
    fn gpu_reserved_bytes(&self) -> Option<u64> {
        self.snapshot.gpu_reserved_bytes
    }

    #[getter]
    fn rows(&self) -> Vec<PyMemoryUsage> {
        let rows = self.snapshot.rows.iter().cloned();
        rows.map(|row| PyMemoryUsage { row }).collect()
    }

    fn by_line(&self) -> Self {
        Self {
            snapshot: self.snapshot.by_line(),
        }
    }

    fn changes_since(&self, before: &Self) -> Vec<PyMemoryChange> {
        let changes = self.snapshot.changes_since(&before.snapshot).into_iter();
        changes.map(|change| PyMemoryChange { change }).collect()
    }

    fn __str__(&self) -> String {
        self.snapshot.to_string()
    }

    fn __repr__(&self) -> String {
        let s = &self.snapshot;
        let gpu = s.gpu_bytes.map_or_else(|| "None".to_owned(), byte_label);
        format!("Memory(cpu={}, gpu={gpu})", byte_label(s.cpu_bytes))
    }
}

/// Lists the memory the solvers hold now, on the CPU and on the GPU of every live `GpuContext`.
#[pyfunction]
fn memory(py: Python<'_>) -> PyMemory {
    PyMemory {
        snapshot: py.detach(MemorySnapshot::take),
    }
}

/// Restarts every CPU peak from what is allocated now.
#[pyfunction]
fn reset_memory_peaks() {
    mem_track::reset_peaks();
}

/// Starts or stops capturing the call stacks of the solvers' CPU allocations.
#[pyfunction]
#[pyo3(signature = (on = true))]
fn capture_memory_lines(on: bool) {
    mem_track::capture::set_capturing(on);
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProfileSession>()?;
    m.add_class::<PyProfileScope>()?;
    m.add_class::<PyScopeStats>()?;
    m.add_class::<PyGpuUsage>()?;
    m.add_class::<PyProfile>()?;
    m.add_class::<PyRecording>()?;
    m.add_class::<PyMemoryUsage>()?;
    m.add_class::<PyMemoryChange>()?;
    m.add_class::<PyMemory>()?;
    m.add_function(wrap_pyfunction!(session, m)?)?;
    m.add_function(wrap_pyfunction!(scope, m)?)?;
    m.add_function(wrap_pyfunction!(record, m)?)?;
    m.add_function(wrap_pyfunction!(memory, m)?)?;
    m.add_function(wrap_pyfunction!(reset_memory_peaks, m)?)?;
    m.add_function(wrap_pyfunction!(capture_memory_lines, m)?)?;
    Ok(())
}
