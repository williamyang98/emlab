//! `em_lab.profiler`: named sessions in the process-wide CPU/GPU profiler.

use pyo3::{prelude::*, types::PyAny};

/// RAII profiler session guard exposed to Python as a context manager (`with em_lab.profiler.session("run"):`).
///
/// Marks a named stretch of work in the process-wide profiler. When the profiler is in
/// "Only during runs" mode (the default), recording starts when the session is created and stops
/// when it exits (or `.stop()` / `.close()` is called). Works with or without a `Window`.
#[pyclass(name = "ProfileSession", module = "em_lab.profiler")]
pub struct PyProfileSession {
    name: String,
    session: Option<gpu_common::profiler::ProfileSession>,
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
/// Use `with em_lab.profiler.session("my_run"):` around your simulation stepping loop so the
/// profiler records only the run and stops automatically when the loop exits.
#[pyfunction]
#[pyo3(signature = (name = "python"))]
fn session(name: &str) -> PyProfileSession {
    PyProfileSession {
        name: name.to_owned(),
        session: Some(gpu_common::profiler::session(name.to_owned())),
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyProfileSession>()?;
    m.add_function(wrap_pyfunction!(session, m)?)?;
    Ok(())
}
