//! Python / NumPy bindings for the solvers, built with `maturin` as the `em_lab` package.
//!
//! Everything lives in one extension module, `em_lab._native`, because PyO3 classes cannot be
//! shared between extensions. Each Rust module here registers one of its submodules, which a thin
//! Python module of the same name re-exports:
//!
//! - **`em_lab.gpu`**: `GpuContext`, `GpuStream` and `GpuEvent`, shared by every GPU solver.
//! - **`em_lab.ec_fdtd_3d`**: the 3D EC-FDTD solver, from `ContinuousScene` and `Mesher` to
//!   `Simulation`, probes, ports, far field and `FieldStreamer`. Readbacks and tickets can be
//!   awaited from `asyncio`.
//! - **`em_lab.rf_math`**: the `rf_math` crate's formulas, pulses and S-parameter extraction.
//! - **`em_lab.profiler`**: recordings and named sessions of the CPU/GPU profiler.
//! - **`em_lab.ui`** (the `ui` feature, on by default): offscreen renderers, the live workbench
//!   `Window`, `inspect` and `run_visualiser`. Without the feature nothing here links `egui` or
//!   `winit`.

mod fdtd_3d;
mod gpu;
mod notify;
mod parse;
mod profiler;
mod rf_math;
#[cfg(feature = "ui")]
mod ui;

use ec_fdtd_3d::FdtdError;
use pyo3::{
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
};

pub(crate) fn fdtd_err_to_py(err: FdtdError) -> PyErr {
    match err {
        FdtdError::BufferTooLarge { .. } => PyMemoryError::new_err(err.to_string()),
        FdtdError::Gpu(_) => PyRuntimeError::new_err(err.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// Adds the submodule `em_lab._native.<name>`, also in `sys.modules` so that
/// `from em_lab._native.<name> import ...` finds it.
fn add_submodule(
    parent: &Bound<'_, PyModule>,
    name: &str,
    register: fn(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let py = parent.py();
    let qualified = format!("em_lab._native.{name}");
    let module = PyModule::new(py, &qualified)?;
    register(&module)?;
    parent.add(name, &module)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item(qualified, module)
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    add_submodule(m, "gpu", gpu::register)?;
    add_submodule(m, "ec_fdtd_3d", fdtd_3d::register)?;
    add_submodule(m, "profiler", profiler::register)?;
    add_submodule(m, "rf_math", rf_math::register)?;
    #[cfg(feature = "ui")]
    add_submodule(m, "ui", ui::register)?;
    m.add("HAS_UI", cfg!(feature = "ui"))?;
    Ok(())
}
