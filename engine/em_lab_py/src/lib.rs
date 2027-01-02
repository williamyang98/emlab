//! Python / NumPy bindings for the solvers, built with `maturin` as the `em_lab` package.
//!
//! Everything lives in one extension module, `em_lab._native`, because PyO3 classes cannot be
//! shared between extensions. Each Rust module here registers one of its submodules, which a thin
//! Python module of the same name re-exports. The stubs in `python/em_lab/_native/` describe them.
//!
//! Without the `ui` feature (on by default), `em_lab.ui` is missing and nothing here links `egui` or
//! `winit`.

mod antenna_3d;
mod arrays;
mod board_power;
mod design_run;
mod electrostatic_2d;
mod electrothermal_25d;
mod fdtd_3d;
mod fields;
mod gpu;
mod line_design;
mod notify;
mod parse;
mod pcb_import;
mod pcb_stackup;
mod phased_array_3d;
mod planar_mom;
mod profiler;
mod rf_math;
mod transmission_line_2d;
mod transmission_line_3d;
#[cfg(feature = "ui")]
mod ui;
mod via_25d;
mod via_3d;

use ec_fdtd_3d::FdtdError;
use pyo3::{
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
};

/// Counts memory by the scope that allocated it, for `mem_track::snapshot`.
#[global_allocator]
static ALLOCATOR: mem_track::TrackingAllocator = mem_track::TrackingAllocator::new();

pub(crate) fn value_err(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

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
    add_submodule(m, "antenna_3d", antenna_3d::register)?;
    add_submodule(m, "board_power", board_power::register)?;
    add_submodule(m, "ec_fdtd_3d", fdtd_3d::register)?;
    add_submodule(m, "electrostatic_2d", electrostatic_2d::register)?;
    add_submodule(m, "electrothermal_25d", electrothermal_25d::register)?;
    add_submodule(m, "line_design", line_design::register)?;
    add_submodule(m, "pcb_import", pcb_import::register)?;
    add_submodule(m, "pcb_stackup", pcb_stackup::register)?;
    add_submodule(m, "phased_array_3d", phased_array_3d::register)?;
    add_submodule(m, "planar_mom", planar_mom::register)?;
    add_submodule(m, "profiler", profiler::register)?;
    add_submodule(m, "rf_math", rf_math::register)?;
    add_submodule(m, "transmission_line_2d", transmission_line_2d::register)?;
    add_submodule(m, "transmission_line_3d", transmission_line_3d::register)?;
    add_submodule(m, "via_25d", via_25d::register)?;
    add_submodule(m, "via_3d", via_3d::register)?;
    #[cfg(feature = "ui")]
    add_submodule(m, "ui", ui::register)?;
    m.add("HAS_UI", cfg!(feature = "ui"))?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
