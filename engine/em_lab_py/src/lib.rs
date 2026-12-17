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
//! - **`em_lab.electrostatic_2d`**: the 2D electrostatic solver, from `ContinuousScene2d` and
//!   `Mesher2d` to potentials, capacitance matrices and quasi-TEM parameters.
//! - **`em_lab.pcb_stackup`**: the layers of a board, for the line and via designs below.
//! - **`em_lab.transmission_line_2d`** and **`em_lab.via_2d`**: PCB lines and vias solved from a
//!   config in 2D.
//! - **`em_lab.transmission_line_3d`**, **`em_lab.via_3d`** and **`em_lab.phased_array_3d`**: PCB
//!   lines, vias and patch arrays simulated from a config with the 3D EC-FDTD solver.
//! - **`em_lab.rf_math`**: the `rf_math` crate's formulas, pulses and S-parameter extraction.
//! - **`em_lab.profiler`**: recordings and named sessions of the CPU/GPU profiler.
//! - **`em_lab.ui`** (the `ui` feature, on by default): offscreen renderers, the live workbench
//!   `Window`, `inspect` and `run_visualiser`. Without the feature nothing here links `egui` or
//!   `winit`.

mod design_run;
mod electrostatic_2d;
mod fdtd_3d;
mod fields;
mod gpu;
mod notify;
mod parse;
mod pcb_stackup;
mod phased_array_3d;
mod profiler;
mod rf_math;
mod transmission_line_2d;
mod transmission_line_3d;
#[cfg(feature = "ui")]
mod ui;
mod via_2d;
mod via_3d;

use ec_fdtd_3d::FdtdError;
use pyo3::{
    exceptions::{PyMemoryError, PyRuntimeError, PyValueError},
    prelude::*,
};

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
    add_submodule(m, "ec_fdtd_3d", fdtd_3d::register)?;
    add_submodule(m, "electrostatic_2d", electrostatic_2d::register)?;
    add_submodule(m, "pcb_stackup", pcb_stackup::register)?;
    add_submodule(m, "phased_array_3d", phased_array_3d::register)?;
    add_submodule(m, "profiler", profiler::register)?;
    add_submodule(m, "rf_math", rf_math::register)?;
    add_submodule(m, "transmission_line_2d", transmission_line_2d::register)?;
    add_submodule(m, "transmission_line_3d", transmission_line_3d::register)?;
    add_submodule(m, "via_2d", via_2d::register)?;
    add_submodule(m, "via_3d", via_3d::register)?;
    #[cfg(feature = "ui")]
    add_submodule(m, "ui", ui::register)?;
    m.add("HAS_UI", cfg!(feature = "ui"))?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
