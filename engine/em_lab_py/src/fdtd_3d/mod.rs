//! `em_lab.ec_fdtd_3d`: the 3D EC-FDTD solver. Declare a `ContinuousScene`, mesh it with `Mesher`,
//! bake the `DiscreteScene` into a `Simulation`, and step it on a `GpuStream`.

mod discrete;
mod field_data;
mod ntff;
mod probes;
mod scene;
mod simulation;
mod streamer;
mod transfer;

use pyo3::prelude::*;

pub(crate) use discrete::PyDiscreteScene;
pub(crate) use field_data::{PyFieldData, extract_field_data_and_stream};
pub(crate) use ntff::*;
pub(crate) use probes::*;
pub(crate) use scene::*;
pub(crate) use simulation::PySimulation;
pub(crate) use streamer::{PyArrayReadback, PyFieldStreamer, PyStreamFrame, PyStreamFrameReadback};
pub(crate) use transfer::{PyReadSpec, PyWriteSpec};

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PySceneId>()?;
    m.add_class::<PyMaterial>()?;
    m.add_class::<PyShape>()?;
    m.add_class::<PyContinuousScene>()?;
    m.add_class::<PyMesher>()?;
    m.add_class::<PyMeshGrid>()?;
    m.add_class::<PyMeshReport>()?;
    m.add_class::<PyDiscreteScene>()?;
    m.add_class::<PySimulation>()?;
    m.add_class::<PyFieldData>()?;
    m.add_class::<PySourceHandle>()?;
    m.add_class::<PyScaledProbe>()?;
    m.add_class::<PyLumpedPort>()?;
    m.add_class::<PyPortProbe>()?;
    m.add_class::<PyProbeSpec>()?;
    m.add_class::<PyProbeHandle>()?;
    m.add_class::<PyProbeTicket>()?;
    m.add_class::<PyVectorProbeSpec>()?;
    m.add_class::<PyVectorProbeHandle>()?;
    m.add_class::<PyVectorProbeTicket>()?;
    m.add_class::<PyNtffProbeSpec>()?;
    m.add_class::<PyNtffProbeHandle>()?;
    m.add_class::<PyNtffTicket>()?;
    m.add_class::<PyNtffSurfaceData>()?;
    m.add_class::<PyFacePhasors>()?;
    m.add_class::<PyFarFieldResult>()?;
    m.add_class::<PyFarFieldTicket>()?;
    m.add_class::<PyWriteSpec>()?;
    m.add_class::<PyReadSpec>()?;
    m.add_class::<PyArrayReadback>()?;
    m.add_class::<PyStreamFrame>()?;
    m.add_class::<PyStreamFrameReadback>()?;
    m.add_class::<PyFieldStreamer>()?;
    m.add("AIR_EPSILON_R", ec_fdtd_3d::AIR_EPSILON_R)?;
    m.add("FR4_EPSILON_R", ec_fdtd_3d::FR4_EPSILON_R)?;
    m.add("VACUUM_MU_R", ec_fdtd_3d::VACUUM_MU_R)?;
    m.add("COPPER_SIGMA", ec_fdtd_3d::COPPER_SIGMA)?;
    m.add("DEFAULT_COURANT_NUMBER", ec_fdtd_3d::DEFAULT_COURANT_NUMBER)?;
    m.add("DEFAULT_PROBE_BATCH_SIZE", ec_fdtd_3d::DEFAULT_PROBE_BATCH_SIZE)?;
    m.add("DEFAULT_PROBE_RING_SLOTS", ec_fdtd_3d::DEFAULT_PROBE_RING_SLOTS)?;
    Ok(())
}
