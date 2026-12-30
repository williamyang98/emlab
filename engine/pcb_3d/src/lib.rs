//! Boards in the 3D solver, [`ec_fdtd_3d`].
//!
//! - [`build_fdtd_scene`] turns a piece of a board into a 3D scene, with its copper, holes and dielectrics.
//! - [`Trace3dScene`] is a [`TraceSetup`](pcb_features::TraceSetup) with what is around it, and ports at its ends. Its TDR
//!   curve is found in one go, vias, branches and all, so it is what `pcb_impedance` is checked against.

mod board_scene;
pub mod error;
mod trace_3d;

pub use board_scene::{BoardCrop3d, BoardFdtdPort, BoardFdtdScene, build_fdtd_scene};
pub use error::Pcb3dError;
pub use trace_3d::{TdrDifference, Trace3dConfig, Trace3dResults, Trace3dScene, Trace3dSimulation};
