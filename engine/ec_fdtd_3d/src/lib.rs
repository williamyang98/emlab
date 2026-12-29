//! A headless 3D Equivalent-Circuit FDTD solver on WebGPU compute (`kernel_*.wgsl`).
//!
//! # From geometry to a running simulation
//!
//! 1. **Declare** the structure in metres on a `ContinuousScene`: materials and shapes in
//!    painter's order, then ports, loads (`add_resistor`, `add_capacitor`, `add_inductor`,
//!    `add_short`), sources, probes, far-field boxes and `LinePort` measurement planes. Each
//!    returns a stable id.
//! 2. **Mesh** it with the `Mesher` builder: a graded grid (a wavelength rule, or a `resolution`
//!    in the densest material), the thirds rule at metal edges, per-axis `pml_axis` /
//!    `padding_axis`, PML clearance, and local refinement by box or shape id
//!    (@pitfall(PIT-007)). `Mesher::mesh` returns a `DiscreteScene` and a `MeshReport` (a
//!    per-id `Trace`, cell owners, mixed-cell composition and warnings); `Mesher::mesh_onto`
//!    reuses a given grid (another scene's, or `MeshGrid::uniform`).
//! 3. **Bake** the `DiscreteScene` (meshed ε/σ/μ and loss, spacing, PEC sheets, lumped elements and the
//!    declared features) into a `Simulation`, and look features up by id with
//!    `Simulation::source`, `probe`, `port`, `line_port` and `far_field`.
//!
//! # What runs on the GPU
//!
//! - A VRAM-only `Grid`, read out as detached `FieldData`, stepped at a configurable Courant
//!   number, with CFS-CPML on each face, zero-thickness PEC sheets and lumped RLC elements.
//! - Probes (`EdgeCurrent`, `PortProbe`, `interior_energy`, spatial stride, ring buffers).
//! - Six-face NTFF Huygens boxes with far-field reductions done on the GPU.
//! - `FieldRenderShader` / `RenderTarget` for drawing fields, and `FieldStreamer` for streaming
//!   slices and subvolumes back to the CPU.
//!
//! The `circuit` module reads back every edge R and C and face L of a baked simulation
//! (`PendingCircuit` into `CircuitArrays`) for inspection.

pub mod circuit;
pub mod cpml;
pub mod copper_loss;
pub mod current_factors;
pub mod cut_copper;
pub mod dielectric_loss;
pub mod error;
pub mod features;
pub mod field_component;
pub mod grid;
pub mod lumped;
pub mod mesher;
pub mod ntff;
pub mod probes;
pub mod pulsed_run;
pub mod render;
pub mod runner;
pub mod scene;
pub mod shaders;
pub mod simulation;
pub mod streamer;

pub use circuit::{
    CellCircuit, CircuitArrays, CircuitElement, CircuitQuantity, CircuitSlice, OPEN_RESISTANCE,
    PendingCircuit, format_circuit_value,
};
pub use error::{FdtdError, FdtdResult};

pub use features::{
    FarFieldId, LinePortId, LinePortSpec, LoadId, LumpedPortHandle, LumpedPortSpec, PortId,
    ProbeId, ScaledProbe, ScaledProbeSpec, SceneId, ShapeId, SourceId,
};
pub use field_component::{FieldComponent, FieldTarget, FieldVector, HasFieldComponents};
pub use grid::{
    AIR_EPSILON_R, COPPER_SIGMA, CellMaterials, CellValues, DEFAULT_COURANT_NUMBER, FR4_EPSILON_R,
    FieldData, Grid, VACUUM_MU_R,
};
pub use lumped::{LumpedElement, LumpedKind, PecSheet};
pub use mesher::{Element, MeshGrid, MeshReport, MeshSummary, Mesher, NodeBox, Region, Trace};
pub use ntff::{
    FacePhasors, FarFieldResult, FarFieldTicket, NtffFace, NtffProbeHandle, NtffProbeSpec,
    NtffRegion, NtffSurfaceData, NtffTicket,
};
pub use probes::{
    DEFAULT_PROBE_BATCH_SIZE, DEFAULT_PROBE_RING_SLOTS, MicrostripPortSpec, PortProbe,
    ProbeHandle, ProbeReduction, ProbeRegion, ProbeSample, ProbeSpec, ProbeTicket,
    VectorProbeHandle, VectorProbeSpec,
};
pub use pulsed_run::{Alongside, PulsedRun};
pub use render::{
    FieldRenderShader, ReadSpec, RenderTarget, RenderView, RgbaImage, TextureSpec, WriteSpec,
};
pub use runner::{Engine, MAX_INDUCTANCE, MAX_RESISTANCE, DiscreteScene, SourceHandle, SourceSpec};
pub use scene::{
    Aabb, ContinuousScene, FarFieldRegion, LinePort, Material, MaterialKind, Measure, Profile2d,
    Shape, ShapeMeta, ShapeRole,
};
pub use simulation::{Probe, ProbeRegistration, Simulation};
pub use streamer::{FieldStreamer, OverflowPolicy, StreamChannelSpec, StreamFrame};
