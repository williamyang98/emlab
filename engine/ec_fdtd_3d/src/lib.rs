pub mod circuit;
pub mod cpml;
pub mod error;
pub mod features;
pub mod field_component;
pub mod grid;
pub mod lumped;
pub mod mesher;
pub mod ntff;
pub mod probes;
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
    AIR_EPSILON_R, COPPER_SIGMA, DEFAULT_COURANT_NUMBER, FR4_EPSILON_R, FieldData, Grid,
    VACUUM_MU_R,
};
pub use lumped::{LumpedElement, LumpedKind, PecSheet};
pub use mesher::{Element, MeshGrid, MeshReport, Mesher, NodeBox, Region, Trace};
pub use ntff::{
    FacePhasors, FarFieldResult, FarFieldTicket, NtffFace, NtffProbeHandle, NtffProbeSpec,
    NtffRegion, NtffSurfaceData, NtffTicket,
};
pub use probes::{
    DEFAULT_PROBE_BATCH_SIZE, DEFAULT_PROBE_RING_SLOTS, MicrostripPortSpec, PortProbe,
    ProbeHandle, ProbeReduction, ProbeRegion, ProbeSample, ProbeSpec, ProbeTicket,
    VectorProbeHandle, VectorProbeSpec,
};
pub use render::{
    FieldRenderShader, ReadSpec, RenderTarget, RenderView, RgbaImage, TextureSpec, WriteSpec,
};
pub use runner::{Engine, MAX_INDUCTANCE, MAX_RESISTANCE, DiscreteScene, SourceHandle, SourceSpec};
pub use scene::{
    Aabb, ContinuousScene, FarFieldRegion, LinePort, Material, MaterialKind, Measure, Shape,
};
pub use simulation::{Probe, ProbeRegistration, Simulation};
pub use streamer::{FieldStreamer, OverflowPolicy, StreamChannelSpec, StreamFrame};
