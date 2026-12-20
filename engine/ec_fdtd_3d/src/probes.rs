use gpu_common::memory::TrackedDevice as _;
use std::{
    collections::VecDeque,
    future::Future,
    ops::Range,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
};

use cgmath::Vector3;
use enum_map::{EnumMap, enum_map};
use gpu_common::{
    GpuError, GpuReadback, GpuStream, MaybeSend, ReadbackDecoder,
    ndgpuarray::GpuBufferBinding,
    primitives::{Axis3D, HasAxis3D},
};

use crate::{
    error::{FdtdError, FdtdResult},
    field_component::{FieldComponent, FieldVector, HasFieldComponents},
    grid::{FieldData, field_component_shape},
    shaders::{
        kernel_sample_edge_current_probe::KernelSampleEdgeCurrentProbes,
        kernel_sample_probes::{
            KernelSampleProbes, PROBE_COUNT_BYTE_OFFSET, ProbeDesc, ProbeParams,
        },
    },
};

static NEXT_BANK_ID: AtomicU64 = AtomicU64::new(1);

/// Default GPU batch size for recording probes (`batch_size = 1` triggers eager readback on every
/// sample, while larger values amortize GPU-to-CPU copy overhead).
pub const DEFAULT_PROBE_BATCH_SIZE: usize = 64;
/// Default circular staging ring depth per probe (>= 2 enables non-blocking double/triple buffering).
pub const DEFAULT_PROBE_RING_SLOTS: usize = 3;

/// Scalar reduction evaluated on GPU across a probe's 3D box.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeReduction {
    /// Sum of all field values in the box (e.g., line-integral port voltage or sheet current).
    Sum = 0,
    /// Arithmetic mean of all field values in the box.
    Mean = 1,
    /// Maximum absolute value `max(|v|)` in the box (stability / peak monitoring).
    MaxAbs = 2,
    /// Sum of squares `sum(v^2)` in the box (energy / power decay monitoring).
    SumSquares = 3,
}

/// Single timestamped sample decoded from a GPU probe readback.
///
/// Timestamps are computed on the CPU from `step as f64 * dt` (zero extra VRAM cost) so probes
/// started at different times or sampled at different cadences remain accurately aligned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProbeSample<T> {
    pub time: f64,
    pub value: T,
}

/// Spatial extent of a [`ProbeSpec`], either an explicit cell box or a domain-relative region
/// resolved against [`FieldData`] when registered with [`crate::Simulation::add_probe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeRegion {
    /// Explicit `[offset .. offset + size)` box on the target field component's Yee grid.
    Box {
        offset: Vector3<u32>,
        size: Vector3<u32>,
    },
    /// Entire staggered grid of the target field component.
    FullDomain,
    /// Non-PML interior of the target field component (equivalent to `FullDomain` when PML is off).
    Interior,
}

/// Descriptor for one scalar GPU probe evaluated over a [`ProbeRegion`] of a field.
///
/// Construct via the builder-pattern constructor [`ProbeSpec::new`] or one of the static recipe
/// helpers ([`ProbeSpec::point`], [`ProbeSpec::box_probe`], [`ProbeSpec::line_voltage`],
/// [`ProbeSpec::edge_current`], [`ProbeSpec::domain_energy`], [`ProbeSpec::interior_energy`],
/// [`ProbeSpec::domain_max_abs`]), chain any `.with_*` modifiers, and register via
/// `sim.add_probe(spec)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeSpec {
    pub label: String,
    pub field: FieldComponent,
    pub region: ProbeRegion,
    pub offset: Vector3<u32>,
    pub size: Vector3<u32>,
    pub reduction: ProbeReduction,
    /// Spatial subsampling stride along `(x, y, z)` (`(1, 1, 1)` visits every element).
    pub stride: Vector3<u32>,
    /// Number of samples accumulated in the GPU batch buffer before enqueuing a GPU-to-CPU copy.
    /// Set to `1` for immediate eager readbacks (e.g. energy decay monitors).
    pub batch_size: usize,
    /// Number of circular staging readback slots per probe (`>= 2` for non-blocking pipelining).
    pub ring_slots: usize,
    /// Whether decoded batches are appended to the probe handle's CPU history `Vec`.
    pub retain_history: bool,
    /// Optional pre-allocated capacity for the CPU history `Vec`.
    pub history_capacity: usize,
    /// When `false` (default), unread circular readback slots are never overwritten (native waits
    /// on the oldest in-flight slot; `wasm32` returns [`GpuError::RingFull`]).
    /// When `true`, the oldest unread slot is dropped and [`ProbeHandle::dropped_samples`] is
    /// incremented by the dropped batch size.
    pub allow_overwrite: bool,
}

impl ProbeSpec {
    /// Builder-pattern constructor starting with a 1x1x1 `Sum` probe at `(0, 0, 0)`.
    ///
    /// Chain `.with_offset(...)`, `.with_size(...)`, `.with_box(...)`, `.with_full_domain()`,
    /// `.with_interior()`, `.with_reduction(...)`, `.with_stride(...)`, `.with_batch_size(...)`,
    /// etc. to build any custom probe setup.
    pub fn new(label: impl Into<String>, field: FieldComponent) -> Self {
        Self::box_probe(
            label,
            field,
            Vector3::new(0, 0, 0),
            Vector3::new(1, 1, 1),
            ProbeReduction::Sum,
        )
    }

    pub fn point(label: impl Into<String>, field: FieldComponent, pos: Vector3<u32>) -> Self {
        Self::box_probe(label, field, pos, Vector3::new(1, 1, 1), ProbeReduction::Sum)
    }

    pub fn box_probe(
        label: impl Into<String>,
        field: FieldComponent,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        reduction: ProbeReduction,
    ) -> Self {
        Self {
            label: label.into(),
            field,
            region: ProbeRegion::Box { offset, size },
            offset,
            size,
            reduction,
            stride: Vector3::new(1, 1, 1),
            batch_size: DEFAULT_PROBE_BATCH_SIZE,
            ring_slots: DEFAULT_PROBE_RING_SLOTS,
            retain_history: true,
            history_capacity: 0,
            allow_overwrite: false,
        }
    }

    /// Line-integral voltage probe summing `length` consecutive edges along `axis` starting at `offset`.
    pub fn line_voltage(
        label: impl Into<String>,
        axis: Axis3D,
        offset: Vector3<u32>,
        length: u32,
    ) -> Self {
        let size = match axis {
            Axis3D::X => Vector3::new(length, 1, 1),
            Axis3D::Y => Vector3::new(1, length, 1),
            Axis3D::Z => Vector3::new(1, 1, length),
        };
        Self::box_probe(
            label,
            FieldComponent::Voltage(axis),
            offset,
            size,
            ProbeReduction::Sum,
        )
    }

    /// Circuital edge-current (`EdgeCurrent(axis)`) sum probe over `[offset .. offset + size)`.
    pub fn edge_current(
        label: impl Into<String>,
        axis: Axis3D,
        offset: Vector3<u32>,
        size: Vector3<u32>,
    ) -> Self {
        Self::box_probe(
            label,
            FieldComponent::EdgeCurrent(axis),
            offset,
            size,
            ProbeReduction::Sum,
        )
    }

    /// Whole-domain sum-of-squares energy probe for one field component.
    ///
    /// Bounds are resolved automatically against the simulation's [`FieldData`] on registration.
    pub fn domain_energy(label: impl Into<String>, field: FieldComponent) -> Self {
        Self::new(label, field)
            .with_full_domain()
            .with_reduction(ProbeReduction::SumSquares)
    }

    /// Non-PML interior sum-of-squares energy probe for one field component.
    ///
    /// Bounds are resolved automatically against the simulation's [`FieldData`] on registration.
    pub fn interior_energy(label: impl Into<String>, field: FieldComponent) -> Self {
        Self::new(label, field)
            .with_interior()
            .with_reduction(ProbeReduction::SumSquares)
    }

    /// Whole-domain `max(|v|)` probe for one field component.
    ///
    /// Bounds are resolved automatically against the simulation's [`FieldData`] on registration.
    pub fn domain_max_abs(label: impl Into<String>, field: FieldComponent) -> Self {
        Self::new(label, field)
            .with_full_domain()
            .with_reduction(ProbeReduction::MaxAbs)
    }

    pub fn with_offset(mut self, offset: Vector3<u32>) -> Self {
        self.offset = offset;
        self.region = ProbeRegion::Box {
            offset: self.offset,
            size: self.size,
        };
        self
    }

    pub fn with_size(mut self, size: Vector3<u32>) -> Self {
        self.size = size;
        self.region = ProbeRegion::Box {
            offset: self.offset,
            size: self.size,
        };
        self
    }

    pub fn with_box(mut self, offset: Vector3<u32>, size: Vector3<u32>) -> Self {
        self.offset = offset;
        self.size = size;
        self.region = ProbeRegion::Box { offset, size };
        self
    }

    pub fn with_region(mut self, region: ProbeRegion) -> Self {
        self.region = region;
        if let ProbeRegion::Box { offset, size } = region {
            self.offset = offset;
            self.size = size;
        }
        self
    }

    pub fn with_full_domain(self) -> Self {
        self.with_region(ProbeRegion::FullDomain)
    }

    pub fn with_interior(self) -> Self {
        self.with_region(ProbeRegion::Interior)
    }

    pub fn with_reduction(mut self, reduction: ProbeReduction) -> Self {
        self.reduction = reduction;
        self
    }

    pub fn with_stride(mut self, stride: Vector3<u32>) -> Self {
        self.stride = stride;
        self
    }

    pub fn with_uniform_stride(mut self, stride: u32) -> Self {
        self.stride = Vector3::new(stride, stride, stride);
        self
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub fn with_ring_slots(mut self, ring_slots: usize) -> Self {
        self.ring_slots = ring_slots;
        self
    }

    pub fn with_retain_history(mut self, retain_history: bool) -> Self {
        self.retain_history = retain_history;
        self
    }

    pub fn with_history_capacity(mut self, capacity: usize) -> Self {
        self.history_capacity = capacity;
        self
    }

    pub fn with_allow_overwrite(mut self, allow_overwrite: bool) -> Self {
        self.allow_overwrite = allow_overwrite;
        self
    }

    /// Resolves any domain-relative [`ProbeRegion`] (`FullDomain` or `Interior`) into concrete
    /// `offset` and `size` bounds for `field_data`.
    pub fn resolve(mut self, field_data: &FieldData) -> Self {
        match self.region {
            ProbeRegion::Box { offset, size } => {
                self.offset = offset;
                self.size = size;
            }
            ProbeRegion::FullDomain => {
                let grid_size = field_data.get_field_shape(self.field);
                self.offset = Vector3::new(0, 0, 0);
                self.size = grid_size.map(|v| v as u32);
            }
            ProbeRegion::Interior => {
                let grid_size = field_data.get_field_shape(self.field);
                if !field_data.pml.is_enabled() {
                    self.offset = Vector3::new(0, 0, 0);
                    self.size = grid_size.map(|v| v as u32);
                } else {
                    let thickness = &field_data.pml.thickness;
                    let offset = Vector3::from_axes(|axis| {
                        let t = thickness.get_axis(axis).neg;
                        t.min(grid_size.get_axis(axis).saturating_sub(1))
                    });
                    let size = Vector3::from_axes(|axis| {
                        let gs = grid_size.get_axis(axis);
                        let t = thickness.get_axis(axis);
                        let shrink = t.neg + t.pos;
                        let sz = gs.saturating_sub(shrink);
                        let off = offset.get_axis(axis);
                        sz.max(1).min(gs.saturating_sub(*off))
                    });
                    self.offset = offset.map(|v| v as u32);
                    self.size = size.map(|v| v as u32);
                }
            }
        }
        self
    }

    pub fn validate(&self, grid_size: Vector3<usize>) -> FdtdResult<()> {
        if self.size.x == 0 || self.size.y == 0 || self.size.z == 0 {
            return Err(FdtdError::InvalidProbe(format!(
                "Probe '{}' size must be >= 1 on every axis (got {:?})",
                self.label, self.size
            )));
        }
        if self.stride.x == 0 || self.stride.y == 0 || self.stride.z == 0 {
            return Err(FdtdError::InvalidProbe(format!(
                "Probe '{}' spatial stride must be >= 1 on every axis (got {:?})",
                self.label, self.stride
            )));
        }
        if self.batch_size == 0 {
            return Err(FdtdError::InvalidProbe(format!(
                "Probe '{}' batch_size must be >= 1 (got 0)",
                self.label
            )));
        }
        if self.ring_slots == 0 {
            return Err(FdtdError::InvalidProbe(format!(
                "Probe '{}' ring_slots must be >= 1 (got 0)",
                self.label
            )));
        }
        let field_size = field_component_shape(grid_size, self.field);
        let end = (self.offset + self.size).map(|v| v as usize);
        if end.x > field_size.x || end.y > field_size.y || end.z > field_size.z {
            return Err(FdtdError::InvalidProbe(format!(
                "Probe '{}' range ({}..{}, {}..{}, {}..{}) exceeds {:?} shape {:?}",
                self.label,
                self.offset.x,
                end.x,
                self.offset.y,
                end.y,
                self.offset.z,
                end.z,
                self.field,
                field_size,
            )));
        }
        Ok(())
    }
}

/// Descriptor for a 3-axis vector probe (`Vector3<f32>`) composed from three scalar axis probes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorProbeSpec {
    pub label: String,
    pub x: ProbeSpec,
    pub y: ProbeSpec,
    pub z: ProbeSpec,
}

impl VectorProbeSpec {
    /// Builder-pattern constructor starting with a 1x1x1 `Sum` vector probe at `(0, 0, 0)`.
    pub fn new(label: impl Into<String>, field: FieldVector) -> Self {
        Self::box_probe(
            label,
            field,
            Vector3::new(0, 0, 0),
            Vector3::new(1, 1, 1),
            ProbeReduction::Sum,
        )
    }

    pub fn point(label: impl Into<String>, field: FieldVector, pos: Vector3<u32>) -> Self {
        Self::box_probe(label, field, pos, Vector3::new(1, 1, 1), ProbeReduction::Sum)
    }

    pub fn box_probe(
        label: impl Into<String>,
        field: FieldVector,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        reduction: ProbeReduction,
    ) -> Self {
        let label = label.into();
        Self {
            x: ProbeSpec::box_probe(
                format!("{label}_x"),
                field.component(Axis3D::X),
                offset,
                size,
                reduction,
            ),
            y: ProbeSpec::box_probe(
                format!("{label}_y"),
                field.component(Axis3D::Y),
                offset,
                size,
                reduction,
            ),
            z: ProbeSpec::box_probe(
                format!("{label}_z"),
                field.component(Axis3D::Z),
                offset,
                size,
                reduction,
            ),
            label,
        }
    }

    /// Whole-domain sum-of-squares energy vector probe `(E_x, E_y, E_z)` using each axis's exact
    /// staggered Yee field shape (resolved on registration).
    pub fn domain_energy(label: impl Into<String>, field: FieldVector) -> Self {
        let label = label.into();
        Self {
            x: ProbeSpec::domain_energy(format!("{label}_x"), field.component(Axis3D::X)),
            y: ProbeSpec::domain_energy(format!("{label}_y"), field.component(Axis3D::Y)),
            z: ProbeSpec::domain_energy(format!("{label}_z"), field.component(Axis3D::Z)),
            label,
        }
    }

    /// Non-PML interior sum-of-squares energy vector probe `(E_x, E_y, E_z)` (resolved on registration).
    pub fn interior_energy(label: impl Into<String>, field: FieldVector) -> Self {
        let label = label.into();
        Self {
            x: ProbeSpec::interior_energy(format!("{label}_x"), field.component(Axis3D::X)),
            y: ProbeSpec::interior_energy(format!("{label}_y"), field.component(Axis3D::Y)),
            z: ProbeSpec::interior_energy(format!("{label}_z"), field.component(Axis3D::Z)),
            label,
        }
    }

    pub fn with_offset(mut self, offset: Vector3<u32>) -> Self {
        self.x = self.x.with_offset(offset);
        self.y = self.y.with_offset(offset);
        self.z = self.z.with_offset(offset);
        self
    }

    pub fn with_size(mut self, size: Vector3<u32>) -> Self {
        self.x = self.x.with_size(size);
        self.y = self.y.with_size(size);
        self.z = self.z.with_size(size);
        self
    }

    pub fn with_box(mut self, offset: Vector3<u32>, size: Vector3<u32>) -> Self {
        self.x = self.x.with_box(offset, size);
        self.y = self.y.with_box(offset, size);
        self.z = self.z.with_box(offset, size);
        self
    }

    pub fn with_region(mut self, region: ProbeRegion) -> Self {
        self.x = self.x.with_region(region);
        self.y = self.y.with_region(region);
        self.z = self.z.with_region(region);
        self
    }

    pub fn with_full_domain(self) -> Self {
        self.with_region(ProbeRegion::FullDomain)
    }

    pub fn with_interior(self) -> Self {
        self.with_region(ProbeRegion::Interior)
    }

    pub fn with_reduction(mut self, reduction: ProbeReduction) -> Self {
        self.x = self.x.with_reduction(reduction);
        self.y = self.y.with_reduction(reduction);
        self.z = self.z.with_reduction(reduction);
        self
    }

    pub fn with_stride(mut self, stride: Vector3<u32>) -> Self {
        self.x = self.x.with_stride(stride);
        self.y = self.y.with_stride(stride);
        self.z = self.z.with_stride(stride);
        self
    }

    pub fn with_uniform_stride(mut self, stride: u32) -> Self {
        self.x = self.x.with_uniform_stride(stride);
        self.y = self.y.with_uniform_stride(stride);
        self.z = self.z.with_uniform_stride(stride);
        self
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.x = self.x.with_batch_size(batch_size);
        self.y = self.y.with_batch_size(batch_size);
        self.z = self.z.with_batch_size(batch_size);
        self
    }

    pub fn with_ring_slots(mut self, ring_slots: usize) -> Self {
        self.x = self.x.with_ring_slots(ring_slots);
        self.y = self.y.with_ring_slots(ring_slots);
        self.z = self.z.with_ring_slots(ring_slots);
        self
    }

    pub fn with_retain_history(mut self, retain_history: bool) -> Self {
        self.x = self.x.with_retain_history(retain_history);
        self.y = self.y.with_retain_history(retain_history);
        self.z = self.z.with_retain_history(retain_history);
        self
    }

    pub fn with_history_capacity(mut self, capacity: usize) -> Self {
        self.x = self.x.with_history_capacity(capacity);
        self.y = self.y.with_history_capacity(capacity);
        self.z = self.z.with_history_capacity(capacity);
        self
    }

    pub fn with_allow_overwrite(mut self, allow_overwrite: bool) -> Self {
        self.x = self.x.with_allow_overwrite(allow_overwrite);
        self.y = self.y.with_allow_overwrite(allow_overwrite);
        self.z = self.z.with_allow_overwrite(allow_overwrite);
        self
    }
}

/// Decodes a packed batch of `f32` probe values and pairs them with their CPU timestamps.
struct ProbeBatchDecoder {
    times: Vec<f64>,
}

impl ReadbackDecoder for ProbeBatchDecoder {
    type Output = Vec<ProbeSample<f32>>;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let values: &[f32] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("Probe batch cast failed: {err}")))?;
        if values.len() != self.times.len() {
            return Err(GpuError::Validation(format!(
                "Probe batch length mismatch: got {} values for {} timestamps",
                values.len(),
                self.times.len()
            )));
        }
        Ok(self
            .times
            .into_iter()
            .zip(values.iter().copied())
            .map(|(time, value)| ProbeSample { time, value })
            .collect())
    }
}

struct InFlightBatch {
    readback: Option<GpuReadback<Vec<ProbeSample<f32>>>>,
    resolved: Option<Result<Vec<ProbeSample<f32>>, GpuError>>,
    batch_len: usize,
    appended_to_history: bool,
}

impl InFlightBatch {
    #[allow(clippy::arc_with_non_send_sync)]
    fn new(readback: GpuReadback<Vec<ProbeSample<f32>>>, batch_len: usize) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            readback: Some(readback),
            resolved: None,
            batch_len,
            appended_to_history: false,
        }))
    }

    /// Non-blockingly polls the underlying `GpuReadback`.
    /// When `auto_flush` is `false`, skips unsubmitted readbacks so callers building a stream
    /// batch never trigger a premature flush.
    fn try_resolve(batch: &Arc<Mutex<Self>>, auto_flush: bool) -> bool {
        let mut guard = batch.lock().unwrap_or_else(|e| e.into_inner());
        if guard.resolved.is_some() {
            return true;
        }
        let Some(rb) = guard.readback.as_mut() else {
            guard.resolved = Some(Err(GpuError::Cancelled));
            return true;
        };
        let poll_res = if auto_flush {
            rb.try_take()
        } else {
            rb.try_take_if_submitted()
        };
        match poll_res {
            Ok(Some(samples)) => {
                guard.readback = None;
                guard.resolved = Some(Ok(samples));
                true
            }
            Ok(None) => false,
            Err(err) => {
                guard.readback = None;
                guard.resolved = Some(Err(err));
                true
            }
        }
    }

    /// Blocks on native until this batch resolves (auto-flushing if needed).
    #[cfg(not(target_arch = "wasm32"))]
    fn wait_resolve(batch: &Arc<Mutex<Self>>) -> Result<Vec<ProbeSample<f32>>, GpuError> {
        let taken_rb = {
            let mut guard = batch.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(res) = &guard.resolved {
                return res.clone();
            }
            guard.readback.take()
        };
        let res = match taken_rb {
            Some(rb) => rb.wait_blocking(),
            None => Err(GpuError::Cancelled),
        };
        let mut guard = batch.lock().unwrap_or_else(|e| e.into_inner());
        guard.resolved = Some(res.clone());
        res
    }

    /// Registers a completion callback (auto-flushing the originating stream if unsubmitted).
    fn on_ready(batch: &Arc<Mutex<Self>>, f: impl FnOnce() + Send + 'static) {
        let guard = batch.lock().unwrap_or_else(|e| e.into_inner());
        if guard.resolved.is_some() {
            drop(guard);
            f();
            return;
        }
        if let Some(rb) = &guard.readback {
            rb.on_ready(f);
        } else {
            drop(guard);
            f();
        }
    }

    /// Polls this batch as a `Future`, storing its decoded result on completion.
    fn poll_future(
        batch: &Arc<Mutex<Self>>,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Vec<ProbeSample<f32>>, GpuError>> {
        let mut guard = batch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(res) = &guard.resolved {
            return Poll::Ready(res.clone());
        }
        let Some(rb) = guard.readback.as_mut() else {
            guard.resolved = Some(Err(GpuError::Cancelled));
            return Poll::Ready(Err(GpuError::Cancelled));
        };
        match Pin::new(rb).poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(res) => {
                guard.readback = None;
                guard.resolved = Some(res.clone());
                Poll::Ready(res)
            }
        }
    }

    /// Cancels an unread batch (used when `allow_overwrite = true` and the ring is full).
    fn cancel_overwrite(batch: &Arc<Mutex<Self>>) -> usize {
        let mut guard = batch.lock().unwrap_or_else(|e| e.into_inner());
        // Dropping `readback` safely defers unmap & returns staging buffer to StagingPool.
        let _ = guard.readback.take();
        if guard.resolved.is_none() {
            guard.resolved = Some(Err(GpuError::Cancelled));
        }
        if !guard.appended_to_history {
            guard.appended_to_history = true;
            guard.batch_len
        } else {
            0
        }
    }
}

struct ProbeState {
    in_flight: VecDeque<Arc<Mutex<InFlightBatch>>>,
    history: Vec<ProbeSample<f32>>,
    dropped_samples: usize,
}

pub(crate) struct ProbeShared {
    pub(crate) bank_id: u64,
    pub(crate) id: usize,
    pub(crate) spec: ProbeSpec,
    state: Mutex<ProbeState>,
}

impl ProbeShared {
    #[allow(clippy::arc_with_non_send_sync)]
    fn new(bank_id: u64, id: usize, spec: ProbeSpec) -> Arc<Self> {
        let history = Vec::with_capacity(spec.history_capacity);
        Arc::new(Self {
            bank_id,
            id,
            spec,
            state: Mutex::new(ProbeState {
                in_flight: VecDeque::new(),
                history,
                dropped_samples: 0,
            }),
        })
    }

    /// Drains all completed batches from the front of `in_flight` in strict FIFO order so
    /// `history` is always chronologically ordered.
    fn drain_ready(&self, auto_flush: bool) {
        loop {
            let front = {
                let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.in_flight.front().cloned()
            };
            let Some(batch) = front else {
                break;
            };
            if !InFlightBatch::try_resolve(&batch, auto_flush) {
                break;
            }
            self.commit_front_if_same(&batch);
        }
    }

    /// Commits a resolved `batch` to `history` if it is currently at the front of `in_flight`,
    /// preserving strict chronological order.
    fn commit_front_if_same(&self, target: &Arc<Mutex<InFlightBatch>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(front) = state.in_flight.front().cloned() {
            let mut b = front.lock().unwrap_or_else(|e| e.into_inner());
            let Some(res) = &b.resolved else {
                break;
            };
            if self.spec.retain_history && !b.appended_to_history {
                if let Ok(samples) = res {
                    state.history.extend_from_slice(samples);
                }
                b.appended_to_history = true;
            }
            drop(b);
            let popped = state.in_flight.pop_front();
            let _ = target;
            if popped.is_none() {
                break;
            }
        }
    }

    fn ensure_ring_capacity(&self) -> Result<(), GpuError> {
        // First reclaim any already-finished submitted slots without forcing a premature flush.
        self.drain_ready(false);

        loop {
            let oldest = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.in_flight.len() < self.spec.ring_slots {
                    return Ok(());
                }
                if self.spec.allow_overwrite {
                    let dropped_batch = state.in_flight.pop_front().expect("ring non-empty");
                    let dropped_count = InFlightBatch::cancel_overwrite(&dropped_batch);
                    state.dropped_samples += dropped_count;
                    continue;
                }
                state.in_flight.front().cloned()
            };

            let Some(oldest_batch) = oldest else {
                return Ok(());
            };

            #[cfg(not(target_arch = "wasm32"))]
            {
                // Native Option A: never overwrite unread values; auto-flush & wait for the oldest
                // in-flight slot to complete and drain into CPU history.
                let _ = InFlightBatch::wait_resolve(&oldest_batch);
                self.commit_front_if_same(&oldest_batch);
            }
            #[cfg(target_arch = "wasm32")]
            {
                // WASM Option B: cannot block; try one auto-flushed non-blocking poll and return
                // a structured `RingFull` error if the GPU hasn't finished yet.
                if InFlightBatch::try_resolve(&oldest_batch, true) {
                    self.commit_front_if_same(&oldest_batch);
                } else {
                    return Err(GpuError::RingFull(format!(
                        "Probe '{}' circular readback buffer ({} slots) is full and allow_overwrite is false",
                        self.spec.label, self.spec.ring_slots
                    )));
                }
            }
        }
    }

    fn push_in_flight(&self, batch: Arc<Mutex<InFlightBatch>>) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight.push_back(batch);
    }

    fn reset(&self) {
        let old = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.history.clear();
            state.dropped_samples = 0;
            std::mem::take(&mut state.in_flight)
        };
        for batch in old {
            let _ = InFlightBatch::cancel_overwrite(&batch);
        }
    }
}

/// Typed, cheaply `Clone`-able handle to a scalar GPU probe registered on a [`crate::simulation::Simulation`].
///
/// Owns shared access to its accumulated CPU history (`Vec<ProbeSample<f32>>`) and diagnostics
/// (`dropped_samples`, `in_flight_batches`) so handles can be passed freely to async tasks and
/// analysis helpers without borrowing `Simulation`.
#[derive(Clone)]
pub struct ProbeHandle {
    pub(crate) shared: Arc<ProbeShared>,
}

impl std::fmt::Debug for ProbeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProbeHandle")
            .field("id", &self.shared.id)
            .field("label", &self.shared.spec.label)
            .field("field", &self.shared.spec.field)
            .finish()
    }
}

impl PartialEq for ProbeHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.shared, &other.shared)
    }
}

impl Eq for ProbeHandle {}

impl ProbeHandle {
    pub fn id(&self) -> usize {
        self.shared.id
    }

    pub fn label(&self) -> &str {
        &self.shared.spec.label
    }

    pub fn spec(&self) -> &ProbeSpec {
        &self.shared.spec
    }

    /// Non-blockingly drains completed GPU batches into CPU history and returns a snapshot of all
    /// accumulated `(time, value)` samples so far.
    pub fn history(&self) -> Vec<ProbeSample<f32>> {
        self.shared.drain_ready(false);
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.history.clone()
    }

    /// Non-blockingly drains completed GPU batches and empties/returns the accumulated history.
    pub fn drain_history(&self) -> Vec<ProbeSample<f32>> {
        self.shared.drain_ready(false);
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut state.history)
    }

    /// Awaits all currently in-flight GPU batches for this probe (submitting them if needed) and
    /// returns the accumulated `(time, value)` history in chronological order. Samples that do not
    /// fill a batch yet are missing: flush the probe first to include them.
    pub async fn read_history(&self) -> Result<Vec<ProbeSample<f32>>, GpuError> {
        loop {
            let front = {
                let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
                state.in_flight.front().cloned()
            };
            let Some(batch) = front else {
                break;
            };
            let ticket = ProbeTicket::<f32>::Pending(ScalarPendingBatch {
                shared: Arc::clone(&self.shared),
                batch,
                consumed: false,
            });
            let _ = ticket.await?;
        }
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        Ok(state.history.clone())
    }

    /// Number of batches currently in flight in this probe's circular readback ring.
    pub fn in_flight_batches(&self) -> usize {
        self.shared.drain_ready(false);
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.in_flight.len()
    }

    /// Number of free circular readback ring slots currently available before backpressure applies.
    pub fn ring_available(&self) -> usize {
        if self.shared.spec.allow_overwrite {
            return usize::MAX;
        }
        self.shared
            .spec
            .ring_slots
            .saturating_sub(self.in_flight_batches())
    }

    /// Total number of samples dropped because `allow_overwrite` was enabled and the circular ring
    /// filled before the CPU/GPU retired the oldest slot.
    pub fn dropped_samples(&self) -> usize {
        let state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.dropped_samples
    }

    /// Clears the accumulated CPU history `Vec` and resets `dropped_samples` to 0.
    pub fn clear_history(&self) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.history.clear();
        state.dropped_samples = 0;
    }
}

/// Composite handle to a 3-axis vector probe (`Vector3<f32>`) backed by three scalar [`ProbeHandle`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VectorProbeHandle {
    pub label: String,
    pub x: ProbeHandle,
    pub y: ProbeHandle,
    pub z: ProbeHandle,
}

impl VectorProbeHandle {
    pub fn handles(&self) -> [&ProbeHandle; 3] {
        [&self.x, &self.y, &self.z]
    }

    pub fn history(&self) -> Vec<ProbeSample<Vector3<f32>>> {
        zip_vector_samples(&self.x.history(), &self.y.history(), &self.z.history())
    }

    pub async fn read_history(&self) -> Result<Vec<ProbeSample<Vector3<f32>>>, GpuError> {
        let hx = self.x.read_history().await?;
        let hy = self.y.read_history().await?;
        let hz = self.z.read_history().await?;
        Ok(zip_vector_samples(&hx, &hy, &hz))
    }

    pub fn dropped_samples(&self) -> usize {
        self.x.dropped_samples() + self.y.dropped_samples() + self.z.dropped_samples()
    }

    pub fn clear_history(&self) {
        self.x.clear_history();
        self.y.clear_history();
        self.z.clear_history();
    }
}

fn zip_vector_samples(
    xs: &[ProbeSample<f32>],
    ys: &[ProbeSample<f32>],
    zs: &[ProbeSample<f32>],
) -> Vec<ProbeSample<Vector3<f32>>> {
    let n = xs.len().min(ys.len()).min(zs.len());
    (0..n)
        .map(|i| ProbeSample {
            time: xs[i].time,
            value: Vector3::new(xs[i].value, ys[i].value, zs[i].value),
        })
        .collect()
}

/// Sealed backend trait allowing a single zero-overhead [`ProbeTicket<T>`] type for both scalar
/// (`f32`) and vector (`Vector3<f32>`) probes without dynamic dispatch.
pub trait ProbeValueType: Sized + MaybeSend + 'static {
    #[doc(hidden)]
    type Pending: Unpin + MaybeSend + 'static;

    #[doc(hidden)]
    fn try_take_pending(pending: &mut Self::Pending) -> Result<Option<Vec<ProbeSample<Self>>>, GpuError>;
    #[doc(hidden)]
    fn on_ready_pending(pending: &Self::Pending, f: impl FnOnce() + Send + 'static);
    #[doc(hidden)]
    #[cfg(not(target_arch = "wasm32"))]
    fn wait_pending(pending: Self::Pending) -> Result<Vec<ProbeSample<Self>>, GpuError>;
    #[doc(hidden)]
    fn poll_pending(
        pending: &mut Self::Pending,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Vec<ProbeSample<Self>>, GpuError>>;
}

pub struct ScalarPendingBatch {
    shared: Arc<ProbeShared>,
    batch: Arc<Mutex<InFlightBatch>>,
    consumed: bool,
}

impl ProbeValueType for f32 {
    type Pending = ScalarPendingBatch;

    fn try_take_pending(
        pending: &mut Self::Pending,
    ) -> Result<Option<Vec<ProbeSample<f32>>>, GpuError> {
        if pending.consumed {
            return Err(GpuError::AlreadyConsumed);
        }
        if !InFlightBatch::try_resolve(&pending.batch, true) {
            return Ok(None);
        }
        pending.shared.commit_front_if_same(&pending.batch);
        pending.consumed = true;
        let guard = pending.batch.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .resolved
            .clone()
            .unwrap_or(Err(GpuError::Cancelled))
            .map(Some)
    }

    fn on_ready_pending(pending: &Self::Pending, f: impl FnOnce() + Send + 'static) {
        if pending.consumed {
            f();
            return;
        }
        InFlightBatch::on_ready(&pending.batch, f);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_pending(mut pending: Self::Pending) -> Result<Vec<ProbeSample<f32>>, GpuError> {
        if pending.consumed {
            return Err(GpuError::AlreadyConsumed);
        }
        let res = InFlightBatch::wait_resolve(&pending.batch);
        pending.shared.commit_front_if_same(&pending.batch);
        pending.consumed = true;
        res
    }

    fn poll_pending(
        pending: &mut Self::Pending,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Vec<ProbeSample<f32>>, GpuError>> {
        if pending.consumed {
            return Poll::Ready(Err(GpuError::AlreadyConsumed));
        }
        match InFlightBatch::poll_future(&pending.batch, cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(res) => {
                pending.shared.commit_front_if_same(&pending.batch);
                pending.consumed = true;
                Poll::Ready(res)
            }
        }
    }
}

pub struct VectorPendingBatch {
    x: ScalarPendingBatch,
    y: ScalarPendingBatch,
    z: ScalarPendingBatch,
    x_done: Option<Vec<ProbeSample<f32>>>,
    y_done: Option<Vec<ProbeSample<f32>>>,
    z_done: Option<Vec<ProbeSample<f32>>>,
    consumed: bool,
}

impl ProbeValueType for Vector3<f32> {
    type Pending = VectorPendingBatch;

    fn try_take_pending(
        pending: &mut Self::Pending,
    ) -> Result<Option<Vec<ProbeSample<Vector3<f32>>>>, GpuError> {
        if pending.consumed {
            return Err(GpuError::AlreadyConsumed);
        }
        if pending.x_done.is_none()
            && let Some(v) = f32::try_take_pending(&mut pending.x)?
        {
            pending.x_done = Some(v);
        }
        if pending.y_done.is_none()
            && let Some(v) = f32::try_take_pending(&mut pending.y)?
        {
            pending.y_done = Some(v);
        }
        if pending.z_done.is_none()
            && let Some(v) = f32::try_take_pending(&mut pending.z)?
        {
            pending.z_done = Some(v);
        }
        if let (Some(xs), Some(ys), Some(zs)) = (&pending.x_done, &pending.y_done, &pending.z_done) {
            let out = zip_vector_samples(xs, ys, zs);
            pending.x_done = None;
            pending.y_done = None;
            pending.z_done = None;
            pending.consumed = true;
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }

    fn on_ready_pending(pending: &Self::Pending, f: impl FnOnce() + Send + 'static) {
        if pending.consumed {
            f();
            return;
        }
        // All 3 copies were recorded in order onto the same stream, so `z` completing implies
        // `x` and `y` have completed too.
        f32::on_ready_pending(&pending.z, f);
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn wait_pending(mut pending: Self::Pending) -> Result<Vec<ProbeSample<Vector3<f32>>>, GpuError> {
        if pending.consumed {
            return Err(GpuError::AlreadyConsumed);
        }
        let xs = match pending.x_done.take() {
            Some(v) => v,
            None => f32::wait_pending(pending.x)?,
        };
        let ys = match pending.y_done.take() {
            Some(v) => v,
            None => f32::wait_pending(pending.y)?,
        };
        let zs = match pending.z_done.take() {
            Some(v) => v,
            None => f32::wait_pending(pending.z)?,
        };
        pending.consumed = true;
        Ok(zip_vector_samples(&xs, &ys, &zs))
    }

    fn poll_pending(
        pending: &mut Self::Pending,
        cx: &mut Context<'_>,
    ) -> Poll<Result<Vec<ProbeSample<Vector3<f32>>>, GpuError>> {
        if pending.consumed {
            return Poll::Ready(Err(GpuError::AlreadyConsumed));
        }
        if pending.x_done.is_none() {
            match f32::poll_pending(&mut pending.x, cx) {
                Poll::Ready(Ok(v)) => pending.x_done = Some(v),
                Poll::Ready(Err(e)) => {
                    pending.consumed = true;
                    return Poll::Ready(Err(e));
                }
                Poll::Pending => {}
            }
        }
        if pending.y_done.is_none() {
            match f32::poll_pending(&mut pending.y, cx) {
                Poll::Ready(Ok(v)) => pending.y_done = Some(v),
                Poll::Ready(Err(e)) => {
                    pending.consumed = true;
                    return Poll::Ready(Err(e));
                }
                Poll::Pending => {}
            }
        }
        if pending.z_done.is_none() {
            match f32::poll_pending(&mut pending.z, cx) {
                Poll::Ready(Ok(v)) => pending.z_done = Some(v),
                Poll::Ready(Err(e)) => {
                    pending.consumed = true;
                    return Poll::Ready(Err(e));
                }
                Poll::Pending => {}
            }
        }
        if let (Some(xs), Some(ys), Some(zs)) = (&pending.x_done, &pending.y_done, &pending.z_done) {
            let out = zip_vector_samples(xs, ys, zs);
            pending.x_done = None;
            pending.y_done = None;
            pending.z_done = None;
            pending.consumed = true;
            Poll::Ready(Ok(out))
        } else {
            Poll::Pending
        }
    }
}

/// Ticket returned by every [`crate::simulation::Simulation::sample_probes`] /
/// [`crate::simulation::Simulation::flush_probes`] call.
///
/// - When the probe's GPU batch buffer did not fill (and was not flushed), returns
///   [`ProbeTicket::Empty`], which resolves immediately to `Ok(None)` with zero allocation.
/// - When a batch readback was staged, returns [`ProbeTicket::Pending`], which resolves to
///   `Ok(Some(Vec<ProbeSample<T>>))` once the GPU finishes the staging copy (auto-flushing the
///   originating [`GpuStream`] if needed so awaiting can never deadlock).
/// - Dropping a `ProbeTicket` **never** cancels recording into [`ProbeHandle::history`].
pub enum ProbeTicket<T: ProbeValueType = f32> {
    Empty,
    Pending(T::Pending),
}

impl<T: ProbeValueType> ProbeTicket<T> {
    /// Returns `true` if no GPU-to-CPU copy was triggered for this sample call.
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Non-blockingly polls for the batch result. Returns `Ok(None)` immediately if `Empty` or
    /// still in flight on GPU.
    pub fn try_take(&mut self) -> Result<Option<Vec<ProbeSample<T>>>, GpuError> {
        match self {
            Self::Empty => Ok(None),
            Self::Pending(p) => T::try_take_pending(p),
        }
    }

    /// Registers a completion callback invoked when the batch finishes (or immediately if `Empty`
    /// or already ready).
    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
        match self {
            Self::Empty => f(),
            Self::Pending(p) => T::on_ready_pending(p, f),
        }
    }

    /// Blocks on native until the batch resolves (returning `Ok(None)` immediately if `Empty`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(self) -> Result<Option<Vec<ProbeSample<T>>>, GpuError> {
        match self {
            Self::Empty => Ok(None),
            Self::Pending(p) => T::wait_pending(p).map(Some),
        }
    }
}

impl<T: ProbeValueType> Future for ProbeTicket<T> {
    type Output = Result<Option<Vec<ProbeSample<T>>>, GpuError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.get_mut() {
            Self::Empty => Poll::Ready(Ok(None)),
            Self::Pending(p) => match T::poll_pending(p, cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(Ok(samples)) => Poll::Ready(Ok(Some(samples))),
                Poll::Ready(Err(err)) => Poll::Ready(Err(err)),
            },
        }
    }
}

/// Geometry descriptor for registering a spatially co-located `(V, I)` planar transmission-line
/// port reference plane perpendicular to the X axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicrostripPortSpec {
    pub label: String,
    pub x_index: usize,
    pub trace_y_range: Range<usize>,
    pub sub_z_range: Range<usize>,
    pub trace_z_end: usize,
    pub loop_margin_y: usize,
    pub loop_margin_z: usize,
    pub spatial_average_x: bool,
    pub batch_size: usize,
}

impl MicrostripPortSpec {
    pub fn new(
        label: impl Into<String>,
        x_index: usize,
        trace_y_range: Range<usize>,
        sub_z_range: Range<usize>,
        trace_z_end: usize,
    ) -> Self {
        Self {
            label: label.into(),
            x_index,
            trace_y_range,
            sub_z_range,
            trace_z_end,
            loop_margin_y: 0,
            loop_margin_z: 0,
            spatial_average_x: true,
            batch_size: DEFAULT_PROBE_BATCH_SIZE,
        }
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub fn build_probe_specs(&self, grid_size: Vector3<usize>) -> FdtdResult<(ProbeSpec, ProbeSpec)> {
        let nx = grid_size.x;
        let ny = grid_size.y;
        let nz = grid_size.z;
        if self.spatial_average_x && self.x_index < 1 {
            return Err(FdtdError::InvalidPort(
                "x_index must be >= 1 when spatial_average_x is true".to_owned(),
            ));
        }
        if self.x_index >= nx {
            return Err(FdtdError::InvalidPort(format!(
                "x_index ({}) must be < nx ({nx})",
                self.x_index
            )));
        }
        if self.trace_y_range.is_empty() || self.trace_y_range.end > ny {
            return Err(FdtdError::InvalidPort(format!(
                "Invalid trace_y_range ({}..{}) for ny={ny}",
                self.trace_y_range.start, self.trace_y_range.end
            )));
        }
        if self.sub_z_range.is_empty() || self.sub_z_range.end > nz {
            return Err(FdtdError::InvalidPort(format!(
                "Invalid sub_z_range ({}..{}) for nz={nz}",
                self.sub_z_range.start, self.sub_z_range.end
            )));
        }

        let y_center = (self.trace_y_range.start + self.trace_y_range.end) / 2;
        let sub_height = self.sub_z_range.len();
        let j0 = self
            .trace_y_range
            .start
            .saturating_sub(self.loop_margin_y)
            .max(1);
        let j1 = (self.trace_y_range.end + self.loop_margin_y).min(ny.saturating_sub(1));
        let k0 = self.sub_z_range.end;
        let k1 = (self.trace_z_end + self.loop_margin_z).min(nz.saturating_sub(1));
        if k0 < 1 || k1 < k0 {
            return Err(FdtdError::InvalidPort(format!(
                "Invalid vertical cross-section bounds k0={k0}, k1={k1} for nz={nz}"
            )));
        }
        if j1 < j0 {
            return Err(FdtdError::InvalidPort(format!(
                "Invalid horizontal cross-section bounds j0={j0}, j1={j1} for ny={ny}"
            )));
        }

        let v_spec = ProbeSpec::line_voltage(
            format!("{}_v", self.label),
            Axis3D::Z,
            Vector3::new(self.x_index as u32, y_center as u32, self.sub_z_range.start as u32),
            sub_height as u32,
        )
        .with_batch_size(self.batch_size);

        let (i_x_off, i_x_len) = if self.spatial_average_x {
            ((self.x_index - 1) as u32, 2u32)
        } else {
            (self.x_index as u32, 1u32)
        };
        let i_spec = ProbeSpec::edge_current(
            format!("{}_i", self.label),
            Axis3D::X,
            Vector3::new(i_x_off, j0 as u32, k0 as u32),
            Vector3::new(i_x_len, (j1 - j0 + 1) as u32, (k1 - k0 + 1) as u32),
        )
        .with_batch_size(self.batch_size);

        Ok((v_spec, i_spec))
    }
}

/// Handle to the two GPU probes forming one spatially co-located `(V, I)` planar port plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortProbe {
    pub label: String,
    pub x_index: usize,
    pub v_probe: ProbeHandle,
    pub i_probe: ProbeHandle,
    pub spatial_average_x: bool,
}

impl PortProbe {
    pub fn handles(&self) -> [&ProbeHandle; 2] {
        [&self.v_probe, &self.i_probe]
    }

    /// Extracts `(V(t), I(t))` in `f64` from the probes' current accumulated CPU histories.
    pub fn extract_vi_from_history(&self) -> (Vec<f64>, Vec<f64>) {
        let vh = self.v_probe.history();
        let ih = self.i_probe.history();
        self.zip_vi(&vh, &ih)
    }

    /// Awaits all in-flight batches for both port probes and returns `(V(t), I(t))` in `f64`.
    pub async fn read_vi(&self) -> Result<(Vec<f64>, Vec<f64>), GpuError> {
        let vh = self.v_probe.read_history().await?;
        let ih = self.i_probe.read_history().await?;
        Ok(self.zip_vi(&vh, &ih))
    }

    fn zip_vi(&self, vh: &[ProbeSample<f32>], ih: &[ProbeSample<f32>]) -> (Vec<f64>, Vec<f64>) {
        let n = vh.len().min(ih.len());
        let i_scale = if self.spatial_average_x { 0.5f64 } else { 1.0f64 };
        let mut v = Vec::with_capacity(n);
        let mut i = Vec::with_capacity(n);
        for k in 0..n {
            v.push(vh[k].value as f64);
            i.push((ih[k].value as f64) * i_scale);
        }
        (v, i)
    }
}

struct RegisteredProbe {
    shared: Arc<ProbeShared>,
    arena_offset: usize,
    write_cursor: usize,
    pending_times: Vec<f64>,
}

struct ComponentProbeGroup {
    params: GpuBufferBinding<ProbeParams>,
    params_uploaded: bool,
    active_descs: wgpu::Buffer,
    active_descs_cap: usize,
    bind_group: Option<wgpu::BindGroup>,
    /// Probe IDs currently in `active_descs`, and the `output_index` each GPU slot holds after
    /// the last dispatch's `+1` auto-increment. When the next step matches both, no upload is needed.
    last_ids: Vec<usize>,
    last_next_output: Vec<u32>,
}

/// GPU-side dynamic probe bank supporting selective sampling, per-probe batching, circular
/// non-overwriting readback rings, and dynamic probe registration at any step.
pub(crate) struct ProbeBank {
    bank_id: u64,
    device: wgpu::Device,
    kernel_sample_probes: KernelSampleProbes,
    kernel_edge_current_probes: KernelSampleEdgeCurrentProbes,
    probes: Vec<RegisteredProbe>,
    arena: wgpu::Buffer,
    arena_len: usize,
    arena_cap: usize,
    groups: EnumMap<FieldComponent, ComponentProbeGroup>,
    scratch_ids: Vec<usize>,
    scratch_grouped: EnumMap<FieldComponent, Vec<ProbeDesc>>,
    scratch_grouped_ids: EnumMap<FieldComponent, Vec<usize>>,
}

impl ProbeBank {
    const INITIAL_ARENA_ELEMS: usize = 256;
    const INITIAL_ACTIVE_DESCS: usize = 16;

    pub fn new(device: wgpu::Device) -> Self {
        let bank_id = NEXT_BANK_ID.fetch_add(1, Ordering::Relaxed);
        let uniform_usage = Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let kernel_sample_probes = KernelSampleProbes::new(device.clone());
        let kernel_edge_current_probes = KernelSampleEdgeCurrentProbes::new(device.clone());

        let arena = Self::create_arena_buffer(&device, Self::INITIAL_ARENA_ELEMS);

        let make_group = |name: &str| ComponentProbeGroup {
            params: GpuBufferBinding::new(
                device.clone(),
                Some(&format!("probe_bank:{name}:params")),
                uniform_usage,
                None,
            ),
            params_uploaded: false,
            active_descs: Self::create_descs_buffer(&device, name, Self::INITIAL_ACTIVE_DESCS),
            active_descs_cap: Self::INITIAL_ACTIVE_DESCS,
            bind_group: None,
            last_ids: Vec::new(),
            last_next_output: Vec::new(),
        };

        let groups = enum_map! {
            FieldComponent::Voltage(Axis3D::X) => make_group("vx"),
            FieldComponent::Voltage(Axis3D::Y) => make_group("vy"),
            FieldComponent::Voltage(Axis3D::Z) => make_group("vz"),
            FieldComponent::Current(Axis3D::X) => make_group("ix"),
            FieldComponent::Current(Axis3D::Y) => make_group("iy"),
            FieldComponent::Current(Axis3D::Z) => make_group("iz"),
            FieldComponent::EdgeCurrent(Axis3D::X) => make_group("edge_ix"),
            FieldComponent::EdgeCurrent(Axis3D::Y) => make_group("edge_iy"),
            FieldComponent::EdgeCurrent(Axis3D::Z) => make_group("edge_iz"),
        };

        Self {
            bank_id,
            device,
            kernel_sample_probes,
            kernel_edge_current_probes,
            probes: Vec::new(),
            arena,
            arena_len: 0,
            arena_cap: Self::INITIAL_ARENA_ELEMS,
            groups,
            scratch_ids: Vec::new(),
            scratch_grouped: EnumMap::from_fn(|_| Vec::new()),
            scratch_grouped_ids: EnumMap::from_fn(|_| Vec::new()),
        }
    }

    fn create_arena_buffer(device: &wgpu::Device, cap_elems: usize) -> wgpu::Buffer {
        let byte_size = ((cap_elems.max(1)) * std::mem::size_of::<f32>()) as u64;
        device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_bank:arena"),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_descs_buffer(device: &wgpu::Device, name: &str, cap_descs: usize) -> wgpu::Buffer {
        let byte_size = ((cap_descs.max(1)) * std::mem::size_of::<ProbeDesc>()) as u64;
        device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("probe_bank:{name}:active_descs")),
            size: byte_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    pub fn len(&self) -> usize {
        self.probes.len()
    }

    pub fn handles(&self) -> Vec<ProbeHandle> {
        self.probes
            .iter()
            .map(|p| ProbeHandle {
                shared: Arc::clone(&p.shared),
            })
            .collect()
    }

    /// Dynamically registers a new probe at any point during simulation execution.
    pub fn add_probe(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        spec: ProbeSpec,
    ) -> FdtdResult<ProbeHandle> {
        gpu_common::profile_scope!("ProbeBank::add_probe");
        let spec = spec.resolve(field_data);
        spec.validate(field_data.grid_size)?;
        let id = self.probes.len();
        let arena_offset = self.arena_len;
        let needed = arena_offset + spec.batch_size;
        if needed > self.arena_cap {
            let new_cap = self.arena_cap.saturating_mul(2).max(needed);
            let new_arena = Self::create_arena_buffer(&self.device, new_cap);
            if self.arena_len > 0 {
                let copy_bytes = (self.arena_len * std::mem::size_of::<f32>()) as u64;
                stream.with_encoder(|enc| {
                    enc.copy_buffer_to_buffer(&self.arena, 0, &new_arena, 0, copy_bytes);
                });
            }
            self.arena = new_arena;
            self.arena_cap = new_cap;
            for group in self.groups.values_mut() {
                group.bind_group = None;
            }
        }
        self.arena_len = needed;

        let batch_cap = spec.batch_size;
        let shared = ProbeShared::new(self.bank_id, id, spec);
        self.probes.push(RegisteredProbe {
            shared: Arc::clone(&shared),
            arena_offset,
            write_cursor: 0,
            pending_times: Vec::with_capacity(batch_cap),
        });
        Ok(ProbeHandle { shared })
    }

    fn validate_handle(&self, handle: &ProbeHandle) -> Result<usize, GpuError> {
        if handle.shared.bank_id != self.bank_id || handle.shared.id >= self.probes.len() {
            return Err(GpuError::Validation(format!(
                "ProbeHandle '{}' does not belong to this Simulation",
                handle.shared.spec.label
            )));
        }
        Ok(handle.shared.id)
    }

    /// Samples an arbitrary subset of probes at `time`, dispatching one GPU pass per touched
    /// [`FieldComponent`] and staging a pooled circular-buffer readback for each probe whose
    /// GPU batch buffer becomes full.
    pub fn sample_probes(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        handles: &[&ProbeHandle],
        time: f64,
    ) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        if handles.is_empty() {
            return Ok(Vec::new());
        }

        self.scratch_ids.clear();
        for h in handles {
            let id = self.validate_handle(h)?;
            if self.scratch_ids.contains(&id) {
                return Err(GpuError::Validation(format!(
                    "Duplicate probe '{}' in single sample_probes call",
                    h.label()
                )));
            }
            self.scratch_ids.push(id);
        }

        // Pre-validate circular ring capacity BEFORE advancing any write_cursor or dispatching
        // GPU passes, so `Err(GpuError::RingFull)` on wasm32 leaves all probe state completely
        // untouched and retryable on the next frame.
        for &id in &self.scratch_ids {
            let p = &self.probes[id];
            if p.write_cursor + 1 >= p.shared.spec.batch_size {
                p.shared.ensure_ring_capacity()?;
            }
        }

        // Group requested probes by FieldComponent while assigning each its exact `output_index`.
        for component in FieldComponent::ALL {
            self.scratch_grouped[component].clear();
            self.scratch_grouped_ids[component].clear();
        }
        for &id in &self.scratch_ids {
            let p = &mut self.probes[id];
            let spec = &p.shared.spec;
            let output_index = (p.arena_offset + p.write_cursor) as u32;
            self.scratch_grouped_ids[spec.field].push(id);
            self.scratch_grouped[spec.field].push(ProbeDesc {
                offset_x: spec.offset.x,
                offset_y: spec.offset.y,
                offset_z: spec.offset.z,
                reduction: spec.reduction as u32,
                size_x: spec.size.x,
                size_y: spec.size.y,
                size_z: spec.size.z,
                output_index,
                stride_x: spec.stride.x,
                stride_y: spec.stride.y,
                stride_z: spec.stride.z,
                _pad: 0,
            });
            p.write_cursor += 1;
            p.pending_times.push(time);
        }

        // Stage descriptor/param uploads and ensure bind groups for all touched FieldComponents.
        let mut any_touched = false;
        for component in FieldComponent::ALL {
            let descs = &self.scratch_grouped[component];
            if descs.is_empty() {
                continue;
            }
            any_touched = true;
            let comp_ids = &self.scratch_grouped_ids[component];
            let count = descs.len();
            let count_u32 = count as u32;
            let group = &mut self.groups[component];

            if !group.params_uploaded {
                let (dx, dy, dz) = match component {
                    FieldComponent::Voltage(_) | FieldComponent::Current(_) => {
                        let s = field_data.get_field_shape(component);
                        (s.x as u32, s.y as u32, s.z as u32)
                    }
                    FieldComponent::EdgeCurrent(_) => (
                        field_data.grid_size.x as u32,
                        field_data.grid_size.y as u32,
                        field_data.grid_size.z as u32,
                    ),
                };
                group.params.cpu = ProbeParams {
                    data_size_x: dx,
                    data_size_y: dy,
                    data_size_z: dz,
                    probe_count: count_u32,
                };
                group.params.stage_write(stream)?;
                group.params_uploaded = true;
            } else if group.params.cpu.probe_count != count_u32 {
                group.params.cpu.probe_count = count_u32;
                stream.stage_pod(&group.params.gpu.data, PROBE_COUNT_BYTE_OFFSET, &count_u32)?;
            }

            if count > group.active_descs_cap {
                let new_cap = group.active_descs_cap.saturating_mul(2).max(count);
                group.active_descs =
                    Self::create_descs_buffer(&self.device, &format!("{component:?}"), new_cap);
                group.active_descs_cap = new_cap;
                group.bind_group = None;
                group.last_ids.clear();
                group.last_next_output.clear();
            }

            // Skip uploading `active_descs` if the GPU buffer already holds the exact probe list
            // and auto-incremented `output_index` values from the previous step.
            let gpu_matches = group.bind_group.is_some()
                && group.last_ids.as_slice() == comp_ids.as_slice()
                && group.last_next_output.len() == count
                && group
                    .last_next_output
                    .iter()
                    .zip(descs.iter())
                    .all(|(&expected, d)| expected == d.output_index);

            if gpu_matches {
                for next in &mut group.last_next_output {
                    *next += 1;
                }
            } else {
                stream.stage_write(&group.active_descs, 0, bytemuck::cast_slice(descs))?;
                group.last_ids.clear();
                group.last_ids.extend_from_slice(comp_ids);
                group.last_next_output.clear();
                group
                    .last_next_output
                    .extend(descs.iter().map(|d| d.output_index + 1));
            }

            if group.bind_group.is_none() {
                let bg = match component {
                    FieldComponent::Voltage(_) | FieldComponent::Current(_) => {
                        let field = field_data
                            .try_get_field_array(component)
                            .expect("Voltage/Current component must have GPU buffer");
                        self.kernel_sample_probes.create_bind_group(
                            &group.params,
                            field,
                            &group.active_descs,
                            &self.arena,
                        )
                    }
                    FieldComponent::EdgeCurrent(axis) => {
                        let (i_next, i_prev) = match axis {
                            Axis3D::X => (&field_data.current.z, &field_data.current.y),
                            Axis3D::Y => (&field_data.current.x, &field_data.current.z),
                            Axis3D::Z => (&field_data.current.y, &field_data.current.x),
                        };
                        self.kernel_edge_current_probes.create_bind_group(
                            &group.params,
                            i_next,
                            i_prev,
                            &group.active_descs,
                            &self.arena,
                        )
                    }
                };
                group.bind_group = Some(bg);
            }
        }

        // Dispatch every touched FieldComponent inside ONE compute pass (all write disjoint arena
        // slots and read fields read-only).
        if any_touched {
            stream.with_encoder(|encoder| {
                let mut compute_pass = gpu_common::profiler::begin_compute_pass(
                    encoder,
                    Some(self.kernel_sample_probes.pass_label()),
                );
                for component in FieldComponent::ALL {
                    let count = self.scratch_grouped[component].len() as u32;
                    if count == 0 {
                        continue;
                    }
                    let bind_group = self.groups[component].bind_group.as_ref().unwrap();
                    match component {
                        FieldComponent::Voltage(_) | FieldComponent::Current(_) => {
                            self.kernel_sample_probes.dispatch_in_pass(
                                &mut compute_pass,
                                count,
                                bind_group,
                            );
                        }
                        FieldComponent::EdgeCurrent(axis) => {
                            self.kernel_edge_current_probes.dispatch_in_pass(
                                &mut compute_pass,
                                axis,
                                count,
                                bind_group,
                            );
                        }
                    }
                }
            });
        }

        // Enqueue circular-ring readbacks for probes whose GPU batch buffer just filled.
        let mut tickets = Vec::with_capacity(self.scratch_ids.len());
        for i in 0..self.scratch_ids.len() {
            let id = self.scratch_ids[i];
            let is_full = {
                let p = &self.probes[id];
                p.write_cursor >= p.shared.spec.batch_size
            };
            if is_full {
                tickets.push(self.enqueue_batch_readback(stream, id)?);
            } else {
                tickets.push(ProbeTicket::Empty);
            }
        }
        Ok(tickets)
    }

    /// Returns the maximum number of consecutive `sample_probes(handles)` calls that can be
    /// encoded without hitting `GpuError::RingFull` (or blocking on native).
    pub fn max_samples_before_ring_full(&self, handles: &[&ProbeHandle]) -> usize {
        let mut limit = usize::MAX;
        for h in handles {
            let Ok(id) = self.validate_handle(h) else {
                continue;
            };
            let p = &self.probes[id];
            let spec = &p.shared.spec;
            if spec.allow_overwrite {
                continue;
            }
            let avail = h.ring_available();
            let batch_size = spec.batch_size.max(1);
            let before_next_flush = (batch_size - 1).saturating_sub(p.write_cursor);
            let cap = avail
                .saturating_mul(batch_size)
                .saturating_add(before_next_flush);
            limit = limit.min(cap);
        }
        limit
    }

    /// Forces a partial GPU-to-CPU batch readback for any requested probes that currently have
    /// buffered samples (`0 < write_cursor < batch_size`). Returns [`ProbeTicket::Empty`] for
    /// probes with zero buffered samples.
    pub fn flush_probes(
        &mut self,
        stream: &GpuStream,
        handles: &[&ProbeHandle],
    ) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        let mut ids = Vec::with_capacity(handles.len());
        for h in handles {
            ids.push(self.validate_handle(h)?);
        }
        // Pre-validate ring capacity atomically so wasm32 `RingFull` never half-flushes a set.
        for &id in &ids {
            if self.probes[id].write_cursor > 0 {
                self.probes[id].shared.ensure_ring_capacity()?;
            }
        }
        let mut tickets = Vec::with_capacity(ids.len());
        for id in ids {
            if self.probes[id].write_cursor > 0 {
                tickets.push(self.enqueue_batch_readback(stream, id)?);
            } else {
                tickets.push(ProbeTicket::Empty);
            }
        }
        Ok(tickets)
    }

    pub fn flush_all(&mut self, stream: &GpuStream) -> Result<Vec<ProbeTicket<f32>>, GpuError> {
        for probe in &self.probes {
            if probe.write_cursor > 0 {
                probe.shared.ensure_ring_capacity()?;
            }
        }
        let mut tickets = Vec::with_capacity(self.probes.len());
        for id in 0..self.probes.len() {
            if self.probes[id].write_cursor > 0 {
                tickets.push(self.enqueue_batch_readback(stream, id)?);
            } else {
                tickets.push(ProbeTicket::Empty);
            }
        }
        Ok(tickets)
    }

    pub fn sample_vector_probe(
        &mut self,
        stream: &GpuStream,
        field_data: &FieldData,
        handle: &VectorProbeHandle,
        time: f64,
    ) -> Result<ProbeTicket<Vector3<f32>>, GpuError> {
        let mut tickets =
            self.sample_probes(stream, field_data, &[&handle.x, &handle.y, &handle.z], time)?;
        combine_vector_tickets(tickets.drain(..))
    }

    pub fn flush_vector_probe(
        &mut self,
        stream: &GpuStream,
        handle: &VectorProbeHandle,
    ) -> Result<ProbeTicket<Vector3<f32>>, GpuError> {
        let mut tickets = self.flush_probes(stream, &[&handle.x, &handle.y, &handle.z])?;
        combine_vector_tickets(tickets.drain(..))
    }

    fn enqueue_batch_readback(
        &mut self,
        stream: &GpuStream,
        id: usize,
    ) -> Result<ProbeTicket<f32>, GpuError> {
        // Enforce circular ring capacity BEFORE scheduling the copy.
        let shared = Arc::clone(&self.probes[id].shared);
        shared.ensure_ring_capacity()?;

        let p = &mut self.probes[id];
        let count = p.write_cursor;
        debug_assert!(count > 0);
        let times = std::mem::take(&mut p.pending_times);
        p.write_cursor = 0;

        let src_offset = (p.arena_offset * std::mem::size_of::<f32>()) as u64;
        let byte_len = (count * std::mem::size_of::<f32>()) as u64;
        let rb = stream.read_buffer(&self.arena, src_offset, byte_len, ProbeBatchDecoder { times })?;

        let batch = InFlightBatch::new(rb, count);
        shared.push_in_flight(Arc::clone(&batch));

        Ok(ProbeTicket::Pending(ScalarPendingBatch {
            shared,
            batch,
            consumed: false,
        }))
    }

    pub fn reset(&mut self) {
        for p in &mut self.probes {
            p.write_cursor = 0;
            p.pending_times.clear();
            p.shared.reset();
        }
    }
}

fn combine_vector_tickets(
    mut iter: impl Iterator<Item = ProbeTicket<f32>>,
) -> Result<ProbeTicket<Vector3<f32>>, GpuError> {
    let tx = iter.next().expect("vector probe x ticket");
    let ty = iter.next().expect("vector probe y ticket");
    let tz = iter.next().expect("vector probe z ticket");
    match (tx, ty, tz) {
        (ProbeTicket::Empty, ProbeTicket::Empty, ProbeTicket::Empty) => Ok(ProbeTicket::Empty),
        (ProbeTicket::Pending(x), ProbeTicket::Pending(y), ProbeTicket::Pending(z)) => {
            Ok(ProbeTicket::Pending(VectorPendingBatch {
                x,
                y,
                z,
                x_done: None,
                y_done: None,
                z_done: None,
                consumed: false,
            }))
        }
        _ => Err(GpuError::Validation(
            "VectorProbeHandle axis probes have mismatched batch_size / flush alignment".to_owned(),
        )),
    }
}
