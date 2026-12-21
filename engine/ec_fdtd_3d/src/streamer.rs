//! Buffered zero-stall GPU-to-CPU async field/slice streaming (`FieldStreamer`) and standalone
//! non-blocking field readbacks (`PendingFieldReadback`).
//!
//! Built directly on shared, cheaply cloneable `(FieldData, GpuStream)` handles so streaming
//! synchronizes with `Simulation::step()` purely through call order on the shared stream.

use gpu_common::memory::TrackedDevice as _;
use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

use cgmath::Vector3;
use gpu_common::{
    GpuContext, GpuError, GpuReadback, GpuStream, ReadbackDecoder,
    ndgpuarray::GpuBufferBinding,
    primitives::{AsNdArrayShape, Axis3D, HasAxis3D},
};
use ndarray::{ArrayD, IxDyn};

use crate::{
    error::{FdtdError, FdtdResult},
    field_component::FieldTarget,
    grid::FieldData,
    shaders::kernel_extract_subvolume::{ExtractParams, KernelExtractSubvolume},
};

/// Behaviour when [`FieldStreamer::capture`] is called while `max_in_flight` frames are already
/// buffered (in flight on GPU or waiting unread in the ready queue).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverflowPolicy {
    /// Drop the oldest buffered frame so GPU FDTD never stalls and consumers see fresh data.
    DropOldest,
    /// Skip the new capture so GPU FDTD never stalls while preserving older buffered frames.
    DropNewest,
    /// Wait for the oldest in-flight GPU frame to finish (native only; lossless offline capture).
    Block,
}

/// Specification of one 2D slice, 3D ROI, or full 3D field channel to extract from [`FieldData`].
///
/// All 3D coordinates (`offset`, `out_size`, `stride`, `field_shape`) use [`Vector3<usize>`] in
/// `(x, y, z)` order. Extracted outputs use C-order `(z, y, x)` (with the sliced axis squeezed
/// for 2D slices).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamChannelSpec {
    pub name: String,
    pub field: FieldTarget,
    /// Start index `(x, y, z)` inside the source field.
    pub offset: Vector3<usize>,
    /// Number of sampled elements `(out_x, out_y, out_z)`.
    pub out_size: Vector3<usize>,
    /// Sampling stride `(stride_x, stride_y, stride_z)` (each >= 1).
    pub stride: Vector3<usize>,
    /// Output ndarray C-order shape (2D for slices, 3D `[out_z, out_y, out_x]` for subvolumes).
    pub output_shape: Vec<usize>,
}

impl StreamChannelSpec {
    pub fn slice(
        name: impl Into<String>,
        field: FieldTarget,
        axis: Axis3D,
        index: usize,
        stride_2d: [usize; 2],
        field_shape: Vector3<usize>,
    ) -> FdtdResult<Self> {
        let [s0, s1] = stride_2d;
        if s0 == 0 || s1 == 0 {
            return Err(FdtdError::InvalidRange(format!(
                "Slice stride must be >= 1 on both axes (got {stride_2d:?})"
            )));
        }
        let (offset, out_size, stride, output_shape) = match axis {
            Axis3D::Z => {
                if index >= field_shape.z {
                    return Err(FdtdError::InvalidRange(format!(
                        "Z slice index {index} out of bounds for nz={}",
                        field_shape.z
                    )));
                }
                let ox = field_shape.x.div_ceil(s1);
                let oy = field_shape.y.div_ceil(s0);
                (
                    Vector3::new(0, 0, index),
                    Vector3::new(ox, oy, 1),
                    Vector3::new(s1, s0, 1),
                    vec![oy, ox],
                )
            }
            Axis3D::Y => {
                if index >= field_shape.y {
                    return Err(FdtdError::InvalidRange(format!(
                        "Y slice index {index} out of bounds for ny={}",
                        field_shape.y
                    )));
                }
                let ox = field_shape.x.div_ceil(s1);
                let oz = field_shape.z.div_ceil(s0);
                (
                    Vector3::new(0, index, 0),
                    Vector3::new(ox, 1, oz),
                    Vector3::new(s1, 1, s0),
                    vec![oz, ox],
                )
            }
            Axis3D::X => {
                if index >= field_shape.x {
                    return Err(FdtdError::InvalidRange(format!(
                        "X slice index {index} out of bounds for nx={}",
                        field_shape.x
                    )));
                }
                let oy = field_shape.y.div_ceil(s1);
                let oz = field_shape.z.div_ceil(s0);
                (
                    Vector3::new(index, 0, 0),
                    Vector3::new(1, oy, oz),
                    Vector3::new(1, s1, s0),
                    vec![oz, oy],
                )
            }
        };
        let spec = Self {
            name: name.into(),
            field,
            offset,
            out_size,
            stride,
            output_shape,
        };
        spec.validate(field_shape)?;
        Ok(spec)
    }

    pub fn subvolume(
        name: impl Into<String>,
        field: FieldTarget,
        offset: Vector3<usize>,
        box_size: Option<Vector3<usize>>,
        stride: Vector3<usize>,
        field_shape: Vector3<usize>,
    ) -> FdtdResult<Self> {
        for axis in Axis3D::ALL {
            if *stride.get_axis(axis) == 0 {
                return Err(FdtdError::InvalidRange(format!(
                    "Subvolume stride must be >= 1 on every axis (got {stride:?})"
                )));
            }
            if *offset.get_axis(axis) >= *field_shape.get_axis(axis) {
                return Err(FdtdError::InvalidRange(format!(
                    "Subvolume offset {offset:?} out of bounds for field size {field_shape:?}"
                )));
            }
        }
        let avail = Vector3::from_axes(|a| *field_shape.get_axis(a) - *offset.get_axis(a));
        let span = box_size.unwrap_or(avail);
        for axis in Axis3D::ALL {
            let s = *span.get_axis(axis);
            if s == 0 {
                return Err(FdtdError::InvalidRange(format!(
                    "Subvolume size must be > 0 on every axis (got {span:?})"
                )));
            }
            if s > *avail.get_axis(axis) {
                return Err(FdtdError::InvalidRange(format!(
                    "Subvolume offset {offset:?} + size {span:?} exceeds field size {field_shape:?}"
                )));
            }
        }
        let out_size = Vector3::from_axes(|a| span.get_axis(a).div_ceil(*stride.get_axis(a)));
        let spec = Self {
            name: name.into(),
            field,
            offset,
            out_size,
            stride,
            output_shape: out_size.into_ndarray_shape().to_vec(),
        };
        spec.validate(field_shape)?;
        Ok(spec)
    }

    pub fn full_field(
        name: impl Into<String>,
        field: FieldTarget,
        field_shape: Vector3<usize>,
    ) -> FdtdResult<Self> {
        Self::subvolume(
            name,
            field,
            Vector3::new(0, 0, 0),
            None,
            Vector3::new(1, 1, 1),
            field_shape,
        )
    }

    pub fn num_elements(&self) -> usize {
        self.out_size.x * self.out_size.y * self.out_size.z
    }

    pub fn validate(&self, field_shape: Vector3<usize>) -> FdtdResult<()> {
        for axis in Axis3D::ALL {
            let out = *self.out_size.get_axis(axis);
            let st = *self.stride.get_axis(axis);
            if out == 0 {
                return Err(FdtdError::InvalidRange(format!(
                    "Channel '{}' out_size must be > 0",
                    self.name
                )));
            }
            if st == 0 {
                return Err(FdtdError::InvalidRange(format!(
                    "Channel '{}' stride must be >= 1",
                    self.name
                )));
            }
            let max_idx = *self.offset.get_axis(axis) + (out - 1) * st;
            if max_idx >= *field_shape.get_axis(axis) {
                return Err(FdtdError::InvalidRange(format!(
                    "Channel '{}' max sample along {} ({max_idx}) exceeds field bound ({})",
                    self.name,
                    axis.label(),
                    field_shape.get_axis(axis)
                )));
            }
        }
        let expected_elems: usize = self.output_shape.iter().product();
        if expected_elems != self.num_elements() {
            return Err(FdtdError::InvalidRange(format!(
                "Channel '{}' output_shape {:?} product ({expected_elems}) != out_size product ({})",
                self.name,
                self.output_shape,
                self.num_elements()
            )));
        }
        Ok(())
    }

    pub(crate) fn is_full_contiguous(&self, field_shape: Vector3<usize>) -> bool {
        self.offset == Vector3::new(0, 0, 0)
            && self.stride == Vector3::new(1, 1, 1)
            && self.out_size == field_shape
    }

    pub(crate) fn to_extract_params(
        &self,
        field_shape: Vector3<usize>,
        dst_offset: u32,
        src_elem_stride: u32,
        src_elem_offset: u32,
    ) -> ExtractParams {
        ExtractParams {
            src_size_x: field_shape.x as u32,
            src_size_y: field_shape.y as u32,
            src_size_z: field_shape.z as u32,
            dst_offset,
            offset_x: self.offset.x as u32,
            offset_y: self.offset.y as u32,
            offset_z: self.offset.z as u32,
            src_elem_stride,
            out_size_x: self.out_size.x as u32,
            out_size_y: self.out_size.y as u32,
            out_size_z: self.out_size.z as u32,
            src_elem_offset,
            stride_x: self.stride.x as u32,
            stride_y: self.stride.y as u32,
            stride_z: self.stride.z as u32,
            _pad2: 0,
        }
    }
}

/// Completed multi-channel field snapshot delivered by [`FieldStreamer`].
#[derive(Clone, Debug)]
pub struct StreamFrame {
    pub step: usize,
    pub dropped_before: u64,
    pub fields: Vec<(String, ArrayD<f32>)>,
}

/// Decodes a packed `f32` slice/subvolume/field into a contiguous `ArrayD<f32>`.
#[derive(Clone, Debug)]
pub struct ArrayDDecoder {
    pub output_shape: Vec<usize>,
}

impl ReadbackDecoder for ArrayDDecoder {
    type Output = ArrayD<f32>;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let slice: &[f32] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("Field slice cast failed: {err}")))?;
        ArrayD::from_shape_vec(IxDyn(&self.output_shape), slice.to_vec())
            .map_err(|err| GpuError::Validation(format!("Field slice shape mismatch: {err}")))
    }
}

/// Decodes a multi-channel packed `FieldStreamer` staging buffer into a [`StreamFrame`].
#[derive(Clone, Debug)]
pub struct StreamFrameDecoder {
    pub step: usize,
    pub dropped_before: u64,
    pub layout: Vec<(String, usize, Vec<usize>)>,
}

impl ReadbackDecoder for StreamFrameDecoder {
    type Output = StreamFrame;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let all: &[f32] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("StreamFrame cast failed: {err}")))?;
        let mut fields = Vec::with_capacity(self.layout.len());
        for (name, offset, shape) in self.layout {
            let count: usize = shape.iter().product();
            let end = offset.checked_add(count).ok_or_else(|| {
                GpuError::Validation("StreamFrame channel offset overflow".to_owned())
            })?;
            if end > all.len() {
                return Err(GpuError::Validation(format!(
                    "StreamFrame channel '{name}' range {offset}..{end} exceeds buffer len {}",
                    all.len()
                )));
            }
            let arr = ArrayD::from_shape_vec(IxDyn(&shape), all[offset..end].to_vec()).map_err(
                |err| GpuError::Validation(format!("StreamFrame channel '{name}' shape: {err}")),
            )?;
            fields.push((name, arr));
        }
        Ok(StreamFrame {
            step: self.step,
            dropped_before: self.dropped_before,
            fields,
        })
    }
}

/// Encodes a pooled GPU-to-CPU extraction of any [`StreamChannelSpec`] from a borrowed
/// [`crate::grid::FieldSliceRef`] directly onto `stream`.
pub fn encode_read_slice(
    stream: &GpuStream,
    kernel: &KernelExtractSubvolume,
    src: crate::grid::FieldSliceRef<'_>,
    spec: &StreamChannelSpec,
) -> FdtdResult<GpuReadback<ArrayD<f32>>> {
    let field_shape = Vector3::from_ndarray_shape(&src.shape);
    spec.validate(field_shape)?;
    let num_elements = spec.num_elements();
    let byte_len = (num_elements * std::mem::size_of::<f32>()) as u64;

    let decoder = ArrayDDecoder {
        output_shape: spec.output_shape.clone(),
    };

    if src.elem_stride == 1 && spec.is_full_contiguous(field_shape) {
        Ok(stream.read_buffer(src.data, src.offset, byte_len, decoder)?)
    } else {
        let device = stream.device().clone();
        let gpu_dst = device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some("field_readback:gpu_dst"),
            size: byte_len.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut params = GpuBufferBinding::new(
            device,
            Some("field_readback:params"),
            Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            None,
        );
        params.cpu = spec.to_extract_params(field_shape, 0, src.elem_stride, src.elem_offset);
        params.stage_write(stream)?;

        let bind_group =
            kernel.create_bind_group(&params, src.data, src.offset, src.size, &gpu_dst);
        stream.with_encoder(|encoder| {
            let mut pass = gpu_common::profiler::begin_compute_pass(
                encoder,
                Some("field_readback:extract"),
            );
            kernel.dispatch_in_pass(&mut pass, &bind_group, num_elements as u32);
        });
        Ok(stream.read_buffer(&gpu_dst, 0, byte_len, decoder)?)
    }
}

/// Encodes a pooled GPU-to-CPU extraction of any [`StreamChannelSpec`] from [`FieldData`]
/// directly onto `stream`.
pub fn encode_read_channel(
    stream: &GpuStream,
    kernel: &KernelExtractSubvolume,
    field_data: &FieldData,
    spec: &StreamChannelSpec,
) -> FdtdResult<GpuReadback<ArrayD<f32>>> {
    let src = field_data.try_target_slice(spec.field).ok_or_else(|| {
        FdtdError::InvalidRange(format!(
            "{:?} buffers are discarded after baking; use Simulation::read_data",
            spec.field
        ))
    })?;
    encode_read_slice(stream, kernel, src, spec)
}

struct RegisteredChannel {
    spec: StreamChannelSpec,
    dst_offset: usize,
    params: GpuBufferBinding<ExtractParams>,
}

/// Multi-channel ring-buffered zero-stall GPU field streamer bound to a shared `(FieldData, GpuStream)`.
///
/// Packs all registered slice/ROI/field channels into one GPU submission and one pooled `MAP_READ`
/// staging buffer per captured frame, synchronized with `Simulation::step()` purely through call
/// order on the shared [`GpuStream`].
pub struct FieldStreamer {
    field_data: FieldData,
    stream: GpuStream,
    kernel: KernelExtractSubvolume,
    channels: Vec<RegisteredChannel>,
    total_elems: usize,
    gpu_scratch: Option<wgpu::Buffer>,
    in_flight: VecDeque<GpuReadback<StreamFrame>>,
    ready: VecDeque<StreamFrame>,
    max_in_flight: usize,
    overflow: OverflowPolicy,
    captured_frames: u64,
    dropped_frames: u64,
    finished: bool,
}

impl FieldStreamer {
    pub fn new(
        field_data: FieldData,
        stream: GpuStream,
        max_in_flight: usize,
        overflow: OverflowPolicy,
    ) -> Self {
        let kernel = KernelExtractSubvolume::new(stream.device().clone());
        Self {
            field_data,
            stream,
            kernel,
            channels: Vec::new(),
            total_elems: 0,
            gpu_scratch: None,
            in_flight: VecDeque::new(),
            ready: VecDeque::new(),
            max_in_flight: max_in_flight.max(1),
            overflow,
            captured_frames: 0,
            dropped_frames: 0,
            finished: false,
        }
    }

    pub fn field_data(&self) -> &FieldData {
        &self.field_data
    }

    pub fn set_field_data(&mut self, field_data: FieldData) {
        self.field_data = field_data;
    }

    pub fn stream(&self) -> &GpuStream {
        &self.stream
    }

    pub fn context(&self) -> &GpuContext {
        self.stream.context()
    }

    pub fn max_in_flight(&self) -> usize {
        self.max_in_flight
    }

    pub fn overflow(&self) -> OverflowPolicy {
        self.overflow
    }

    pub fn captured_frames(&self) -> u64 {
        self.captured_frames
    }

    pub fn dropped_frames(&self) -> u64 {
        self.dropped_frames
    }

    pub fn in_flight_count(&self) -> usize {
        self.in_flight.len()
    }

    pub fn ready_count(&self) -> usize {
        self.ready.len()
    }

    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    pub fn channel_names(&self) -> Vec<String> {
        self.channels.iter().map(|c| c.spec.name.clone()).collect()
    }

    pub fn is_finished(&self) -> bool {
        self.finished
    }

    pub fn finish(&mut self) {
        self.finished = true;
    }

    pub fn reset_stream(&mut self) {
        self.in_flight.clear();
        self.ready.clear();
        self.captured_frames = 0;
        self.dropped_frames = 0;
        self.finished = false;
    }

    pub fn add_channel(&mut self, spec: StreamChannelSpec) -> FdtdResult<usize> {
        let field_shape = self.field_data.target_shape(spec.field);
        spec.validate(field_shape)?;
        if self.channels.iter().any(|c| c.spec.name == spec.name) {
            return Err(FdtdError::InvalidRange(format!(
                "Duplicate stream channel name '{}'",
                spec.name
            )));
        }

        let dst_offset = self.total_elems;
        let elems = spec.num_elements();
        let mut params = GpuBufferBinding::new(
            self.stream.device().clone(),
            Some(&format!("field_streamer:params:{}", spec.name)),
            Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            None,
        );
        let src = self.field_data.try_target_slice(spec.field).ok_or_else(|| {
            FdtdError::InvalidRange(format!(
                "{:?} buffers are discarded after baking and cannot be streamed directly",
                spec.field
            ))
        })?;
        params.cpu =
            spec.to_extract_params(field_shape, dst_offset as u32, src.elem_stride, src.elem_offset);
        params.stage_write(&self.stream)?;

        self.channels.push(RegisteredChannel {
            spec,
            dst_offset,
            params,
        });
        self.total_elems += elems;
        Ok(self.channels.len() - 1)
    }

    pub fn clear_channels(&mut self) {
        self.channels.clear();
        self.total_elems = 0;
        self.gpu_scratch = None;
    }

    fn ensure_gpu_scratch(&mut self, byte_len: u64) {
        let needs_alloc = match &self.gpu_scratch {
            Some(buf) => buf.size() < byte_len,
            None => true,
        };
        if needs_alloc {
            self.gpu_scratch = Some(self.stream.device().tracked_buffer(&wgpu::BufferDescriptor {
                label: Some("field_streamer:gpu_scratch"),
                size: byte_len.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
    }

    /// Non-blockingly polls submitted frames and promotes completed in-flight frames to `ready`.
    pub fn poll(&mut self) -> usize {
        if !self.in_flight.is_empty() {
            self.stream.context().poll_once();
            while let Some(front) = self.in_flight.front_mut() {
                match front.try_take_if_submitted() {
                    Ok(Some(frame)) => {
                        self.in_flight.pop_front();
                        self.ready.push_back(frame);
                    }
                    Ok(None) => break,
                    Err(_) => {
                        self.in_flight.pop_front();
                    }
                }
            }
        }
        self.ready.len()
    }

    /// Encodes extraction + pooled readback of all registered channels onto `self.stream` and
    /// returns the standalone [`GpuReadback<StreamFrame>`] ticket directly (bypassing the ring).
    pub fn capture_ticket(&mut self) -> FdtdResult<Option<GpuReadback<StreamFrame>>> {
        gpu_common::profile_scope!("FieldStreamer::capture_ticket");
        if self.channels.is_empty() || self.total_elems == 0 {
            return Ok(None);
        }

        for ch in &mut self.channels {
            let field_shape = self.field_data.target_shape(ch.spec.field);
            ch.spec.validate(field_shape)?;
            let src = self
                .field_data
                .try_target_slice(ch.spec.field)
                .expect("validated channel target");
            let desired = ch.spec.to_extract_params(
                field_shape,
                ch.dst_offset as u32,
                src.elem_stride,
                src.elem_offset,
            );
            if bytemuck::bytes_of(&ch.params.cpu) != bytemuck::bytes_of(&desired) {
                ch.params.cpu = desired;
                ch.params.stage_write(&self.stream)?;
            }
        }

        let step = self.field_data.current_step();
        let byte_len = (self.total_elems * std::mem::size_of::<f32>()) as u64;
        let layout = self
            .channels
            .iter()
            .map(|c| (c.spec.name.clone(), c.dst_offset, c.spec.output_shape.clone()))
            .collect();
        let decoder = StreamFrameDecoder {
            step,
            dropped_before: self.dropped_frames,
            layout,
        };

        let single_full = self.channels.len() == 1
            && self
                .field_data
                .try_target_slice(self.channels[0].spec.field)
                .is_some_and(|s| s.elem_stride == 1)
            && self.channels[0]
                .spec
                .is_full_contiguous(self.field_data.target_shape(self.channels[0].spec.field));

        let readback = if single_full {
            let src = self
                .field_data
                .try_target_slice(self.channels[0].spec.field)
                .expect("validated channel target");
            self.stream.read_buffer(src.data, src.offset, byte_len, decoder)?
        } else {
            self.ensure_gpu_scratch(byte_len);
            let gpu_scratch = self.gpu_scratch.as_ref().unwrap();
            let bind_groups: Vec<(wgpu::BindGroup, u32)> = self
                .channels
                .iter()
                .map(|ch| {
                    let src = self
                        .field_data
                        .try_target_slice(ch.spec.field)
                        .expect("validated channel target");
                    let bg = self.kernel.create_bind_group(
                        &ch.params,
                        src.data,
                        src.offset,
                        src.size,
                        gpu_scratch,
                    );
                    (bg, ch.spec.num_elements() as u32)
                })
                .collect();

            self.stream.with_encoder(|encoder| {
                let mut pass = gpu_common::profiler::begin_compute_pass(
                    encoder,
                    Some("field_streamer:extract_all"),
                );
                for (bg, count) in &bind_groups {
                    self.kernel.dispatch_in_pass(&mut pass, bg, *count);
                }
            });

            self.stream.read_buffer(gpu_scratch, 0, byte_len, decoder)?
        };

        Ok(Some(readback))
    }

    /// Captures all registered channels into the bounded ring queue on `self.stream`.
    pub fn capture(&mut self) -> FdtdResult<bool> {
        gpu_common::profile_scope!("FieldStreamer::capture");
        if self.channels.is_empty() || self.total_elems == 0 {
            return Ok(false);
        }

        self.poll();

        if self.ready.len() + self.in_flight.len() >= self.max_in_flight {
            match self.overflow {
                OverflowPolicy::DropOldest => {
                    if self.ready.pop_front().is_some() || self.in_flight.pop_front().is_some() {
                        self.dropped_frames += 1;
                    }
                }
                OverflowPolicy::DropNewest => {
                    self.dropped_frames += 1;
                    return Ok(false);
                }
                OverflowPolicy::Block => {
                    #[cfg(not(target_arch = "wasm32"))]
                    {
                        while self.ready.len() + self.in_flight.len() >= self.max_in_flight {
                            if let Some(oldest) = self.in_flight.pop_front() {
                                if let Ok(frame) = oldest.wait_blocking() {
                                    self.ready.push_back(frame);
                                    break;
                                }
                            } else {
                                return Err(FdtdError::InvalidRange(
                                    "FieldStreamer ready queue is full in 'block' mode; consume frames before capturing more"
                                        .to_owned(),
                                ));
                            }
                        }
                    }
                    #[cfg(target_arch = "wasm32")]
                    {
                        self.dropped_frames += 1;
                        return Ok(false);
                    }
                }
            }
        }

        let Some(rb) = self.capture_ticket()? else {
            return Ok(false);
        };
        self.stream.flush();
        self.in_flight.push_back(rb);
        self.captured_frames += 1;
        Ok(true)
    }

    pub fn try_next(&mut self) -> Option<StreamFrame> {
        self.poll();
        self.ready.pop_front()
    }

    pub fn take_all_ready(&mut self) -> Vec<StreamFrame> {
        self.poll();
        self.ready.drain(..).collect()
    }

    pub fn on_next_ready(&self, f: impl FnOnce() + Send + 'static) -> bool {
        if !self.ready.is_empty() {
            f();
            return true;
        }
        if let Some(front) = self.in_flight.front() {
            front.on_ready(f);
            return true;
        }
        false
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_next(&mut self) -> Option<StreamFrame> {
        self.poll();
        if let Some(frame) = self.ready.pop_front() {
            return Some(frame);
        }
        while let Some(oldest) = self.in_flight.pop_front() {
            if let Ok(frame) = oldest.wait_blocking() {
                return Some(frame);
            }
        }
        None
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn drain(&mut self) -> Vec<StreamFrame> {
        let mut out = self.take_all_ready();
        while let Some(oldest) = self.in_flight.pop_front() {
            if let Ok(frame) = oldest.wait_blocking() {
                out.push(frame);
            }
        }
        out
    }

    pub fn next_frame(&mut self) -> NextFrameFuture<'_> {
        NextFrameFuture { streamer: self }
    }
}

/// Zero-spin `Future` returned by [`FieldStreamer::next_frame`].
pub struct NextFrameFuture<'a> {
    streamer: &'a mut FieldStreamer,
}

impl Future for NextFrameFuture<'_> {
    type Output = Option<StreamFrame>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let streamer = &mut self.get_mut().streamer;
        if let Some(frame) = streamer.ready.pop_front() {
            return Poll::Ready(Some(frame));
        }
        while let Some(front) = streamer.in_flight.front_mut() {
            match Pin::new(front).poll(cx) {
                Poll::Ready(Ok(frame)) => {
                    streamer.in_flight.pop_front();
                    return Poll::Ready(Some(frame));
                }
                Poll::Ready(Err(_)) => {
                    streamer.in_flight.pop_front();
                }
                Poll::Pending => return Poll::Pending,
            }
        }
        Poll::Ready(None)
    }
}
