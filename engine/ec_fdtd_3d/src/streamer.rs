//! Buffered zero-stall GPU-to-CPU async field/slice streaming (`FieldStreamer`) and standalone
//! non-blocking field readbacks (`PendingFieldReadback`).
//!
//! Uses a lightweight compute shader ([`KernelExtractSubvolume`], 2 storage buffers) to pack 2D
//! slices (along X, Y, or Z), 3D ROIs, or strided downsampled 3D volumes contiguously on the GPU
//! before copying into a reusable ring pool of `MAP_READ` staging buffers. Multiple channels are
//! packed into a single GPU submission and a single staging buffer per captured frame so FDTD
//! stepping is never stalled by Python visualization or I/O consumers.

use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

use gpu_common::{
    GpuContext, GpuError, GpuReadback, GpuStream, PollMode, ReadbackDecoder,
    ndgpuarray::{GpuBufferBinding, NdGpuArray},
    primitives::Axis3D,
};
use ndarray::{ArrayD, IxDyn};

use crate::{
    grid::{FieldView, Grid},
    probes::FieldComponent,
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

/// Specification of one 2D slice, 3D ROI, or full 3D field channel to extract from a [`Grid`].
///
/// Coordinates `offset`, `out_size`, and `stride` use `(x, y, z)` axis order, matching
/// [`crate::probes::ProbeSpec`]. Extracted NumPy/ndarray outputs use `(z, y, x)` C-order (with
/// the sliced axis squeezed for 2D slices), matching `Grid` field arrays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamChannelSpec {
    pub name: String,
    pub field: FieldComponent,
    /// Start index `[x, y, z]` inside the source field.
    pub offset: [usize; 3],
    /// Number of sampled elements `[out_x, out_y, out_z]`.
    pub out_size: [usize; 3],
    /// Sampling stride `[stride_x, stride_y, stride_z]` (each >= 1).
    pub stride: [usize; 3],
    /// Output ndarray shape (2D for slices, 3D for subvolumes / full fields).
    pub output_shape: Vec<usize>,
}

impl StreamChannelSpec {
    /// Builds a 2D slice channel along `axis` (`X`, `Y`, or `Z`) at `index` with optional 2D
    /// downsampling strides matching the 2D output shape:
    /// - `Z` slice -> shape `(out_y, out_x)`, `stride_2d = [stride_y, stride_x]`
    /// - `Y` slice -> shape `(out_z, out_x)`, `stride_2d = [stride_z, stride_x]`
    /// - `X` slice -> shape `(out_z, out_y)`, `stride_2d = [stride_z, stride_y]`
    pub fn slice(
        name: impl Into<String>,
        field: FieldComponent,
        axis: Axis3D,
        index: usize,
        stride_2d: [usize; 2],
        field_shape: [usize; 3],
    ) -> Result<Self, String> {
        let [nz, ny, nx] = field_shape;
        let [s0, s1] = stride_2d;
        if s0 == 0 || s1 == 0 {
            return Err(format!("Slice stride must be >= 1 on both axes (got {stride_2d:?})"));
        }
        let (offset, out_size, stride, output_shape) = match axis {
            Axis3D::Z => {
                if index >= nz {
                    return Err(format!("Z slice index {index} out of bounds for nz={nz}"));
                }
                let ox = nx.div_ceil(s1);
                let oy = ny.div_ceil(s0);
                ([0, 0, index], [ox, oy, 1], [s1, s0, 1], vec![oy, ox])
            }
            Axis3D::Y => {
                if index >= ny {
                    return Err(format!("Y slice index {index} out of bounds for ny={ny}"));
                }
                let ox = nx.div_ceil(s1);
                let oz = nz.div_ceil(s0);
                ([0, index, 0], [ox, 1, oz], [s1, 1, s0], vec![oz, ox])
            }
            Axis3D::X => {
                if index >= nx {
                    return Err(format!("X slice index {index} out of bounds for nx={nx}"));
                }
                let oy = ny.div_ceil(s1);
                let oz = nz.div_ceil(s0);
                ([index, 0, 0], [1, oy, oz], [1, s1, s0], vec![oz, oy])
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

    /// Builds a 3D ROI / strided downsampled subvolume channel with `(x, y, z)` coordinates.
    ///
    /// `size` specifies the **source box extent** `(box_x, box_y, box_z)` starting at `offset`
    /// (`None` spans to the end of the field). The extracted output has dimensions
    /// `(ceil(box_z / stride_z), ceil(box_y / stride_y), ceil(box_x / stride_x))`.
    pub fn subvolume(
        name: impl Into<String>,
        field: FieldComponent,
        offset: [usize; 3],
        box_size: Option<[usize; 3]>,
        stride: [usize; 3],
        field_shape: [usize; 3],
    ) -> Result<Self, String> {
        let [nz, ny, nx] = field_shape;
        if stride[0] == 0 || stride[1] == 0 || stride[2] == 0 {
            return Err(format!("Subvolume stride must be >= 1 on every axis (got {stride:?})"));
        }
        if offset[0] >= nx || offset[1] >= ny || offset[2] >= nz {
            return Err(format!(
                "Subvolume offset {offset:?} out of bounds for field size ({nx}, {ny}, {nz})"
            ));
        }
        let avail = [nx - offset[0], ny - offset[1], nz - offset[2]];
        let span = box_size.unwrap_or(avail);
        if span[0] == 0 || span[1] == 0 || span[2] == 0 {
            return Err(format!("Subvolume size must be > 0 on every axis (got {span:?})"));
        }
        if span[0] > avail[0] || span[1] > avail[1] || span[2] > avail[2] {
            return Err(format!(
                "Subvolume offset {offset:?} + size {span:?} exceeds field size ({nx}, {ny}, {nz})"
            ));
        }
        let ox = span[0].div_ceil(stride[0]);
        let oy = span[1].div_ceil(stride[1]);
        let oz = span[2].div_ceil(stride[2]);
        let spec = Self {
            name: name.into(),
            field,
            offset,
            out_size: [ox, oy, oz],
            stride,
            output_shape: vec![oz, oy, ox],
        };
        spec.validate(field_shape)?;
        Ok(spec)
    }

    /// Builds a full 3D field channel matching `field_shape = [nz, ny, nx]`.
    pub fn full_field(
        name: impl Into<String>,
        field: FieldComponent,
        field_shape: [usize; 3],
    ) -> Result<Self, String> {
        Self::subvolume(name, field, [0, 0, 0], None, [1, 1, 1], field_shape)
    }

    pub fn num_elements(&self) -> usize {
        self.out_size[0] * self.out_size[1] * self.out_size[2]
    }

    pub fn validate(&self, field_shape: [usize; 3]) -> Result<(), String> {
        let [nz, ny, nx] = field_shape;
        for ax in 0..3 {
            if self.out_size[ax] == 0 {
                return Err(format!("Channel '{}' out_size must be > 0", self.name));
            }
            if self.stride[ax] == 0 {
                return Err(format!("Channel '{}' stride must be >= 1", self.name));
            }
        }
        let max_x = self.offset[0] + (self.out_size[0] - 1) * self.stride[0];
        let max_y = self.offset[1] + (self.out_size[1] - 1) * self.stride[1];
        let max_z = self.offset[2] + (self.out_size[2] - 1) * self.stride[2];
        if max_x >= nx || max_y >= ny || max_z >= nz {
            return Err(format!(
                "Channel '{}' max sample ({max_x}, {max_y}, {max_z}) exceeds field bounds ({nx}, {ny}, {nz})",
                self.name
            ));
        }
        let expected_elems: usize = self.output_shape.iter().product();
        if expected_elems != self.num_elements() {
            return Err(format!(
                "Channel '{}' output_shape {:?} product ({expected_elems}) != out_size product ({})",
                self.name,
                self.output_shape,
                self.num_elements()
            ));
        }
        Ok(())
    }

    fn is_full_contiguous(&self, field_shape: [usize; 3]) -> bool {
        let [nz, ny, nx] = field_shape;
        self.offset == [0, 0, 0]
            && self.stride == [1, 1, 1]
            && self.out_size == [nx, ny, nz]
    }

    fn to_extract_params(&self, field_shape: [usize; 3], dst_offset: u32) -> ExtractParams {
        let [nz, ny, nx] = field_shape;
        ExtractParams {
            src_size_x: nx as u32,
            src_size_y: ny as u32,
            src_size_z: nz as u32,
            dst_offset,
            offset_x: self.offset[0] as u32,
            offset_y: self.offset[1] as u32,
            offset_z: self.offset[2] as u32,
            _pad0: 0,
            out_size_x: self.out_size[0] as u32,
            out_size_y: self.out_size[1] as u32,
            out_size_z: self.out_size[2] as u32,
            _pad1: 0,
            stride_x: self.stride[0] as u32,
            stride_y: self.stride[1] as u32,
            stride_z: self.stride[2] as u32,
            _pad2: 0,
        }
    }
}

/// Completed multi-channel field snapshot delivered by [`FieldStreamer`].
#[derive(Clone, Debug)]
pub struct StreamFrame {
    pub step: usize,
    /// Number of frames dropped by the ring overflow policy before this frame was captured.
    pub dropped_before: u64,
    /// Ordered `(channel_name, array)` pairs captured atomically at `step`.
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

/// Non-blocking single-channel GPU-to-CPU field readback (2D slice, 3D ROI, or full 3D field)
/// backed by [`GpuReadback`] and [`gpu_common::StagingPool`].
pub struct PendingFieldReadback {
    step: usize,
    field: FieldComponent,
    output_shape: Vec<usize>,
    readback: GpuReadback<ArrayD<f32>>,
}

impl PendingFieldReadback {
    pub fn step(&self) -> usize {
        self.step
    }

    pub fn field(&self) -> FieldComponent {
        self.field
    }

    pub fn shape(&self) -> &[usize] {
        &self.output_shape
    }

    pub fn is_consumed(&self) -> bool {
        self.readback.is_consumed()
    }

    /// Registers a one-shot wakeup callback invoked when the GPU readback finishes.
    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
        self.readback.on_ready(f);
    }

    /// Unwraps the underlying [`GpuReadback`].
    pub fn into_readback(self) -> GpuReadback<ArrayD<f32>> {
        self.readback
    }

    /// Polls the GPU non-blockingly and returns the extracted `f32` array once ready, or `None`
    /// if the copy/map is still in flight (or already consumed).
    pub fn try_take(&mut self) -> Option<ArrayD<f32>> {
        self.readback.try_take().ok().flatten()
    }

    /// Non-blocking poll preserving structured [`GpuError`]s.
    pub fn try_take_result(&mut self) -> Result<Option<ArrayD<f32>>, GpuError> {
        self.readback.try_take()
    }

    /// Explicitly waits for *this specific readback* to complete (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(self) -> Result<ArrayD<f32>, GpuError> {
        self.readback.wait_blocking()
    }

    /// Convenience blocking wait returning the decoded array directly (native only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_and_take(self) -> ArrayD<f32> {
        self.readback
            .wait_blocking()
            .expect("PendingFieldReadback failed")
    }
}

impl Future for PendingFieldReadback {
    type Output = Result<ArrayD<f32>, GpuError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.get_mut().readback).poll(cx)
    }
}

fn encode_read_array(
    stream: &mut GpuStream,
    kernel: &KernelExtractSubvolume,
    src: &NdGpuArray<f32, 3>,
    step: usize,
    spec: &StreamChannelSpec,
) -> Result<PendingFieldReadback, String> {
    let field_shape = src.shape;
    spec.validate(field_shape)?;
    let num_elements = spec.num_elements();
    let byte_len = (num_elements * std::mem::size_of::<f32>()) as u64;

    let decoder = ArrayDDecoder {
        output_shape: spec.output_shape.clone(),
    };

    let readback = if spec.is_full_contiguous(field_shape) {
        stream
            .read_buffer(&src.data, 0, byte_len, decoder)
            .map_err(|e| e.to_string())?
    } else {
        let device = stream.device().clone();
        let gpu_dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pending_field_readback:gpu_dst"),
            size: byte_len.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut params = GpuBufferBinding::new(
            device,
            Some("pending_field_readback:params"),
            Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            None,
        );
        params.cpu = spec.to_extract_params(field_shape, 0);
        params.stage_write(stream).map_err(|e| e.to_string())?;

        let bind_group = kernel.create_bind_group(&params, src, &gpu_dst);
        {
            let mut pass = stream
                .encoder()
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("pending_field_readback:extract"),
                    timestamp_writes: None,
                });
            kernel.dispatch_in_pass(&mut pass, &bind_group, num_elements as u32);
        }
        stream
            .read_buffer(&gpu_dst, 0, byte_len, decoder)
            .map_err(|e| e.to_string())?
    };

    Ok(PendingFieldReadback {
        step,
        field: spec.field,
        output_shape: spec.output_shape.clone(),
        readback,
    })
}

/// Encodes a pooled GPU-to-CPU extraction of any [`StreamChannelSpec`] (2D slice, 3D ROI/strided
/// subvolume, or full 3D field) from a [`Grid`] directly onto `stream`.
pub fn encode_read_channel(
    stream: &mut GpuStream,
    kernel: &KernelExtractSubvolume,
    grid: &Grid,
    step: usize,
    spec: &StreamChannelSpec,
) -> Result<PendingFieldReadback, String> {
    encode_read_array(stream, kernel, spec.field.array(grid), step, spec)
}

/// Encodes a pooled GPU-to-CPU extraction of any [`StreamChannelSpec`] from a [`FieldView`]
/// directly onto `stream` without borrowing [`Grid`] or `Simulation`.
pub fn encode_read_channel_view(
    stream: &mut GpuStream,
    kernel: &KernelExtractSubvolume,
    view: &FieldView,
    step: usize,
    spec: &StreamChannelSpec,
) -> Result<PendingFieldReadback, String> {
    encode_read_array(stream, kernel, view.field_array(spec.field), step, spec)
}

/// Starts a standalone non-blocking GPU-to-CPU extraction of any [`StreamChannelSpec`] (2D slice,
/// 3D ROI/strided subvolume, or full 3D field) on `ctx`.
pub fn begin_read_channel(
    ctx: &GpuContext,
    kernel: &KernelExtractSubvolume,
    grid: &Grid,
    step: usize,
    spec: &StreamChannelSpec,
) -> Result<PendingFieldReadback, String> {
    let mut stream = ctx.stream(Some("pending_field_readback"));
    let pending = encode_read_channel(&mut stream, kernel, grid, step, spec)?;
    stream.submit();
    Ok(pending)
}

/// Starts a standalone non-blocking GPU-to-CPU extraction from a [`FieldView`] on `ctx`.
pub fn begin_read_channel_view(
    ctx: &GpuContext,
    kernel: &KernelExtractSubvolume,
    view: &FieldView,
    step: usize,
    spec: &StreamChannelSpec,
) -> Result<PendingFieldReadback, String> {
    let mut stream = ctx.stream(Some("pending_field_readback"));
    let pending = encode_read_channel_view(&mut stream, kernel, view, step, spec)?;
    stream.submit();
    Ok(pending)
}

struct RegisteredChannel {
    spec: StreamChannelSpec,
    dst_offset: usize,
    params: GpuBufferBinding<ExtractParams>,
}

/// Multi-channel ring-buffered zero-stall GPU field streamer.
///
/// Packs all registered slice/ROI/field channels into one [`GpuStream`] submission and one pooled
/// `MAP_READ` staging buffer per captured step, decoupling high-speed GPU FDTD execution from
/// slower Rust, Python, or WASM consumers.
pub struct FieldStreamer {
    ctx: GpuContext,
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
    /// Creates a `FieldStreamer` sharing `ctx`'s pooled staging buffers and completion poller.
    pub fn with_context(
        ctx: GpuContext,
        max_in_flight: usize,
        overflow: OverflowPolicy,
    ) -> Self {
        let kernel = KernelExtractSubvolume::new(ctx.device.clone());
        Self {
            ctx,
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

    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        max_in_flight: usize,
        overflow: OverflowPolicy,
    ) -> Self {
        let ctx = GpuContext::from_device_queue(device, queue, PollMode::default_for_target());
        Self::with_context(ctx, max_in_flight, overflow)
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.ctx.device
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

    /// Marks the stream as finished so async consumers know no more frames will be captured.
    pub fn finish(&mut self) {
        self.finished = true;
    }

    /// Re-opens a finished streamer for a new run without removing registered channels.
    pub fn reset_stream(&mut self) {
        self.in_flight.clear();
        self.ready.clear();
        self.captured_frames = 0;
        self.dropped_frames = 0;
        self.finished = false;
    }

    fn add_channel_with_shape(
        &mut self,
        field_shape: [usize; 3],
        spec: StreamChannelSpec,
    ) -> Result<usize, String> {
        spec.validate(field_shape)?;
        if self.channels.iter().any(|c| c.spec.name == spec.name) {
            return Err(format!("Duplicate stream channel name '{}'", spec.name));
        }

        let dst_offset = self.total_elems;
        let elems = spec.num_elements();
        let mut params = GpuBufferBinding::new(
            self.ctx.device.clone(),
            Some(&format!("field_streamer:params:{}", spec.name)),
            Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            None,
        );
        params.cpu = spec.to_extract_params(field_shape, dst_offset as u32);
        params.write(&self.ctx.queue);

        self.channels.push(RegisteredChannel {
            spec,
            dst_offset,
            params,
        });
        self.total_elems += elems;
        Ok(self.channels.len() - 1)
    }

    /// Registers a validated channel on `grid` and returns its channel index.
    pub fn add_channel(&mut self, grid: &Grid, spec: StreamChannelSpec) -> Result<usize, String> {
        let field_shape = spec.field.shape(grid);
        self.add_channel_with_shape(field_shape, spec)
    }

    /// Registers a validated channel against a detached [`FieldView`] and returns its channel index.
    pub fn add_channel_view(
        &mut self,
        view: &FieldView,
        spec: StreamChannelSpec,
    ) -> Result<usize, String> {
        let field_shape = view.field_shape(spec.field);
        self.add_channel_with_shape(field_shape, spec)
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
            self.gpu_scratch = Some(self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("field_streamer:gpu_scratch"),
                size: byte_len.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
    }

    /// Non-blockingly polls the GPU and promotes all completed in-flight frames to `ready`.
    pub fn poll(&mut self) -> usize {
        if !self.in_flight.is_empty() {
            self.ctx.poll_once();
            while let Some(front) = self.in_flight.front_mut() {
                match front.try_take() {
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

    fn encode_capture_with<'a>(
        &mut self,
        stream: &mut GpuStream,
        step: usize,
        field_for: impl Fn(FieldComponent) -> &'a NdGpuArray<f32, 3>,
    ) -> Result<Option<GpuReadback<StreamFrame>>, String> {
        if self.channels.is_empty() || self.total_elems == 0 {
            return Ok(None);
        }

        // Validate current field bounds & stage any updated uniform params in stream order.
        for ch in &mut self.channels {
            let field_shape = field_for(ch.spec.field).shape;
            ch.spec.validate(field_shape)?;
            let desired = ch.spec.to_extract_params(field_shape, ch.dst_offset as u32);
            if bytemuck::bytes_of(&ch.params.cpu) != bytemuck::bytes_of(&desired) {
                ch.params.cpu = desired;
                ch.params.stage_write(stream).map_err(|e| e.to_string())?;
            }
        }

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

        // Fast path: single full contiguous 3D field -> direct GPU-to-staging copy, 0 compute!
        let readback = if self.channels.len() == 1
            && self.channels[0]
                .spec
                .is_full_contiguous(field_for(self.channels[0].spec.field).shape)
        {
            let src = field_for(self.channels[0].spec.field);
            stream
                .read_buffer(&src.data, 0, byte_len, decoder)
                .map_err(|e| e.to_string())?
        } else {
            self.ensure_gpu_scratch(byte_len);
            let gpu_scratch = self.gpu_scratch.as_ref().unwrap();
            let bind_groups: Vec<(wgpu::BindGroup, u32)> = self
                .channels
                .iter()
                .map(|ch| {
                    let src = field_for(ch.spec.field);
                    let bg = self.kernel.create_bind_group(&ch.params, src, gpu_scratch);
                    (bg, ch.spec.num_elements() as u32)
                })
                .collect();

            {
                let mut pass = stream
                    .encoder()
                    .begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("field_streamer:extract_all"),
                        timestamp_writes: None,
                    });
                for (bg, count) in &bind_groups {
                    self.kernel.dispatch_in_pass(&mut pass, bg, *count);
                }
            }

            stream
                .read_buffer(gpu_scratch, 0, byte_len, decoder)
                .map_err(|e| e.to_string())?
        };

        Ok(Some(readback))
    }

    /// Encodes extraction + pooled readback of all registered channels at `step` directly onto
    /// `stream`, returning a standalone [`GpuReadback<StreamFrame>`] without submitting `stream`.
    ///
    /// Returns `Ok(None)` if no channels are registered.
    pub fn encode_capture(
        &mut self,
        stream: &mut GpuStream,
        grid: &Grid,
        step: usize,
    ) -> Result<Option<GpuReadback<StreamFrame>>, String> {
        self.encode_capture_with(stream, step, |comp| comp.array(grid))
    }

    /// Encodes extraction + pooled readback of all registered channels from a detached
    /// [`FieldView`] directly onto `stream` without borrowing `Grid` or `Simulation`.
    pub fn encode_capture_view(
        &mut self,
        stream: &mut GpuStream,
        view: &FieldView,
        step: usize,
    ) -> Result<Option<GpuReadback<StreamFrame>>, String> {
        self.encode_capture_with(stream, step, |comp| view.field_array(comp))
    }

    fn capture_with<'a>(
        &mut self,
        step: usize,
        field_for: impl Fn(FieldComponent) -> &'a NdGpuArray<f32, 3>,
    ) -> Result<bool, String> {
        if self.channels.is_empty() || self.total_elems == 0 {
            return Ok(false);
        }

        // First reclaim any completed GPU frames without stalling.
        self.poll();

        // Enforce ring capacity `max_in_flight` across (ready + in_flight).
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
                                return Err(
                                    "FieldStreamer ready queue is full in 'block' mode; consume frames with poll()/try_next() before capturing more"
                                        .to_owned(),
                                );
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

        let mut stream = self.ctx.stream(Some("field_streamer:capture"));
        let Some(rb) = self.encode_capture_with(&mut stream, step, field_for)? else {
            return Ok(false);
        };
        stream.submit();

        self.in_flight.push_back(rb);
        self.captured_frames += 1;
        Ok(true)
    }

    /// Captures all registered channels at `step` in a single non-blocking GPU submission.
    ///
    /// Returns `true` if a frame was queued, or `false` if skipped (no channels registered or
    /// dropped under [`OverflowPolicy::DropNewest`]).
    pub fn capture(&mut self, grid: &Grid, step: usize) -> Result<bool, String> {
        self.capture_with(step, |comp| comp.array(grid))
    }

    /// Captures all registered channels from a detached [`FieldView`] at `step` in a single
    /// non-blocking GPU submission.
    pub fn capture_view(&mut self, view: &FieldView, step: usize) -> Result<bool, String> {
        self.capture_with(step, |comp| view.field_array(comp))
    }

    /// Non-blockingly returns the oldest ready frame, or `None` if none have completed yet.
    pub fn try_next(&mut self) -> Option<StreamFrame> {
        self.poll();
        self.ready.pop_front()
    }

    /// Non-blockingly drains all currently ready frames in chronological order.
    pub fn take_all_ready(&mut self) -> Vec<StreamFrame> {
        self.poll();
        self.ready.drain(..).collect()
    }

    /// Registers a one-shot callback invoked when the oldest in-flight frame completes (or
    /// immediately if a completed frame is already queued).
    ///
    /// Returns `true` if a frame was ready or in flight, or `false` if the streamer is currently
    /// idle (no ready or in-flight frames).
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

    /// Asynchronously awaits the next captured frame without polling or blocking the executor.
    ///
    /// Returns `None` if no frames are ready or currently in flight.
    pub async fn next_frame(&mut self) -> Option<StreamFrame> {
        if let Some(frame) = self.try_next() {
            return Some(frame);
        }
        while let Some(oldest) = self.in_flight.pop_front() {
            if let Ok(frame) = oldest.await {
                return Some(frame);
            }
        }
        None
    }

    /// Blocks until the next frame is ready (returns `None` if neither ready nor in-flight).
    ///
    /// Waits *only* on the oldest in-flight frame's `SubmissionIndex` rather than draining the
    /// entire GPU device.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_next(&mut self) -> Option<StreamFrame> {
        if let Some(frame) = self.try_next() {
            return Some(frame);
        }
        while let Some(oldest) = self.in_flight.pop_front() {
            if let Ok(frame) = oldest.wait_blocking() {
                return Some(frame);
            }
        }
        None
    }

    /// Waits for all remaining in-flight GPU frames and returns all buffered frames in order.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn drain(&mut self) -> Vec<StreamFrame> {
        let mut out = Vec::with_capacity(self.ready.len() + self.in_flight.len());
        while let Some(frame) = self.wait_next() {
            out.push(frame);
        }
        out
    }
}
