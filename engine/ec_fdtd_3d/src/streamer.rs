//! Buffered zero-stall GPU-to-CPU async field/slice streaming (`FieldStreamer`) and standalone
//! non-blocking field readbacks (`PendingFieldReadback`).
//!
//! Built directly on shared, cheaply cloneable `(FieldData, GpuStream)` handles so streaming
//! synchronizes with `Simulation::step()` purely through call order on the shared stream.

use std::{
    collections::VecDeque,
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

use gpu_common::{
    GpuContext, GpuError, GpuReadback, GpuStream, ReadbackDecoder,
    ndgpuarray::GpuBufferBinding,
    primitives::{AsNdArrayShape, Axis3D},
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
/// Coordinates `offset`, `out_size`, and `stride` use `(x, y, z)` axis order. Extracted outputs
/// use `(z, y, x)` C-order (with the sliced axis squeezed for 2D slices).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamChannelSpec {
    pub name: String,
    pub field: FieldTarget,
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
    pub fn slice(
        name: impl Into<String>,
        field: FieldTarget,
        axis: Axis3D,
        index: usize,
        stride_2d: [usize; 2],
        field_shape: [usize; 3],
    ) -> FdtdResult<Self> {
        let [nz, ny, nx] = field_shape;
        let [s0, s1] = stride_2d;
        if s0 == 0 || s1 == 0 {
            return Err(FdtdError::InvalidRange(format!(
                "Slice stride must be >= 1 on both axes (got {stride_2d:?})"
            )));
        }
        let (offset, out_size, stride, output_shape) = match axis {
            Axis3D::Z => {
                if index >= nz {
                    return Err(FdtdError::InvalidRange(format!(
                        "Z slice index {index} out of bounds for nz={nz}"
                    )));
                }
                let ox = nx.div_ceil(s1);
                let oy = ny.div_ceil(s0);
                ([0, 0, index], [ox, oy, 1], [s1, s0, 1], vec![oy, ox])
            }
            Axis3D::Y => {
                if index >= ny {
                    return Err(FdtdError::InvalidRange(format!(
                        "Y slice index {index} out of bounds for ny={ny}"
                    )));
                }
                let ox = nx.div_ceil(s1);
                let oz = nz.div_ceil(s0);
                ([0, index, 0], [ox, 1, oz], [s1, 1, s0], vec![oz, ox])
            }
            Axis3D::X => {
                if index >= nx {
                    return Err(FdtdError::InvalidRange(format!(
                        "X slice index {index} out of bounds for nx={nx}"
                    )));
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

    pub fn subvolume(
        name: impl Into<String>,
        field: FieldTarget,
        offset: [usize; 3],
        box_size: Option<[usize; 3]>,
        stride: [usize; 3],
        field_shape: [usize; 3],
    ) -> FdtdResult<Self> {
        let [nz, ny, nx] = field_shape;
        if stride[0] == 0 || stride[1] == 0 || stride[2] == 0 {
            return Err(FdtdError::InvalidRange(format!(
                "Subvolume stride must be >= 1 on every axis (got {stride:?})"
            )));
        }
        if offset[0] >= nx || offset[1] >= ny || offset[2] >= nz {
            return Err(FdtdError::InvalidRange(format!(
                "Subvolume offset {offset:?} out of bounds for field size ({nx}, {ny}, {nz})"
            )));
        }
        let avail = [nx - offset[0], ny - offset[1], nz - offset[2]];
        let span = box_size.unwrap_or(avail);
        if span[0] == 0 || span[1] == 0 || span[2] == 0 {
            return Err(FdtdError::InvalidRange(format!(
                "Subvolume size must be > 0 on every axis (got {span:?})"
            )));
        }
        if span[0] > avail[0] || span[1] > avail[1] || span[2] > avail[2] {
            return Err(FdtdError::InvalidRange(format!(
                "Subvolume offset {offset:?} + size {span:?} exceeds field size ({nx}, {ny}, {nz})"
            )));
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

    pub fn full_field(
        name: impl Into<String>,
        field: FieldTarget,
        field_shape: [usize; 3],
    ) -> FdtdResult<Self> {
        Self::subvolume(name, field, [0, 0, 0], None, [1, 1, 1], field_shape)
    }

    pub fn num_elements(&self) -> usize {
        self.out_size[0] * self.out_size[1] * self.out_size[2]
    }

    pub fn validate(&self, field_shape: [usize; 3]) -> FdtdResult<()> {
        let [nz, ny, nx] = field_shape;
        for ax in 0..3 {
            if self.out_size[ax] == 0 {
                return Err(FdtdError::InvalidRange(format!(
                    "Channel '{}' out_size must be > 0",
                    self.name
                )));
            }
            if self.stride[ax] == 0 {
                return Err(FdtdError::InvalidRange(format!(
                    "Channel '{}' stride must be >= 1",
                    self.name
                )));
            }
        }
        let max_x = self.offset[0] + (self.out_size[0] - 1) * self.stride[0];
        let max_y = self.offset[1] + (self.out_size[1] - 1) * self.stride[1];
        let max_z = self.offset[2] + (self.out_size[2] - 1) * self.stride[2];
        if max_x >= nx || max_y >= ny || max_z >= nz {
            return Err(FdtdError::InvalidRange(format!(
                "Channel '{}' max sample ({max_x}, {max_y}, {max_z}) exceeds field bounds ({nx}, {ny}, {nz})",
                self.name
            )));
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

    pub(crate) fn is_full_contiguous(&self, field_shape: [usize; 3]) -> bool {
        let [nz, ny, nx] = field_shape;
        self.offset == [0, 0, 0]
            && self.stride == [1, 1, 1]
            && self.out_size == [nx, ny, nz]
    }

    pub(crate) fn to_extract_params(&self, field_shape: [usize; 3], dst_offset: u32) -> ExtractParams {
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

/// Encodes a pooled GPU-to-CPU extraction of any [`StreamChannelSpec`] from [`FieldData`]
/// directly onto `stream`.
pub fn encode_read_channel(
    stream: &GpuStream,
    kernel: &KernelExtractSubvolume,
    field_data: &FieldData,
    spec: &StreamChannelSpec,
) -> FdtdResult<GpuReadback<ArrayD<f32>>> {
    let src = field_data.target_array(spec.field);
    let field_shape = src.shape;
    spec.validate(field_shape)?;
    let num_elements = spec.num_elements();
    let byte_len = (num_elements * std::mem::size_of::<f32>()) as u64;

    let decoder = ArrayDDecoder {
        output_shape: spec.output_shape.clone(),
    };

    if spec.is_full_contiguous(field_shape) {
        Ok(stream.read_buffer(&src.data, 0, byte_len, decoder)?)
    } else {
        let device = stream.device().clone();
        let gpu_dst = device.create_buffer(&wgpu::BufferDescriptor {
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
        params.cpu = spec.to_extract_params(field_shape, 0);
        params.stage_write(stream)?;

        let bind_group = kernel.create_bind_group(&params, src, &gpu_dst);
        stream.with_encoder(|encoder| {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("field_readback:extract"),
                timestamp_writes: None,
            });
            kernel.dispatch_in_pass(&mut pass, &bind_group, num_elements as u32);
        });
        Ok(stream.read_buffer(&gpu_dst, 0, byte_len, decoder)?)
    }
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
        let field_shape = self
            .field_data
            .target_shape(spec.field)
            .into_ndarray_shape();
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
        params.cpu = spec.to_extract_params(field_shape, dst_offset as u32);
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
            self.gpu_scratch = Some(self.stream.device().create_buffer(&wgpu::BufferDescriptor {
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
        if self.channels.is_empty() || self.total_elems == 0 {
            return Ok(None);
        }

        for ch in &mut self.channels {
            let field_shape = self
                .field_data
                .target_shape(ch.spec.field)
                .into_ndarray_shape();
            ch.spec.validate(field_shape)?;
            let desired = ch.spec.to_extract_params(field_shape, ch.dst_offset as u32);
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
            && self.channels[0].spec.is_full_contiguous(
                self.field_data
                    .target_shape(self.channels[0].spec.field)
                    .into_ndarray_shape(),
            );

        let readback = if single_full {
            let src = self.field_data.target_array(self.channels[0].spec.field);
            self.stream.read_buffer(&src.data, 0, byte_len, decoder)?
        } else {
            self.ensure_gpu_scratch(byte_len);
            let gpu_scratch = self.gpu_scratch.as_ref().unwrap();
            let bind_groups: Vec<(wgpu::BindGroup, u32)> = self
                .channels
                .iter()
                .map(|ch| {
                    let src = self.field_data.target_array(ch.spec.field);
                    let bg = self.kernel.create_bind_group(&ch.params, src, gpu_scratch);
                    (bg, ch.spec.num_elements() as u32)
                })
                .collect();

            self.stream.with_encoder(|encoder| {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("field_streamer:extract_all"),
                    timestamp_writes: None,
                });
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
