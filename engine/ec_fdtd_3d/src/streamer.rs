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
    sync::{Arc, Mutex},
};

use gpu_common::{
    ndgpuarray::GpuBufferBinding,
    primitives::Axis3D,
};
use ndarray::{ArrayD, IxDyn};

use crate::{
    grid::Grid,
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

/// Non-blocking single-channel GPU-to-CPU field readback (2D slice, 3D ROI, or full 3D field).
pub struct PendingFieldReadback {
    step: usize,
    field: FieldComponent,
    output_shape: Vec<usize>,
    num_elements: usize,
    staging: Option<wgpu::Buffer>,
    ready: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>,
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
        self.staging.is_none()
    }

    /// Polls the GPU non-blockingly and returns the extracted `f32` array once ready, or `None`
    /// if the copy/map is still in flight (or already consumed).
    pub fn try_take(&mut self, device: &wgpu::Device) -> Option<ArrayD<f32>> {
        let _ = device.poll(wgpu::PollType::Poll);
        let status = self.ready.lock().ok()?.take()?;
        status.ok()?;
        let buffer = self.staging.take()?;
        let byte_len = (self.num_elements * std::mem::size_of::<f32>()) as u64;
        let mapped = buffer.get_mapped_range(0..byte_len).ok()?;
        let slice: &[f32] = bytemuck::cast_slice(&mapped);
        let data = slice.to_vec();
        drop(mapped);
        buffer.unmap();
        Some(
            ArrayD::from_shape_vec(IxDyn(&self.output_shape), data)
                .expect("PendingFieldReadback shape must match element count"),
        )
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_and_take(mut self, device: &wgpu::Device) -> ArrayD<f32> {
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .unwrap();
        self.try_take(device)
            .expect("PendingFieldReadback must be ready after blocking device poll")
    }
}

impl Drop for PendingFieldReadback {
    fn drop(&mut self) {
        if let Some(buf) = self.staging.take() {
            buf.unmap();
        }
    }
}

/// Starts a standalone non-blocking GPU-to-CPU extraction of any [`StreamChannelSpec`] (2D slice,
/// 3D ROI/strided subvolume, or full 3D field).
pub fn begin_read_channel(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    kernel: &KernelExtractSubvolume,
    grid: &Grid,
    step: usize,
    spec: &StreamChannelSpec,
) -> Result<PendingFieldReadback, String> {
    let field_shape = spec.field.shape(grid);
    spec.validate(field_shape)?;
    let num_elements = spec.num_elements();
    let byte_len = (num_elements * std::mem::size_of::<f32>()) as u64;

    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pending_field_readback:staging"),
        size: byte_len.max(4),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("pending_field_readback:encoder"),
    });

    let src = &spec.field.array(grid).gpu;
    if spec.is_full_contiguous(field_shape) {
        encoder.copy_buffer_to_buffer(&src.data, 0, &staging, 0, byte_len);
    } else {
        let gpu_dst = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("pending_field_readback:gpu_dst"),
            size: byte_len.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let mut params = GpuBufferBinding::new(
            device.clone(),
            Some("pending_field_readback:params"),
            Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            None,
        );
        params.cpu = spec.to_extract_params(field_shape, 0);
        params.write(queue);
        let bind_group = kernel.create_bind_group(&params, src, &gpu_dst);
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("pending_field_readback:extract"),
                timestamp_writes: None,
            });
            kernel.dispatch_in_pass(&mut pass, &bind_group, num_elements as u32);
        }
        encoder.copy_buffer_to_buffer(&gpu_dst, 0, &staging, 0, byte_len);
    }

    queue.submit([encoder.finish()]);

    let ready = Arc::new(Mutex::new(None));
    let ready_cb = Arc::clone(&ready);
    staging
        .slice(0..byte_len)
        .map_async(wgpu::MapMode::Read, move |res| {
            if let Ok(mut guard) = ready_cb.lock() {
                *guard = Some(res);
            }
        });

    Ok(PendingFieldReadback {
        step,
        field: spec.field,
        output_shape: spec.output_shape.clone(),
        num_elements,
        staging: Some(staging),
        ready,
    })
}

struct RegisteredChannel {
    spec: StreamChannelSpec,
    dst_offset: usize,
    params: GpuBufferBinding<ExtractParams>,
}

struct InFlightFrame {
    step: usize,
    dropped_before: u64,
    layout: Vec<(String, usize, Vec<usize>)>,
    total_elems: usize,
    staging: Option<wgpu::Buffer>,
    pool: Arc<Mutex<Vec<wgpu::Buffer>>>,
    max_pool: usize,
    ready: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>>,
}

impl InFlightFrame {
    fn try_finish(&mut self) -> Option<StreamFrame> {
        let status = self.ready.lock().ok()?.take()?;
        status.ok()?;
        let buffer = self.staging.take()?;
        let byte_len = (self.total_elems * std::mem::size_of::<f32>()) as u64;
        let mapped = buffer.get_mapped_range(0..byte_len).ok()?;
        let all: &[f32] = bytemuck::cast_slice(&mapped);

        let mut fields = Vec::with_capacity(self.layout.len());
        for (name, offset, shape) in &self.layout {
            let count: usize = shape.iter().product();
            let slice = all[*offset..*offset + count].to_vec();
            let arr = ArrayD::from_shape_vec(IxDyn(shape), slice)
                .expect("StreamFrame channel shape must match packed length");
            fields.push((name.clone(), arr));
        }

        drop(mapped);
        buffer.unmap();
        if let Ok(mut pool) = self.pool.lock()
            && pool.len() < self.max_pool
        {
            pool.push(buffer);
        }

        Some(StreamFrame {
            step: self.step,
            dropped_before: self.dropped_before,
            fields,
        })
    }
}

impl Drop for InFlightFrame {
    fn drop(&mut self) {
        if let Some(buf) = self.staging.take() {
            let is_ready = self.ready.lock().is_ok_and(|g| g.is_some());
            buf.unmap();
            if is_ready
                && let Ok(mut pool) = self.pool.lock()
                && pool.len() < self.max_pool
            {
                pool.push(buf);
            }
        }
    }
}

/// Multi-channel ring-buffered zero-stall GPU field streamer.
///
/// Packs all registered slice/ROI/field channels into one GPU submission and one pooled `MAP_READ`
/// staging buffer per captured step, decoupling high-speed GPU FDTD execution from slower Python
/// or `asyncio` visualization / analytics consumers.
pub struct FieldStreamer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernel: KernelExtractSubvolume,
    channels: Vec<RegisteredChannel>,
    total_elems: usize,
    gpu_scratch: Option<wgpu::Buffer>,
    staging_pool: Arc<Mutex<Vec<wgpu::Buffer>>>,
    in_flight: VecDeque<InFlightFrame>,
    ready: VecDeque<StreamFrame>,
    max_in_flight: usize,
    overflow: OverflowPolicy,
    captured_frames: u64,
    dropped_frames: u64,
    finished: bool,
}

impl FieldStreamer {
    pub fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        max_in_flight: usize,
        overflow: OverflowPolicy,
    ) -> Self {
        let kernel = KernelExtractSubvolume::new(device.clone());
        Self {
            device,
            queue,
            kernel,
            channels: Vec::new(),
            total_elems: 0,
            gpu_scratch: None,
            staging_pool: Arc::new(Mutex::new(Vec::new())),
            in_flight: VecDeque::new(),
            ready: VecDeque::new(),
            max_in_flight: max_in_flight.max(1),
            overflow,
            captured_frames: 0,
            dropped_frames: 0,
            finished: false,
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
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

    /// Marks the stream as finished so `asyncio` consumers know no more frames will be captured.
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

    /// Registers a validated channel on `grid` and returns its channel index.
    pub fn add_channel(&mut self, grid: &Grid, spec: StreamChannelSpec) -> Result<usize, String> {
        let field_shape = spec.field.shape(grid);
        spec.validate(field_shape)?;
        if self.channels.iter().any(|c| c.spec.name == spec.name) {
            return Err(format!("Duplicate stream channel name '{}'", spec.name));
        }

        let dst_offset = self.total_elems;
        let elems = spec.num_elements();
        let mut params = GpuBufferBinding::new(
            self.device.clone(),
            Some(&format!("field_streamer:params:{}", spec.name)),
            Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
            None,
        );
        params.cpu = spec.to_extract_params(field_shape, dst_offset as u32);
        params.write(&self.queue);

        self.channels.push(RegisteredChannel {
            spec,
            dst_offset,
            params,
        });
        self.total_elems += elems;
        // Invalidate staging pool size when total packed bytes change.
        if let Ok(mut pool) = self.staging_pool.lock() {
            pool.clear();
        }
        Ok(self.channels.len() - 1)
    }

    pub fn clear_channels(&mut self) {
        self.channels.clear();
        self.total_elems = 0;
        self.gpu_scratch = None;
        if let Ok(mut pool) = self.staging_pool.lock() {
            pool.clear();
        }
    }

    fn ensure_gpu_scratch(&mut self, byte_len: u64) {
        let needs_alloc = match &self.gpu_scratch {
            Some(buf) => buf.size() < byte_len,
            None => true,
        };
        if needs_alloc {
            self.gpu_scratch = Some(self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("field_streamer:gpu_scratch"),
                size: byte_len.max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
    }

    fn acquire_staging(&self, byte_len: u64) -> wgpu::Buffer {
        let req = byte_len.max(4);
        if let Ok(mut pool) = self.staging_pool.lock() {
            while let Some(buf) = pool.pop() {
                if buf.size() == req {
                    return buf;
                }
            }
        }
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("field_streamer:staging"),
            size: req,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    /// Non-blockingly polls the GPU and promotes all completed in-flight frames to `ready`.
    pub fn poll(&mut self) -> usize {
        if !self.in_flight.is_empty() {
            let _ = self.device.poll(wgpu::PollType::Poll);
            while let Some(front) = self.in_flight.front_mut() {
                if let Some(frame) = front.try_finish() {
                    self.in_flight.pop_front();
                    self.ready.push_back(frame);
                } else {
                    break;
                }
            }
        }
        self.ready.len()
    }

    /// Captures all registered channels at `step` in a single non-blocking GPU submission.
    ///
    /// Returns `true` if a frame was queued, or `false` if skipped (no channels registered or
    /// dropped under [`OverflowPolicy::DropNewest`]).
    pub fn capture(&mut self, grid: &Grid, step: usize) -> Result<bool, String> {
        if self.channels.is_empty() || self.total_elems == 0 {
            return Ok(false);
        }

        // First reclaim any completed GPU frames without stalling.
        self.poll();

        // Enforce ring capacity `max_in_flight` across (ready + in_flight).
        if self.ready.len() + self.in_flight.len() >= self.max_in_flight {
            match self.overflow {
                OverflowPolicy::DropOldest => {
                    if self.ready.pop_front().is_some() {
                        self.dropped_frames += 1;
                    } else if self.in_flight.pop_front().is_some() {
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
                            if let Some(front) = self.in_flight.front_mut() {
                                let _ = self.device.poll(wgpu::PollType::Wait {
                                    submission_index: None,
                                    timeout: None,
                                });
                                if let Some(frame) = front.try_finish() {
                                    self.in_flight.pop_front();
                                    self.ready.push_back(frame);
                                    break;
                                }
                            } else {
                                // Ready queue itself is full and nothing is in flight; consumer
                                // hasn't drained yet. Drop oldest only as a deadlock safeguard?
                                // Actually in Block mode if ready is full, we can't wait on GPU,
                                // so return an error telling caller to drain `try_next`/`poll`.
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

        // Validate current grid bounds & refresh uniform params if needed.
        for ch in &mut self.channels {
            let field_shape = ch.spec.field.shape(grid);
            ch.spec.validate(field_shape)?;
            let desired = ch.spec.to_extract_params(field_shape, ch.dst_offset as u32);
            if bytemuck::bytes_of(&ch.params.cpu) != bytemuck::bytes_of(&desired) {
                ch.params.cpu = desired;
                ch.params.write(&self.queue);
            }
        }

        let byte_len = (self.total_elems * std::mem::size_of::<f32>()) as u64;
        self.ensure_gpu_scratch(byte_len);
        let staging = self.acquire_staging(byte_len);
        let gpu_scratch = self.gpu_scratch.as_ref().unwrap();

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("field_streamer:capture"),
            });

        // Fast path: single full contiguous 3D field -> direct GPU-to-staging copy, 0 compute!
        if self.channels.len() == 1
            && self.channels[0]
                .spec
                .is_full_contiguous(self.channels[0].spec.field.shape(grid))
        {
            let src = &self.channels[0].spec.field.array(grid).gpu;
            encoder.copy_buffer_to_buffer(&src.data, 0, &staging, 0, byte_len);
        } else {
            let bind_groups: Vec<(wgpu::BindGroup, u32)> = self
                .channels
                .iter()
                .map(|ch| {
                    let src = &ch.spec.field.array(grid).gpu;
                    let bg = self.kernel.create_bind_group(&ch.params, src, gpu_scratch);
                    (bg, ch.spec.num_elements() as u32)
                })
                .collect();

            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("field_streamer:extract_all"),
                    timestamp_writes: None,
                });
                for (bg, count) in &bind_groups {
                    self.kernel.dispatch_in_pass(&mut pass, bg, *count);
                }
            }

            encoder.copy_buffer_to_buffer(gpu_scratch, 0, &staging, 0, byte_len);
        }

        self.queue.submit([encoder.finish()]);

        let ready_flag = Arc::new(Mutex::new(None));
        let ready_cb = Arc::clone(&ready_flag);
        staging
            .slice(0..byte_len)
            .map_async(wgpu::MapMode::Read, move |res| {
                if let Ok(mut guard) = ready_cb.lock() {
                    *guard = Some(res);
                }
            });

        let layout = self
            .channels
            .iter()
            .map(|c| (c.spec.name.clone(), c.dst_offset, c.spec.output_shape.clone()))
            .collect();

        self.in_flight.push_back(InFlightFrame {
            step,
            dropped_before: self.dropped_frames,
            layout,
            total_elems: self.total_elems,
            staging: Some(staging),
            pool: Arc::clone(&self.staging_pool),
            max_pool: self.max_in_flight + 2,
            ready: ready_flag,
        });
        self.captured_frames += 1;
        Ok(true)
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

    /// Blocks until the next frame is ready (returns `None` if neither ready nor in-flight).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_next(&mut self) -> Option<StreamFrame> {
        if let Some(frame) = self.try_next() {
            return Some(frame);
        }
        while !self.in_flight.is_empty() {
            let _ = self.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if let Some(frame) = self.try_next() {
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
