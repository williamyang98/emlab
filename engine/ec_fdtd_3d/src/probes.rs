use std::ops::Range;

use cgmath::Vector3;
use gpu_common::{
    GpuContext, GpuError, GpuReadback, GpuStream, ReadbackDecoder,
    ndgpuarray::{GpuBufferBinding, NdGpuArrayBinding},
    primitives::{Axis3D, HasAxis3D},
};
use ndarray::{Array2, Array3};

use crate::{
    grid::Grid,
    shaders::kernel_sample_probes::{
        ComponentParams, KernelSampleProbes, ProbeDesc, SAMPLE_INDEX_BYTE_OFFSET, SampleCursor,
    },
};

/// Selects one of the six staggered Yee field buffers on a [`Grid`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FieldComponent {
    Voltage(Axis3D),
    Current(Axis3D),
}

impl FieldComponent {
    pub const ALL: [Self; 6] = [
        Self::Voltage(Axis3D::X),
        Self::Voltage(Axis3D::Y),
        Self::Voltage(Axis3D::Z),
        Self::Current(Axis3D::X),
        Self::Current(Axis3D::Y),
        Self::Current(Axis3D::Z),
    ];

    pub fn index(self) -> usize {
        match self {
            Self::Voltage(Axis3D::X) => 0,
            Self::Voltage(Axis3D::Y) => 1,
            Self::Voltage(Axis3D::Z) => 2,
            Self::Current(Axis3D::X) => 3,
            Self::Current(Axis3D::Y) => 4,
            Self::Current(Axis3D::Z) => 5,
        }
    }

    pub fn array(self, grid: &Grid) -> &NdGpuArrayBinding<f32, 3> {
        match self {
            Self::Voltage(axis) => grid.voltage.get_axis(axis),
            Self::Current(axis) => grid.current.get_axis(axis),
        }
    }

    pub fn array_mut(self, grid: &mut Grid) -> &mut NdGpuArrayBinding<f32, 3> {
        match self {
            Self::Voltage(axis) => grid.voltage.get_axis_mut(axis),
            Self::Current(axis) => grid.current.get_axis_mut(axis),
        }
    }

    pub fn shape(self, grid: &Grid) -> [usize; 3] {
        self.array(grid).gpu.shape
    }
}

/// Scalar reduction evaluated by `kernel_sample_probes.wgsl` across a probe's 3D box.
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

/// Descriptor for one scalar GPU probe evaluated over `[offset .. offset + size)` of a field,
/// optionally subsampled spatially via `stride` and/or temporally via `sample_stride`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProbeSpec {
    pub label: String,
    pub field: FieldComponent,
    pub offset: Vector3<u32>,
    pub size: Vector3<u32>,
    pub reduction: ProbeReduction,
    /// Spatial subsampling stride along `(x, y, z)` (`(1, 1, 1)` visits every element).
    pub stride: Vector3<u32>,
    /// Temporal subsampling stride in recorded samples (`1` evaluates on every recorded sample;
    /// `N > 1` evaluates when `sample_index % N == 0` and holds the previous value on skipped steps).
    pub sample_stride: u32,
}

impl ProbeSpec {
    pub fn point(label: impl Into<String>, field: FieldComponent, pos: Vector3<u32>) -> Self {
        Self {
            label: label.into(),
            field,
            offset: pos,
            size: Vector3::new(1, 1, 1),
            reduction: ProbeReduction::Sum,
            stride: Vector3::new(1, 1, 1),
            sample_stride: 1,
        }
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
            offset,
            size,
            reduction,
            stride: Vector3::new(1, 1, 1),
            sample_stride: 1,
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
        Self {
            label: label.into(),
            field: FieldComponent::Voltage(axis),
            offset,
            size,
            reduction: ProbeReduction::Sum,
            stride: Vector3::new(1, 1, 1),
            sample_stride: 1,
        }
    }

    /// Whole-domain sum-of-squares energy probe for one field component.
    pub fn domain_energy(label: impl Into<String>, field: FieldComponent, grid: &Grid) -> Self {
        let [nz, ny, nx] = field.shape(grid);
        Self {
            label: label.into(),
            field,
            offset: Vector3::new(0, 0, 0),
            size: Vector3::new(nx as u32, ny as u32, nz as u32),
            reduction: ProbeReduction::SumSquares,
            stride: Vector3::new(1, 1, 1),
            sample_stride: 1,
        }
    }

    /// Non-PML interior sum-of-squares energy probe for one field component.
    ///
    /// Excludes the CPML boundary slabs when CPML is enabled (falling back to the full domain
    /// when CPML is disabled). Chain `.with_stride(...)` or `.with_sample_stride(...)` to reduce
    /// GPU summation overhead on long runs.
    pub fn interior_energy(label: impl Into<String>, field: FieldComponent, grid: &Grid) -> Self {
        let [nz, ny, nx] = field.shape(grid);
        if !grid.pml.is_enabled() {
            return Self::domain_energy(label, field, grid);
        }
        let t = &grid.pml.thickness;
        let ox = t.x.neg.min(nx.saturating_sub(1));
        let oy = t.y.neg.min(ny.saturating_sub(1));
        let oz = t.z.neg.min(nz.saturating_sub(1));
        let sx = grid
            .size
            .x
            .saturating_sub(t.x.neg + t.x.pos)
            .max(1)
            .min(nx.saturating_sub(ox));
        let sy = grid
            .size
            .y
            .saturating_sub(t.y.neg + t.y.pos)
            .max(1)
            .min(ny.saturating_sub(oy));
        let sz = grid
            .size
            .z
            .saturating_sub(t.z.neg + t.z.pos)
            .max(1)
            .min(nz.saturating_sub(oz));
        Self {
            label: label.into(),
            field,
            offset: Vector3::new(ox as u32, oy as u32, oz as u32),
            size: Vector3::new(sx as u32, sy as u32, sz as u32),
            reduction: ProbeReduction::SumSquares,
            stride: Vector3::new(1, 1, 1),
            sample_stride: 1,
        }
    }

    /// Whole-domain `max(|v|)` probe for one field component.
    pub fn domain_max_abs(label: impl Into<String>, field: FieldComponent, grid: &Grid) -> Self {
        let [nz, ny, nx] = field.shape(grid);
        Self {
            label: label.into(),
            field,
            offset: Vector3::new(0, 0, 0),
            size: Vector3::new(nx as u32, ny as u32, nz as u32),
            reduction: ProbeReduction::MaxAbs,
            stride: Vector3::new(1, 1, 1),
            sample_stride: 1,
        }
    }

    /// Sets the 3D spatial subsampling stride `(sx, sy, sz)` (each axis must be `>= 1`).
    pub fn with_stride(mut self, stride: Vector3<u32>) -> Self {
        self.stride = stride;
        self
    }

    /// Sets a uniform 3D spatial subsampling stride `(s, s, s)` (`s >= 1`).
    pub fn with_uniform_stride(mut self, stride: u32) -> Self {
        self.stride = Vector3::new(stride, stride, stride);
        self
    }

    /// Sets the temporal sampling stride (`N >= 1`): evaluates the probe every `N`-th recorded
    /// sample and reuses the previous value in between without reading the 3D field buffer.
    pub fn with_sample_stride(mut self, sample_stride: u32) -> Self {
        self.sample_stride = sample_stride;
        self
    }

    pub fn validate(&self, grid: &Grid) -> Result<(), String> {
        if self.size.x == 0 || self.size.y == 0 || self.size.z == 0 {
            return Err(format!(
                "Probe '{}' size must be >= 1 on every axis (got {:?})",
                self.label, self.size
            ));
        }
        if self.stride.x == 0 || self.stride.y == 0 || self.stride.z == 0 {
            return Err(format!(
                "Probe '{}' spatial stride must be >= 1 on every axis (got {:?})",
                self.label, self.stride
            ));
        }
        if self.sample_stride == 0 {
            return Err(format!(
                "Probe '{}' sample_stride must be >= 1 (got 0)",
                self.label
            ));
        }
        let [nz, ny, nx] = self.field.shape(grid);
        let end_x = self.offset.x as usize + self.size.x as usize;
        let end_y = self.offset.y as usize + self.size.y as usize;
        let end_z = self.offset.z as usize + self.size.z as usize;
        if end_x > nx || end_y > ny || end_z > nz {
            return Err(format!(
                "Probe '{}' range ({}..{}, {}..{}, {}..{}) exceeds {:?} shape [{nz}, {ny}, {nx}]",
                self.label,
                self.offset.x,
                end_x,
                self.offset.y,
                end_y,
                self.offset.z,
                end_z,
                self.field,
            ));
        }
        Ok(())
    }
}

struct ComponentProbeGroup {
    params: GpuBufferBinding<ComponentParams>,
    descriptors: Option<wgpu::Buffer>,
    bind_group: Option<wgpu::BindGroup>,
}

/// GPU-side recorder that samples registered [`ProbeSpec`]s directly into a dense GPU buffer
/// without stalling the CPU between time steps.
///
/// Output layout is row-major `[sample_index, probe_id]` (`Array2<f32>`), read back on demand via
/// [`ProbeRecorder::read_all`].
pub struct ProbeRecorder {
    device: wgpu::Device,
    kernel: KernelSampleProbes,
    specs: Vec<ProbeSpec>,
    cursor: GpuBufferBinding<SampleCursor>,
    groups: [ComponentProbeGroup; 6],
    descriptors_dirty: bool,
    bind_groups_dirty: bool,
    output: Option<wgpu::Buffer>,
    index_staging: Option<wgpu::Buffer>,
    capacity: usize,
    recorded_samples: usize,
}

impl ProbeRecorder {
    pub fn new(device: wgpu::Device) -> Self {
        let uniform_usage = Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let kernel = KernelSampleProbes::new(device.clone());
        let cursor = GpuBufferBinding::new(
            device.clone(),
            Some("probe_recorder:cursor_uniform"),
            uniform_usage,
            None,
        );
        let make_group = |name: &str| ComponentProbeGroup {
            params: GpuBufferBinding::new(
                device.clone(),
                Some(&format!("probe_recorder:{name}:params")),
                uniform_usage,
                None,
            ),
            descriptors: None,
            bind_group: None,
        };
        let groups = [
            make_group("vx"),
            make_group("vy"),
            make_group("vz"),
            make_group("ix"),
            make_group("iy"),
            make_group("iz"),
        ];

        Self {
            device,
            kernel,
            specs: Vec::new(),
            cursor,
            groups,
            descriptors_dirty: true,
            bind_groups_dirty: true,
            output: None,
            index_staging: None,
            capacity: 0,
            recorded_samples: 0,
        }
    }

    pub fn add_probe(&mut self, grid: &Grid, spec: ProbeSpec) -> Result<usize, String> {
        if self.recorded_samples > 0 {
            return Err(
                "Cannot add probes while samples are recorded; call clear_samples() first"
                    .to_owned(),
            );
        }
        spec.validate(grid)?;
        let id = self.specs.len();
        self.specs.push(spec);
        self.descriptors_dirty = true;
        self.bind_groups_dirty = true;
        // Row stride (`total_probes`) changed, so reallocate output on next prepare().
        self.output = None;
        self.capacity = 0;
        Ok(id)
    }

    pub fn len(&self) -> usize {
        self.specs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    pub fn specs(&self) -> &[ProbeSpec] {
        &self.specs
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn recorded_samples(&self) -> usize {
        self.recorded_samples
    }

    pub fn needs_grow(&self, required_samples: usize) -> bool {
        !self.specs.is_empty() && (self.output.is_none() || required_samples > self.capacity)
    }

    pub fn needs_prepare(&self, required_samples: usize) -> bool {
        !self.specs.is_empty()
            && (self.descriptors_dirty
                || self.bind_groups_dirty
                || self.needs_grow(required_samples))
    }

    /// Invalidates cached per-component probe bind groups so the next [`ProbeRecorder::prepare`]
    /// rebuilds them against the current grid buffers.
    pub fn invalidate_bind_groups(&mut self) {
        self.bind_groups_dirty = true;
        for group in &mut self.groups {
            group.bind_group = None;
        }
    }

    /// Resets the recorded sample counter to 0 while keeping all probe definitions and GPU capacity.
    pub fn clear_samples(&mut self) {
        self.recorded_samples = 0;
    }

    /// Removes all probe definitions and resets recorded samples.
    pub fn clear_probes(&mut self) {
        self.specs.clear();
        for group in &mut self.groups {
            group.params.cpu.probe_count = 0;
            group.descriptors = None;
            group.bind_group = None;
        }
        self.output = None;
        self.index_staging = None;
        self.capacity = 0;
        self.recorded_samples = 0;
        self.descriptors_dirty = true;
        self.bind_groups_dirty = true;
    }

    /// Ensures the GPU recording buffer can hold at least `min_capacity` samples.
    ///
    /// If growing an active recording (`recorded_samples > 0`), existing GPU samples are preserved
    /// via a GPU-to-GPU buffer copy. Callers must flush any pending command encoder that writes to
    /// the previous output buffer before calling `reserve`.
    pub fn reserve(&mut self, queue: &wgpu::Queue, min_capacity: usize) {
        if self.specs.is_empty() || min_capacity == 0 {
            return;
        }
        if self.output.is_some() && self.capacity >= min_capacity {
            return;
        }

        let new_capacity = self
            .capacity
            .saturating_mul(2)
            .max(min_capacity)
            .max(64);
        let num_probes = self.specs.len();
        let elem_bytes = std::mem::size_of::<f32>() as u64;
        let new_size_bytes = (new_capacity as u64) * (num_probes as u64) * elem_bytes;

        let new_output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_recorder:output"),
            size: new_size_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        if let Some(old_output) = &self.output
            && self.recorded_samples > 0
        {
            let copy_bytes = (self.recorded_samples as u64) * (num_probes as u64) * elem_bytes;
            let mut encoder =
                self.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("probe_recorder:grow_copy"),
                    });
            encoder.copy_buffer_to_buffer(old_output, 0, &new_output, 0, copy_bytes);
            queue.submit([encoder.finish()]);
        }

        let indices: Vec<u32> = (0..new_capacity as u32).collect();
        let index_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_recorder:index_staging"),
            size: (new_capacity * std::mem::size_of::<u32>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&index_staging, 0, bytemuck::cast_slice(&indices));

        self.output = Some(new_output);
        self.index_staging = Some(index_staging);
        self.capacity = new_capacity;
        self.bind_groups_dirty = true;
    }

    /// Uploads probe descriptors / component metadata (if dirty), reserves capacity for at
    /// least `min_capacity` samples, and builds cached probe bind groups.
    pub fn prepare(&mut self, queue: &wgpu::Queue, grid: &Grid, min_capacity: usize) {
        if self.specs.is_empty() {
            return;
        }
        self.reserve(queue, min_capacity.max(self.recorded_samples + 1));

        if self.descriptors_dirty {
            let mut grouped: [Vec<ProbeDesc>; 6] = std::array::from_fn(|_| Vec::new());
            for (slot, spec) in self.specs.iter().enumerate() {
                spec.validate(grid)
                    .expect("ProbeSpec must remain within grid bounds");
                grouped[spec.field.index()].push(ProbeDesc {
                    offset_x: spec.offset.x,
                    offset_y: spec.offset.y,
                    offset_z: spec.offset.z,
                    reduction: spec.reduction as u32,
                    size_x: spec.size.x,
                    size_y: spec.size.y,
                    size_z: spec.size.z,
                    output_slot: slot as u32,
                    stride_x: spec.stride.x,
                    stride_y: spec.stride.y,
                    stride_z: spec.stride.z,
                    sample_stride: spec.sample_stride,
                });
            }

            for component in FieldComponent::ALL {
                let idx = component.index();
                let descs = &grouped[idx];
                let [nz, ny, nx] = component.shape(grid);
                let group = &mut self.groups[idx];
                group.params.cpu = ComponentParams {
                    data_size_x: nx as u32,
                    data_size_y: ny as u32,
                    data_size_z: nz as u32,
                    probe_count: descs.len() as u32,
                };
                group.params.write(queue);

                if descs.is_empty() {
                    group.descriptors = None;
                    group.bind_group = None;
                } else {
                    let bytes: &[u8] = bytemuck::cast_slice(descs);
                    let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(&format!("probe_recorder:descs_{component:?}")),
                        size: bytes.len() as wgpu::BufferAddress,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    queue.write_buffer(&buffer, 0, bytes);
                    group.descriptors = Some(buffer);
                }
            }

            self.cursor.cpu = SampleCursor {
                sample_index: 0,
                total_probes: self.specs.len() as u32,
                _pad_0: 0,
                _pad_1: 0,
            };
            self.cursor.write(queue);
            self.descriptors_dirty = false;
            self.bind_groups_dirty = true;
        }

        if self.bind_groups_dirty {
            let output_buffer = self
                .output
                .as_ref()
                .expect("ProbeRecorder output buffer must be allocated");
            for component in FieldComponent::ALL {
                let group = &mut self.groups[component.index()];
                if let Some(descs_buffer) = &group.descriptors {
                    let field = &component.array(grid).gpu;
                    group.bind_group = Some(self.kernel.create_bind_group(
                        &group.params,
                        &self.cursor,
                        field,
                        descs_buffer,
                        output_buffer,
                    ));
                } else {
                    group.bind_group = None;
                }
            }
            self.bind_groups_dirty = false;
        }
    }

    /// Encodes GPU sampling of all probes into row `sample_index` of the output buffer.
    ///
    /// Call [`ProbeRecorder::prepare`] first with `min_capacity > sample_index`.
    pub fn encode_sample_at(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        _grid: &Grid,
        sample_index: usize,
    ) {
        if self.specs.is_empty() {
            return;
        }
        assert!(
            !self.descriptors_dirty && !self.bind_groups_dirty,
            "ProbeRecorder::prepare() must be called before encode_sample_at()"
        );
        assert!(
            sample_index < self.capacity,
            "Sample index {sample_index} exceeds reserved probe capacity {}",
            self.capacity
        );

        let index_staging = self
            .index_staging
            .as_ref()
            .expect("ProbeRecorder index staging buffer must be allocated");

        let index_byte_offset = (sample_index * std::mem::size_of::<u32>()) as u64;
        command_encoder.copy_buffer_to_buffer(
            index_staging,
            index_byte_offset,
            &self.cursor.gpu.data,
            SAMPLE_INDEX_BYTE_OFFSET,
            std::mem::size_of::<u32>() as u64,
        );

        for component in FieldComponent::ALL {
            let group = &self.groups[component.index()];
            let Some(bind_group) = &group.bind_group else {
                continue;
            };
            self.kernel.create_pass_with_bind_group(
                command_encoder,
                group.params.cpu.probe_count,
                bind_group,
            );
        }

        self.recorded_samples = self.recorded_samples.max(sample_index + 1);
    }

    /// Stream-ordered variant of [`Self::reserve`]: grows the GPU output buffer inside `stream`
    /// without forcing a flush/submit.
    pub fn reserve_stream(&mut self, stream: &mut GpuStream, min_capacity: usize) {
        if self.specs.is_empty() || min_capacity == 0 {
            return;
        }
        if self.output.is_some() && self.capacity >= min_capacity {
            return;
        }

        let new_capacity = self
            .capacity
            .saturating_mul(2)
            .max(min_capacity)
            .max(64);
        let num_probes = self.specs.len();
        let elem_bytes = std::mem::size_of::<f32>() as u64;
        let new_size_bytes = (new_capacity as u64) * (num_probes as u64) * elem_bytes;

        let new_output = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_recorder:output"),
            size: new_size_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        if let Some(old_output) = &self.output
            && self.recorded_samples > 0
        {
            let copy_bytes = (self.recorded_samples as u64) * (num_probes as u64) * elem_bytes;
            stream
                .encoder()
                .copy_buffer_to_buffer(old_output, 0, &new_output, 0, copy_bytes);
        }

        // Freshly allocated staging table for legacy `encode_sample_at(&mut CommandEncoder, ...)`.
        let indices: Vec<u32> = (0..new_capacity as u32).collect();
        let index_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe_recorder:index_staging"),
            size: (new_capacity * std::mem::size_of::<u32>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        stream
            .queue()
            .write_buffer(&index_staging, 0, bytemuck::cast_slice(&indices));

        self.output = Some(new_output);
        self.index_staging = Some(index_staging);
        self.capacity = new_capacity;
        self.bind_groups_dirty = true;
    }

    /// Stream-ordered variant of [`Self::prepare`]: grows capacity, stages metadata uniforms into
    /// `stream`, and rebuilds probe bind groups without forcing a flush.
    pub fn prepare_stream(&mut self, stream: &mut GpuStream, grid: &Grid, min_capacity: usize) {
        if self.specs.is_empty() {
            return;
        }
        self.reserve_stream(stream, min_capacity.max(self.recorded_samples + 1));

        if self.descriptors_dirty {
            let mut grouped: [Vec<ProbeDesc>; 6] = std::array::from_fn(|_| Vec::new());
            for (slot, spec) in self.specs.iter().enumerate() {
                spec.validate(grid)
                    .expect("ProbeSpec must remain within grid bounds");
                grouped[spec.field.index()].push(ProbeDesc {
                    offset_x: spec.offset.x,
                    offset_y: spec.offset.y,
                    offset_z: spec.offset.z,
                    reduction: spec.reduction as u32,
                    size_x: spec.size.x,
                    size_y: spec.size.y,
                    size_z: spec.size.z,
                    output_slot: slot as u32,
                    stride_x: spec.stride.x,
                    stride_y: spec.stride.y,
                    stride_z: spec.stride.z,
                    sample_stride: spec.sample_stride,
                });
            }

            for component in FieldComponent::ALL {
                let idx = component.index();
                let descs = &grouped[idx];
                let [nz, ny, nx] = component.shape(grid);
                let group = &mut self.groups[idx];
                group.params.cpu = ComponentParams {
                    data_size_x: nx as u32,
                    data_size_y: ny as u32,
                    data_size_z: nz as u32,
                    probe_count: descs.len() as u32,
                };
                group
                    .params
                    .stage_write(stream)
                    .expect("ProbeRecorder component params staging must succeed");

                if descs.is_empty() {
                    group.descriptors = None;
                    group.bind_group = None;
                } else {
                    let bytes: &[u8] = bytemuck::cast_slice(descs);
                    // Freshly allocated buffer: safe to populate directly via `queue.write_buffer`.
                    let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(&format!("probe_recorder:descs_{component:?}")),
                        size: bytes.len() as wgpu::BufferAddress,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    });
                    stream.queue().write_buffer(&buffer, 0, bytes);
                    group.descriptors = Some(buffer);
                }
            }

            self.cursor.cpu = SampleCursor {
                sample_index: 0,
                total_probes: self.specs.len() as u32,
                _pad_0: 0,
                _pad_1: 0,
            };
            self.cursor
                .stage_write(stream)
                .expect("ProbeRecorder cursor staging must succeed");
            self.descriptors_dirty = false;
            self.bind_groups_dirty = true;
        }

        if self.bind_groups_dirty {
            let output_buffer = self
                .output
                .as_ref()
                .expect("ProbeRecorder output buffer must be allocated");
            for component in FieldComponent::ALL {
                let group = &mut self.groups[component.index()];
                if let Some(descs_buffer) = &group.descriptors {
                    let field = &component.array(grid).gpu;
                    group.bind_group = Some(self.kernel.create_bind_group(
                        &group.params,
                        &self.cursor,
                        field,
                        descs_buffer,
                        output_buffer,
                    ));
                } else {
                    group.bind_group = None;
                }
            }
            self.bind_groups_dirty = false;
        }
    }

    /// Stream-ordered GPU probe sampling at `sample_index`, staging the 4-byte cursor index
    /// directly onto `stream` (automatically preparing/growing capacity in stream order if needed).
    pub fn encode_sample_at_stream(
        &mut self,
        stream: &mut GpuStream,
        grid: &Grid,
        sample_index: usize,
    ) {
        if self.specs.is_empty() {
            return;
        }
        if self.needs_prepare(sample_index + 1) {
            self.prepare_stream(stream, grid, sample_index + 1);
        }
        let idx_u32 = sample_index as u32;
        stream
            .stage_pod(&self.cursor.gpu.data, SAMPLE_INDEX_BYTE_OFFSET, &idx_u32)
            .expect("ProbeRecorder sample_index staging must succeed");

        let encoder = stream.encoder();
        for component in FieldComponent::ALL {
            let group = &self.groups[component.index()];
            let Some(bind_group) = &group.bind_group else {
                continue;
            };
            self.kernel.create_pass_with_bind_group(
                encoder,
                group.params.cpu.probe_count,
                bind_group,
            );
        }

        self.recorded_samples = self.recorded_samples.max(sample_index + 1);
    }

    /// Stream-ordered GPU probe sampling into the next sequential slot (`recorded_samples`).
    pub fn encode_sample_next_stream(&mut self, stream: &mut GpuStream, grid: &Grid) -> usize {
        let slot = self.recorded_samples;
        self.encode_sample_at_stream(stream, grid, slot);
        slot
    }

    /// Encodes GPU sampling into the next sequential sample slot (`recorded_samples`) and returns
    /// that slot index.
    pub fn encode_sample_next(
        &mut self,
        command_encoder: &mut wgpu::CommandEncoder,
        grid: &Grid,
    ) -> usize {
        let slot = self.recorded_samples;
        self.encode_sample_at(command_encoder, grid, slot);
        slot
    }

    /// Encodes a pooled GPU-to-CPU snapshot of all currently recorded probe samples onto `stream`.
    ///
    /// Returns `None` if no probes are registered or no samples have been recorded yet.
    pub fn encode_read_all(&self, stream: &mut GpuStream) -> Option<GpuReadback<Array2<f32>>> {
        let num_probes = self.specs.len();
        let num_samples = self.recorded_samples;
        if num_probes == 0 || num_samples == 0 {
            return None;
        }
        let output_buffer = self.output.as_ref()?;
        let byte_len = ((num_samples * num_probes) * std::mem::size_of::<f32>()) as u64;
        let readback = stream
            .read_buffer(
                output_buffer,
                0,
                byte_len,
                ProbeMatrixDecoder {
                    num_samples,
                    num_probes,
                },
            )
            .expect("ProbeRecorder output buffer size must cover recorded samples");
        Some(readback)
    }

    /// Reads all recorded probe samples back to CPU as an `Array2<f32>` of shape
    /// `[recorded_samples, num_probes]` using a pooled, non-blocking [`GpuReadback`].
    pub async fn read_all(&self, ctx: &GpuContext) -> Array2<f32> {
        let num_probes = self.specs.len();
        let num_samples = self.recorded_samples;
        let Some(rb) = self.begin_read_all(ctx) else {
            return Array2::zeros((num_samples, num_probes));
        };
        rb.await.expect("Failed to read GPU probe samples")
    }

    /// Starts a non-blocking GPU-to-CPU snapshot of all currently recorded probe samples.
    ///
    /// Poll the returned [`PendingProbeReadback`] with [`GpuReadback::try_take`], `.await` it
    /// directly, or wait explicitly on native with [`GpuReadback::wait_blocking`].
    pub fn begin_read_all(&self, ctx: &GpuContext) -> Option<PendingProbeReadback> {
        let mut stream = ctx.stream(Some("probe_recorder:begin_read_all"));
        let rb = self.encode_read_all(&mut stream)?;
        stream.submit();
        Some(rb)
    }
}

/// Decodes a packed row-major `[num_samples, num_probes]` `f32` probe matrix from mapped staging.
#[derive(Clone, Copy, Debug)]
pub struct ProbeMatrixDecoder {
    pub num_samples: usize,
    pub num_probes: usize,
}

impl ReadbackDecoder for ProbeMatrixDecoder {
    type Output = Array2<f32>;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let values: &[f32] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("Probe buffer cast failed: {err}")))?;
        Array2::from_shape_vec((self.num_samples, self.num_probes), values.to_vec())
            .map_err(|err| GpuError::Validation(format!("Probe output shape mismatch: {err}")))
    }
}

/// Non-blocking in-flight GPU probe readback started by [`ProbeRecorder::begin_read_all`] or
/// [`ProbeRecorder::encode_read_all`].
pub type PendingProbeReadback = GpuReadback<Array2<f32>>;

/// Geometry descriptor for registering a spatially co-located `(V, I)` planar transmission-line
/// port reference plane perpendicular to the X axis.
///
/// Follows the EC-FDTD sign & Yee staggering convention:
/// - `V_port = +sum(Vz)` from `sub_z_range.start` to `sub_z_range.end` at `x = x_index`.
/// - `I_port = -(sum(Iy_top) - sum(Iy_bot) - sum(Iz_right) + sum(Iz_left))` around the trace,
///   optionally averaged over `x_index - 1` and `x_index` (`spatial_average_x = true`) so `I_port`
///   is co-located at the exact plane `x = x_index` of `V_port`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MicrostripPortSpec {
    pub label: String,
    pub x_index: usize,
    pub trace_y_range: Range<usize>,
    pub sub_z_range: Range<usize>,
    /// Upper Z cell boundary of the signal trace (`sub_z_range.end` for a zero-thickness PEC sheet,
    /// or `sub_z_range.end + metal_thickness` for volumetric copper).
    pub trace_z_end: usize,
    pub loop_margin_y: usize,
    pub loop_margin_z: usize,
    pub spatial_average_x: bool,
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
            loop_margin_y: 2,
            loop_margin_z: 2,
            spatial_average_x: true,
        }
    }
}

/// Handle to the five GPU probe channels forming one spatially co-located `(V, I)` port plane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PortProbe {
    pub label: String,
    pub x_index: usize,
    pub v_probe_id: usize,
    pub iy_top_id: usize,
    pub iy_bot_id: usize,
    pub iz_right_id: usize,
    pub iz_left_id: usize,
    pub spatial_average_x: bool,
}

impl PortProbe {
    /// Registers the 5 GPU probes (`V`, `Iy_top`, `Iy_bot`, `Iz_right`, `Iz_left`) on `recorder`.
    pub fn register(
        recorder: &mut ProbeRecorder,
        grid: &Grid,
        spec: &MicrostripPortSpec,
    ) -> Result<Self, String> {
        let nx = grid.size.x;
        let ny = grid.size.y;
        let nz = grid.size.z;
        if spec.spatial_average_x && spec.x_index < 1 {
            return Err("x_index must be >= 1 when spatial_average_x is true".to_owned());
        }
        if spec.x_index >= nx {
            return Err(format!("x_index ({}) must be < nx ({nx})", spec.x_index));
        }
        if spec.trace_y_range.is_empty() || spec.trace_y_range.end > ny {
            return Err(format!(
                "Invalid trace_y_range ({}..{}) for ny={ny}",
                spec.trace_y_range.start, spec.trace_y_range.end
            ));
        }
        if spec.sub_z_range.is_empty() || spec.sub_z_range.end > nz {
            return Err(format!(
                "Invalid sub_z_range ({}..{}) for nz={nz}",
                spec.sub_z_range.start, spec.sub_z_range.end
            ));
        }

        let y_center = (spec.trace_y_range.start + spec.trace_y_range.end) / 2;
        let sub_height = spec.sub_z_range.len();

        let j0 = spec.trace_y_range.start.saturating_sub(spec.loop_margin_y).max(1);
        let j1 = (spec.trace_y_range.end + spec.loop_margin_y).min(ny.saturating_sub(1));
        let k0 = spec.sub_z_range.end;
        let k1 = (spec.trace_z_end + spec.loop_margin_z).min(nz.saturating_sub(1));
        if k0 < 1 || k1 <= k0 {
            return Err(format!(
                "Invalid vertical Ampere loop bounds k0={k0}, k1={k1} for nz={nz}"
            ));
        }
        if j1 < j0 {
            return Err(format!(
                "Invalid horizontal Ampere loop bounds j0={j0}, j1={j1} for ny={ny}"
            ));
        }

        let ix_start = if spec.spatial_average_x {
            spec.x_index - 1
        } else {
            spec.x_index
        };
        let ix_len = if spec.spatial_average_x { 2 } else { 1 };
        let y_span = (j1 - j0 + 1) as u32;
        let z_span = (k1 - k0 + 1) as u32;

        let v_probe = ProbeSpec::line_voltage(
            format!("{}:V", spec.label),
            Axis3D::Z,
            Vector3::new(spec.x_index as u32, y_center as u32, spec.sub_z_range.start as u32),
            sub_height as u32,
        );
        let iy_top = ProbeSpec::box_probe(
            format!("{}:Iy_top", spec.label),
            FieldComponent::Current(Axis3D::Y),
            Vector3::new(ix_start as u32, j0 as u32, k1 as u32),
            Vector3::new(ix_len, y_span, 1),
            ProbeReduction::Sum,
        );
        let iy_bot = ProbeSpec::box_probe(
            format!("{}:Iy_bot", spec.label),
            FieldComponent::Current(Axis3D::Y),
            Vector3::new(ix_start as u32, j0 as u32, (k0 - 1) as u32),
            Vector3::new(ix_len, y_span, 1),
            ProbeReduction::Sum,
        );
        let iz_right = ProbeSpec::box_probe(
            format!("{}:Iz_right", spec.label),
            FieldComponent::Current(Axis3D::Z),
            Vector3::new(ix_start as u32, j1 as u32, k0 as u32),
            Vector3::new(ix_len, 1, z_span),
            ProbeReduction::Sum,
        );
        let iz_left = ProbeSpec::box_probe(
            format!("{}:Iz_left", spec.label),
            FieldComponent::Current(Axis3D::Z),
            Vector3::new(ix_start as u32, (j0 - 1) as u32, k0 as u32),
            Vector3::new(ix_len, 1, z_span),
            ProbeReduction::Sum,
        );

        // Validate all 5 before mutating recorder so partial registration cannot occur on error.
        for s in [&v_probe, &iy_top, &iy_bot, &iz_right, &iz_left] {
            s.validate(grid)?;
        }

        let v_probe_id = recorder.add_probe(grid, v_probe)?;
        let iy_top_id = recorder.add_probe(grid, iy_top)?;
        let iy_bot_id = recorder.add_probe(grid, iy_bot)?;
        let iz_right_id = recorder.add_probe(grid, iz_right)?;
        let iz_left_id = recorder.add_probe(grid, iz_left)?;

        Ok(Self {
            label: spec.label.clone(),
            x_index: spec.x_index,
            v_probe_id,
            iy_top_id,
            iy_bot_id,
            iz_right_id,
            iz_left_id,
            spatial_average_x: spec.spatial_average_x,
        })
    }

    /// Extracts `(V(t), I(t))` time series (in Volts and Amperes) from a raw `[samples, probes]`
    /// GPU probe matrix using the exact EC-FDTD Ampere-loop sign convention.
    pub fn extract_vi(&self, raw_probes: &Array2<f32>) -> (Vec<f64>, Vec<f64>) {
        let n = raw_probes.nrows();
        let scale = if self.spatial_average_x { 0.5 } else { 1.0 };
        let mut v_t = Vec::with_capacity(n);
        let mut i_t = Vec::with_capacity(n);
        for row in 0..n {
            let v = raw_probes[[row, self.v_probe_id]] as f64;
            let iy_top = raw_probes[[row, self.iy_top_id]] as f64;
            let iy_bot = raw_probes[[row, self.iy_bot_id]] as f64;
            let iz_right = raw_probes[[row, self.iz_right_id]] as f64;
            let iz_left = raw_probes[[row, self.iz_left_id]] as f64;
            let i_loop = -(iy_top - iy_bot - iz_right + iz_left) * scale;
            v_t.push(v);
            i_t.push(i_loop);
        }
        (v_t, i_t)
    }
}

/// Decodes a contiguous 3D `[nz, ny, nx]` `f32` field array from mapped staging bytes.
#[derive(Clone, Copy, Debug)]
pub struct Field3DDecoder {
    pub shape: [usize; 3],
}

impl ReadbackDecoder for Field3DDecoder {
    type Output = Array3<f32>;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let values: &[f32] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("Field3D buffer cast failed: {err}")))?;
        Array3::from_shape_vec(self.shape, values.to_vec())
            .map_err(|err| GpuError::Validation(format!("Field3D shape mismatch: {err}")))
    }
}

/// Encodes a pooled GPU-to-CPU readback of one full 3D field component (`shape = [nz, ny, nx]`)
/// onto `stream`.
pub fn encode_read_field(
    stream: &mut GpuStream,
    grid: &Grid,
    component: FieldComponent,
) -> GpuReadback<Array3<f32>> {
    let field = &component.array(grid).gpu;
    let byte_len = field.data.size();
    stream
        .read_buffer(&field.data, 0, byte_len, Field3DDecoder { shape: field.shape })
        .expect("Field GPU buffer must be readable")
}

/// Reads one full 3D field component from GPU into a freshly allocated `Array3<f32>`
/// (`shape = [nz, ny, nx]`) using `ctx`'s pooled staging allocator.
pub async fn read_field_from_gpu(
    ctx: &GpuContext,
    grid: &Grid,
    component: FieldComponent,
) -> Array3<f32> {
    let mut stream = ctx.stream(Some("read_field_from_gpu"));
    let rb = encode_read_field(&mut stream, grid, component);
    stream.submit();
    rb.await.expect("Failed to read 3D field from GPU")
}
