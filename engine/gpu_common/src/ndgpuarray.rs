use crate::memory::TrackedDevice as _;
use std::{marker::PhantomData, num::NonZeroU64};
use cgmath::Vector3;
use ndarray::{Array, Dim, Dimension, Ix, ShapeBuilder};

use crate::{error::GpuError, stream::GpuStream};

/// WebGPU's worst-case `min_storage_buffer_offset_alignment` (256 bytes). Aligning packed
/// sub-arrays to this guarantees valid storage bindings on every native and browser backend.
const PACKED_ALIGN: wgpu::BufferAddress = 256;

fn align_up(value: wgpu::BufferAddress, align: wgpu::BufferAddress) -> wgpu::BufferAddress {
    value.div_ceil(align) * align
}

#[derive(Clone, Debug)]
pub struct NdGpuArray<T, const N: usize> {
    pub device: wgpu::Device,
    pub data: wgpu::Buffer,
    /// Byte offset of this array's slice inside `data` (0 for standalone buffers).
    pub offset: wgpu::BufferAddress,
    /// Byte length of this array's slice inside `data`.
    pub size: wgpu::BufferAddress,
    pub shape: [usize; N],
    _phantom_type: PhantomData<T>,
}

impl<T: Sized, const N: usize> NdGpuArray<T, N> {
    #[track_caller]
    pub fn new(
        device: wgpu::Device,
        shape: [usize; N],
        label: Option<&'_ str>,
        usage: Option<wgpu::BufferUsages>,
        mapped_at_creation: Option<bool>,
    ) -> Self {
        let total_elems = shape.iter().product::<usize>();
        let size_bytes = (std::mem::size_of::<T>() * total_elems) as wgpu::BufferAddress;
        let default_usage_flags =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let usage = usage.unwrap_or(default_usage_flags);
        let mapped_at_creation = mapped_at_creation.unwrap_or(false);
        let data = device.tracked_buffer(&wgpu::BufferDescriptor {
            label,
            size: size_bytes,
            usage,
            mapped_at_creation,
        });
        Self {
            device,
            data,
            offset: 0,
            size: size_bytes,
            shape,
            _phantom_type: PhantomData,
        }
    }

    /// Allocates `K` arrays inside one shared `wgpu::Buffer`, each 256-byte aligned so it can be
    /// bound either individually via [`Self::bind_entry`] or together as one packed storage buffer.
    #[track_caller]
    pub fn new_packed<const K: usize>(
        device: wgpu::Device,
        shapes: [[usize; N]; K],
        label: Option<&'_ str>,
        usage: Option<wgpu::BufferUsages>,
    ) -> [Self; K] {
        let elem_size = std::mem::size_of::<T>() as wgpu::BufferAddress;
        let mut offsets = [0 as wgpu::BufferAddress; K];
        let mut sizes = [0 as wgpu::BufferAddress; K];
        let mut cursor: wgpu::BufferAddress = 0;
        for i in 0..K {
            let elems = shapes[i].iter().product::<usize>() as wgpu::BufferAddress;
            let bytes = elem_size * elems;
            offsets[i] = cursor;
            sizes[i] = bytes;
            cursor = align_up(cursor + bytes.max(4), PACKED_ALIGN);
        }
        let default_usage_flags =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let data = device.tracked_buffer(&wgpu::BufferDescriptor {
            label,
            size: cursor.max(4),
            usage: usage.unwrap_or(default_usage_flags),
            mapped_at_creation: false,
        });
        std::array::from_fn(|i| Self {
            device: device.clone(),
            data: data.clone(),
            offset: offsets[i],
            size: sizes[i],
            shape: shapes[i],
            _phantom_type: PhantomData,
        })
    }

    /// Element offset of this slice inside `self.data`.
    pub fn elem_offset(&self) -> u32 {
        debug_assert_eq!(self.offset as usize % std::mem::size_of::<T>(), 0);
        (self.offset as usize / std::mem::size_of::<T>()) as u32
    }

    /// Bind group entry for this array's slice inside `self.data`.
    pub fn bind_entry(&self, binding: u32) -> wgpu::BindGroupEntry<'_> {
        wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &self.data,
                offset: self.offset,
                size: NonZeroU64::new(self.size),
            }),
        }
    }
}

impl<T: bytemuck::Pod, const N: usize> NdGpuArray<T, N>
where
    Dim<[Ix; N]>: Dimension,
{
    pub fn write(&self, queue: &wgpu::Queue, src: &Array<T, Dim<[Ix; N]>>) {
        assert_eq!(
            src.shape(),
            self.shape,
            "Source cpu buffer had shape={:?} but source gpu buffer had shape={:?}",
            src.shape(),
            self.shape
        );
        let src_view: &[T] = src.as_slice().expect("Expected contiguous array");
        let bytes_view: &[u8] = bytemuck::cast_slice(src_view);
        queue.write_buffer(&self.data, self.offset, bytes_view);
    }
}

#[derive(Clone, Debug)]
pub struct GpuBuffer<T: Sized> {
    pub device: wgpu::Device,
    pub data: wgpu::Buffer,
    _phantom_type: PhantomData<T>,
}

impl<T: Sized> GpuBuffer<T> {
    #[track_caller]
    pub fn new(
        device: wgpu::Device,
        label: Option<&'_ str>,
        usage: Option<wgpu::BufferUsages>,
        mapped_at_creation: Option<bool>,
    ) -> Self {
        let size_bytes = std::mem::size_of::<T>();
        let default_usage_flags =
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let usage = usage.unwrap_or(default_usage_flags);
        let mapped_at_creation = mapped_at_creation.unwrap_or(false);
        let data = device.tracked_buffer(&wgpu::BufferDescriptor {
            label,
            size: size_bytes as wgpu::BufferAddress,
            usage,
            mapped_at_creation,
        });
        Self {
            device,
            data,
            _phantom_type: PhantomData,
        }
    }
}

impl<T: bytemuck::Pod> GpuBuffer<T> {
    pub fn write(&self, queue: &wgpu::Queue, src: &T) {
        let bytes_view: &[u8] = bytemuck::bytes_of(src);
        queue.write_buffer(&self.data, 0, bytes_view);
    }
}

#[derive(Clone, Debug)]
pub struct GpuBufferBinding<T> {
    pub cpu: T,
    pub gpu: GpuBuffer<T>,
}

impl<T: bytemuck::Pod> GpuBufferBinding<T> {
    #[track_caller]
    pub fn new(
        device: wgpu::Device,
        label: Option<&'_ str>,
        usage: Option<wgpu::BufferUsages>,
        mapped_at_creation: Option<bool>,
    ) -> Self {
        Self {
            cpu: T::zeroed(),
            gpu: GpuBuffer::new(device, label, usage, mapped_at_creation),
        }
    }

    pub fn write(&self, queue: &wgpu::Queue) {
        self.gpu.write(queue, &self.cpu);
    }

    /// Stream-ordered uniform/buffer upload into `stream`.
    pub fn stage_write(&self, stream: &GpuStream) -> Result<(), GpuError> {
        stream.stage_pod(&self.gpu.data, 0, &self.cpu)
    }
}

#[derive(Clone, Debug)]
pub struct NdGpuArrayBinding<T: bytemuck::Pod, const N: usize>
where
    Dim<[Ix; N]>: Dimension,
{
    pub cpu: Array<T, Dim<[Ix; N]>>,
    pub gpu: NdGpuArray<T, N>,
}

impl<T: bytemuck::Pod + Default, const N: usize> NdGpuArrayBinding<T, N>
where
    Dim<[Ix; N]>: Dimension,
{
    #[track_caller]
    pub fn new(
        device: wgpu::Device,
        shape: [usize; N],
        label: Option<&str>,
        usage: Option<wgpu::BufferUsages>,
        mapped_at_creation: Option<bool>,
    ) -> Self
    where
        [usize; N]: ShapeBuilder<Dim = Dim<[Ix; N]>>,
    {
        Self {
            cpu: Array::default(shape),
            gpu: NdGpuArray::new(device, shape, label, usage, mapped_at_creation),
        }
    }

    #[track_caller]
    pub fn new_packed<const K: usize>(
        device: wgpu::Device,
        shapes: [[usize; N]; K],
        label: Option<&str>,
        usage: Option<wgpu::BufferUsages>,
    ) -> [Self; K]
    where
        [usize; N]: ShapeBuilder<Dim = Dim<[Ix; N]>>,
    {
        let gpus = NdGpuArray::new_packed(device, shapes, label, usage);
        let mut iter = gpus.into_iter();
        std::array::from_fn(|i| Self {
            cpu: Array::default(shapes[i]),
            gpu: iter.next().expect("exact length"),
        })
    }

    pub fn write(&self, queue: &wgpu::Queue) {
        self.gpu.write(queue, &self.cpu);
    }

    /// Stream-ordered contiguous array upload into `stream`.
    pub fn stage_write(&self, stream: &GpuStream) -> Result<(), GpuError> {
        let src_view: &[T] = self.cpu.as_slice().expect("Expected contiguous array");
        stream.stage_write(&self.gpu.data, self.gpu.offset, bytemuck::cast_slice(src_view))
    }
}

pub trait GpuVector3Ref<T, const N: usize> {
    fn as_vec_ref(&self) -> Vector3<&NdGpuArray<T, N>>;
}

impl<T, const N: usize> GpuVector3Ref<T, N> for Vector3<NdGpuArray<T, N>> {
    fn as_vec_ref(&self) -> Vector3<&NdGpuArray<T, N>> {
        Vector3 {
            x: &self.x,
            y: &self.y,
            z: &self.z,
        }
    }
}

impl<T: bytemuck::Pod, const N: usize> GpuVector3Ref<T, N> for Vector3<NdGpuArrayBinding<T, N>>
where
    Dim<[Ix; N]>: Dimension,
{
    fn as_vec_ref(&self) -> Vector3<&NdGpuArray<T, N>> {
        Vector3 {
            x: &self.x.gpu,
            y: &self.y.gpu,
            z: &self.z.gpu,
        }
    }
}
