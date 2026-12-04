use std::marker::PhantomData;
use cgmath::Vector3;
use ndarray::{Array, Dim, Dimension, Ix, ShapeBuilder};
use futures::channel::oneshot;

use crate::{error::GpuError, stream::GpuStream};

#[derive(Clone, Debug)]
pub struct NdGpuArray<T, const N: usize> {
    pub device: wgpu::Device,
    pub data: wgpu::Buffer,
    pub shape: [usize; N],
    _phantom_type: PhantomData<T>,
}

impl<T: Sized, const N: usize> NdGpuArray<T, N> {
    pub fn new(device: wgpu::Device, shape: [usize; N], label: Option<&'_ str>, usage: Option<wgpu::BufferUsages>, mapped_at_creation: Option<bool>) -> Self {
        let total_elems = shape.iter().product::<usize>();
        let size_bytes = std::mem::size_of::<T>()*total_elems;
        let default_usage_flags = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let usage = usage.unwrap_or(default_usage_flags);
        let mapped_at_creation = mapped_at_creation.unwrap_or(false);
        let data = device.create_buffer(&wgpu::BufferDescriptor {
            label,
            size: size_bytes as wgpu::BufferAddress,
            usage,
            mapped_at_creation,
        });
        Self {
            device,
            data,
            shape,
            _phantom_type: PhantomData,
        }
    }
}

impl<T: bytemuck::Pod, const N: usize> NdGpuArray<T, N>
where
    Dim<[Ix; N]>: Dimension
{
    pub fn write(&self, queue: &wgpu::Queue, src: &Array<T, Dim<[Ix; N]>>) {
        assert_eq!(src.shape(), self.shape, "Source cpu buffer had shape={:?} but source gpu buffer had shape={:?}", src.shape(), self.shape);
        let src_view: &[T] = src.as_slice().expect("Expected contiguous array");
        let bytes_view: &[u8] = bytemuck::cast_slice(src_view);
        queue.write_buffer(&self.data, 0, bytes_view);
    }

    pub async fn mapped_read(&self, queue: &wgpu::Queue, dest: &mut Array<T, Dim<[Ix; N]>>, readback: &wgpu::Buffer) {
        let src_size_bytes = self.data.size();
        let required_usage_flags = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        assert!(readback.usage().contains(required_usage_flags), "Readback buffer must have flags {:?} but got {:?}", required_usage_flags, readback.usage());
        assert!(readback.size() as usize >= src_size_bytes as usize, "Readback buffer of size {} bytes must be larger or equal to gpu buffer of size {}", readback.size(), src_size_bytes);
        let dest_size_bytes = dest.len() * std::mem::size_of::<T>();
        assert_eq!(dest_size_bytes, src_size_bytes as usize, "Destination buffer of size {} bytes must be equal to gpu buffer of size {}", dest_size_bytes, src_size_bytes);
        assert_eq!(dest.shape(), self.shape, "Destination cpu buffer had shape={:?} but source gpu buffer had shape={:?}", dest.shape(), self.shape);

        let mut command_encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("copy_buffer_to_buffer for async mapped_read"),
        });
        command_encoder.copy_buffer_to_buffer(&self.data, 0, readback, 0, self.data.size());
        queue.submit([command_encoder.finish()]);

        let (tx, rx) = oneshot::channel();
        let bounds = 0..src_size_bytes;
        readback.slice(bounds.clone()).map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).expect("Failed to send map_async result to oneshot channel");
        });

        // Native only: drive the callback if outside browser to resolve it
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }).unwrap();

        let read_result = rx.await.expect("Failed to receive map_async result from oneshot channel");
        read_result.expect("Failed map_async from readback buffer");

        let mapped_view = readback.get_mapped_range(bounds).expect("Failed to get mapped range");
        let src_view: &[T] = bytemuck::cast_slice(&mapped_view);
        let dest_view = dest.as_slice_mut().expect("Failed to get mutable slice of ndarray");
        dest_view.copy_from_slice(src_view);
        drop(mapped_view);
        readback.unmap();
    }
}

#[derive(Clone, Debug)]
pub struct GpuBuffer<T: Sized> {
    pub device: wgpu::Device,
    pub data: wgpu::Buffer,
    _phantom_type: PhantomData<T>,
}

impl<T: Sized> GpuBuffer<T> {
    pub fn new(device: wgpu::Device, label: Option<&'_ str>, usage: Option<wgpu::BufferUsages>, mapped_at_creation: Option<bool>) -> Self {
        let size_bytes = std::mem::size_of::<T>();
        let default_usage_flags = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let usage = usage.unwrap_or(default_usage_flags);
        let mapped_at_creation = mapped_at_creation.unwrap_or(false);
        let data = device.create_buffer(&wgpu::BufferDescriptor {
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

    pub async fn mapped_read(&self, queue: &wgpu::Queue, dest: &mut T, readback: &wgpu::Buffer) {
        let src_size_bytes = self.data.size();
        let required_usage_flags = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ;
        assert!(readback.usage().contains(required_usage_flags), "Readback buffer must have flags {:?} but got {:?}", required_usage_flags, readback.usage());
        assert!(readback.size() as usize >= src_size_bytes as usize, "Readback buffer of size {} bytes must be larger or equal to gpu buffer of size {}", readback.size(), src_size_bytes);
        let dest_size_bytes = std::mem::size_of::<T>();
        assert_eq!(dest_size_bytes, src_size_bytes as usize, "Destination buffer of size {} bytes must be larger or equal to gpu buffer of size {}", dest_size_bytes, src_size_bytes);

        let mut command_encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("copy_buffer_to_buffer for async mapped_read"),
        });
        command_encoder.copy_buffer_to_buffer(&self.data, 0, readback, 0, self.data.size());
        queue.submit([command_encoder.finish()]);

        let (tx, rx) = oneshot::channel();
        let bounds = 0..src_size_bytes;
        readback.slice(bounds.clone()).map_async(wgpu::MapMode::Read, move |res| {
            tx.send(res).expect("Failed to send map_async result to oneshot channel");
        });

        // Native only: drive the callback if outside browser to resolve it
        #[cfg(not(target_arch = "wasm32"))]
        self.device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        }).unwrap();

        let read_result = rx.await.expect("Failed to receive map_async result from oneshot channel");
        read_result.expect("Failed map_async from readback buffer");

        let mapped_view = readback.get_mapped_range(bounds).expect("Failed to get mapped range");
        *dest = bytemuck::pod_read_unaligned(&mapped_view);
        drop(mapped_view);
        readback.unmap();
    }
}

#[derive(Clone, Debug)]
pub struct GpuBufferBinding<T> {
    pub cpu: T,
    pub gpu: GpuBuffer<T>,
}

impl<T: bytemuck::Pod> GpuBufferBinding<T> {
    pub fn new(device: wgpu::Device, label: Option<&'_ str>, usage: Option<wgpu::BufferUsages>, mapped_at_creation: Option<bool>) -> Self {
        Self {
            cpu: T::zeroed(),
            gpu: GpuBuffer::new(device, label, usage, mapped_at_creation),
        }
    }

    pub fn write(&self, queue: &wgpu::Queue) {
        self.gpu.write(queue, &self.cpu);
    }

    /// Stream-ordered uniform/buffer upload into `stream`.
    pub fn stage_write(&self, stream: &mut GpuStream) -> Result<(), GpuError> {
        stream.stage_pod(&self.gpu.data, 0, &self.cpu)
    }

    pub async fn mapped_read(&mut self, queue: &wgpu::Queue, readback: &wgpu::Buffer) {
        self.gpu.mapped_read(queue, &mut self.cpu, readback).await
    }
}

#[derive(Clone, Debug)]
pub struct NdGpuArrayBinding<T: bytemuck::Pod,  const N: usize>
where
    Dim<[Ix; N]>: Dimension
{
    pub cpu: Array<T, Dim<[Ix; N]>>,
    pub gpu: NdGpuArray<T, N>,
}

impl<T: bytemuck::Pod + Default, const N: usize> NdGpuArrayBinding<T, N>
where
    Dim<[Ix; N]>: Dimension,
{
    pub fn new(device: wgpu::Device, shape: [usize; N], label: Option<&str>, usage: Option<wgpu::BufferUsages>, mapped_at_creation: Option<bool>) -> Self
    where
        [usize; N]: ShapeBuilder<Dim = Dim<[Ix; N]>>,
    {
        Self {
            cpu: Array::default(shape),
            gpu: NdGpuArray::new(device, shape, label, usage, mapped_at_creation),
        }
    }

    pub fn write(&self, queue: &wgpu::Queue) {
        self.gpu.write(queue, &self.cpu);
    }

    /// Stream-ordered contiguous array upload into `stream`.
    pub fn stage_write(&self, stream: &mut GpuStream) -> Result<(), GpuError> {
        let src_view: &[T] = self.cpu.as_slice().expect("Expected contiguous array");
        stream.stage_write(&self.gpu.data, 0, bytemuck::cast_slice(src_view))
    }

    pub async fn mapped_read(&mut self, queue: &wgpu::Queue, readback: &wgpu::Buffer) {
        self.gpu.mapped_read(queue, &mut self.cpu, readback).await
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
    Dim<[Ix; N]>: Dimension
{
    fn as_vec_ref(&self) -> Vector3<&NdGpuArray<T, N>> {
        Vector3 {
            x: &self.x.gpu,
            y: &self.y.gpu,
            z: &self.z.gpu,
        }
    }
}
