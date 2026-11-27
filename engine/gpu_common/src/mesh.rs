use ndarray::{Array2, array};
use crate::ndgpuarray::NdGpuArray;

pub struct SquareMesh {
    pub device: wgpu::Device,
    pub vertices: NdGpuArray<f32, 2>,
    pub indices: NdGpuArray<u16, 2>,
    pub index_format: wgpu::IndexFormat,
}

impl SquareMesh {
    pub fn new(device: wgpu::Device, queue: &wgpu::Queue) -> Self {
        let vertices_data: Array2<f32> = array![
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
        ];
        let indices_data: Array2<u16> = array![
            [0, 1, 2],
            [0, 2, 3],
        ];
        let vertices_shape: [usize; 2] = vertices_data.shape().try_into().unwrap();
        let indices_shape: [usize; 2] = indices_data.shape().try_into().unwrap();
        let vertices: NdGpuArray<f32, 2> = NdGpuArray::new(
            device.clone(), vertices_shape,
            Some("square_mesh_vertices"),
            Some(wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST),
            Some(false),
        );
        let indices: NdGpuArray<u16,2> = NdGpuArray::new(
            device.clone(), indices_shape,
            Some("square_mesh_indices"),
            Some(wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST),
            Some(false),
        );
        vertices.write(queue, &vertices_data);
        indices.write(queue, &indices_data);

        let index_format = wgpu::IndexFormat::Uint16;

        Self {
            device,
            vertices,
            indices,
            index_format,
        }
    }

    pub fn get_total_indices(&self) -> usize {
        self.indices.shape.iter().product()
    }

    pub fn get_vertex_buffer_layout() -> &'static wgpu::VertexBufferLayout<'static> {
        static VERTEX_BUFFER_ATTRIBUTES: [wgpu::VertexAttribute; 1] = [
            wgpu::VertexAttribute { shader_location: 0, offset: 0, format: wgpu::VertexFormat::Float32x2 },
        ];
        static VERTEX_BUFFER_LAYOUT: wgpu::VertexBufferLayout<'static> = wgpu::VertexBufferLayout {
            array_stride: 8, 
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &VERTEX_BUFFER_ATTRIBUTES,
        };
        &VERTEX_BUFFER_LAYOUT
    }
}