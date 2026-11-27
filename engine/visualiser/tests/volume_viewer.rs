use cgmath::{Vector2, Vector3};
use ec_fdtd_3d::grid::Grid;
use gpu_common::primitives::{Axis3D, RGBA};
use ndarray::Array3;
use visualiser::{ec_fdtd_3d_viewer::Quantity, volume_viewer::VolumeViewer};

fn test_size() -> Vector2<u32> {
    Vector2::new(64, 64)
}

async fn test_device(label: &'static str) -> Option<(wgpu::Device, wgpu::Queue)> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::GL | wgpu::Backends::DX12,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = match instance
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
    {
        Ok(adapter) => adapter,
        Err(error) => {
            eprintln!("Skipping {label} test: no wgpu adapter available: {error}");
            return None;
        }
    };
    let (device, queue) = match adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some(label),
            required_limits: adapter.limits(),
            ..Default::default()
        })
        .await
    {
        Ok(device) => device,
        Err(error) => {
            eprintln!("Skipping {label} test: device request failed: {error}");
            return None;
        }
    };
    Some((device, queue))
}

fn test_grid(device: &wgpu::Device) -> Grid {
    Grid::new(
        device.clone(),
        Vector3 {
            x: 8,
            y: 8,
            z: 4,
        },
    )
}

fn command_encoder(device: &wgpu::Device, label: &str) -> wgpu::CommandEncoder {
    device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some(label),
    })
}

async fn assert_non_background(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    mut encoder: wgpu::CommandEncoder,
    texture: &wgpu::Texture,
    size: Vector2<u32>,
    background: RGBA<f32>,
    message: &str,
) {
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("volume_viewer_test_readback"),
        size: (size.x * size.y * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.x * 4),
                rows_per_image: Some(size.y),
            },
        },
        wgpu::Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(Some(encoder.finish()));

    let (tx, rx) = futures::channel::oneshot::channel();
    readback.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        tx.send(result).expect("map result channel");
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .expect("poll");
    rx.await.expect("map callback").expect("map result");

    let mapped = readback.get_mapped_range(..).expect("mapped readback");
    let changed = mapped
        .chunks_exact(4)
        .filter(|pixel| {
            let red = pixel[0] as f32 / 255.0;
            let green = pixel[1] as f32 / 255.0;
            let blue = pixel[2] as f32 / 255.0;
            (red - background.r).abs()
                + (green - background.g).abs()
                + (blue - background.b).abs()
                > 0.1
        })
        .count();
    drop(mapped);
    readback.unmap();

    assert!(changed > 0, "{message}");
}

#[pollster::test]
async fn dda_samples_nonzero_volume() {
    let Some((device, queue)) = test_device("dda_test_device").await else {
        return;
    };

    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    let size = test_size();
    let mut viewer = VolumeViewer::new(device.clone(), queue.clone(), size);
    viewer.on_egui_init(&mut renderer);

    let mut grid = test_grid(&device);
    let shape = grid.voltage.z.gpu.shape;
    let mut data = Array3::<f32>::zeros(shape);
    data.fill(1.0);
    grid.voltage.z.cpu = data;
    grid.voltage.z.write(&queue);
    viewer.set_view_to_grid(&grid);

    let mut encoder = command_encoder(&device, "dda_test_encoder");
    viewer.on_command_encoder(&mut encoder, &mut renderer);

    assert_non_background(
        &device,
        &queue,
        encoder,
        viewer.render_texture(),
        size,
        viewer.background(),
        "DDA produced only background pixels",
    )
    .await;
}

#[pollster::test]
async fn cell_topology_samples_nonzero_volume() {
    let Some((device, queue)) = test_device("cell_topology_test_device").await else {
        return;
    };

    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    let size = test_size();
    let mut viewer = VolumeViewer::new(device.clone(), queue.clone(), size);
    viewer.on_egui_init(&mut renderer);
    viewer.set_quantity(Quantity::EpsilonR);

    let mut grid = test_grid(&device);
    let shape = grid.epsilon_r.gpu.shape;
    let mut data = Array3::<f32>::zeros(shape);
    data.fill(1.0);
    grid.epsilon_r.cpu = data;
    grid.epsilon_r.write(&queue);
    viewer.set_view_to_grid(&grid);

    let mut encoder = command_encoder(&device, "cell_topology_test_encoder");
    viewer.on_command_encoder(&mut encoder, &mut renderer);

    assert_non_background(
        &device,
        &queue,
        encoder,
        viewer.render_texture(),
        size,
        viewer.background(),
        "cell topology produced only background pixels",
    )
    .await;
}

#[pollster::test]
async fn edge_current_topology_samples_reconstructed_field() {
    let Some((device, queue)) = test_device("edge_current_topology_test_device").await else {
        return;
    };

    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        wgpu::TextureFormat::Bgra8Unorm,
        egui_wgpu::RendererOptions::default(),
    );
    let size = test_size();
    let mut viewer = VolumeViewer::new(device.clone(), queue.clone(), size);
    viewer.on_egui_init(&mut renderer);
    viewer.set_quantity(Quantity::EdgeCurrent);
    viewer.set_axis_mode(Axis3D::X);

    let mut grid = test_grid(&device);
    let shape = grid.current.y.gpu.shape;
    let data = Array3::<f32>::from_shape_fn(shape, |(k, _, _)| {
        if k % 2 == 0 { 1.0 } else { -1.0 }
    });
    grid.current.y.cpu = data;
    grid.current.y.write(&queue);
    viewer.set_view_to_grid(&grid);

    let mut encoder = command_encoder(&device, "edge_current_topology_test_encoder");
    viewer.on_command_encoder(&mut encoder, &mut renderer);

    assert_non_background(
        &device,
        &queue,
        encoder,
        viewer.render_texture(),
        size,
        viewer.background(),
        "edge-current topology produced only background pixels",
    )
    .await;
}
