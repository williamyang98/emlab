use std::sync::{Arc, atomic::AtomicUsize};

use cgmath::Vector3;
use ec_fdtd_3d::grid::{FieldData, Grid};
use gpu_common::{
    primitives::{Axis3D, RGBA},
    tests::get_test_harness,
};
use ndarray::Array3;
use visualiser_ui::{ec_fdtd_3d_viewer::Quantity, volume_viewer::VolumeViewer};

const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;
const VIEWPORT_W: u32 = 384;
const VIEWPORT_H: u32 = 256;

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

async fn render_volume_viewer_into_egui_target(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    viewer: &mut VolumeViewer,
    renderer: &mut egui_wgpu::Renderer,
) -> Vec<u8> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("volume_viewer_egui_target"),
        size: wgpu::Extent3d {
            width: VIEWPORT_W,
            height: VIEWPORT_H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target.create_view(&wgpu::TextureViewDescriptor::default());

    let ctx = egui::Context::default();
    let raw_input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(VIEWPORT_W as f32, VIEWPORT_H as f32),
        )),
        ..Default::default()
    };

    ctx.begin_pass(raw_input);
    ctx.root_ui(|ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            viewer.render(ui);
        });
    });
    let mut full_output = ctx.end_pass();
    let paint_jobs = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);

    let screen_descriptor = egui_wgpu::ScreenDescriptor {
        size_in_pixels: [VIEWPORT_W, VIEWPORT_H],
        pixels_per_point: full_output.pixels_per_point,
    };

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("volume_viewer_test_encoder"),
    });
    viewer.on_command_encoder(&mut encoder, renderer);

    for (id, deltas) in full_output.textures_delta.set.iter_mut() {
        while let Some(delta) = deltas.pop() {
            renderer.update_texture(device, queue, *id, &delta);
        }
    }
    for id in full_output.textures_delta.free.iter() {
        renderer.free_texture(id);
    }
    full_output.textures_delta.clear();

    let extra_cbs = renderer.update_buffers(
        device,
        queue,
        &mut encoder,
        paint_jobs.as_slice(),
        &screen_descriptor,
    );

    let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("volume_viewer_egui_pass"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: &target_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    let mut render_pass = render_pass.forget_lifetime();
    renderer.render(&mut render_pass, paint_jobs.as_slice(), &screen_descriptor);
    drop(render_pass);

    let bytes_per_row = VIEWPORT_W * 4;
    assert_eq!(bytes_per_row % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT, 0);
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("volume_viewer_test_readback"),
        size: (bytes_per_row * VIEWPORT_H) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &target,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(VIEWPORT_H),
            },
        },
        wgpu::Extent3d {
            width: VIEWPORT_W,
            height: VIEWPORT_H,
            depth_or_array_layers: 1,
        },
    );
    queue.submit(extra_cbs.into_iter().chain(std::iter::once(encoder.finish())));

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
    let pixels = mapped.to_vec();
    drop(mapped);
    readback.unmap();
    pixels
}

fn assert_non_background_in_viewport_bgra(pixels: &[u8], background: RGBA<f32>, message: &str) {
    // Inspect only the right-hand 3D viewport area (x >= 200) to exclude the left controls column.
    let mut changed = 0usize;
    for y in 20..(VIEWPORT_H - 20) {
        for x in 200..(VIEWPORT_W - 10) {
            let idx = ((y * VIEWPORT_W + x) * 4) as usize;
            let blue = pixels[idx] as f32 / 255.0;
            let green = pixels[idx + 1] as f32 / 255.0;
            let red = pixels[idx + 2] as f32 / 255.0;
            if (red - background.r).abs()
                + (green - background.g).abs()
                + (blue - background.b).abs()
                > 0.1
            {
                changed += 1;
            }
        }
    }
    assert!(changed > 0, "{message}");
}

#[pollster::test]
async fn dda_samples_nonzero_volume() {
    let (device, queue) = get_test_harness().await;

    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        TARGET_FORMAT,
        egui_wgpu::RendererOptions::default(),
    );
    let mut viewer = VolumeViewer::new(device.clone());
    viewer.on_egui_init(&mut renderer, TARGET_FORMAT);

    let grid = test_grid(&device);
    let shape = grid.voltage.z.shape;
    let mut data = Array3::<f32>::zeros(shape);
    data.fill(1.0);
    grid.voltage.z.write(&queue, &data);
    viewer.set_field_data(FieldData::from_grid(&grid, Arc::new(AtomicUsize::new(0))));

    let pixels = render_volume_viewer_into_egui_target(&device, &queue, &mut viewer, &mut renderer).await;
    assert_non_background_in_viewport_bgra(
        &pixels,
        viewer.background(),
        "DDA produced only background pixels",
    );
    assert!(
        (viewer.camera_aspect_ratio() - 1.0).abs() > 0.05,
        "expected dynamic aspect ratio matching egui panel, got {}",
        viewer.camera_aspect_ratio()
    );
}

#[pollster::test]
async fn cell_topology_samples_nonzero_volume() {
    let (device, queue) = get_test_harness().await;

    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        TARGET_FORMAT,
        egui_wgpu::RendererOptions::default(),
    );
    let mut viewer = VolumeViewer::new(device.clone());
    viewer.on_egui_init(&mut renderer, TARGET_FORMAT);
    viewer.set_quantity(Quantity::EpsilonR);

    let mut grid = test_grid(&device);
    let shape = grid.epsilon_r.gpu.shape;
    let mut data = Array3::<f32>::zeros(shape);
    data.fill(1.0);
    grid.epsilon_r.cpu = data;
    grid.epsilon_r.write(&queue);
    viewer.set_field_data(FieldData::from_grid(&grid, Arc::new(AtomicUsize::new(0))));

    let pixels = render_volume_viewer_into_egui_target(&device, &queue, &mut viewer, &mut renderer).await;
    assert_non_background_in_viewport_bgra(
        &pixels,
        viewer.background(),
        "cell topology produced only background pixels",
    );
}

#[pollster::test]
async fn edge_current_topology_samples_reconstructed_field() {
    let (device, queue) = get_test_harness().await;

    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        TARGET_FORMAT,
        egui_wgpu::RendererOptions::default(),
    );
    let mut viewer = VolumeViewer::new(device.clone());
    viewer.on_egui_init(&mut renderer, TARGET_FORMAT);
    viewer.set_quantity(Quantity::EdgeCurrent);
    viewer.set_axis_mode(Axis3D::X);

    let grid = test_grid(&device);
    let shape = grid.current.y.shape;
    let data = Array3::<f32>::from_shape_fn(shape, |(k, _, _)| {
        if k % 2 == 0 { 1.0 } else { -1.0 }
    });
    grid.current.y.write(&queue, &data);
    viewer.set_field_data(FieldData::from_grid(&grid, Arc::new(AtomicUsize::new(0))));

    let pixels = render_volume_viewer_into_egui_target(&device, &queue, &mut viewer, &mut renderer).await;
    assert_non_background_in_viewport_bgra(
        &pixels,
        viewer.background(),
        "edge-current topology produced only background pixels",
    );
}
