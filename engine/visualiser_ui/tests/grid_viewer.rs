use std::sync::{Arc, atomic::AtomicUsize};

use cgmath::Vector3;
use ec_fdtd_3d::grid::{FieldData, Grid};
use gpu_common::{primitives::Axis3D, tests::get_test_harness};
use ndarray::Array3;
use visualiser_ui::ec_fdtd_3d_viewer::{GridViewer, Quantity};

const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Bgra8Unorm;
const VIEWPORT_W: u32 = 384;
const VIEWPORT_H: u32 = 256;

fn test_grid(device: &wgpu::Device, queue: &wgpu::Queue) -> Grid {
    let mut grid = Grid::new(device.clone(), Vector3::new(16, 12, 4));
    for (i, v) in grid.grid_lines.x.cpu.iter_mut().enumerate() {
        *v = i as f32;
    }
    for (i, v) in grid.grid_lines.y.cpu.iter_mut().enumerate() {
        *v = i as f32;
    }
    for (i, v) in grid.grid_lines.z.cpu.iter_mut().enumerate() {
        *v = i as f32;
    }
    grid.grid_lines.x.write(queue);
    grid.grid_lines.y.write(queue);
    grid.grid_lines.z.write(queue);
    grid
}

async fn render_grid_viewer_into_egui_target(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    viewer: &mut GridViewer,
    renderer: &mut egui_wgpu::Renderer,
) -> Vec<u8> {
    let target = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("grid_viewer_egui_target"),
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
        label: Some("grid_viewer_test_encoder"),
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
        label: Some("grid_viewer_egui_pass"),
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
        label: Some("grid_viewer_readback"),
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
    readback.slice(..).map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).expect("map channel");
    });
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .expect("poll");
    rx.await.expect("callback").expect("map result");

    let mapped = readback.get_mapped_range(..).expect("mapped range");
    let pixels = mapped.to_vec();
    drop(mapped);
    readback.unmap();
    pixels
}

fn count_strongly_coloured_pixels_bgra(pixels: &[u8]) -> usize {
    // Positive values paint bright green (G > 180, B < 50, R < 50) and negative values paint bright red.
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            let b = px[0];
            let g = px[1];
            let r = px[2];
            (g > 150 && r < 60 && b < 60) || (r > 150 && g < 60 && b < 60)
        })
        .count()
}

#[pollster::test]
async fn grid_viewer_renders_directly_into_egui_pass_for_voltage_cell_and_edge_current() {
    let (device, queue) = get_test_harness().await;
    let mut renderer = egui_wgpu::Renderer::new(
        &device,
        TARGET_FORMAT,
        egui_wgpu::RendererOptions::default(),
    );

    let mut viewer = GridViewer::new(device.clone());
    viewer.on_egui_init(&mut renderer, TARGET_FORMAT);

    let mut grid = test_grid(&device, &queue);
    let vx_data = Array3::from_elem(grid.voltage.x.shape, 1.0f32);
    grid.voltage.x.write(&queue, &vx_data);
    grid.epsilon_r.cpu.fill(1.0);
    grid.epsilon_r.write(&queue);

    let shape_iy = grid.current.y.shape;
    let iy_data = Array3::from_shape_fn(shape_iy, |(k, _, _)| {
        if k % 2 == 0 { 1.0 } else { -1.0 }
    });
    grid.current.y.write(&queue, &iy_data);

    viewer.set_field_data(FieldData::from_grid(&grid, Arc::new(AtomicUsize::new(0))));
    viewer.set_z_slice(1);

    // 1. Voltage (EdgeX)
    viewer.set_quantity(Quantity::Voltage);
    viewer.set_axis_mode(Axis3D::X);
    let px_v = render_grid_viewer_into_egui_target(&device, &queue, &mut viewer, &mut renderer).await;
    let coloured_v = count_strongly_coloured_pixels_bgra(&px_v);
    assert!(
        coloured_v > 100,
        "expected bright green Voltage pixels in egui render pass, got {coloured_v}"
    );
    // Viewport width (384 - 170 left controls ~= 200) vs height (~240) should produce a non-1:1 aspect ratio.
    assert!(
        (viewer.camera_aspect_ratio() - 1.0).abs() > 0.05,
        "expected dynamic aspect ratio matching egui panel, got {}",
        viewer.camera_aspect_ratio()
    );

    // 2. EpsilonR (Cell)
    viewer.set_quantity(Quantity::EpsilonR);
    let px_eps = render_grid_viewer_into_egui_target(&device, &queue, &mut viewer, &mut renderer).await;
    let coloured_eps = count_strongly_coloured_pixels_bgra(&px_eps);
    assert!(
        coloured_eps > 100,
        "expected bright green EpsilonR pixels in egui render pass, got {coloured_eps}"
    );

    // 3. EdgeCurrent (reconstructed curl on EdgeX)
    viewer.set_quantity(Quantity::EdgeCurrent);
    viewer.set_axis_mode(Axis3D::X);
    let px_ec = render_grid_viewer_into_egui_target(&device, &queue, &mut viewer, &mut renderer).await;
    let coloured_ec = count_strongly_coloured_pixels_bgra(&px_ec);
    assert!(
        coloured_ec > 100,
        "expected strongly coloured EdgeCurrent pixels in egui render pass, got {coloured_ec}"
    );
}
