//! GPU memory reports name the scope and line that made each allocation, and agree with wgpu's
//! own counters.
//!
//! Each test has its own device, so that it sees only its own memory, and they take turns, because
//! creating several devices at once can lose them (@pitfall(PIT-013)).

use std::sync::{Mutex, MutexGuard};

use gpu_common::{
    GpuContext,
    memory::{GpuMemoryReport, SiteUsage, TrackedDevice as _, report, totals},
    ndgpuarray::{NdGpuArray, NdGpuArrayBinding},
};
use scope::scope;

fn context() -> (GpuContext, MutexGuard<'static, ()>) {
    static TURN: Mutex<()> = Mutex::new(());
    let turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = pollster::block_on(GpuContext::new(None, Some("gpu_memory_test")))
        .expect("Failed to create a GpuContext for the test");
    (ctx, turn)
}

/// The report, checked against its own sum and wgpu's counters.
fn checked_report(ctx: &GpuContext) -> GpuMemoryReport {
    let report = report(&ctx.device).expect("this backend lists its allocations");
    let sum: u64 = report.allocations.iter().map(|a| a.bytes).sum();
    let totals = totals(&ctx.device);
    assert_eq!(report.allocated_bytes, sum);
    // The counters leave out padding, of which 64 KiB is the most that devices ask for.
    let padding = sum.checked_sub(totals.buffer_bytes + totals.texture_bytes);
    assert!(
        padding.is_some_and(|p| p < (report.allocations.len() as u64) << 16),
        "{totals:?} {report:#?}"
    );
    assert!(
        report
            .reserved_bytes
            .is_some_and(|r| r >= report.allocated_bytes)
    );
    report
}

fn site_at(report: &GpuMemoryReport, line: u32) -> Option<SiteUsage> {
    report.by_site().into_iter().find(|usage| {
        usage
            .site
            .is_some_and(|s| s.location.file() == file!() && s.location.line() == line)
    })
}

fn buffer(label: &str, size: u64) -> wgpu::BufferDescriptor<'_> {
    wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    }
}

#[test]
fn gpu_buffers_are_reported_by_site_until_they_are_freed() {
    const SIZE: u64 = 1 << 20;
    let (ctx, _turn) = context();
    let before = checked_report(&ctx);

    scope!("fields");
    let line = line!() + 2;
    let held: Vec<_> = (0..3)
        .map(|_| ctx.device.tracked_buffer(&buffer("field", SIZE)))
        .collect();

    let during = checked_report(&ctx);
    let usage = site_at(&during, line).expect("the buffers are listed");
    assert_eq!((usage.label.as_str(), usage.allocations), ("field", 3));
    assert_eq!(usage.bytes, 3 * SIZE);
    assert_eq!(scope::path(usage.site.unwrap().scope), "fields");
    assert_eq!(during.allocated_bytes, before.allocated_bytes + 3 * SIZE);

    drop(held);
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("the device is alive");
    let after = checked_report(&ctx);
    assert_eq!(site_at(&after, line), None);
    assert_eq!(after.allocated_bytes, before.allocated_bytes);
}

#[test]
fn gpu_arrays_show_where_they_were_made() {
    let (ctx, _turn) = context();
    let line = line!() + 1;
    let array = NdGpuArray::<f32, 1>::new(ctx.device.clone(), [1 << 18], Some("array"), None, None);
    let binding_line = line!() + 1;
    let binding = NdGpuArrayBinding::<f32, 1>::new(
        ctx.device.clone(),
        [1 << 16],
        Some("binding"),
        None,
        None,
    );
    let report = checked_report(&ctx);
    assert_eq!(site_at(&report, line).unwrap().bytes, array.data.size());
    let usage = site_at(&report, binding_line).unwrap();
    assert_eq!(usage.label, "binding");
    assert_eq!(usage.bytes, binding.gpu.data.size());
}

#[test]
fn gpu_textures_count_apart_from_buffers() {
    let (ctx, _turn) = context();
    let before = totals(&ctx.device);
    let line = line!() + 1;
    let _texture = ctx.device.tracked_texture(&wgpu::TextureDescriptor {
        label: Some("image"),
        size: wgpu::Extent3d {
            width: 1024,
            height: 1024,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let usage = site_at(&checked_report(&ctx), line).expect("the texture is listed");
    let after = totals(&ctx.device);
    let counted = after.texture_bytes - before.texture_bytes;
    assert!(counted >= 1024 * 1024 * 4);
    assert!(usage.bytes >= counted);
    assert_eq!(after.buffer_bytes, before.buffer_bytes);
}

#[test]
fn gpu_untracked_buffers_keep_their_label() {
    let (ctx, _turn) = context();
    let _buffer = ctx.device.create_buffer(&buffer("someone else's", 4096));
    let groups = checked_report(&ctx).by_site();
    let usage = groups.iter().find(|g| g.label == "someone else's");
    assert_eq!(usage.expect("the buffer is listed").site, None);
}
