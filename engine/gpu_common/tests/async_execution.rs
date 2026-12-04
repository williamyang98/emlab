use std::sync::{
    Arc, LazyLock,
    atomic::{AtomicBool, Ordering},
};

use gpu_common::{
    BytesDecoder, FnDecoder, GpuContext, GpuError, PollMode, PodVecDecoder, ReadbackDecoder,
    WgpuContext,
};

static SHARED_WGPU: LazyLock<WgpuContext> = LazyLock::new(|| {
    pollster::block_on(WgpuContext::new(None, Some("gpu_common_async_test")))
        .expect("Failed to create shared WgpuContext for tests")
});

/// Creates an isolated `GpuContext` (fresh `StagingPool`, `UploadArenaPool`, and `PollDriver`)
/// sharing the process-wide GPU `Device`/`Queue` so parallel tests avoid concurrent driver init.
fn make_ctx(mode: PollMode) -> GpuContext {
    let base = &*SHARED_WGPU;
    GpuContext::from_device_queue(base.device.clone(), base.queue.clone(), mode)
}

#[test]
fn stream_stage_write_ordering_within_single_submission() {
    let ctx = make_ctx(PollMode::Background);
    let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ordered_dst"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let first: [u32; 4] = [10, 20, 30, 40];
    let second: [u32; 4] = [99, 88, 77, 66];

    let mut stream = ctx.stream(Some("ordered_stage_write"));
    stream.stage_pod(&dst, 0, &first).unwrap();
    let rb_first = stream
        .read_buffer(&dst, 0, 16, PodVecDecoder::<u32>::new())
        .unwrap();

    // Overwrite the SAME GPU buffer inside the SAME command encoder.
    // With `queue.write_buffer`, `rb_first` would see `second`; with `stage_write`, each copy sees
    // the exact state at its stream position.
    stream.stage_pod(&dst, 0, &second).unwrap();
    let rb_second = stream
        .read_buffer(&dst, 0, 16, PodVecDecoder::<u32>::new())
        .unwrap();

    let done = stream.submit_with_event();
    done.wait_blocking().unwrap();

    assert_eq!(rb_first.wait_blocking().unwrap(), first);
    assert_eq!(rb_second.wait_blocking().unwrap(), second);

    // Upload slab should have been recycled immediately after `submit()`.
    let upload_stats = ctx.upload_stats();
    assert_eq!(upload_stats.total_allocations, 1);
    assert_eq!(upload_stats.cached_slabs, 1);
}

#[test]
fn background_poller_resolves_futures_without_manual_poll() {
    let ctx = make_ctx(PollMode::Background);
    let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("future_src"),
        size: 32,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let expected: [f32; 8] = [1.0, 2.5, -3.0, 4.25, 5.0, 6.0, 7.5, 8.0];

    let cb_fired = Arc::new(AtomicBool::new(false));
    let cb_flag = Arc::clone(&cb_fired);

    let mut stream = ctx.stream(Some("bg_future_test"));
    stream.stage_pod(&src, 0, &expected).unwrap();
    let rb = stream
        .read_buffer(&src, 0, 32, PodVecDecoder::<f32>::new())
        .unwrap()
        .map(|vals| vals.into_iter().map(|x| x * 2.0).collect::<Vec<f32>>());
    rb.on_ready(move || {
        cb_flag.store(true, Ordering::SeqCst);
    });
    let ev = stream.submit_with_event();

    // `futures::executor::block_on` NEVER calls `device.poll`; resolution relies 100% on the
    // background poller thread waking the Rust `Waker`.
    let (ev_res, data_res) = futures::executor::block_on(futures::future::join(ev, rb));
    ev_res.unwrap();
    let doubled = data_res.unwrap();
    let expected_doubled: Vec<f32> = expected.iter().map(|x| x * 2.0).collect();
    assert_eq!(doubled, expected_doubled);
    assert!(cb_fired.load(Ordering::SeqCst));
}

#[test]
fn manual_poller_supports_blocking_and_non_blocking_try_take() {
    let ctx = make_ctx(PollMode::Manual);
    let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("manual_src"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let payload: [u32; 4] = [0x11223344, 0x55667788, 0xAABBCCDD, 0xCAFEBABE];

    let mut stream = ctx.stream(Some("manual_test"));
    stream.stage_pod(&src, 0, &payload).unwrap();
    let mut rb = stream
        .read_buffer(&src, 0, 16, PodVecDecoder::<u32>::new())
        .unwrap();
    let ev = stream.submit_with_event();

    ev.wait_blocking().unwrap();
    assert!(ev.is_ready().unwrap());

    // After the event completed, `try_take` should yield the decoded result immediately.
    let mut result = None;
    for _ in 0..1000 {
        if let Some(vals) = rb.try_take().unwrap() {
            result = Some(vals);
            break;
        }
        std::thread::yield_now();
    }
    assert_eq!(result.expect("readback must become ready"), payload);
    assert!(rb.is_consumed());
    assert!(matches!(rb.try_take(), Err(GpuError::AlreadyConsumed)));
}

#[test]
fn staging_pool_reuses_buffers_and_reclaims_early_dropped_readbacks() {
    let ctx = make_ctx(PollMode::Manual);
    let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("pool_src"),
        size: 1024,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let data: Vec<u32> = (0..256).collect();

    // 4 sequential readbacks of the same size class should allocate only 1 staging buffer.
    for iter in 0..4 {
        let mut stream = ctx.stream(Some("pool_reuse"));
        stream
            .stage_write(&src, 0, bytemuck::cast_slice(&data))
            .unwrap();
        let rb = stream
            .read_buffer(&src, 0, 1024, PodVecDecoder::<u32>::new())
            .unwrap();
        stream.submit();
        let out = rb.wait_blocking().unwrap();
        assert_eq!(out, data, "mismatch on iter {iter}");
    }

    let stats_after_reuse = ctx.staging_stats();
    assert_eq!(stats_after_reuse.total_allocations, 1);
    assert_eq!(stats_after_reuse.pool_hits, 3);
    assert_eq!(stats_after_reuse.cached_buffers, 1);

    // Now drop an in-flight readback BEFORE completion and verify it is safely unmapped and
    // returned to the pool (no callback deadlock, no leaked buffer).
    let mut stream = ctx.stream(Some("early_drop"));
    let rb_dropped = stream.read_buffer(&src, 0, 1024, BytesDecoder).unwrap();
    let ev = stream.submit_with_event();
    drop(rb_dropped);

    ev.wait_blocking().unwrap();
    ctx.poll_once();

    let stats_after_drop = ctx.staging_stats();
    assert_eq!(stats_after_drop.pending_reclaim, 0);
    assert_eq!(stats_after_drop.cached_buffers, 1);
    assert_eq!(stats_after_drop.total_allocations, 1);
}

#[test]
fn unsubmitted_wait_and_abort_do_not_deadlock() {
    let ctx = make_ctx(PollMode::Background);
    let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("abort_src"),
        size: 64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    let mut stream = ctx.stream(Some("abort_test"));
    let ev = stream.record_event();
    let rb = stream.read_buffer(&src, 0, 64, BytesDecoder).unwrap();

    // Waiting on an unsubmitted event must return `NotSubmitted` immediately instead of hanging.
    assert!(matches!(ev.wait_blocking(), Err(GpuError::NotSubmitted)));

    // Aborting the stream cancels all pending events & readbacks and returns the staging buffer.
    stream.abort();
    assert!(matches!(ev.wait_blocking(), Err(GpuError::Cancelled)));
    assert!(matches!(rb.wait_blocking(), Err(GpuError::Cancelled)));
    assert_eq!(ctx.staging_stats().cached_buffers, 1);
}

#[test]
fn zero_byte_readback_and_texture_2d_readback() {
    let ctx = make_ctx(PollMode::Background);

    // 1. Zero-byte readback allocates no staging buffer.
    let dummy = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("zero_src"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let mut stream = ctx.stream(Some("zero_byte"));
    let rb0 = stream
        .read_buffer(&dummy, 0, 0, FnDecoder::new(|b| Ok(b.len())))
        .unwrap();
    stream.submit();
    assert_eq!(rb0.wait_blocking().unwrap(), 0);
    assert_eq!(ctx.staging_stats().total_allocations, 0);

    // 2. 2D texture readback with non-aligned width (17x5 RGBA8 -> 256 padded bytes/row).
    let width = 17u32;
    let height = 5u32;
    let unpadded_bpr = width * 4;
    let padded_bpr = unpadded_bpr.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_tex_2d"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    let mut expected_rgba = vec![0u8; (width * height * 4) as usize];
    for y in 0..height {
        for x in 0..width {
            let idx = ((y * width + x) * 4) as usize;
            expected_rgba[idx] = (x * 13) as u8;
            expected_rgba[idx + 1] = (y * 41) as u8;
            expected_rgba[idx + 2] = ((x + y) * 7) as u8;
            expected_rgba[idx + 3] = 255;
        }
    }
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &expected_rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(unpadded_bpr),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    struct TightRgbaDecoder {
        width: usize,
        height: usize,
        padded_bpr: usize,
    }
    impl ReadbackDecoder for TightRgbaDecoder {
        type Output = Vec<u8>;
        fn decode(self, mapped: &[u8]) -> Result<Vec<u8>, GpuError> {
            let unpadded = self.width * 4;
            let mut out = vec![0u8; unpadded * self.height];
            for row in 0..self.height {
                let src_start = row * self.padded_bpr;
                let dst_start = row * unpadded;
                out[dst_start..dst_start + unpadded]
                    .copy_from_slice(&mapped[src_start..src_start + unpadded]);
            }
            Ok(out)
        }
    }

    let mut stream = ctx.stream(Some("tex_readback"));
    let tex_rb = stream
        .read_texture_2d(
            &texture,
            width,
            height,
            padded_bpr,
            TightRgbaDecoder {
                width: width as usize,
                height: height as usize,
                padded_bpr: padded_bpr as usize,
            },
        )
        .unwrap();
    stream.submit();

    let got_rgba = futures::executor::block_on(tex_rb).unwrap();
    assert_eq!(got_rgba, expected_rgba);
}

#[test]
fn wgpu_context_shares_gpu_context_and_drop_auto_submits() {
    let wctx = SHARED_WGPU.clone();
    let wctx_clone = wctx.clone();
    let before_hits = wctx_clone.gpu_context().staging_stats().pool_hits;
    let before_allocs = wctx_clone.gpu_context().staging_stats().total_allocations;

    let buf = wctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("drop_submit_buf"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let expected: [u32; 4] = [1, 2, 3, 4];

    // Drop the stream without explicitly calling `submit()`: `Drop` must auto-submit!
    let (ev1, ev2, rb) = {
        let mut stream = wctx.stream(Some("auto_submit"));
        stream.stage_pod(&buf, 0, &expected).unwrap();
        let rb = stream
            .read_buffer(&buf, 0, 16, PodVecDecoder::<u32>::new())
            .unwrap();
        let ev1 = stream.record_event();
        let ev2 = ev1.clone();
        (ev1, ev2, rb)
    };

    let (r1, r2, data) = futures::executor::block_on(futures::future::join3(ev1, ev2, rb));
    r1.unwrap();
    r2.unwrap();
    assert_eq!(data.unwrap(), expected);

    // Cloned `WgpuContext` must observe the exact same underlying `StagingPool` stats.
    let after = wctx_clone.gpu_context().staging_stats();
    assert!(after.cached_buffers >= 1);
    assert!(after.total_allocations > before_allocs || after.pool_hits > before_hits);
}
