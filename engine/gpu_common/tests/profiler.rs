//! The profiler records CPU scopes, times compute passes, and places them on the CPU clock.
//!
//! Profiling is process-wide and `collect` drains everything, so these tests run one at a time.

use std::{
    sync::{LazyLock, Mutex, MutexGuard},
    time::{Duration, Instant},
};

use gpu_common::{
    GpuContext, PollMode, profile_scope,
    profiler::{self, IdleCause, ProfileBatch, Utilisation},
};

static SHARED_CTX: LazyLock<GpuContext> = LazyLock::new(|| {
    pollster::block_on(GpuContext::new(None, Some("gpu_common_profiler_test")))
        .expect("Failed to create shared GpuContext for tests")
});

static SERIAL: Mutex<()> = Mutex::new(());

/// Holds the test lock and turns profiling off again when the test ends, even on panic.
struct Profiling(#[allow(dead_code)] MutexGuard<'static, ()>);

impl Profiling {
    fn start() -> Self {
        let guard = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        profiler::set_enabled(false);
        let _ = profiler::collect();
        profiler::set_enabled(true);
        Self(guard)
    }
}

impl Drop for Profiling {
    fn drop(&mut self) {
        profiler::set_sessions_only(false);
        profiler::set_enabled(false);
        let _ = profiler::collect();
    }
}

const BUSY_WGSL: &str = r#"
@group(0) @binding(0) var<storage, read_write> data: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&data)) {
        return;
    }
    var x = data[id.x];
    for (var i = 0u; i < 256u; i = i + 1u) {
        x = x * 0.999 + 0.5;
    }
    data[id.x] = x;
}
"#;

struct Busy {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    groups: u32,
}

fn busy_kernel(ctx: &GpuContext) -> Busy {
    let elems = 1u32 << 18;
    let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("profiler_test:data"),
        size: u64::from(elems) * 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("profiler_test:busy"),
            source: wgpu::ShaderSource::Wgsl(BUSY_WGSL.into()),
        });
    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("profiler_test:busy"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("profiler_test:busy"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    });
    Busy {
        pipeline,
        bind_group,
        groups: elems / 64,
    }
}

/// Collects until `done` holds for everything collected so far, or panics after 10 s.
fn collect_until(ctx: &GpuContext, done: impl Fn(&ProfileBatch) -> bool) -> ProfileBatch {
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut all = ProfileBatch::default();
    loop {
        ctx.poll_once();
        all.append(profiler::collect());
        if done(&all) {
            return all;
        }
        assert!(Instant::now() < deadline, "profiler results never arrived");
        std::thread::sleep(Duration::from_millis(5));
    }
}

#[test]
fn cpu_scopes_nest_and_drain_once() {
    let _profiling = Profiling::start();
    {
        profile_scope!("outer");
        {
            profile_scope!("inner");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    let batch = profiler::collect();
    let outer = batch.cpu_scopes.iter().find(|s| s.name == "outer").unwrap();
    let inner = batch.cpu_scopes.iter().find(|s| s.name == "inner").unwrap();
    assert_eq!(outer.lane, inner.lane);
    assert_eq!(inner.depth, outer.depth + 1);
    assert!(outer.start_ns <= inner.start_ns && inner.end_ns <= outer.end_ns);
    assert!(inner.end_ns - inner.start_ns >= 1_000_000);
    assert!(batch.cpu_lanes.iter().any(|l| l.lane == outer.lane));

    let again = profiler::collect();
    assert!(!again.cpu_scopes.iter().any(|s| s.name == "outer"));
}

#[test]
fn gpu_nothing_is_recorded_while_disabled() {
    let _profiling = Profiling::start();
    profiler::set_enabled(false);
    {
        profile_scope!("disabled_scope");
    }
    let ctx = GpuContext::from_device_queue(
        SHARED_CTX.device.clone(),
        SHARED_CTX.queue.clone(),
        PollMode::Background,
    );
    let busy = busy_kernel(&ctx);
    let stream = ctx.stream(Some("profiler_test:disabled"));
    stream.with_encoder(|encoder| {
        let mut pass = profiler::begin_compute_pass(encoder, Some("disabled_pass"));
        pass.set_pipeline(&busy.pipeline);
        pass.set_bind_group(0, &busy.bind_group, &[]);
        pass.dispatch_workgroups(busy.groups, 1, 1);
    });
    stream.sync().unwrap();
    ctx.poll_once();

    let batch = profiler::collect();
    assert!(!batch.cpu_scopes.iter().any(|s| s.name == "disabled_scope"));
    assert!(!batch.gpu_scopes.iter().any(|s| &*s.label == "disabled_pass"));
    assert!(
        !batch
            .submissions
            .iter()
            .any(|s| &*s.stream == "profiler_test:disabled")
    );
}

#[test]
fn gpu_passes_land_between_submit_and_completion() {
    let _profiling = Profiling::start();
    let ctx = GpuContext::from_device_queue(
        SHARED_CTX.device.clone(),
        SHARED_CTX.queue.clone(),
        PollMode::Background,
    );
    if !ctx.supports_gpu_timestamps() {
        eprintln!("skipping: the adapter has no TIMESTAMP_QUERY");
        return;
    }
    let busy = busy_kernel(&ctx);
    let stream = ctx.stream(Some("profiler_test:stream"));

    const SUBMISSIONS: usize = 6;
    const PASSES: usize = 3;
    for _ in 0..SUBMISSIONS {
        profile_scope!("encode_batch");
        stream.with_encoder(|encoder| {
            for _ in 0..PASSES {
                let mut pass = profiler::begin_compute_pass(encoder, Some("busy"));
                pass.set_pipeline(&busy.pipeline);
                pass.set_bind_group(0, &busy.bind_group, &[]);
                pass.dispatch_workgroups(busy.groups, 1, 1);
            }
        });
        stream.sync().unwrap();
    }

    let ours = |b: &ProfileBatch| {
        b.submissions
            .iter()
            .filter(|s| &*s.stream == "profiler_test:stream" && s.timed_passes > 0)
            .count()
    };
    let batch = collect_until(&ctx, |b| ours(b) >= SUBMISSIONS);

    let subs: Vec<_> = batch
        .submissions
        .iter()
        .filter(|s| &*s.stream == "profiler_test:stream" && s.timed_passes > 0)
        .collect();
    assert_eq!(subs.len(), SUBMISSIONS);
    let device = subs[0].device;
    let clock = batch.clocks.iter().find(|c| c.device == device).unwrap();
    assert!(clock.timestamps_supported && clock.timestamp_period_ns > 0.0);
    let estimate = clock.estimate.expect("no clock offset estimate");
    eprintln!(
        "offset {:.0} ns, uncertainty {:.1} µs over {} samples ({} resets)",
        estimate.offset_ns,
        estimate.uncertainty_ns() / 1e3,
        clock.samples,
        clock.resets
    );

    for sub in &subs {
        assert_eq!(sub.timed_passes, PASSES);
        assert!(sub.cpu_done_ns >= sub.cpu_submit_ns);
        let scopes: Vec<_> = batch
            .gpu_scopes
            .iter()
            .filter(|s| s.device == device && s.submission == sub.id)
            .collect();
        assert_eq!(scopes.len(), PASSES);
        for pair in scopes.windows(2) {
            assert!(pair[0].gpu_begin_ns <= pair[1].gpu_begin_ns, "passes out of order");
        }
        for scope in &scopes {
            assert_eq!(&*scope.label, "busy");
            assert!(scope.gpu_end_ns > scope.gpu_begin_ns, "pass took no time");
            // Mapped with the newest estimate, every pass sits inside its submission's CPU
            // window, allowing for the estimator's tolerance.
            let slack = profiler::ClockSync::DEFAULT_TOLERANCE_NS + 1.0;
            let begin = estimate.gpu_to_cpu_ns(scope.gpu_begin_ns);
            let end = estimate.gpu_to_cpu_ns(scope.gpu_end_ns);
            assert!(begin + slack >= sub.cpu_submit_ns as f64, "pass starts before submit");
            assert!(end <= sub.cpu_done_ns as f64 + slack, "pass ends after completion");
            assert!(scope.cpu_begin_ns.is_some());
        }
    }

    // The CPU side saw the same submissions.
    let lane_flushes = batch
        .cpu_scopes
        .iter()
        .filter(|s| s.name == "GpuStream::flush")
        .count();
    assert!(lane_flushes >= SUBMISSIONS);
    assert!(
        batch
            .cpu_scopes
            .iter()
            .filter(|s| s.name == "encode_batch")
            .count()
            >= SUBMISSIONS
    );
}

#[test]
fn gpu_query_sets_span_many_passes_in_one_submission() {
    let _profiling = Profiling::start();
    let ctx = GpuContext::from_device_queue(
        SHARED_CTX.device.clone(),
        SHARED_CTX.queue.clone(),
        PollMode::Background,
    );
    if !ctx.supports_gpu_timestamps() {
        eprintln!("skipping: the adapter has no TIMESTAMP_QUERY");
        return;
    }
    let busy = busy_kernel(&ctx);
    let stream = ctx.stream(Some("profiler_test:many"));
    // More than one 512-query chunk (256 passes).
    const PASSES: usize = 600;
    stream.with_encoder(|encoder| {
        for _ in 0..PASSES {
            let mut pass = profiler::begin_compute_pass(encoder, Some("tiny"));
            pass.set_pipeline(&busy.pipeline);
            pass.set_bind_group(0, &busy.bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    });
    stream.sync().unwrap();

    let batch = collect_until(&ctx, |b| {
        b.submissions
            .iter()
            .any(|s| &*s.stream == "profiler_test:many")
    });
    let sub = batch
        .submissions
        .iter()
        .find(|s| &*s.stream == "profiler_test:many")
        .unwrap();
    assert_eq!(sub.timed_passes, PASSES);
    let scopes = batch
        .gpu_scopes
        .iter()
        .filter(|s| s.submission == sub.id && s.device == sub.device)
        .count();
    assert_eq!(scopes, PASSES);
    assert_eq!(batch.dropped.gpu_passes, 0);
}

/// Encodes `passes` busy passes on `stream`.
fn encode_busy(stream: &gpu_common::GpuStream, busy: &Busy, passes: usize) {
    stream.with_encoder(|encoder| {
        for _ in 0..passes {
            let mut pass = profiler::begin_compute_pass(encoder, Some("busy"));
            pass.set_pipeline(&busy.pipeline);
            pass.set_bind_group(0, &busy.bind_group, &[]);
            pass.dispatch_workgroups(busy.groups, 1, 1);
        }
    });
}

#[test]
fn gpu_waiting_before_queueing_more_work_shows_as_sync_stalls() {
    let _profiling = Profiling::start();
    let ctx = GpuContext::from_device_queue(
        SHARED_CTX.device.clone(),
        SHARED_CTX.queue.clone(),
        PollMode::Background,
    );
    if !ctx.supports_gpu_timestamps() {
        eprintln!("skipping: the adapter has no TIMESTAMP_QUERY");
        return;
    }
    let busy = busy_kernel(&ctx);
    let stream = ctx.stream(Some("profiler_test:stall"));

    // Blocking: each batch waits for the GPU to finish before the next is encoded, and the CPU
    // then takes a while to queue more, so the GPU sits idle while the CPU catches up.
    const BLOCKING: usize = 5;
    for _ in 0..BLOCKING {
        encode_busy(&stream, &busy, 40);
        stream.sync().unwrap();
        std::thread::sleep(Duration::from_millis(2));
    }
    // Awaiting does the same, without blocking an executor thread.
    encode_busy(&stream, &busy, 40);
    pollster::block_on(stream.flush_with_event()).unwrap();
    std::thread::sleep(Duration::from_millis(2));
    encode_busy(&stream, &busy, 1);
    stream.sync().unwrap();

    let ours = |b: &ProfileBatch| {
        b.submissions
            .iter()
            .filter(|s| &*s.stream == "profiler_test:stall" && s.timed_passes > 0)
            .count()
    };
    let batch = collect_until(&ctx, |b| ours(b) >= BLOCKING + 2);
    let ids: Vec<u64> = batch
        .submissions
        .iter()
        .filter(|s| &*s.stream == "profiler_test:stall")
        .map(|s| s.id)
        .collect();

    let syncs: Vec<_> = batch
        .waits
        .iter()
        .filter(|w| w.what == "GpuStream::sync")
        .collect();
    assert_eq!(syncs.len(), BLOCKING + 1);
    for w in &syncs {
        assert!(w.blocking && w.end_ns >= w.start_ns);
        let waited = w.submission.expect("wait not linked to its submission");
        assert!(
            ids.contains(&waited),
            "waited on submission {waited}, not one of ours"
        );
    }
    let awaited: Vec<_> = batch.waits.iter().filter(|w| !w.blocking).collect();
    assert_eq!(awaited.len(), 1, "{:?}", batch.waits);
    assert_eq!(awaited[0].what, "await GpuEvent");

    let whole_cb = ctx.device.features().contains(
        wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS,
    );
    for sub in batch
        .submissions
        .iter()
        .filter(|s| &*s.stream == "profiler_test:stall")
    {
        assert_eq!(sub.gpu_cb_begin_ns.is_some(), whole_cb);
        if let (Some(cb_begin), Some(cb_end)) = (sub.gpu_cb_begin_ns, sub.gpu_cb_end_ns) {
            assert!(
                cb_begin <= sub.gpu_begin_ns.unwrap(),
                "command buffer starts after its first pass"
            );
            assert!(
                cb_end >= sub.gpu_end_ns.unwrap(),
                "command buffer ends before its last pass"
            );
        }
    }

    let utilisation = Utilisation::from_batch(&batch, None);
    let summary = batch.summary();
    eprintln!("{summary}");
    let device = &utilisation.devices[0];
    let stalls = device
        .gaps
        .iter()
        .filter(|g| g.cause == IdleCause::SyncStall)
        .count();
    // Every gap follows a wait that began while the GPU still had 40 passes to run.
    assert_eq!(stalls, device.gaps.len(), "{:#?}", device.gaps);
    assert_eq!(device.gaps.len(), BLOCKING + 1);
    for gap in &device.gaps {
        assert!(
            gap.duration_ns() >= 1.5e6,
            "gap of {} ns",
            gap.duration_ns()
        );
        let ctx = gap.wait.as_ref().unwrap();
        assert_eq!(ctx.wait.submission, Some(gap.before));
    }
    assert!(device.busy_fraction() < 1.0);
    let lane = utilisation.lanes.iter().find(|l| l.waits > 0).unwrap();
    assert!(lane.blocked_ns > 0.0 && lane.awaiting_ns > 0.0);
    assert!(summary.to_string().contains("CPU waiting (sync stall)"));
}

#[test]
fn sessions_only_records_inside_sessions() {
    let _profiling = Profiling::start();
    profiler::set_sessions_only(true);
    {
        profile_scope!("between_runs");
    }
    assert!(!profiler::is_enabled());
    let session = profiler::session("run 1");
    assert!(profiler::is_enabled());
    {
        profile_scope!("in_run");
    }
    drop(session);
    assert!(!profiler::is_enabled());
    {
        profile_scope!("after_run");
    }

    let batch = profiler::collect();
    let names: Vec<_> = batch.cpu_scopes.iter().map(|s| s.name).collect();
    assert!(names.contains(&"in_run"), "{names:?}");
    assert!(!names.contains(&"between_runs") && !names.contains(&"after_run"));
    let [begin, end] = &batch.sessions[..] else {
        panic!("expected a begin and an end, got {:?}", batch.sessions);
    };
    assert_eq!(
        (begin.edge, end.edge),
        (profiler::SessionEdge::Begin, profiler::SessionEdge::End)
    );
    assert_eq!(begin.id, end.id);
    assert_eq!(&*begin.name, "run 1");
    let scope = batch
        .cpu_scopes
        .iter()
        .find(|s| s.name == "in_run")
        .unwrap();
    assert!(begin.at_ns <= scope.start_ns && scope.end_ns <= end.at_ns);

    // Without sessions-only, recording no longer waits for a session.
    profiler::set_sessions_only(false);
    assert!(profiler::is_enabled());
}

#[test]
fn gpu_recorder_keeps_a_run_whose_context_and_threads_are_gone() {
    let _profiling = Profiling::start();
    let recorder = profiler::Recorder::start();
    let timestamps = {
        let ctx = pollster::block_on(GpuContext::new(None, Some("profiler_test:recorder")))
            .expect("create a context");
        let busy = busy_kernel(&ctx);
        let stream = ctx.stream(Some("profiler_test:recorder"));
        encode_busy(&stream, &busy, 2);
        stream.flush();
        // Long enough for the recorder to see the device; the last submission is left running.
        std::thread::sleep(Duration::from_millis(100));
        encode_busy(&stream, &busy, 2);
        stream.flush();
        ctx.supports_gpu_timestamps()
    };
    std::thread::Builder::new()
        .name("short-lived".into())
        .spawn(|| {
            profile_scope!("on_short_lived_thread");
        })
        .unwrap()
        .join()
        .unwrap();
    std::thread::sleep(Duration::from_millis(100));
    profiler::set_enabled(false);
    let batch = recorder.finish();

    let scope = batch.cpu_scopes.iter().find(|s| s.name == "on_short_lived_thread").unwrap();
    let lane = batch.cpu_lanes.iter().find(|l| l.lane == scope.lane).unwrap();
    assert_eq!(&*lane.name, "short-lived");
    if timestamps {
        let passes = batch.gpu_scopes.iter().filter(|s| &*s.stream == "profiler_test:recorder");
        assert_eq!(passes.count(), 4);
        assert!(!batch.summary().utilisation.devices.is_empty(), "the device's clock was lost");
    }
}

#[test]
fn gpu_contexts_with_their_own_instances_are_timed_separately() {
    let _profiling = Profiling::start();
    let contexts: Vec<GpuContext> = (0..2)
        .map(|_| pollster::block_on(GpuContext::new(None, Some("profiler_test:own"))).unwrap())
        .collect();
    if !contexts[0].supports_gpu_timestamps() {
        eprintln!("skipping: the adapter has no TIMESTAMP_QUERY");
        return;
    }
    let recorder = profiler::Recorder::start();
    for (ctx, name) in contexts.iter().zip(["first", "second"]) {
        let busy = busy_kernel(ctx);
        let stream = ctx.stream(Some(name));
        encode_busy(&stream, &busy, 1);
        stream.sync().unwrap();
    }
    // A context built on an existing device shares that device's profiler.
    let adopted = GpuContext::from_device_queue(
        contexts[1].device.clone(),
        contexts[1].queue.clone(),
        PollMode::Background,
    );
    let busy = busy_kernel(&adopted);
    let stream = adopted.stream(Some("adopted"));
    encode_busy(&stream, &busy, 1);
    stream.sync().unwrap();
    profiler::set_enabled(false);
    let batch = recorder.finish();

    let device = |stream: &str| {
        let mut scopes = batch.gpu_scopes.iter().filter(|s| &*s.stream == stream);
        scopes.next().unwrap_or_else(|| panic!("{stream} was not timed")).device
    };
    assert_ne!(device("first"), device("second"));
    assert_eq!(device("second"), device("adopted"));
}
