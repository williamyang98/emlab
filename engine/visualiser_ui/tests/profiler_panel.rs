//! The profiler panel drawn from a fixed capture shaped like a real `ec_fdtd_3d` run: ten steps
//! per submission, each step's seven passes, and a GPU that falls behind the CPU, except where the
//! CPU blocks on a sync, awaits a probe readback, or spends a while on something else.
//!
//! Accept changed snapshots with `UPDATE_SNAPSHOTS=1 cargo test -p visualiser_ui --test
//! profiler_panel` after reviewing them.

use std::sync::Arc;

use egui_kittest::{Harness, kittest::Queryable as _};
use gpu_common::profiler::{
    ClockStatus, CpuLaneInfo, CpuScopeRecord, GpuScopeRecord, IdleCause, OffsetEstimate,
    ProfileBatch, SubmissionRecord, WaitRecord,
};
use visualiser_ui::{
    kittest,
    profiler_panel::{ProfileHistory, ProfilerPanel},
    ui::theme,
};

const PASSES: [(&str, f64); 7] = [
    ("kernel_update_voltage:X:compute_pass", 48_000.0),
    ("kernel_update_voltage:Y:compute_pass", 75_000.0),
    ("kernel_update_voltage:Z:compute_pass", 80_000.0),
    ("kernel_apply_current_source:compute_pass", 2_000.0),
    ("kernel_update_current:X:compute_pass", 53_000.0),
    ("kernel_update_current:Y:compute_pass", 59_000.0),
    ("kernel_update_current:Z:compute_pass", 63_000.0),
];

/// A capture with the GPU clock equal to the CPU clock (offset 0).
fn capture() -> ProfileHistory {
    let mut batch = ProfileBatch {
        cpu_lanes: vec![CpuLaneInfo {
            lane: 0,
            name: Arc::from("main"),
        }],
        clocks: vec![ClockStatus {
            device: 0,
            timestamps_supported: true,
            timestamp_period_ns: 1.0,
            estimate: Some(OffsetEstimate {
                offset_ns: 0.0,
                lower_ns: -4_000_000.0,
                upper_ns: 350_000.0,
            }),
            samples: 12,
            resets: 0,
            rejected: 0,
        }],
        ..Default::default()
    };
    let cpu = |name, depth, start: u64, end: u64| CpuScopeRecord {
        lane: 0,
        name,
        depth,
        start_ns: start,
        end_ns: end,
    };
    let stream: Arc<str> = Arc::from("sim");
    let mut t: u64 = 1_000_000;
    let mut gpu_free = 0.0f64;
    for id in 0..12u64 {
        for _ in 0..10 {
            batch.cpu_scopes.push(cpu("Simulation::update_sources", 0, t, t + 800));
            batch.cpu_scopes.push(cpu("Simulation::step", 0, t + 1_000, t + 4_000));
            t += 5_000;
        }
        let submit = t + 20_000;
        let submitted = submit + 2_000_000;
        batch.cpu_scopes.push(cpu("Simulation::flush", 0, t, submitted + 10_000));
        batch.cpu_scopes.push(cpu("GpuStream::flush", 1, t + 5_000, submitted + 5_000));
        batch.cpu_scopes.push(cpu("queue.submit", 2, submit, submitted));
        let mut g = gpu_free.max(submitted as f64 + 30_000.0);
        let begin = g;
        for _ in 0..10 {
            for (label, d) in PASSES {
                batch.gpu_scopes.push(GpuScopeRecord {
                    device: 0,
                    stream: Arc::clone(&stream),
                    submission: id,
                    label: Arc::from(label),
                    gpu_begin_ns: g,
                    gpu_end_ns: g + d,
                    cpu_begin_ns: Some(g),
                    cpu_end_ns: Some(g + d),
                });
                g += d + 5_000.0;
            }
        }
        gpu_free = g;
        batch.submissions.push(SubmissionRecord {
            device: 0,
            stream: Arc::clone(&stream),
            id,
            cpu_submit_ns: submit,
            cpu_submitted_ns: submitted,
            cpu_done_ns: g as u64 + 400_000,
            gpu_begin_ns: Some(begin),
            gpu_end_ns: Some(g),
            // Copies before the first pass and after the last.
            gpu_cb_begin_ns: Some(begin - 8_000.0),
            gpu_cb_end_ns: Some(g + 12_000.0),
            timed_passes: 70,
        });
        t = submitted + 20_000;
        let done = g as u64 + 12_000 + 400_000;
        match id {
            // Wait for this submission before encoding more: a blocking sync, then awaiting a
            // probe readback. Either way the GPU drains and idles until the next submit.
            4 | 7 => {
                let (scope, what, blocking) = if id == 4 {
                    ("Simulation::sync", "GpuStream::sync", true)
                } else {
                    ("Simulation::sample_probe", "await GpuReadback", false)
                };
                batch.cpu_scopes.push(cpu(scope, 0, t, done + 5_000));
                batch.waits.push(WaitRecord {
                    lane: 0,
                    what,
                    blocking,
                    device: Some(0),
                    submission: Some(id),
                    start_ns: t + 2_000,
                    end_ns: done,
                });
                t = done + 10_000;
            }
            // Busy with something else long enough for the GPU to run dry.
            8 => {
                batch
                    .cpu_scopes
                    .push(cpu("evaluate_report", 0, t, t + 7_000_000));
                t += 7_000_000;
            }
            _ => {}
        }
    }
    let mut history = ProfileHistory::new(u64::MAX / 4);
    history.append(batch);
    history
}

/// The panel over [`capture`], 1200×420 in the dark theme. With `gpu`, it can render snapshots.
fn harness(gpu: bool) -> Harness<'static, ProfilerPanel> {
    let mut builder = Harness::builder()
        .with_size([1200.0, 420.0])
        .with_pixels_per_point(1.0)
        .with_theme(egui::Theme::Dark)
        .with_context_setup(theme::install);
    if gpu {
        builder = builder.wgpu_setup(kittest::gpu_setup());
    }
    builder.build_ui_state(
        |ui, panel: &mut ProfilerPanel| {
            egui::CentralPanel::default().show(ui, |ui| panel.ui(ui));
        },
        ProfilerPanel::with_history(capture()),
    )
}

fn show(harness: &mut Harness<'_, ProfilerPanel>, tab: &str) {
    harness
        .get_by_role_and_label(egui::accesskit::Role::Tab, tab)
        .click();
    harness.run();
}

/// One harness for all three views: creating several GPU devices at once can fail with
/// `Device(Lost)` on Vulkan (@pitfall(PIT-013)).
#[test]
fn gpu_views_match_snapshots() {
    let mut harness = harness(true);
    harness.run();
    harness.snapshot("profiler_timeline");
    show(&mut harness, "Flamegraph");
    harness.snapshot("profiler_flamegraph");
    show(&mut harness, "Utilisation");
    harness.snapshot("profiler_utilisation");
    show(&mut harness, "Table");
    harness.snapshot("profiler_table");
}

#[test]
fn idle_gaps_are_blamed_on_their_cause() {
    let mut harness = harness(false);
    show(&mut harness, "Utilisation");
    let u = harness
        .state()
        .history()
        .utilisation((f64::NEG_INFINITY, f64::INFINITY), true);
    let device = &u.devices[0];
    let causes: Vec<_> = device.gaps.iter().map(|g| (g.before, g.cause)).collect();
    assert_eq!(
        causes,
        [
            (4, IdleCause::SyncStall),
            (7, IdleCause::SyncStall),
            (8, IdleCause::Starved)
        ]
    );
    assert!(device.whole_command_buffers);
    let blamed = device.gaps[0].wait.as_ref().unwrap();
    assert_eq!(blamed.scopes, ["Simulation::sync"]);
    assert_eq!(&*blamed.lane_name, "main");
    let lane = &u.lanes[0];
    assert_eq!(lane.waits, 2);
    assert!(lane.blocked_ns > 0.0 && lane.awaiting_ns > 0.0);
    harness.get_by_label("idle, CPU waiting (sync stall)");
}

#[test]
fn table_counts_every_pass() {
    let mut harness = harness(false);
    show(&mut harness, "Table");
    // 12 submissions × 10 steps of each pass.
    let window = harness.state().history().window((f64::NEG_INFINITY, f64::INFINITY));
    let summary = window.summary();
    assert_eq!(summary.gpu.len(), PASSES.len());
    assert!(summary.gpu.iter().all(|r| r.count == 120));
    harness.get_by_label("kernel_update_voltage:Z:compute_pass");
}
