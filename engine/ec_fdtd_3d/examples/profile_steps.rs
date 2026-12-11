//! Runs a dipole in a cubic grid with the profiler on and prints the CPU and GPU tables.
//!
//! ```text
//! cargo run --release -p ec_fdtd_3d --example profile_steps -- [cells] [steps] [steps_per_flush] [off]
//! ```
//!
//! Defaults: a 96³ grid, 300 steps, 10 steps per submission. A fourth argument `off` runs the
//! same steps with the profiler off and prints only the step rate, to measure its overhead.

use std::time::{Duration, Instant};

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, SourceSpec, cpml::PmlConfig};
use gpu_common::{GpuContext, primitives::Axis3D, profiler};

fn arg(index: usize, default: usize) -> usize {
    std::env::args()
        .nth(index)
        .map(|a| a.parse().expect("arguments are whole numbers"))
        .unwrap_or(default)
}

fn main() {
    let cells = arg(1, 96).max(24);
    let steps = arg(2, 300).max(1);
    let per_flush = arg(3, 10).max(1);
    let profile = std::env::args().nth(4).as_deref() != Some("off");

    let ctx = pollster::block_on(GpuContext::new_default()).expect("no GPU");
    if let Some(adapter) = &ctx.adapter {
        let info = adapter.get_info();
        println!("{} ({:?})", info.name, info.backend);
    }
    if !ctx.supports_gpu_timestamps() {
        println!("This adapter has no TIMESTAMP_QUERY: only CPU scopes will be recorded.");
    }

    let mut setup = DiscreteScene::new(Vector3::new(cells, cells, cells));
    setup.pml = PmlConfig::uniform(8);
    let mut sim = setup
        .bake_simulation(ctx.stream(Some("sim")))
        .expect("bake failed");
    let c = (cells / 2) as u32;
    let source = sim
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(c, c, c - 2),
            Vector3::new(1, 1, 4),
            Axis3D::Z,
            0.0,
        ))
        .expect("source");
    sim.sync().expect("sync");

    profiler::set_enabled(profile);
    let _ = profiler::collect();

    let started = Instant::now();
    for t in 0..steps {
        let env = (-((t as f32 - 60.0) / 20.0).powi(2)).exp();
        sim.update_source(source, env * (t as f32 * 0.3).sin())
            .expect("update source");
        sim.step();
        if (t + 1) % per_flush == 0 {
            sim.flush();
        }
    }
    sim.sync().expect("sync");
    let elapsed = started.elapsed();
    let rate = |on: &str| {
        println!(
            "{cells}³ cells, {steps} steps, {per_flush} steps per submission: {:.3} s, {:.1} steps/s \
             (profiling {on})",
            elapsed.as_secs_f64(),
            steps as f64 / elapsed.as_secs_f64()
        )
    };
    if !profile {
        rate("off");
        return;
    }

    // Every submission with timed passes has to come back before the tables are complete.
    let expected = if ctx.supports_gpu_timestamps() {
        steps.div_ceil(per_flush)
    } else {
        0
    };
    let mut batch = profiler::collect();
    let deadline = Instant::now() + Duration::from_secs(10);
    let timed = |b: &profiler::ProfileBatch| {
        b.submissions
            .iter()
            .filter(|s| &*s.stream == "sim" && s.timed_passes > 0)
            .count()
    };
    while timed(&batch) < expected && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
        ctx.poll_once();
        batch.append(profiler::collect());
    }
    profiler::set_enabled(false);

    rate("on");
    println!();
    print!("{}", batch.summary());
}
