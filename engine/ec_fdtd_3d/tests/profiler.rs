//! A profiled simulation reports every step's kernels on the GPU and its calls on the CPU.
//!
//! Profiling is process-wide, so this file has a single test.

use std::time::{Duration, Instant};

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, SourceSpec, cpml::PmlConfig};
use gpu_common::{
    primitives::Axis3D,
    profiler::{self, ProfileBatch},
    tests::get_test_context,
};

#[pollster::test]
async fn gpu_profiled_steps_report_every_kernel_in_order() {
    let ctx = get_test_context().await;
    if !ctx.supports_gpu_timestamps() {
        eprintln!("skipping: the adapter has no TIMESTAMP_QUERY");
        return;
    }

    let mut setup = DiscreteScene::new(Vector3::new(24, 24, 20));
    setup.pml = PmlConfig::uniform(4);
    let mut sim = setup
        .bake_simulation(ctx.stream(Some("profiled_sim")))
        .unwrap();
    let source = sim
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(12, 12, 8),
            Vector3::new(1, 1, 4),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();
    sim.sync().unwrap();

    profiler::set_enabled(true);
    let _ = profiler::collect();

    const STEPS: usize = 8;
    for t in 0..STEPS {
        sim.update_source(source, (t as f32 * 0.3).sin()).unwrap();
        sim.step();
        sim.flush();
    }
    sim.sync().unwrap();

    let deadline = Instant::now() + Duration::from_secs(10);
    let mut batch = ProfileBatch::default();
    let ours = |b: &ProfileBatch| {
        b.submissions
            .iter()
            .filter(|s| &*s.stream == "profiled_sim" && s.timed_passes > 0)
            .count()
    };
    while ours(&batch) < STEPS {
        assert!(Instant::now() < deadline, "profiler results never arrived");
        std::thread::sleep(Duration::from_millis(5));
        let next = profiler::collect();
        batch.cpu_scopes.extend(next.cpu_scopes);
        batch.gpu_scopes.extend(next.gpu_scopes);
        batch.submissions.extend(next.submissions);
    }
    profiler::set_enabled(false);

    let count = |label: &str| {
        batch
            .gpu_scopes
            .iter()
            .filter(|s| &*s.stream == "profiled_sim" && &*s.label == label)
            .count()
    };
    for kernel in ["kernel_update_voltage", "kernel_update_current"] {
        for axis in ["X", "Y", "Z"] {
            assert_eq!(count(&format!("{kernel}:{axis}:compute_pass")), STEPS);
        }
    }
    assert_eq!(count("kernel_apply_current_source:compute_pass"), STEPS);

    // Within each step's submission, voltage runs before the source, which runs before current.
    for sub in batch
        .submissions
        .iter()
        .filter(|s| &*s.stream == "profiled_sim" && s.timed_passes > 0)
    {
        let mut passes: Vec<_> = batch
            .gpu_scopes
            .iter()
            .filter(|s| s.device == sub.device && s.submission == sub.id)
            .collect();
        passes.sort_by(|a, b| a.gpu_begin_ns.total_cmp(&b.gpu_begin_ns));
        let order: Vec<&str> = passes.iter().map(|p| &*p.label).collect();
        let at = |label: &str| order.iter().position(|l| *l == label).unwrap();
        let source = at("kernel_apply_current_source:compute_pass");
        assert!(at("kernel_update_voltage:Z:compute_pass") < source);
        assert!(source < at("kernel_update_current:X:compute_pass"));
        assert!(passes.iter().all(|p| p.cpu_begin_ns.is_some()));
    }

    let cpu = |name: &str| batch.cpu_scopes.iter().filter(|s| s.name == name).count();
    assert_eq!(cpu("Simulation::step"), STEPS);
    assert_eq!(cpu("Simulation::update_sources"), STEPS);
    assert!(cpu("GpuStream::flush") >= STEPS);
}
