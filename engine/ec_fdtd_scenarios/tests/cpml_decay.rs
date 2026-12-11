//! Long-run CPML absorption regression tests for the built-in single-ended and differential-pair
//! transmission-line scenarios, verifying fields decay cleanly rather than lingering at the x-axis
//! CPML boundary and rebounding back into the simulation interior.

use ec_fdtd_3d::{field_component::FieldVector, probes::VectorProbeSpec};
use ec_fdtd_scenarios::{ScenarioId, steps_for};
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn transmission_line_scenarios_decay_cleanly_without_cpml_rebound() {
    let ctx = get_test_context().await;
    let cases = [
        // (scenario, simulated time, final energy below, late maximum below)
        (ScenarioId::SingleEndedMicrostrip, 0.35e-9, -50.0f64, -40.0f64),
        (ScenarioId::DifferentialPair, 0.35e-9, -50.0, -40.0),
        (ScenarioId::Microstrip50OhmFr4, 0.52e-9, -55.0, -45.0),
        (ScenarioId::DiffPair100OhmFr4, 0.39e-9, -55.0, -45.0),
    ];

    for (id, time_s, min_final_db, min_late_max_db) in cases {
        let mut built = id.default_config().build(ctx.clone()).unwrap();
        let steps = steps_for(time_s, built.sim.dt());
        let int_e = built
            .sim
            .add_probe(
                VectorProbeSpec::interior_energy("int_v", FieldVector::Voltage)
                    .with_uniform_stride(2),
            )
            .unwrap();

        let stride = 8usize;
        let mut done = 0usize;
        while done < steps {
            let chunk = stride.min(steps - done);
            built.encode_steps(chunk);
            done += chunk;
            drop(built.sim.sample_probe(&int_e).unwrap());
        }
        drop(built.sim.flush_probe(&int_e).unwrap());
        built.sim.flush();

        let hist = int_e.read_history().await.unwrap();
        let energies: Vec<f64> = hist
            .iter()
            .map(|s| (s.value.x as f64) + (s.value.y as f64) + (s.value.z as f64))
            .collect();
        assert!(
            energies.iter().all(|v| v.is_finite()),
            "{id:?}: non-finite probe values at {steps} steps"
        );

        let n = energies.len();
        let pk = energies.iter().copied().fold(1e-30f64, f64::max);
        let final_db = 10.0 * (energies[n - 1].max(1e-30) / pk).log10();

        let late_start = (n * 3) / 4;
        let late_max = energies[late_start..]
            .iter()
            .copied()
            .fold(1e-30f64, f64::max);
        let late_max_db = 10.0 * (late_max / pk).log10();

        assert!(
            final_db < min_final_db,
            "{id:?}: interior energy at step {steps} was {final_db:.1} dB (expected < {min_final_db:.1} dB)"
        );
        assert!(
            late_max_db < min_late_max_db,
            "{id:?}: late-time CPML rebound detected ({late_max_db:.1} dB >= {min_late_max_db:.1} dB)"
        );
    }
}

#[pollster::test]
async fn cpml_line_xyz_scenarios_pass_unified_evaluator() {
    let ctx = get_test_context().await;
    for id in [
        ScenarioId::CpmlLineX,
        ScenarioId::CpmlLineY,
        ScenarioId::CpmlLineZ,
    ] {
        let mut built = id
            .default_config()
            .build(ctx.clone())
            .unwrap_or_else(|e| panic!("failed to build {id:?}: {e}"));
        let steps = built.target_steps();
        let report = built.run_and_evaluate(steps).await;
        report.assert_all_passed(id.label());
    }
}
