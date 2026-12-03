//! Long-run CPML absorption regression tests for the built-in single-ended and differential-pair
//! transmission-line scenarios, verifying fields decay cleanly rather than lingering at the x-axis
//! CPML boundary and rebounding back into the simulation interior.

use ec_fdtd_3d::probes::{FieldComponent, ProbeSpec};
use ec_fdtd_scenarios::ScenarioId;
use gpu_common::{primitives::Axis3D, tests::get_test_harness};

#[pollster::test]
async fn transmission_line_scenarios_decay_cleanly_without_cpml_rebound() {
    let (device, queue) = get_test_harness().await;
    let cases = [
        (ScenarioId::SingleEndedMicrostrip, 1600usize, -50.0f64, -40.0f64),
        (ScenarioId::DifferentialPair, 1600, -50.0, -40.0),
        (ScenarioId::Microstrip50OhmFr4, 2400, -55.0, -45.0),
        (ScenarioId::DiffPair100OhmFr4, 2400, -55.0, -45.0),
    ];

    for (id, steps, min_final_db, min_late_max_db) in cases {
        let mut built = id
            .default_config()
            .build(device.clone(), queue.clone())
            .unwrap();
        let mut int_e_ids = Vec::with_capacity(3);
        for ax in Axis3D::ALL {
            let spec = ProbeSpec::interior_energy(
                format!("int_v_{ax:?}"),
                FieldComponent::Voltage(ax),
                &built.sim.setup().grid,
            )
            .with_uniform_stride(2)
            .with_sample_stride(8);
            int_e_ids.push(built.sim.add_probe(spec).unwrap());
        }

        built.step(steps);
        let raw = built.sim.read_probes().await;
        assert!(
            raw.iter().all(|v| v.is_finite()),
            "{id:?}: non-finite probe values at {steps} steps"
        );

        let energy = |row: usize| -> f64 {
            int_e_ids.iter().map(|&pid| raw[[row, pid]] as f64).sum()
        };
        let n = raw.nrows();
        let pk = (0..n).map(energy).fold(1e-30f64, f64::max);
        let final_db = 10.0 * (energy(n - 1).max(1e-30) / pk).log10();

        let late_start = (n * 3) / 4;
        let late_max = (late_start..n).map(energy).fold(1e-30f64, f64::max);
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
    let (device, queue) = get_test_harness().await;
    for id in [
        ScenarioId::CpmlLineX,
        ScenarioId::CpmlLineY,
        ScenarioId::CpmlLineZ,
    ] {
        let mut built = id
            .default_config()
            .build(device.clone(), queue.clone())
            .unwrap_or_else(|e| panic!("failed to build {id:?}: {e}"));
        let steps = built.target_steps();
        let report = built.run_and_evaluate(steps).await;
        report.assert_all_passed(id.label());
    }
}
