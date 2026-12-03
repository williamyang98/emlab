//! End-to-end 3D FDTD validation of edge-coupled differential microstrip pairs:
//! - Even-mode impedance (`Z0e`), odd-mode impedance (`Z0o`), differential impedance (`Z_diff = 2*Z0o`),
//!   common-mode impedance (`Z_comm = Z0e/2`), voltage coupling coefficient (`k`), and modal
//!   effective permittivities (`eps_eff_e`, `eps_eff_o`) against Kirschning & Jansen (1984).
//! - Monotonic variation of `Z0e`, `Z0o`, `Z_diff`, and `k` across trace gap `S`.
//! - Modal velocity skew (`vp_odd > vp_even` in inhomogeneous FR-4 microstrip).
//! - Exact linearity cross-check between pure Even (`+I/+I`), pure Odd (`+I/-I`), and Single-Ended
//!   modal decomposition (`+I/0`).

use ec_fdtd_scenarios::{
    ScenarioConfig, ScenarioId,
    cases::coupled_microstrip::{
        CoupledExcitationMode, CoupledMicrostripScenario, CoupledMicrostripSpec,
    },
};
use gpu_common::tests::get_test_harness;

#[pollster::test]
async fn differential_pair_scenarios_match_kirschning_jensen() {
    let (device, queue) = get_test_harness().await;
    let ids = [
        ScenarioId::DiffPair100OhmFr4,
        ScenarioId::DiffPair85OhmTightFr4,
        ScenarioId::DiffPair120OhmLooseFr4,
        ScenarioId::DiffPair100OhmOddMode,
    ];

    for id in ids {
        let mut built = id
            .default_config()
            .build(device.clone(), queue.clone())
            .unwrap_or_else(|e| panic!("failed to build {id:?}: {e}"));
        let steps = built.scenario.recommended_steps();
        let report = built.run_and_evaluate(steps).await;
        report.assert_all_passed(id.label());
    }
}

#[pollster::test]
async fn differential_pair_gap_sweep_and_even_odd_superposition_match_theory() {
    let (device, queue) = get_test_harness().await;

    // 1. Sweep trace gap S = 2, 4, 8 cells at fixed W = 6, h = 4 on FR-4 (single-ended modal).
    let gaps = [2usize, 4, 8];
    let mut z_even = Vec::new();
    let mut z_odd = Vec::new();
    let mut z_diff = Vec::new();
    let mut coupling_k = Vec::new();

    for gap in gaps {
        let spec = CoupledMicrostripSpec::new(
            format!("gap={gap}"),
            6,
            gap,
            4,
            0.2e-3,
            4.4,
            CoupledExcitationMode::SingleEndedModal,
        );
        let (mut sim, scenario) =
            CoupledMicrostripScenario::build(device.clone(), queue.clone(), spec).unwrap();
        let dt = sim.setup().grid.dt as f64;
        let wf = scenario.waveform_matrix(1100);
        sim.run_with_waveforms(&wf, 64, Some(1)).unwrap();
        let raw = sim.read_probes().await;
        let sum = scenario.extract_summary(&raw, dt, 4096);

        let ze = sum.z0_even_ohms.expect("Z0e extracted");
        let zo = sum.z0_odd_ohms.expect("Z0o extracted");
        let zd = sum.z_diff_ohms.expect("Z_diff extracted");
        let k = sum.coupling_k.expect("coupling k extracted");
        let ee = sum.eps_eff_even.expect("eps_eff_e extracted");
        let eo = sum.eps_eff_odd.expect("eps_eff_o extracted");

        // Even mode must always have higher impedance and slower phase velocity than odd mode on FR-4.
        assert!(ze > zo, "gap={gap}: expected Z0e ({ze:.2}) > Z0o ({zo:.2})");
        assert!(
            eo < ee,
            "gap={gap}: expected odd mode faster than even mode (eps_o={eo:.3} < eps_e={ee:.3})"
        );

        z_even.push(ze);
        z_odd.push(zo);
        z_diff.push(zd);
        coupling_k.push(k);
    }

    // Tighter spacing must monotonically increase Z0e & coupling k, and decrease Z0o & Z_diff.
    assert!(
        z_even[0] > z_even[1] && z_even[1] > z_even[2],
        "expected monotonic Z0e decrease with gap: {z_even:?}"
    );
    assert!(
        z_odd[0] < z_odd[1] && z_odd[1] < z_odd[2],
        "expected monotonic Z0o increase with gap: {z_odd:?}"
    );
    assert!(
        z_diff[0] < z_diff[1] && z_diff[1] < z_diff[2],
        "expected monotonic Z_diff increase with gap: {z_diff:?}"
    );
    assert!(
        coupling_k[0] > coupling_k[1] && coupling_k[1] > coupling_k[2],
        "expected monotonic coupling k decrease with gap: {coupling_k:?}"
    );

    // 2. Cross-check pure Even (+I/+I) and pure Odd (+I/-I) runs against Single-Ended modal
    //    decomposition on the exact same 100-ohm FR-4 geometry.
    let run_mode = |mode: CoupledExcitationMode| {
        let mut spec = CoupledMicrostripSpec::fr4_100ohm_modal();
        spec.excitation_mode = mode;
        ScenarioConfig::CoupledMicrostrip(spec)
    };

    let mut modal_built = run_mode(CoupledExcitationMode::SingleEndedModal)
        .build(device.clone(), queue.clone())
        .unwrap();
    let modal_raw = {
        modal_built.step(1100);
        modal_built.sim.read_probes().await
    };
    let modal_dt = modal_built.sim.setup().grid.dt as f64;
    let (_, modal_sc) = CoupledMicrostripScenario::build(
        device.clone(),
        queue.clone(),
        CoupledMicrostripSpec::fr4_100ohm_modal(),
    )
    .unwrap();
    let modal_sum = modal_sc.extract_summary(&modal_raw, modal_dt, 4096);

    let mut odd_spec = CoupledMicrostripSpec::fr4_100ohm_modal();
    odd_spec.excitation_mode = CoupledExcitationMode::OddDifferential;
    let (mut odd_sim, odd_sc) =
        CoupledMicrostripScenario::build(device.clone(), queue.clone(), odd_spec).unwrap();
    let odd_wf = odd_sc.waveform_matrix(1100);
    odd_sim.run_with_waveforms(&odd_wf, 64, Some(1)).unwrap();
    let odd_raw = odd_sim.read_probes().await;
    let odd_sum = odd_sc.extract_summary(&odd_raw, odd_sim.setup().grid.dt as f64, 4096);

    let mut even_spec = CoupledMicrostripSpec::fr4_100ohm_modal();
    even_spec.excitation_mode = CoupledExcitationMode::EvenCommon;
    let (mut even_sim, even_sc) =
        CoupledMicrostripScenario::build(device.clone(), queue.clone(), even_spec).unwrap();
    let even_wf = even_sc.waveform_matrix(1100);
    even_sim.run_with_waveforms(&even_wf, 64, Some(1)).unwrap();
    let even_raw = even_sim.read_probes().await;
    let even_sum = even_sc.extract_summary(&even_raw, even_sim.setup().grid.dt as f64, 4096);

    // Pure Even/Odd modes must agree with Single-Ended modal decomposition within 1%.
    let ze_modal = modal_sum.z0_even_ohms.unwrap();
    let ze_pure = even_sum.z0_even_ohms.unwrap();
    let zo_modal = modal_sum.z0_odd_ohms.unwrap();
    let zo_pure = odd_sum.z0_odd_ohms.unwrap();

    assert!(
        (ze_modal - ze_pure).abs() / ze_pure < 0.01,
        "Even-mode superposition mismatch: modal={ze_modal:.3}, pure={ze_pure:.3}"
    );
    assert!(
        (zo_modal - zo_pure).abs() / zo_pure < 0.01,
        "Odd-mode superposition mismatch: modal={zo_modal:.3}, pure={zo_pure:.3}"
    );
    assert!(odd_sum.balance_ratio.unwrap() < 1e-3);
    assert!(even_sum.balance_ratio.unwrap() < 1e-3);
}
