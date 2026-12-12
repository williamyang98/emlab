//! End-to-end 3D FDTD validation of edge-coupled differential microstrip pairs:
//! - Even-mode impedance (`Z0e`), odd-mode impedance (`Z0o`), differential impedance (`Z_diff = 2*Z0o`),
//!   common-mode impedance (`Z_comm = Z0e/2`), voltage coupling coefficient (`k`), and modal
//!   effective permittivities (`eps_eff_e`, `eps_eff_o`) against Kirschning & Jansen (1984).
//! - Monotonic variation of `Z0e`, `Z0o`, `Z_diff`, and `k` across trace gap `S`.
//! - Modal velocity skew (`vp_odd > vp_even` in inhomogeneous FR-4 microstrip).
//! - Exact linearity cross-check between pure Even (`+I/+I`), pure Odd (`+I/-I`), and Single-Ended
//!   modal decomposition (`+I/0`).

use ec_fdtd_scenarios::{
    ScenarioId,
    cases::coupled_microstrip::{
        CoupledExcitationMode, CoupledMicrostrip, CoupledMicrostripSpec,
    },
    flush_scenario_probes, step_scenario,
};
use gpu_common::tests::get_test_context;

type Pair = ec_fdtd_scenarios::family::FamilyScenario<CoupledMicrostrip>;

fn build(
    stream: gpu_common::GpuStream,
    spec: CoupledMicrostripSpec,
) -> Result<(ec_fdtd_3d::simulation::Simulation, Pair), String> {
    Pair::build(spec, stream)
}

#[pollster::test]
async fn differential_pair_scenarios_match_kirschning_jensen() {
    let ctx = get_test_context().await;
    let ids = [
        ScenarioId::DiffPair100OhmFr4,
        ScenarioId::DiffPair85OhmTightFr4,
        ScenarioId::DiffPair120OhmLooseFr4,
        ScenarioId::DiffPair100OhmOddMode,
    ];

    for id in ids {
        let mut built = id
            .default_config()
            .build(ctx.clone())
            .unwrap_or_else(|e| panic!("failed to build {id:?}: {e}"));
        let (_, report) = built.run_to_stop().await;
        report.assert_all_passed(id.label());
    }
}

#[pollster::test]
async fn differential_pair_gap_sweep_and_even_odd_superposition_match_theory() {
    let ctx = get_test_context().await;

    // 1. Sweep trace gap S = 2, 4, 8 cells at fixed W = 6, h = 4 on FR-4 (single-ended modal).
    let gaps = [2usize, 4, 8];
    let mut z_even = Vec::new();
    let mut z_odd = Vec::new();
    let mut z_diff = Vec::new();
    let mut coupling_k = Vec::new();

    for gap in gaps {
        let cell = 0.2e-3;
        let spec = CoupledMicrostripSpec::new(
            format!("gap={gap}"),
            6.0 * cell,
            gap as f64 * cell,
            4.0 * cell,
            4.4,
            CoupledExcitationMode::SingleEndedModal,
            cell,
        );
        let (mut sim, scenario) =
            build(ctx.stream(Some("gap")), spec).unwrap();
        let dt = sim.dt();
        step_scenario(&mut sim, &scenario, 1100);
        flush_scenario_probes(&mut sim, &scenario).await;
        let sum = scenario.run().extract_summary(dt, 4096);

        let ze = sum.z0_even_ohms.expect("Z0e extracted");
        let zo = sum.z0_odd_ohms.expect("Z0o extracted");
        let zd = sum.z_diff_ohms.expect("Z_diff extracted");
        let k = sum.coupling_k.expect("coupling k extracted");
        let ee = sum.eps_eff_even.expect("eps_eff_e extracted");
        let eo = sum.eps_eff_odd.expect("eps_eff_o extracted");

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
    let (mut modal_sim, modal_sc) = build(
        ctx.stream(Some("modal")),
        CoupledMicrostripSpec::fr4_100ohm_modal(),
    )
    .unwrap();
    step_scenario(&mut modal_sim, &modal_sc, 1100);
    flush_scenario_probes(&mut modal_sim, &modal_sc).await;
    let modal_sum = modal_sc.run().extract_summary(modal_sim.dt(), 4096);

    let mut odd_spec = CoupledMicrostripSpec::fr4_100ohm_modal();
    odd_spec.excitation_mode = CoupledExcitationMode::OddDifferential;
    let (mut odd_sim, odd_sc) =
        build(ctx.stream(Some("odd")), odd_spec).unwrap();
    step_scenario(&mut odd_sim, &odd_sc, 1100);
    flush_scenario_probes(&mut odd_sim, &odd_sc).await;
    let odd_sum = odd_sc.run().extract_summary(odd_sim.dt(), 4096);

    let mut even_spec = CoupledMicrostripSpec::fr4_100ohm_modal();
    even_spec.excitation_mode = CoupledExcitationMode::EvenCommon;
    let (mut even_sim, even_sc) =
        build(ctx.stream(Some("even")), even_spec).unwrap();
    step_scenario(&mut even_sim, &even_sc, 1100);
    flush_scenario_probes(&mut even_sim, &even_sc).await;
    let even_sum = even_sc.run().extract_summary(even_sim.dt(), 4096);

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
