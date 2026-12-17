//! Mesh convergence of microstrip characteristic impedance: the terminated line of
//! [`ec_fdtd_scenarios::cases::terminated_line`] (50 ohm at both ends, declared once in metres,
//! one pulse) run on every mesh the "8. Mesh Convergence" scenarios declare. At one resolution
//! the grading must not change `Z0`; across resolutions `Z0` must converge on Hammerstad-Jensen.

use ec_fdtd_scenarios::{
    ScenarioId,
    cases::terminated_line::{MeshConvergence, extrapolated_z0, mesh_convergence_checks},
    report::MetricStatus,
};
use gpu_common::tests::get_test_context;

#[pollster::test]
async fn gpu_terminated_microstrip_z0_agrees_across_meshes_and_with_hammerstad_jensen() {
    let ctx = get_test_context().await;
    let mut points = Vec::new();
    for id in ScenarioId::ALL
        .into_iter()
        .filter(|id| id.category() == "8. Mesh Convergence")
    {
        let config = id.default_config();
        assert!(config.downcast_ref::<MeshConvergence>().is_some());
        let mut built = config
            .build_on_stream(ctx.stream(Some(id.label())))
            .unwrap_or_else(|e| panic!("{}: {e}", id.label()));
        let (outcome, report) = built.run_to_stop().await;
        assert!(outcome.converged(), "{}: {outcome:?}", id.label());
        report.assert_all_passed(id.label());
        points.push(
            built
                .mesh_convergence()
                .expect("a mesh-convergence scenario"),
        );
    }
    assert_eq!(points.len(), 5);

    let theory = points[0].theory_ohms;
    println!("Hammerstad-Jensen Z0 = {theory:.2} ohm");
    for p in &points {
        println!(
            "{:<28} {:>8} cells, {:>5.0}-{:>5.0} um: Z0 = {:6.2} ohm ({:+5.1}% vs theory)",
            p.spec.label(),
            p.cells,
            p.min_cell_m * 1e6,
            p.max_cell_m * 1e6,
            p.measured_ohms.unwrap(),
            100.0 * p.error_vs_theory().unwrap(),
        );
    }
    println!(
        "Extrapolated to zero cell size: Z0 = {:.2} ohm",
        extrapolated_z0(&points).unwrap()
    );

    let checks = mesh_convergence_checks(&points);
    for c in &checks {
        println!(
            "[{:?}] {}: {} (expected {}, {})",
            c.status, c.name, c.measured, c.expected, c.error
        );
    }
    assert!(checks.iter().all(|c| c.status == MetricStatus::Pass));
}
