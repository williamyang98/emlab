//! The coaxial via of [`ec_fdtd_scenarios::cases::coax_via`]: a 50 Ω microstrip on the top layer
//! through a via caged by stitching vias into a coaxial section, to a 50 Ω microstrip on the
//! bottom layer, run on every mesh the "9. Coaxial Via" scenarios declare.
//!
//! Each mesh must read the via's impedance (two planes in the core) within its tolerance of a 2D
//! quasi-static solve of the cage, and see both microstrips at their Hammerstad-Jensen impedance
//! on the reflectometer trace. Across meshes the via's error must close in as the staircased
//! barrel gains cells, and extrapolate to the 2D solve.

use cgmath::Vector3;
use ec_fdtd_scenarios::{
    ScenarioId,
    cases::coax_via::{CoaxVia, CoaxViaSpec, coax_via_checks, extrapolated_coax_z0},
    report::MetricStatus,
};
use gpu_common::tests::get_test_context;

#[test]
fn every_mesh_puts_the_barrel_stitching_vias_and_probes_on_the_grid() {
    for r in CoaxViaSpec::SWEEP_M {
        let spec = CoaxViaSpec::new(r);
        let (geom, discrete, report) = spec.compile().unwrap_or_else(|e| panic!("{r}: {e}"));
        let size = report.grid.size;
        println!(
            "{:<40} {:>4} x {:>4} x {:>4} = {:>9} cells, dt = {:.1} fs",
            spec.label(),
            size.x,
            size.y,
            size.z,
            size.x * size.y * size.z,
            discrete.dt * 1e15,
        );
        // The board runs into the PML on purpose, so the line looks infinite past each port.
        let unexpected: Vec<_> = report
            .warnings
            .iter()
            .filter(|w| !w.contains("PML clearance"))
            .collect();
        assert!(unexpected.is_empty(), "{}: {unexpected:?}", spec.label());

        // Each zero-thickness pad owns PEC sheet faces on its copper plane inside its radius.
        let (vx, yc) = CoaxViaSpec::via_centre();
        let [l4, _, _, l1] = CoaxViaSpec::layers_z();
        for (pad, z) in geom.pads.into_iter().zip([l1, l4]) {
            let cell = report
                .grid
                .cell_at(Vector3::new(vx + 0.25e-3, yc, z + 1e-6))
                .unwrap();
            let owns_sheet = report.sheet_planes.iter().any(|plane| {
                plane.normal == gpu_common::primitives::Axis3D::Z
                    && (report.grid.lines.z[plane.plane_index] - z).abs() < 1e-6
                    && plane.owner(cell.x, cell.y) == Some(pad)
            });
            assert!(owns_sheet, "{}: pad {pad:?} missing sheet face at z={z}", spec.label());
        }
    }
}

/// Every mesh, down to 25 um cells. `catalog` runs the two coarse ones.
#[pollster::test]
#[ignore = "slow: 3 minutes"]
async fn gpu_coaxial_via_z0_converges_on_the_2d_solve_and_the_tdr_locates_each_transition() {
    let ctx = get_test_context().await;
    let mut points = Vec::new();
    for id in ScenarioId::ALL
        .into_iter()
        .filter(|id| id.category() == "9. Coaxial Via")
    {
        let config = id.default_config();
        assert!(config.downcast_ref::<CoaxVia>().is_some());
        let started = std::time::Instant::now();
        let mut built = config
            .build_on_stream(ctx.stream(Some(id.label())))
            .unwrap_or_else(|e| panic!("{}: {e}", id.label()));
        let (outcome, report) = built.run_to_stop().await;
        assert!(outcome.converged(), "{}: {outcome:?}", id.label());
        let steps = outcome.steps_run;
        println!(
            "{} ({steps} steps, {:.1} s)\n  {}",
            id.label(),
            started.elapsed().as_secs_f64(),
            report.summary
        );
        for m in &report.metrics {
            println!(
                "  [{:?}] {}: {} (expected {}, {})",
                m.status, m.name, m.measured, m.expected, m.error
            );
        }
        report.assert_all_passed(id.label());
        points.push(built.coax_via().expect("a coaxial-via scenario"));
    }
    assert_eq!(points.len(), CoaxViaSpec::SWEEP_M.len());

    let p = &points[0];
    println!(
        "Via Z0: 2D solve {:.2} ohm, closed form {:.2} ohm",
        p.coax_z0_2d, p.coax_z0_closed_form
    );
    for p in &points {
        println!(
            "{:<40} {:>9} cells, {:>4.0}-{:>4.0} um: via Z0 = {:6.2} ohm ({:+5.1}% vs 2D), microstrip TDR {:6.2} ohm",
            p.spec.label(),
            p.cells,
            p.min_cell_m * 1e6,
            p.max_cell_m * 1e6,
            p.coax_z0.unwrap_or(f64::NAN),
            100.0 * p.coax_error().unwrap_or(f64::NAN),
            p.microstrip_tdr_ohms.unwrap_or(f64::NAN),
        );
    }
    println!(
        "Extrapolated to zero cell size: via Z0 = {:.2} ohm",
        extrapolated_coax_z0(&points).unwrap_or(f64::NAN)
    );
    let checks = coax_via_checks(&points);
    for c in &checks {
        println!(
            "[{:?}] {}: {} (expected {}, {})",
            c.status, c.name, c.measured, c.expected, c.error
        );
    }
    assert!(checks.iter().all(|c| c.status == MetricStatus::Pass));
}
