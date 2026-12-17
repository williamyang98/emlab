use std::f64::consts::PI;

use electrostatic_2d::{
    CoordSystem2d, EPSILON_0, EdgeSpec, ElectrostaticError, FactorizedSolver, Grid2d, OuterBoundary,
    Problem2d, solve,
};

#[test]
fn parallel_plate_uniform_grid_exact_potential_field_and_capacitance() {
    let nx = 20;
    let ny = 16;
    let dx = 1e-3;
    let dy = 0.5e-3;
    let eps_r = 3.5;
    let v_top = 5.0;
    let v_bot = 1.0;

    let grid = Grid2d::uniform(nx, ny, dx, dy).unwrap();
    let width = grid.width();
    let height = grid.height();

    let mut problem = Problem2d::new(grid);
    problem.fill_cells_eps_r(0..=nx - 1, 0..=ny - 1, eps_r);
    problem.set_forcing_rect(0..=nx, 0..=0, v_bot);
    problem.set_forcing_rect(0..=nx, ny..=ny, v_top);
    // Left and right walls are Neumann (dV/dx = 0), so the 2D solution is purely 1D along y.

    let sol = solve(&problem).unwrap();
    assert!(sol.max_residual() < 1e-12, "residual = {}", sol.max_residual());

    for j in 0..=ny {
        let y = sol.grid().node_y(j);
        let expected_v = v_bot + (v_top - v_bot) * (y / height);
        for i in 0..=nx {
            let err = (sol.voltage(i, j) - expected_v).abs();
            assert!(err < 1e-12, "node ({i},{j}): got {}, expected {expected_v}", sol.voltage(i, j));
        }
    }

    // E_x = 0, E_y = -(v_top - v_bot) / height
    let expected_ey = -(v_top - v_bot) / height;
    for j in 0..ny {
        for i in 0..=nx {
            assert!((sol.ey(i, j) - expected_ey).abs() < 1e-8);
        }
    }
    for j in 0..=ny {
        for i in 0..nx {
            assert!(sol.ex(i, j).abs() < 1e-8);
        }
    }

    // Exact per-unit-length capacitance C' = eps_0 * eps_r * W / d
    let q_top = sol.conductor_charge_per_meter((0..=nx).map(|i| (i, ny)));
    let q_bot = sol.conductor_charge_per_meter((0..=nx).map(|i| (i, 0)));
    let expected_c = EPSILON_0 * eps_r * width / height;
    let c_measured = q_top / (v_top - v_bot);

    assert!(
        ((c_measured - expected_c) / expected_c).abs() < 1e-12,
        "C' = {c_measured}, expected {expected_c}"
    );
    assert!(
        ((q_top + q_bot) / q_top).abs() < 1e-12,
        "charge not conserved: q_top={q_top}, q_bot={q_bot}"
    );
}

#[test]
fn parallel_plate_graded_grid_exact_potential_and_capacitance() {
    // Strongly non-uniform grid with 20x ratio between finest and coarsest cells
    let dx = vec![0.1e-3, 0.2e-3, 0.5e-3, 1.0e-3, 2.0e-3, 1.5e-3, 0.4e-3, 0.1e-3];
    let dy = vec![0.05e-3, 0.1e-3, 0.3e-3, 0.8e-3, 1.0e-3, 0.4e-3, 0.15e-3];
    let nx = dx.len();
    let ny = dy.len();
    let eps_r = 4.4;
    let v_right = 10.0;

    let grid = Grid2d::graded(dx, dy).unwrap();
    let width = grid.width();
    let height = grid.height();

    let mut problem = Problem2d::new(grid);
    problem.fill_cells_eps_r(0..=nx - 1, 0..=ny - 1, eps_r);
    problem.set_forcing_rect(0..=0, 0..=ny, 0.0);
    problem.set_forcing_rect(nx..=nx, 0..=ny, v_right);

    let sol = solve(&problem).unwrap();
    assert!(sol.max_residual() < 1e-11);

    for j in 0..=ny {
        for i in 0..=nx {
            let expected = v_right * sol.grid().node_x(i) / width;
            assert!(
                (sol.voltage(i, j) - expected).abs() < 1e-11,
                "node ({i},{j}): got {}, expected {expected}",
                sol.voltage(i, j)
            );
        }
    }

    let q_right = sol.conductor_charge_per_meter((0..=ny).map(|j| (nx, j)));
    let expected_c = EPSILON_0 * eps_r * height / width;
    let c_measured = q_right / v_right;
    assert!(
        ((c_measured - expected_c) / expected_c).abs() < 1e-11,
        "graded C' = {c_measured}, expected {expected_c}"
    );
}

#[test]
fn series_two_dielectric_capacitor_matches_interface_jump_and_capacitance() {
    // Bottom half: FR4 (eps_r = 4.4, thickness d1); top half: air (eps_r = 1.0, thickness d2)
    let nx = 10;
    let ny1 = 6;
    let ny2 = 4;
    let ny = ny1 + ny2;
    let dx = vec![0.5e-3; nx];
    let mut dy = vec![0.2e-3; ny1];
    dy.extend(vec![0.3e-3; ny2]);

    let eps1 = 4.4;
    let eps2 = 1.0;
    let d1 = ny1 as f64 * 0.2e-3;
    let d2 = ny2 as f64 * 0.3e-3;
    let v_top = 1.0;

    let grid = Grid2d::graded(dx, dy).unwrap();
    let width = grid.width();

    let mut problem = Problem2d::new(grid);
    problem.fill_cells_eps_r(0..=nx - 1, 0..=ny1 - 1, eps1);
    problem.fill_cells_eps_r(0..=nx - 1, ny1..=ny - 1, eps2);
    problem.set_forcing_rect(0..=nx, 0..=0, 0.0);
    problem.set_forcing_rect(0..=nx, ny..=ny, v_top);

    let sol = solve(&problem).unwrap();
    assert!(sol.max_residual() < 1e-12);

    // Analytical series capacitor:
    //   C1' = eps0 * eps1 * W / d1,  C2' = eps0 * eps2 * W / d2
    //   C'  = (C1' * C2') / (C1' + C2')
    //   V_interface = V_top * C2' / (C1' + C2')
    let c1 = EPSILON_0 * eps1 * width / d1;
    let c2 = EPSILON_0 * eps2 * width / d2;
    let c_series = (c1 * c2) / (c1 + c2);
    let expected_v_mid = v_top * c2 / (c1 + c2);

    for i in 0..=nx {
        let v_mid = sol.voltage(i, ny1);
        assert!(
            (v_mid - expected_v_mid).abs() < 1e-12,
            "interface node ({i},{ny1}): got {v_mid}, expected {expected_v_mid}"
        );
    }

    // Normal D continuity across interface: eps1 * E_y1 == eps2 * E_y2
    let d_below = eps1 * sol.ey(nx / 2, ny1 - 1);
    let d_above = eps2 * sol.ey(nx / 2, ny1);
    assert!(
        ((d_below - d_above) / d_below).abs() < 1e-12,
        "D_n jump across interface: below={d_below}, above={d_above}"
    );

    let q_top = sol.conductor_charge_per_meter((0..=nx).map(|i| (i, ny)));
    let c_measured = q_top / v_top;
    assert!(
        ((c_measured - c_series) / c_series).abs() < 1e-12,
        "series C' = {c_measured}, expected {c_series}"
    );
}

#[test]
fn laplace_rectangle_2d_analytic_converges_second_order() {
    // Exact solution on [0, Lx] x [0, Ly]:
    //   V(x, y) = sin(pi * x / Lx) * sinh(pi * y / Lx) / sinh(pi * Ly / Lx)
    // Boundary conditions: V = 0 on x=0, x=Lx, y=0; V(x, Ly) = sin(pi * x / Lx).
    let lx = 1.0;
    let ly = 0.75;
    let exact = |x: f64, y: f64| -> f64 {
        (PI * x / lx).sin() * (PI * y / lx).sinh() / (PI * ly / lx).sinh()
    };

    let mut errors = Vec::new();
    for &n in &[16_usize, 32, 64] {
        let grid = Grid2d::uniform(n, n, lx / n as f64, ly / n as f64).unwrap();
        let mut problem = Problem2d::new(grid);
        problem.set_outer_boundary(OuterBoundary::Dirichlet(0.0));
        for i in 0..=n {
            let x = problem.grid().node_x(i);
            problem.set_forcing(i, n, (PI * x / lx).sin());
        }

        let sol = solve(&problem).unwrap();
        assert!(sol.max_residual() < 1e-12);

        let mut max_err = 0.0_f64;
        for j in 0..=n {
            let y = sol.grid().node_y(j);
            for i in 0..=n {
                let x = sol.grid().node_x(i);
                max_err = max_err.max((sol.voltage(i, j) - exact(x, y)).abs());
            }
        }
        errors.push(max_err);
    }

    // Halving h should cut the error by ~4x (O(h^2))
    let order_1 = (errors[0] / errors[1]).log2();
    let order_2 = (errors[1] / errors[2]).log2();
    assert!(
        (order_1 - 2.0).abs() < 0.05 && (order_2 - 2.0).abs() < 0.05,
        "expected O(h^2), got orders {order_1:.3}, {order_2:.3} (errors: {errors:?})"
    );
}

#[test]
fn factorized_solver_reuses_lu_across_multiple_forcing_vectors() {
    let nx = 16;
    let ny = 12;
    let grid = Grid2d::uniform(nx, ny, 1e-3, 1e-3).unwrap();
    let mut problem = Problem2d::new(grid);
    problem.set_forcing_rect(0..=nx, 0..=0, 0.0);
    problem.set_forcing_rect(6..=10, 5..=7, 1.0);

    let solver = FactorizedSolver::new(problem.clone()).unwrap();
    let sol1 = solver.solve();

    // Double the excitation on the inner conductor without re-factorising A
    let mut forcing2 = problem.forcing().to_vec();
    for j in 5..=7 {
        for i in 6..=10 {
            forcing2[problem.grid().node_index(i, j)] = Some(-2.5);
        }
    }
    let sol2 = solver.solve_with_forcing(&forcing2).unwrap();

    for j in 0..=ny {
        for i in 0..=nx {
            let expected = -2.5 * sol1.voltage(i, j);
            assert!((sol2.voltage(i, j) - expected).abs() < 1e-12);
        }
    }

    // Changing the conductor mask must fail instead of silently solving the wrong matrix
    let mut bad_forcing = forcing2;
    bad_forcing[problem.grid().node_index(2, 2)] = Some(1.0);
    assert!(matches!(
        solver.solve_with_forcing(&bad_forcing),
        Err(ElectrostaticError::ForcingMaskMismatch { i: 2, j: 2 })
    ));
}

#[test]
fn validation_and_boundary_modes() {
    assert!(matches!(
        Grid2d::uniform(0, 4, 1.0, 1.0),
        Err(ElectrostaticError::EmptyGrid { nx: 0, ny: 4 })
    ));
    assert!(matches!(
        Grid2d::uniform(4, 4, -1.0, 1.0),
        Err(ElectrostaticError::InvalidSpacing { axis: "x", .. })
    ));

    let grid = Grid2d::uniform(6, 6, 1.0, 1.0).unwrap();
    let problem = Problem2d::new(grid.clone());
    assert!(matches!(
        solve(&problem),
        Err(ElectrostaticError::NoForcingNodes)
    ));

    let mut bad_eps = Problem2d::new(grid.clone());
    bad_eps.set_forcing(3, 3, 1.0);
    bad_eps.set_cell_eps_r(1, 2, 0.0);
    assert!(matches!(
        solve(&bad_eps),
        Err(ElectrostaticError::InvalidPermittivity { i: 1, j: 2, .. })
    ));

    for fraction in [0.0, 1.1, f64::NAN] {
        let mut bad_open = Problem2d::new(grid.clone());
        bad_open.set_forcing(3, 3, 1.0).set_open_fraction_x(3, 3, fraction);
        assert!(matches!(solve(&bad_open), Err(ElectrostaticError::InvalidOpenFraction { .. })));
    }

    // GhostZero is non-singular even with a single forcing node and decays toward 0 at the edges
    let mut ghost = Problem2d::new(grid);
    ghost.set_outer_boundary(OuterBoundary::GhostZero);
    ghost.set_forcing(3, 3, 1.0);
    let sol = solve(&ghost).unwrap();
    assert!(sol.max_residual() < 1e-12);
    assert!(sol.voltage(0, 0) > 0.0 && sol.voltage(0, 0) < 1.0);
}

#[test]
fn large_200x200_grid_solves_accurately() {
    // 200x200 cells = 40,401 nodes — exercises faer sparse Cholesky at realistic 2D cross-section scale
    let nx = 200;
    let ny = 200;
    let grid = Grid2d::uniform(nx, ny, 1e-4, 1e-4).unwrap();
    let mut problem = Problem2d::new(grid);
    // Substrate in bottom half, air in top half
    problem.fill_cells_eps_r(0..=nx - 1, 0..=ny / 2 - 1, 4.4);
    // Ground plane along bottom, microstrip trace at mid-plane
    problem.set_forcing_rect(0..=nx, 0..=0, 0.0);
    problem.set_forcing_rect(90..=110, ny / 2..=ny / 2 + 2, 1.0);

    let sol = solve(&problem).unwrap();
    assert!(sol.max_residual() < 1e-11, "residual = {}", sol.max_residual());

    // Discrete maximum principle: 0 <= V <= 1 everywhere
    for &v in sol.voltages() {
        assert!((-1e-12..=1.0 + 1e-12).contains(&v), "out of bounds V = {v}");
    }
    // Left/right symmetry around i = 100
    for j in 0..=ny {
        assert!((sol.voltage(40, j) - sol.voltage(160, j)).abs() < 1e-11);
    }
    // Exact charge conservation on Neumann domain
    let q_trace = sol.conductor_charge_per_meter(
        (ny / 2..=ny / 2 + 2).flat_map(|j| (90..=110).map(move |i| (i, j))),
    );
    let q_gnd = sol.conductor_charge_per_meter((0..=nx).map(|i| (i, 0)));
    assert!(q_trace > 0.0);
    assert!(((q_trace + q_gnd) / q_trace).abs() < 1e-10);
}

#[test]
fn every_boundary_kind_at_once_solves_accurately() {
    // Fixed voltages reach free nodes from a wall, a conductor and a ghost node, on a graded grid
    let dr = vec![0.1e-3, 0.2e-3, 0.4e-3, 0.3e-3, 0.1e-3, 0.2e-3];
    let dz = vec![0.3e-3, 0.1e-3, 0.1e-3, 0.2e-3, 0.5e-3];
    let grid = Grid2d::graded(dr, dz).unwrap();
    for coords in [CoordSystem2d::Cartesian, CoordSystem2d::Cylindrical] {
        let mut problem = Problem2d::with_coord_system(grid.clone(), coords);
        problem.fill_cells_eps_r(0..=5, 0..=1, 4.4);
        problem.set_forcing_rect(2..=3, 2..=2, -2.0);
        problem.set_outer_boundaries(EdgeSpec {
            neg_x: OuterBoundary::Neumann,
            pos_x: OuterBoundary::GhostZero,
            neg_y: OuterBoundary::Dirichlet(3.0),
            pos_y: OuterBoundary::GhostZero,
        });
        let sol = solve(&problem).unwrap();
        assert!(sol.max_residual() < 1e-12, "{coords:?}: residual = {}", sol.max_residual());
        assert_eq!((sol.voltage(2, 2), sol.voltage(4, 0)), (-2.0, 3.0));
        assert!(sol.voltages().iter().all(|v| (-2.0..=3.0).contains(v)));
    }
}
