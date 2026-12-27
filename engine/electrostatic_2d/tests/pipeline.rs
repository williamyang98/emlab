use std::f64::consts::PI;

use electrostatic_2d::{
    Aabb2d, Axis2d, ContinuousScene2d, CoordSystem2d, EPSILON_0, ElectrostaticError, Grid2d, Material2d,
    Mesher2d, NetId, Problem2d, SceneSolver, Shape2d, Solution2d, Solve2d, SolveJob, SolveOutput, TemParameters,
    TemResults2d, solve, solve_tem,
};
use rf_math::{ETA_0_SI, LineMode, MU_0_SI, square_coax_z0};

#[test]
fn cylindrical_coaxial_capacitor_converges_second_order_and_matches_energy() {
    // Analytical coaxial cylinder: inner radius a, outer radius b, length L, dielectric eps_r.
    //   V(r) = V0 * ln(b / r) / ln(b / a)
    //   C    = 2 * pi * eps_0 * eps_r * L / ln(b / a)
    let a: f64 = 0.5e-3;
    let b: f64 = 2.0e-3;
    let length = 1.6e-3;
    let eps_r = 4.4;
    let v0 = 1.0;
    let c_exact = 2.0 * PI * EPSILON_0 * eps_r * length / (b / a).ln();

    let mut v_errors = Vec::new();
    for &nr in &[16_usize, 32, 64] {
        let nz = 8;
        let grid = Grid2d::uniform_at([a, 0.0], nr, nz, (b - a) / nr as f64, length / nz as f64)
            .unwrap();
        let mut problem = Problem2d::with_coord_system(grid, CoordSystem2d::Cylindrical);
        problem.fill_cells_eps_r(0..=nr - 1, 0..=nz - 1, eps_r);
        problem.set_forcing_rect(0..=0, 0..=nz, v0);
        problem.set_forcing_rect(nr..=nr, 0..=nz, 0.0);

        let sol = solve(&problem).unwrap();
        assert!(sol.max_residual() < 1e-12);

        let mut max_v_err = 0.0_f64;
        for i in 0..=nr {
            let r = sol.grid().node_x(i);
            let exact = v0 * (b / r).ln() / (b / a).ln();
            max_v_err = max_v_err.max((sol.voltage(i, nz / 2) - exact).abs());
        }
        v_errors.push(max_v_err);

        // Charge-derived capacitance and energy-derived capacitance must agree to machine precision
        let q_inner = sol.conductor_charge((0..=nz).map(|j| (0, j)));
        let q_outer = sol.conductor_charge((0..=nz).map(|j| (nr, j)));
        let c_charge = q_inner / v0;
        let c_energy = 2.0 * sol.field_energy() / (v0 * v0);
        assert!(
            ((c_charge - c_energy) / c_charge).abs() < 1e-12,
            "charge C={c_charge} vs energy C={c_energy}"
        );
        assert!(((q_inner + q_outer) / q_inner).abs() < 1e-12);

        if nr == 64 {
            assert!(
                ((c_charge - c_exact) / c_exact).abs() < 1e-3,
                "coax C={c_charge}, exact={c_exact}"
            );
        }
    }

    let order1 = (v_errors[0] / v_errors[1]).log2();
    let order2 = (v_errors[1] / v_errors[2]).log2();
    assert!(
        (order1 - 2.0).abs() < 0.05 && (order2 - 2.0).abs() < 0.05,
        "expected O(h^2), got orders {order1:.3}, {order2:.3}"
    );
}

#[test]
fn pipeline_tapered_trapezoid_microstrip_cartesian() {
    // 50-ohm-ish FR-4 microstrip cross-section with an etched trapezoidal trace:
    //   substrate h = 0.2 mm (eps_r = 4.4), trace bottom w = 0.36 mm, top w = 0.32 mm, t = 0.035 mm
    let h = 0.2e-3;
    let t = 0.035e-3;
    let w_bot = 0.36e-3;
    let w_top = 0.32e-3;
    let board_half_w = 1.5e-3;

    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let sig = scene.add_net("sig");

    let sub = scene.add_dielectric(
        Material2d::fr4(),
        Shape2d::rect([-board_half_w, 0.0], [board_half_w, h]),
    );
    let _gnd_plane = scene.add_conductor(gnd, Shape2d::segment([-board_half_w, 0.0], [board_half_w, 0.0]));
    let trace = scene.add_conductor(sig, Shape2d::trapezoid(0.0, h, h + t, w_bot, w_top));

    let mesher = Mesher2d::new()
        .max_cell(0.15e-3)
        .max_ratio(1.3)
        .padding_axis(Axis2d::X, 1.0e-3, 1.0e-3)
        .padding_axis(Axis2d::Y, 0.0, 1.5e-3)
        .refine(trace, 0.015e-3)
        .min_cells(sub, Axis2d::Y, 10);

    let (discrete, report) = mesher.mesh(&scene).unwrap();
    assert!(report.warnings.is_empty(), "unexpected warnings: {:?}", report.warnings);
    assert!(discrete.net_nodes(gnd).len() > 10);
    assert!(discrete.net_nodes(sig).len() > 10);

    let tem = solve_tem(&discrete, gnd).unwrap();
    let LineMode { z0_ohms: z0, eps_eff } = tem.modes().single.unwrap();

    // For w/h ~ 1.7 on FR-4 (eps_r = 4.4), Hammerstad-Jensen gives Z0 ~ 49-54 ohm, eps_eff ~ 3.2-3.5
    assert!(
        (45.0..=58.0).contains(&z0),
        "unexpected microstrip Z0 = {z0:.2} ohm"
    );
    assert!(
        (2.8..=3.8).contains(&eps_eff),
        "unexpected microstrip eps_eff = {eps_eff:.3}"
    );
}

#[test]
fn pipeline_single_ended_via_side_cross_section_cylindrical() {
    // Axisymmetric (r, z) single-ended via barrel through a 2-layer FR-4 stackup with ground plane
    // and circular antipad cutout.
    let r_drill = 0.15e-3;
    let r_barrel = 0.175e-3;
    let r_pad = 0.30e-3;
    let r_antipad = 0.55e-3;
    let r_outer = 1.5e-3;
    let h_sub = 0.4e-3;
    let t_cu = 0.035e-3;

    let mut scene = ContinuousScene2d::cylindrical();
    let gnd = scene.add_net("gnd");
    let via = scene.add_net("via");

    // FR-4 dielectric spanning r in [r_barrel, r_outer]
    scene.add_dielectric(
        Material2d::fr4(),
        Shape2d::rect([r_barrel, 0.0], [r_outer, h_sub]),
    );
    // Ground plane at bottom with antipad cutout [0, r_antipad]
    scene.add_conductor(gnd, Shape2d::rect([0.0, 0.0], [r_outer, t_cu]));
    scene.remove_conductor(gnd, Shape2d::rect([0.0, 0.0], [r_antipad, t_cu]));

    // Via barrel + top pad on the same net
    let barrel = scene.add_conductor(via, Shape2d::rect([r_drill, 0.0], [r_barrel, h_sub + t_cu]));
    let pad = scene.add_conductor(via, Shape2d::rect([r_drill, h_sub], [r_pad, h_sub + t_cu]));

    let mesher = Mesher2d::new()
        .max_cell(0.1e-3)
        .max_ratio(1.3)
        .padding_axis(Axis2d::X, 0.0, 0.5e-3)
        .padding_axis(Axis2d::Y, 0.5e-3, 0.5e-3)
        .refine(barrel, 0.025e-3)
        .refine(pad, 0.025e-3);

    let (discrete, report) = mesher.mesh(&scene).unwrap();
    assert_eq!(discrete.coord_system(), CoordSystem2d::Cylindrical);
    assert!(discrete.grid().node_x(0) >= 0.0);
    assert!(report.warnings.is_empty(), "warnings: {:?}", report.warnings);

    let solver = SceneSolver::new(discrete.clone()).unwrap();
    let cap = solver.capacitance_matrix(Some(gnd)).unwrap();
    let c_via = cap.get(0, 0);

    // Typical PCB via pad/barrel-to-plane capacitance is on the order of tens to hundreds of fF
    assert!(
        c_via > 1e-15 && c_via < 1e-11,
        "unexpected cylindrical via capacitance C = {c_via:.3e} F"
    );

    // Verify exact charge conservation Q_via + Q_gnd = 0 and energy consistency
    let sol = solver.solve_nets(&[(via, 1.0)]).unwrap();
    let q_via = sol.conductor_charge(discrete.net_nodes(via).iter().copied());
    let q_gnd = sol.conductor_charge(discrete.net_nodes(gnd).iter().copied());
    assert!(((q_via + q_gnd) / q_via).abs() < 1e-10);
    assert!(((2.0 * sol.field_energy() - c_via) / c_via).abs() < 1e-10);
}

#[test]
fn pipeline_differential_via_top_cross_section_cartesian() {
    // Top cross-section (infinite via length) of a symmetric differential via pair inside a
    // ground plane with two circular antipads carved out.
    let pitch = 1.0e-3;
    let r_barrel = 0.15e-3;
    let r_antipad = 0.40e-3;
    let half_w = 1.2e-3;
    let half_h = 0.9e-3;

    let mut scene = ContinuousScene2d::cartesian();
    let gnd = scene.add_net("gnd");
    let via_p = scene.add_net("via_p");
    let via_n = scene.add_net("via_n");

    // Background FR-4 dielectric + ground plane with two circular antipad cutouts
    scene.add_dielectric(
        Material2d::fr4(),
        Shape2d::rect([-half_w, -half_h], [half_w, half_h]),
    );
    scene.add_conductor(gnd, Shape2d::rect([-half_w, -half_h], [half_w, half_h]));
    let ap_p = scene.remove_conductor(gnd, Shape2d::circle([-0.5 * pitch, 0.0], r_antipad));
    let ap_n = scene.remove_conductor(gnd, Shape2d::circle([0.5 * pitch, 0.0], r_antipad));

    // Differential via barrels inside the antipads
    scene.add_conductor(via_p, Shape2d::circle([-0.5 * pitch, 0.0], r_barrel));
    scene.add_conductor(via_n, Shape2d::circle([0.5 * pitch, 0.0], r_barrel));

    let mesher = Mesher2d::new()
        .max_cell(0.08e-3)
        .max_ratio(1.25)
        .refine(ap_p, 0.03e-3)
        .refine(ap_n, 0.03e-3);

    let (discrete, report) = mesher.mesh(&scene).unwrap();
    assert!(report.warnings.is_empty(), "warnings: {:?}", report.warnings);

    let tem = solve_tem(&discrete, gnd).unwrap();
    assert_eq!(tem.len(), 2);
    assert!(
        tem.capacitance.max_asymmetry() / tem.capacitance.get(0, 0) < 1e-10,
        "capacitance matrix not symmetric"
    );

    // Symmetric pair: C_00 == C_11, C_01 < 0 (coupled through shared antipad / surrounding field),
    // and Z_odd <= Z_even.
    let c00 = tem.capacitance.get(0, 0);
    let c11 = tem.capacitance.get(1, 1);
    let c01 = tem.capacitance.get(0, 1);
    assert!(((c00 - c11) / c00).abs() < 1e-9, "c00={c00} vs c11={c11}");
    assert!(c01 <= 0.0, "mutual capacitance entry must be <= 0, got {c01}");

    let modes = tem.modes();
    let z_even = modes.even.unwrap().z0_ohms;
    let z_odd = modes.odd.unwrap().z0_ohms;
    let differential = modes.differential().unwrap();
    assert!(z_odd <= z_even + 1e-9, "z_odd={z_odd}, z_even={z_even}");
    assert!((differential.z0_ohms - 2.0 * z_odd).abs() < 1e-12);
    // In homogeneous FR-4 (eps_r = 4.4), eps_eff must be ~4.4
    assert!((modes.odd.unwrap().eps_eff - 4.4).abs() < 1e-6);
    // What the differential mode derives is what the matrices say between the two nets
    let relative = |a: f64, b: f64| (a / b - 1.0).abs();
    let l_diff = 2.0 * (tem.inductance(0, 0) - tem.inductance(0, 1));
    assert!(relative(differential.capacitance_f_per_m(), 0.5 * (c00 - c01)) < 1e-9);
    assert!(relative(differential.inductance_h_per_m(), l_diff) < 1e-9);
}

/// Meshes `scene` and solves it with `net` at 1 V and the others grounded. Returns the field and the
/// capacitance of `net` over epsilon_0, after checking that its charge and the energy agree on it.
fn solve_at_1v(scene: &ContinuousScene2d, mesher: &Mesher2d, net: NetId) -> (Solution2d, f64) {
    let (discrete, _) = mesher.mesh(scene).unwrap();
    let solution = SceneSolver::new(discrete.clone()).unwrap().solve_nets(&[(net, 1.0)]).unwrap();
    let c_charge = solution.conductor_charge(discrete.net_nodes(net).iter().copied());
    let c_energy = 2.0 * solution.field_energy();
    assert!(((c_charge - c_energy) / c_charge).abs() < 1e-10, "C={c_charge} vs energy {c_energy}");
    (solution, c_charge / EPSILON_0)
}

/// A grounded block with the hole `outer`, and the conductor `inner` in it.
fn coax(outer: Shape2d, inner: Shape2d) -> (ContinuousScene2d, NetId) {
    let mut scene = ContinuousScene2d::cartesian();
    let (gnd, sig) = (scene.add_net("gnd"), scene.add_net("sig"));
    scene.add_conductor(gnd, Shape2d::rect([-1.6e-3, -1.6e-3], [1.6e-3, 1.6e-3]));
    scene.remove_conductor(gnd, outer);
    scene.add_conductor(sig, inner);
    (scene, sig)
}

#[test]
fn round_conductors_keep_their_shape_between_the_nodes() {
    let (a, b) = (0.31e-3_f64, 1.07e-3_f64);
    let (scene, sig) = coax(Shape2d::circle([0.0, 0.0], b), Shape2d::circle([0.0, 0.0], a));
    let exact = 2.0 * PI / (b / a).ln();

    // Only 4 cells across the radius of the inner conductor, then twice and four times as many
    let errors = [80e-6, 40e-6, 20e-6].map(|cell| {
        let (_, c) = solve_at_1v(&scene, &Mesher2d::new().max_cell(cell), sig);
        ((c - exact) / exact).abs()
    });
    assert!(errors[0] < 1e-2, "{errors:?}");
    assert!(errors[2] < 1e-3, "{errors:?}");
    let order = (errors[0] / errors[2]).log2() / 2.0;
    assert!(order > 1.5, "expected about O(h^2), got order {order:.2} from {errors:?}");
}

#[test]
fn slanted_conductors_solve_like_straight_ones() {
    let square = |half: f64, degrees: f64| {
        let (sin, cos) = degrees.to_radians().sin_cos();
        let corners = [[-half, -half], [half, -half], [half, half], [-half, half]];
        Shape2d::polygon(corners.map(|[x, y]| [cos * x - sin * y, sin * x + cos * y]).to_vec())
    };
    // Square coax with sides 2:1, from its exact conformal map
    let exact = 10.23409;
    let mesher = Mesher2d::new().max_cell(25e-6);
    for degrees in [0.0, 20.0, 45.0] {
        let (scene, sig) = coax(square(1e-3, degrees), square(0.5e-3, degrees));
        let error = |mesher: &Mesher2d| (solve_at_1v(&scene, mesher, sig).1 - exact).abs() / exact;
        let plain = error(&mesher);
        let refined = error(&mesher.clone().corner_cell(3e-6));
        assert!(plain < 4e-3, "{degrees} degrees: error {plain}");
        assert!(refined < 0.4 * plain, "{degrees} degrees: {refined} with fine corners, {plain} without");
    }
}

/// When all its copper recedes, the inner square shrinks and the outer one grows. So the exact impedance has the loss
/// too.
#[test]
fn copper_loss_of_a_square_coax_is_exact() {
    let (inner, outer) = (0.6e-3, 1.0e-3);
    let capacitance = |deeper: f64| ETA_0_SI / square_coax_z0(inner - 2.0 * deeper, outer + 2.0 * deeper, 1.0);
    let step = 1e-9;
    let exact = (capacitance(-step) - capacitance(step)) / (2.0 * step) / capacitance(0.0).powi(2);

    let square = |side: f64| Shape2d::rect([-0.5 * side; 2], [0.5 * side; 2]);
    let (mut scene, _) = coax(square(outer), square(inner));
    // It has no effect on the copper, but the field is another
    scene.add_dielectric(Material2d::dielectric("half", 4.0, [0.0; 4]), Shape2d::rect([-1e-3, -1e-3], [1e-3, 0.0]));
    let errors = [40e-6, 20e-6, 10e-6].map(|cell| {
        let (discrete, mesh) = Mesher2d::new().max_cell(cell).mesh(&scene).unwrap();
        let signal = scene.nets().iter().find(|name| *name != "gnd").unwrap();
        let line = Solve2d::tem((scene.clone(), discrete, mesh), "gnd", &[signal]).unwrap().run().unwrap();
        line.squares_per_m.unwrap() / exact - 1.0
    });
    eprintln!("{exact:.1} squares in a metre, off by {errors:.5?}");
    assert!(errors[0].abs() < 0.02 && errors[2].abs() < 0.004, "{errors:?}");
}

/// The shape of a trapezoid whose sides have all gone inwards by `deeper`.
fn receded([bottom, top]: [f64; 2], [y_bottom, y_top]: [f64; 2], x: f64, deeper: f64) -> Shape2d {
    let lean = 0.5 * (bottom - top) / (y_top - y_bottom);
    // Half of the width at a height, for a side that goes in along its normal
    let half = |y: f64| 0.5 * bottom - lean * (y - y_bottom) - deeper * lean.hypot(1.0);
    let (low, high) = if y_top > y_bottom { (deeper, -deeper) } else { (-deeper, deeper) };
    let (y0, y1) = (y_bottom + low, y_top + high);
    Shape2d::trapezoid(x, y0, y1, 2.0 * half(y0), 2.0 * half(y1))
}

/// There is no formula for slanted sides. So these lines are solved again with copper that is really a bit thinner, on
/// very fine grids. The traces of a pair are on two layers, the lower one plated upside down.
#[test]
fn copper_loss_of_slanted_sides_is_how_the_inductance_grows() {
    const UM: f64 = 1e-6;
    let line = |widths: [f64; 2], offset: Option<f64>, deeper: f64| {
        let mut scene = ContinuousScene2d::cartesian();
        let (gnd, p) = (scene.add_net("gnd"), scene.add_net("p"));
        scene.add_conductor(gnd, Shape2d::rect([-600.0 * UM, -40.0 * UM], [600.0 * UM, -deeper]));
        let heights = if offset.is_some() { [250.0 * UM, 285.0 * UM] } else { [100.0 * UM, 135.0 * UM] };
        scene.add_conductor(p, receded(widths, heights, -0.5 * offset.unwrap_or(0.0), deeper));
        if let Some(offset) = offset {
            let n = scene.add_net("n");
            scene.add_conductor(n, receded(widths, [150.0 * UM, 115.0 * UM], 0.5 * offset, deeper));
        }
        scene
    };
    let solve = |scene: ContinuousScene2d, cell: f64, corner: f64| {
        let fine = Aabb2d::new([-220.0 * UM, 0.0], [220.0 * UM, 330.0 * UM]);
        let mesher = Mesher2d::new().max_cell(40.0 * UM).max_ratio(1.3).refine(fine, cell).corner_cell(corner);
        let mesher = mesher.padding_axis(Axis2d::X, 0.0, 0.0).padding_axis(Axis2d::Y, 100.0 * UM, 500.0 * UM);
        let (discrete, mesh) = mesher.mesh(&scene).unwrap();
        let signals: &[&str] = if scene.nets().len() > 2 { &["p", "n"] } else { &["p"] };
        Solve2d::tem((scene, discrete, mesh), "gnd", signals).unwrap().run().unwrap()
    };
    let inductance = |results: &TemResults2d| {
        let modes = results.modes();
        modes.single.or(modes.differential()).unwrap().inductance_h_per_m()
    };
    let cases = [
        ([200.0, 200.0], None),
        ([200.0, 175.0], None),
        ([200.0, 130.0], None),
        ([200.0, 175.0], Some(0.0)),
        ([200.0, 175.0], Some(60.0)),
        // The left side of one trace is right above the right side of the other
        ([200.0, 200.0], Some(200.0)),
    ];
    std::thread::scope(|scope| {
        for (widths, offset) in cases {
            scope.spawn(move || {
                let (widths_m, offset_m) = (widths.map(|w| w * UM), offset.map(|o: f64| o * UM));
                let at = |deeper: f64| inductance(&solve(line(widths_m, offset_m, deeper), 4.0 * UM, 0.25 * UM));
                let step = 0.5 * UM;
                let expected = (at(step) - at(-step)) / (2.0 * step) / MU_0_SI;
                let found = [8.0, 4.0].map(|cell| {
                    let results = solve(line(widths_m, offset_m, 0.0), cell * UM, cell * UM / 8.0);
                    results.squares_per_m.unwrap() / expected - 1.0
                });
                eprintln!("{widths:?} {offset:?}: {expected:.0} squares in a metre, off by {found:.4?}");
                assert!(found[0].abs() < 0.008 && found[1].abs() < 0.005, "{widths:?} {offset:?}: {found:?}");
            });
        }
    });
}

#[test]
fn round_copper_has_no_number_of_squares() {
    let (scene, _) = coax(Shape2d::circle([0.0, 0.0], 1e-3), Shape2d::circle([0.0, 0.0], 0.4e-3));
    let (discrete, mesh) = Mesher2d::new().max_cell(80e-6).mesh(&scene).unwrap();
    let line = Solve2d::tem((scene, discrete, mesh), "gnd", &["sig"]).unwrap().run().unwrap();
    assert_eq!(line.squares_per_m, None);
}

#[test]
fn cylindrical_surfaces_between_the_nodes_match_exact_coax() {
    // Neither radius is on a grid line
    let (a, b, height) = (0.333e-3_f64, 1.217e-3_f64, 0.4e-3_f64);
    let mut scene = ContinuousScene2d::cylindrical();
    let (gnd, via) = (scene.add_net("gnd"), scene.add_net("via"));
    scene.add_conductor(via, Shape2d::rect([0.0, 0.0], [a, height]));
    scene.add_conductor(gnd, Shape2d::rect([b, 0.0], [1.5e-3, height]));
    let grid = Grid2d::uniform_at([0.0, 0.0], 30, 4, 50e-6, 100e-6).unwrap();
    let (discrete, _) = Mesher2d::new().mesh_onto(&scene, grid).unwrap();

    // The surface of the via is 0.66 of the way from node 6 to node 7
    assert!((discrete.open_fraction_x(6, 2) - 0.34).abs() < 1e-6);
    assert_eq!(discrete.open_fraction_x(10, 2), 1.0);
    assert_eq!(discrete.open_fraction_y(6, 2), 1.0);

    let solution = SceneSolver::new(discrete.clone()).unwrap().solve_nets(&[(via, 1.0)]).unwrap();
    let c = solution.conductor_charge(discrete.net_nodes(via).iter().copied());
    let exact = 2.0 * PI * EPSILON_0 * height / (b / a).ln();
    assert!(((c - exact) / exact).abs() < 1e-3, "C={c}, exact={exact}");

    // The field from the surface to the first free node, which is not V / (cell width)
    let field = solution.ex(6, 2);
    let exact = 1.0 / (0.5 * (a + 0.35e-3) * (b / a).ln());
    assert!(((field - exact) / exact).abs() < 1e-2, "E={field}, exact={exact}");
}

#[test]
fn corner_cells_only_refine_sharp_outer_corners() {
    let fine = 2e-6;
    let widths_at = |scene: &ContinuousScene2d, x: f64| {
        let mesher = Mesher2d::new().max_cell(0.1e-3).padding(0.5e-3).corner_cell(fine);
        let (discrete, _) = mesher.mesh(scene).unwrap();
        let grid = discrete.grid();
        let k = grid.x_lines().iter().position(|line| (line - x).abs() < 1e-9).unwrap();
        grid.dx()[k - 1].max(grid.dx()[k])
    };
    // Two flush blocks: the line where they meet is no corner, but the end of the second is one
    let mut scene = ContinuousScene2d::cartesian();
    let net = scene.add_net("sig");
    scene.add_conductor(net, Shape2d::rect([0.0, 0.0], [0.4e-3, 0.2e-3]));
    scene.add_conductor(net, Shape2d::rect([0.4e-3, 0.0], [0.9e-3, 0.2e-3]));
    assert!(widths_at(&scene, 0.9e-3) <= fine * 1.001);
    assert!(widths_at(&scene, 0.4e-3) > 10.0 * fine);

    // A circle has none, and neither does a dielectric
    let mut round = ContinuousScene2d::cartesian();
    let net = round.add_net("sig");
    round.add_conductor(net, Shape2d::circle([0.0, 0.0], 0.3e-3));
    let fr4 = Material2d::dielectric("FR-4", 4.4, [0.2, 0.5, 0.2, 0.5]);
    round.add_dielectric(fr4, Shape2d::rect([0.5e-3, 0.0], [1.0e-3, 0.2e-3]));
    assert!(widths_at(&round, 0.3e-3) > 10.0 * fine);
    assert!(widths_at(&round, 0.5e-3) > 10.0 * fine);

    let bad = Mesher2d::new().corner_cell(0.0).mesh(&scene);
    assert!(matches!(bad, Err(ElectrostaticError::Meshing(_))));
}

/// Two wires of radii `a` that far apart, in a wide box of `epsilon_r`, with ground `depth` below
/// them or nowhere.
fn two_wires(a: [f64; 2], apart: f64, epsilon_r: f64, depth: Option<f64>) -> TemParameters {
    let mut scene = ContinuousScene2d::cartesian();
    let (gnd, p, n) = (scene.add_net("gnd"), scene.add_net("p"), scene.add_net("n"));
    let half = 40.0 * apart;
    let filling = Material2d::dielectric("filling", epsilon_r, [0.5; 4]);
    let bottom = depth.map_or(-half, |depth| -depth);
    scene.add_dielectric(filling, Shape2d::rect([-half, bottom], [half, half]));
    if let Some(depth) = depth {
        scene.add_conductor(gnd, Shape2d::segment([-half, -depth], [half, -depth]));
    }
    scene.add_conductor(p, Shape2d::circle([-0.5 * apart, 0.0], a[0]));
    scene.add_conductor(n, Shape2d::circle([0.5 * apart, 0.0], a[1]));
    let fine = Aabb2d::new([-apart, -0.5 * apart], [apart, 0.5 * apart]);
    let mesher = Mesher2d::new().max_cell(2.0 * apart).max_ratio(1.2).refine(fine, apart / 50.0);
    solve_tem(&mesher.mesh(&scene).unwrap().0, gnd).unwrap()
}

#[test]
fn a_pair_without_ground_only_has_a_differential_mode() {
    let (r, s) = ([0.3e-3, 0.3e-3], 1.0e-3);
    let tem = two_wires(r, s, 4.0, None);
    assert!(!tem.is_grounded());
    let modes = tem.modes();
    assert_eq!((modes.single, modes.even), (None, None));
    // The two-wire line
    let exact = 119.916_983 * (s / (2.0 * r[0])).acosh() / 4f64.sqrt();
    let differential = modes.differential().unwrap();
    assert!((differential.z0_ohms / exact - 1.0).abs() < 5e-3, "{differential:?} vs {exact}");
    assert!((differential.eps_eff - 4.0).abs() < 1e-6);
    let loop_inductance = tem.inductance(0, 0) + tem.inductance(1, 1) - 2.0 * tem.inductance(0, 1);
    assert!((loop_inductance / differential.inductance_h_per_m() - 1.0).abs() < 1e-9);
}

/// Uneven wires, where averaging the two would be wrong.
#[test]
fn an_uneven_pair_is_driven_with_balanced_currents() {
    let (r, s) = ([0.1e-3, 0.4e-3_f64], 1.0e-3_f64);
    let exact = 59.958_492
        * ((s * s - r[0] * r[0] - r[1] * r[1]) / (2.0 * r[0] * r[1])).acosh();
    for depth in [None, Some(20.0e-3)] {
        let tem = two_wires(r, s, 1.0, depth);
        assert_eq!(tem.is_grounded(), depth.is_some());
        let modes = tem.modes();
        assert_eq!(modes.even.is_some(), depth.is_some());
        let z_diff = modes.differential().unwrap().z0_ohms;
        assert!((z_diff / exact - 1.0).abs() < 5e-3, "{depth:?}: {z_diff:.3} vs {exact:.3}");
    }
}

/// A thin floating sheet between two plates is at the voltage that is there anyway, so it changes
/// nothing. A grounded one takes all the field.
#[test]
fn a_floating_conductor_has_no_net_charge() {
    let mm = 1e-3;
    let mut scene = ContinuousScene2d::cartesian();
    let [ground, signal, sheet] = ["gnd", "sig", "sheet"].map(|name| scene.add_net(name));
    let dielectric = Material2d::dielectric("d", 4.0, [0.5; 4]);
    scene.add_dielectric(dielectric, Shape2d::rect([0.0, 0.0], [mm, mm]));
    for (net, y) in [(ground, 0.0), (sheet, 0.25 * mm), (signal, mm)] {
        scene.add_conductor(net, Shape2d::segment([0.0, y], [mm, y]));
    }
    let mesher = Mesher2d::new().max_cell(0.05 * mm).padding_axis(Axis2d::X, 0.0, 0.0).padding_axis(Axis2d::Y, 0.0, 0.0);
    let (discrete, _) = mesher.mesh(&scene).unwrap();

    let tem = solve_tem(&discrete, ground).unwrap().with_floating(&[sheet]);
    let mode = tem.modes().single.unwrap();
    // C = 4 eps0 w / h with w = h
    assert!((tem.capacitance.get(0, 0) / (4.0 * EPSILON_0) - 1.0).abs() < 1e-9);
    assert!((mode.eps_eff - 4.0).abs() < 1e-9);
    assert!((mode.z0_ohms / (376.730 / 2.0) - 1.0).abs() < 1e-4, "{}", mode.z0_ohms);

    let solver = SceneSolver::new(discrete).unwrap();
    let field = solver.solve_nets_with_floating(ground, &[(signal, 1.0)], &[sheet]).unwrap();
    let on_sheet: Vec<(usize, usize)> = solver.scene().net_nodes(sheet).to_vec();
    let (i, j) = on_sheet[0];
    assert!((field.voltage(i, j) - 0.25).abs() < 1e-9);
    assert!(field.conductor_charge(on_sheet).abs() < 1e-9 * EPSILON_0);
}

/// Where a line has one material everywhere, the vacuum isn't solved, and no field is solved again for a plot. Both
/// have to be what a solve gives.
#[test]
fn what_a_tem_solve_skips_is_what_a_solve_would_give() {
    for eps_below in [4.2, 3.1] {
        let mut scene = ContinuousScene2d::cartesian();
        let [gnd, p, n] = ["gnd", "p", "n"].map(|name| scene.add_net(name));
        scene.add_dielectric(Material2d::dielectric("above", 4.2, [0.5; 4]), Shape2d::rect([-1e-3; 2], [1e-3; 2]));
        let below = Material2d::dielectric("below", eps_below, [0.5; 4]);
        scene.add_dielectric(below, Shape2d::rect([-1e-3; 2], [1e-3, 0.0]));
        scene.add_conductor(gnd, Shape2d::segment([-1e-3, -1e-3], [1e-3, -1e-3]));
        scene.add_conductor(p, Shape2d::circle([-0.3e-3, 0.1e-3], 0.15e-3));
        scene.add_conductor(n, Shape2d::circle([0.4e-3, 0.0], 0.1e-3));
        let mesher = Mesher2d::new().max_cell(0.05e-3).padding_axis(Axis2d::X, 0.0, 0.0).padding_axis(Axis2d::Y, 0.0, 0.0);
        let (discrete, _) = mesher.mesh(&scene).unwrap();

        // The last one drives the reference too
        let voltages = [vec![(p, 0.5), (n, -0.5)], vec![(p, 1.0), (n, 1.0)], vec![(n, 2.0), (gnd, 0.7)]];
        let job = SolveJob::SolveTem {
            scene: discrete.clone(),
            reference: gnd,
            field_excitations: voltages.to_vec(),
        };
        let SolveOutput::Tem { tem, solutions, .. } = job.execute().unwrap() else { panic!("not a line") };

        let vacuum = SceneSolver::new(discrete.with_vacuum_dielectric()).unwrap();
        let expected = vacuum.capacitance_matrix(Some(gnd)).unwrap();
        for (c, expected) in tem.capacitance_vacuum.data.iter().zip(&expected.data) {
            assert!((c / expected - 1.0).abs() < 1e-10, "{c:e} {expected:e}");
        }
        let solver = SceneSolver::new(discrete).unwrap();
        for (voltages, field) in voltages.iter().zip(&solutions) {
            let expected = solver.solve_nets(voltages).unwrap();
            for (v, expected) in field.voltages().iter().zip(expected.voltages()) {
                assert!((v - expected).abs() < 1e-10, "{v} {expected}");
            }
            assert!((field.field_energy() / expected.field_energy() - 1.0).abs() < 1e-10);
        }
    }
}

/// Two layers one after the other: the field is stronger in the one with less permittivity, so its loss counts more.
#[test]
fn the_loss_tangent_of_two_layers_is_exact() {
    let mm = 1e-3;
    let layers = [(0.4, 3.0, 0.02), (0.6, 9.0, 0.001)];
    let mut scene = ContinuousScene2d::cartesian();
    let [ground, signal] = ["gnd", "sig"].map(|name| scene.add_net(name));
    let mut y = 0.0;
    for (height, epsilon_r, loss_tangent) in layers {
        let material = Material2d::dielectric("d", epsilon_r, [0.5; 4]).with_loss_tangent(loss_tangent);
        scene.add_dielectric(material, Shape2d::rect([0.0, y * mm], [mm, (y + height) * mm]));
        y += height;
    }
    for (net, y) in [(ground, 0.0), (signal, mm)] {
        scene.add_conductor(net, Shape2d::segment([0.0, y], [mm, y]));
    }
    let mesher = Mesher2d::new().max_cell(0.05 * mm).padding_axis(Axis2d::X, 0.0, 0.0).padding_axis(Axis2d::Y, 0.0, 0.0);
    let solver = SceneSolver::new(mesher.mesh(&scene).unwrap().0).unwrap();
    let field = solver.solve_nets(&[(signal, 1.0)]).unwrap();

    let [whole, lost] = [|_| 1.0, |tan| tan].map(|f: fn(f64) -> f64| layers.map(|(h, er, tan)| f(tan) * h / er).iter().sum::<f64>());
    let found = field.loss_tangent(solver.scene());
    assert!((found / (lost / whole) - 1.0).abs() < 1e-9, "{found} instead of {}", lost / whole);
}

/// Round shapes, where many cells are of several materials. What each node loses is how much its charge grows with the
/// permittivity of every material, in proportion to its loss tangent.
#[test]
fn the_lost_charge_is_how_the_charge_grows_with_the_permittivity() {
    let materials = [(3.0, 0.02), (6.0, 0.005)];
    let solve = |more: f64| {
        let mut scene = ContinuousScene2d::cartesian();
        let [ground, signal] = ["gnd", "sig"].map(|name| scene.add_net(name));
        let [outer, inner] = materials.map(|(epsilon_r, loss_tangent)| {
            Material2d::dielectric("d", epsilon_r * (1.0 + more * loss_tangent), [0.5; 4]).with_loss_tangent(loss_tangent)
        });
        scene.add_dielectric(outer, Shape2d::circle([0.0, 0.0], 0.8e-3));
        scene.add_dielectric(inner, Shape2d::circle([0.0, 0.1e-3], 0.5e-3));
        scene.add_conductor(signal, Shape2d::circle([0.0, 0.0], 0.3e-3));
        scene.add_conductor(ground, Shape2d::segment([1.0e-3, -1.0e-3], [1.0e-3, 1.0e-3]));
        let solver = SceneSolver::new(Mesher2d::new().max_cell(0.04e-3).mesh(&scene).unwrap().0).unwrap();
        let field = solver.solve_nets(&[(signal, 1.0)]).unwrap();
        (solver, field, signal)
    };
    let (solver, field, signal) = solve(0.0);
    let lost = solver.lost_charge(&field);
    let nodes = solver.scene().net_nodes(signal);
    let whole = field.conductor_charge(nodes.iter().copied());
    // No node is off by more than this
    let tolerance = 1e-6 * 0.02 * whole;

    let step = 0.05;
    let [less, more] = [-step, step].map(|more| solve(more).1);
    let mut sum = 0.0;
    for &(i, j) in nodes {
        let grows = (more.node_charge(i, j) - less.node_charge(i, j)) / (2.0 * step);
        let lost = lost[field.grid().node_index(i, j)];
        assert!((lost - grows).abs() < tolerance, "node {i} {j}: {lost:e} instead of {grows:e}");
        sum += lost;
    }
    // Both ways to the loss of the whole conductor agree
    assert!((sum / whole / field.loss_tangent(solver.scene()) - 1.0).abs() < 1e-9);
}

#[test]
fn a_scene_without_loss_has_no_lost_charge() {
    let mut scene = ContinuousScene2d::cartesian();
    let signal = scene.add_net("sig");
    scene.add_dielectric(Material2d::fr4(), Shape2d::rect([-1e-3; 2], [1e-3; 2]));
    scene.add_conductor(signal, Shape2d::circle([0.0, 0.0], 0.2e-3));
    scene.add_conductor(signal, Shape2d::segment([-1e-3, -1e-3], [1e-3, -1e-3]));
    let solver = SceneSolver::new(Mesher2d::new().max_cell(0.1e-3).mesh(&scene).unwrap().0).unwrap();
    let field = solver.solve_nets(&[(signal, 1.0)]).unwrap();
    assert!(solver.lost_charge(&field).is_empty());
    assert_eq!(field.loss_tangent(solver.scene()), 0.0);

    let negative = Material2d::fr4().with_loss_tangent(-0.1);
    assert!(matches!(negative.validate(), Err(ElectrostaticError::InvalidScene(_))));
}
