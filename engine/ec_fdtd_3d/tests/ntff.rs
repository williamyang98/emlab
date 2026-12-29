use std::f64::consts::PI;

use cgmath::Vector3;
use ec_fdtd_3d::{
    Aabb, ContinuousScene, DiscreteScene, FarFieldRegion, Material, Mesher, NtffProbeSpec, Shape,
    SourceSpec, cpml::PmlConfig,
};
use gpu_common::{primitives::Axis3D, tests::get_test_context};

const C0_SI: f64 = 299_792_458.0;

#[pollster::test]
async fn gpu_hertzian_dipole_ntff_matches_analytic_directivity_pattern_and_poynting_power() {
    let ctx = get_test_context().await;

    // 10 GHz z-directed Hertzian dipole in free space with CPML on all 6 faces
    // lambda = 30 mm, dx = 1.5 mm (20 cells / lambda)
    let freq_hz = 10.0e9_f64;
    let lambda = C0_SI / freq_hz;
    let dx = lambda / 20.0;

    let pml = 8usize;
    let interior = 22usize;
    let n = interior + 2 * pml; // 38x38x38 grid
    let mid = (n / 2) as u32;

    let mut setup = DiscreteScene::uniform(
        Vector3::new(n, n, n),
        Vector3::new(dx as f32, dx as f32, dx as f32),
    )
    .expect("uniform setup");
    setup.pml = PmlConfig::uniform(pml);

    let stream = ctx.stream(Some("ntff_dipole"));
    let mut sim = setup.bake_simulation(stream).expect("bake_simulation");

    let src = sim
        .add_source(SourceSpec::new(
            "z_dipole",
            Vector3::new(mid, mid, mid - 1),
            Vector3::new(1, 1, 2),
            Axis3D::Z,
            0.0,
        ))
        .expect("add_source");

    // Register NTFF Huygens box via unified sim.add_probe(NtffProbeSpec::inset_from_pml(...))
    let ntff = sim
        .add_probe(NtffProbeSpec::inset_from_pml("huygens", 2, vec![freq_hz]))
        .expect("add NTFF probe");
    assert_eq!(sim.num_ntff_probes(), 1);

    // Broadband differentiated Gaussian pulse covering 10 GHz (rings down cleanly inside CPML)
    let dt = sim.dt();
    let sigma_t = 0.25 / freq_hz;
    let t0 = 5.0 * sigma_t;
    let num_steps = 450usize;

    for step in 0..num_steps {
        let t = (step as f64) * dt;
        let arg = (t - t0) / sigma_t;
        let pulse = (-arg * (-0.5 * arg * arg).exp()) as f32;
        sim.update_source(src, pulse).expect("update_source");
        sim.step();
        let ticket = sim.sample_probe(&ntff).expect("sample NTFF probe");
        assert!(ticket.is_empty(), "NTFF sample_probe should return Empty");
    }

    // Flush non-destructive snapshot and await decoded NtffSurfaceData
    let ticket = sim.flush_probe(&ntff).expect("flush NTFF probe");
    assert!(!ticket.is_empty());
    let data = ticket
        .await
        .expect("readback ok")
        .expect("Some(NtffSurfaceData)");
    assert_eq!(data.num_samples, num_steps);
    assert_eq!(data.faces.len(), 6);

    // 1. Outward Poynting radiated power must be strictly positive
    let p_rad = data.radiated_power()[0];
    assert!(
        p_rad > 0.0 && p_rad.is_finite(),
        "Poynting radiated power must be > 0 (got {p_rad})"
    );

    // 2. E-plane elevation cut (phi = 0, theta in [0, pi]):
    //    Analytic z-dipole: |E_theta| ~ sin(theta), E_phi = 0, D(theta) = 1.5 * sin^2(theta)
    let e_plane = data.phi_cut(0.0, 181);
    let idx_90 = 90usize; // theta = pi/2
    let d_max_lin = e_plane.directivity[idx_90];
    let d_max_dbi = e_plane.directivity_dbi[idx_90];
    let expected_dbi = 10.0 * 1.5_f64.log10(); // 1.7609 dBi
    assert!(
        (d_max_dbi - expected_dbi).abs() < 0.15,
        "Hertzian dipole peak directivity expected ~{expected_dbi:.3} dBi (1.50), got {d_max_dbi:.3} dBi ({d_max_lin:.4})"
    );

    // Polar nulls at theta = 0 and theta = pi
    assert!(
        e_plane.directivity[0] < 1e-3 && e_plane.directivity[180] < 1e-3,
        "Expected deep polar nulls at theta=0,pi (got {}, {})",
        e_plane.directivity[0],
        e_plane.directivity[180]
    );

    // Cross-polarization |E_phi| << |E_theta| at broadside
    let xpol_ratio = e_plane.e_phi[idx_90].norm() / e_plane.e_theta[idx_90].norm();
    assert!(
        xpol_ratio < 1e-3,
        "Expected negligible cross-pol in E-plane (got |E_phi|/|E_theta| = {xpol_ratio})"
    );

    // Shape correlation of U(theta) with analytic sin^2(theta)
    let u_peak = e_plane.u_intensity[idx_90];
    let mut max_shape_err = 0.0f64;
    for (i, &th) in e_plane.theta_rad.iter().enumerate() {
        let sim_norm = e_plane.u_intensity[i] / u_peak;
        let exact_norm = th.sin().powi(2);
        max_shape_err = max_shape_err.max((sim_norm - exact_norm).abs());
    }
    assert!(
        max_shape_err < 0.015,
        "E-plane normalized U(theta) deviated from sin^2(theta) by {max_shape_err:.4}"
    );

    // 3. H-plane azimuth cut (theta = pi/2, phi in [0, 2*pi]): omnidirectional
    let h_plane = data.theta_cut(0.5 * PI, 73);
    let h_min = h_plane
        .directivity_dbi
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let h_max = h_plane
        .directivity_dbi
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    assert!(
        (h_max - h_min) < 0.15,
        "H-plane should be omnidirectional (ripple {:.3} dB)",
        h_max - h_min
    );

    // 4. Spherical integration of U(theta, phi) must agree with closed-surface Poynting P_rad
    let n_th = 37usize;
    let n_ph = 72usize;
    let d_th = PI / ((n_th - 1) as f64);
    let d_ph = 2.0 * PI / (n_ph as f64);
    let mut thetas = Vec::with_capacity(n_th * n_ph);
    let mut phis = Vec::with_capacity(n_th * n_ph);
    for it in 0..n_th {
        let th = (it as f64) * d_th;
        for ip in 0..n_ph {
            thetas.push(th);
            phis.push((ip as f64) * d_ph);
        }
    }
    let sphere = data.far_field(&thetas, &phis);
    let mut p_sphere = 0.0f64;
    for it in 0..n_th {
        let w_th = if it == 0 || it == n_th - 1 { 0.5 } else { 1.0 };
        let sin_th = ((it as f64) * d_th).sin();
        for ip in 0..n_ph {
            p_sphere += w_th * sphere.u_intensity[it * n_ph + ip] * sin_th * d_th * d_ph;
        }
    }
    let rel_p_err = (p_sphere - p_rad).abs() / p_rad;
    assert!(
        rel_p_err < 0.03,
        "Sphere-integrated power ({p_sphere:.6e}) vs Poynting P_rad ({p_rad:.6e}) rel err = {rel_p_err:.4}"
    );

    // 4b. Full-GPU far-field reduction must match CPU f64 reference to < 1e-3 dB
    let gpu_e_plane = sim
        .eval_ntff_phi_cut(&ntff, 0.0, 181, Some(&[0]))
        .expect("eval_ntff_phi_cut")
        .await
        .expect("gpu e-plane readback");
    let gpu_prad_rel = (gpu_e_plane.radiated_power[0] - p_rad).abs() / p_rad;
    assert!(
        gpu_prad_rel < 1e-4,
        "GPU P_rad ({:.6e}) vs CPU P_rad ({:.6e}) rel err = {gpu_prad_rel:.3e}",
        gpu_e_plane.radiated_power[0],
        p_rad
    );
    let max_dbi_diff = gpu_e_plane
        .directivity_dbi
        .iter()
        .zip(e_plane.directivity_dbi.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f64, f64::max);
    assert!(
        max_dbi_diff < 5e-3,
        "GPU vs CPU E-plane directivity_dbi max diff = {max_dbi_diff:.4e} dB"
    );

    // 5. reset_fields() clears the GPU NTFF accumulator
    sim.reset_fields();
    let zero_data = sim
        .flush_probe(&ntff)
        .expect("flush after reset")
        .await
        .expect("readback ok")
        .expect("Some");
    assert_eq!(zero_data.num_samples, 0);
    assert_eq!(zero_data.radiated_power()[0], 0.0);
}

/// The mesher leaves timesteps out between far-field samples. That must give the same fields as
/// sampling after every one, for plain and leaky boxes.
#[pollster::test]
async fn gpu_far_field_sampled_at_the_mesher_interval_matches_every_step() {
    let ctx = get_test_context().await;
    let (f_hz, f_max_hz) = (10.0e9, 16.0e9);
    let mut scene = ContinuousScene::new();
    let half = 0.5e-3;
    for (lo, hi) in [(-3.0e-3, -half), (half, 3.0e-3)] {
        let arm = Shape::cuboid([-half, -half, lo], [half, half, hi]);
        scene.add(Material::pec(), arm);
    }
    let gap = Aabb::cuboid([0.0, 0.0, -half], [0.0, 0.0, half]);
    let source = scene.add_source(gap, Axis3D::Z);
    scene.add_resistor(gap, Axis3D::Z, 50.0);
    let freqs = vec![0.75 * f_hz, f_hz, f_max_hz];
    let plain = scene.add_far_field(FarFieldRegion::Inset(2), freqs.clone());
    let leaky = scene.add_far_field(FarFieldRegion::Inset(2), freqs);
    scene.far_field_decay_time(leaky, 4.0 / f_hz);
    let mesher = Mesher::new(f_max_hz).max_cell(1.0e-3).padding(6.0e-3).pml(6);
    let (mut discrete, _) = mesher.mesh(&scene).unwrap();

    // The same two boxes, sampled after every step.
    let stride = discrete.far_fields[plain.index()].sample_stride;
    assert!(stride >= 3, "{stride}");
    let mut ids = vec![plain, leaky];
    for id in [plain, leaky] {
        let mut spec = discrete.far_fields[id.index()].clone().with_sample_stride(1);
        spec.decay = spec.decay.powf(1.0 / stride as f32);
        ids.push(discrete.add_far_field(spec).unwrap());
    }

    let mut sim = discrete.bake_simulation(ctx.stream(Some("far_field_interval"))).unwrap();
    let source = sim.source(source).unwrap();
    let boxes: Vec<_> = ids.iter().map(|&id| sim.far_field(id).unwrap().clone()).collect();

    // A pulse that is 20 dB down at the highest frequency, as the antennas use.
    let sigma = (2.0 * 10f64.ln()).sqrt() / (2.0 * PI * f_max_hz);
    let steps = (16.0 / f_hz / sim.dt()) as usize;
    for step in 0..steps {
        let t = (step as f64 * sim.dt() - 5.0 * sigma) / sigma;
        sim.update_source(source, (-t * (-0.5 * t * t).exp()) as f32).unwrap();
        sim.step();
        for b in &boxes {
            sim.sample_probe(b).unwrap();
        }
    }
    let mut data = Vec::new();
    for b in &boxes {
        data.push(sim.flush_probe(b).unwrap().await.unwrap().unwrap());
    }
    assert_eq!(data[0].num_samples, steps.div_ceil(stride));
    assert_eq!(data[2].num_samples, steps);

    // A leaky box fades a little less when its last sample is a few steps old. That scales all of
    // its fields alike, by up to `exp(stride * dt / tau)`.
    for (name, few, every, limit) in [("plain", 0, 2, 1e-4), ("leaky", 1, 3, 2e-2)] {
        let (mut diff, mut sum) = (0.0, 0.0);
        for (a, b) in data[few].faces.iter().zip(&data[every].faces) {
            for (a, b) in [(&a.e1, &b.e1), (&a.e2, &b.e2)] {
                for (a, b) in a.iter().zip(b) {
                    diff += (*a - *b).norm_sqr();
                    sum += b.norm_sqr();
                }
            }
        }
        let error = (diff / sum).sqrt();
        println!("{name}: every {stride} steps differs by {error:.2e} from every step");
        assert!(sum > 0.0 && error < limit, "{name}: {error:.2e}");
    }
}
