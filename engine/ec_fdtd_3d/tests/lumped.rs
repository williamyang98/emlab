use cgmath::Vector3;
use ec_fdtd_3d::{
    FieldComponent, FieldTarget, FieldVector, LumpedElement, PecSheet, ProbeSpec, ReadSpec,
    DiscreteScene,
    SourceSpec, VectorProbeSpec, cpml::PmlConfig,
};
use gpu_common::{
    primitives::Axis3D,
    tests::{get_test_context, get_test_context_with_limits},
};
use ndarray::{Array3, Ix3};

fn into_3d(arr: ndarray::ArrayD<f32>) -> Array3<f32> {
    arr.into_dimensionality::<Ix3>().unwrap()
}

#[pollster::test]
async fn gpu_pec_sheet_zeroes_only_tangential_plane_edges_and_blocks_wave() {
    let ctx = get_test_context().await;
    let size = Vector3::new(20, 20, 20);
    let mut setup = DiscreteScene::new(size);
    setup.pml = PmlConfig::uniform(4);

    let sheet_z = 10usize;
    setup
        .add_pec_sheet(PecSheet::xy(sheet_z, 0..size.x, 0..size.y))
        .expect("valid XY PEC sheet");

    let mut sim = setup.bake_simulation(ctx.stream(Some("pec_sheet"))).unwrap();
    let src = sim
        .add_source(SourceSpec::new(
            "above_sheet",
            Vector3::new(10, 10, 13),
            Vector3::new(1, 1, 2),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();

    let bake_rx = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Resistance(Axis3D::X))).unwrap().await.unwrap());
    let bake_ry = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Resistance(Axis3D::Y))).unwrap().await.unwrap());
    let bake_ax = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Alpha(Axis3D::X))).unwrap().await.unwrap());
    let bake_ay = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Alpha(Axis3D::Y))).unwrap().await.unwrap());
    let bake_bx = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Beta(Axis3D::X))).unwrap().await.unwrap());
    let bake_by = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Beta(Axis3D::Y))).unwrap().await.unwrap());

    for j in 0..=size.y {
        for i in 0..size.x {
            assert_eq!(bake_rx[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_ax[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_bx[[sheet_z, j, i]], 0.0);
        }
    }
    for j in 0..size.y {
        for i in 0..=size.x {
            assert_eq!(bake_ry[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_ay[[sheet_z, j, i]], 0.0);
            assert_eq!(bake_by[[sheet_z, j, i]], 0.0);
        }
    }

    assert!(bake_ax[[sheet_z - 1, 10, 10]] > 0.0);
    assert!(bake_ax[[sheet_z + 1, 10, 10]] > 0.0);
    assert_eq!(bake_bx[[sheet_z - 1, 10, 10]], 1.0);
    assert_eq!(bake_bx[[sheet_z + 1, 10, 10]], 1.0);

    for t in 0..30 {
        let arg = (t as f32 - 8.0) / 3.0;
        sim.update_source(src, (-0.5 * arg * arg).exp()).unwrap();
        sim.step();
    }

    let vx = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Voltage(Axis3D::X))).unwrap().await.unwrap());
    let vy = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Voltage(Axis3D::Y))).unwrap().await.unwrap());
    let vz = into_3d(sim.read_data(ReadSpec::full(FieldTarget::Voltage(Axis3D::Z))).unwrap().await.unwrap());

    let max_on_sheet_vx = vx
        .slice(ndarray::s![sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    let max_on_sheet_vy = vy
        .slice(ndarray::s![sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    assert_eq!(max_on_sheet_vx, 0.0);
    assert_eq!(max_on_sheet_vy, 0.0);

    let max_above = vz
        .slice(ndarray::s![(sheet_z + 1)..size.z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    let max_below = vz
        .slice(ndarray::s![0..sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    assert!(max_above > 0.0);
    assert!(max_below < 1e-7 * max_above);
}

#[pollster::test]
async fn gpu_lumped_resistor_and_capacitor_bake_exact_series_parallel_values() {
    let ctx = get_test_context().await;
    let size = Vector3::new(12, 12, 12);
    let mut setup = DiscreteScene::uniform(size, Vector3::new(1e-3, 1e-3, 1e-3)).unwrap();

    // Baseline free-space capacitance
    let sim_bg = setup.bake_simulation(ctx.stream(Some("lumped_bg"))).unwrap();
    let c_bg = into_3d(
        sim_bg
            .read_data(ReadSpec::full(FieldTarget::Capacitance(Axis3D::Z)))
            .unwrap()
            .await
            .unwrap(),
    )[[4, 5, 6]];

    // 50-ohm resistor + 2 pF capacitor distributed across (1 x 5 x 4) Z edges:
    let offset = Vector3::new(6, 4, 3);
    let box_size = Vector3::new(1, 5, 4);
    setup
        .add_lumped_element(LumpedElement::resistor(Axis3D::Z, offset, box_size, 50.0))
        .unwrap();
    setup
        .add_lumped_element(LumpedElement::capacitor(Axis3D::Z, offset, box_size, 2.0e-12))
        .unwrap();

    let sim = setup.bake_simulation(ctx.stream(Some("lumped_rc"))).unwrap();
    let bake_rz = into_3d(
        sim.read_data(ReadSpec::full(FieldTarget::Resistance(Axis3D::Z)))
            .unwrap()
            .await
            .unwrap(),
    );
    let bake_cz = into_3d(
        sim.read_data(ReadSpec::full(FieldTarget::Capacitance(Axis3D::Z)))
            .unwrap()
            .await
            .unwrap(),
    );

    let expected_r_edge = 50.0 * (5.0 / 4.0);
    let expected_c_edge = c_bg + 2.0e-12 * (4.0 / 5.0);

    for k in 3..7 {
        for j in 4..9 {
            let r = bake_rz[[k, j, 6]];
            let c = bake_cz[[k, j, 6]];
            assert!((r - expected_r_edge).abs() / expected_r_edge < 1e-5);
            assert!((c - expected_c_edge).abs() / expected_c_edge < 1e-5);
        }
    }
    assert!((bake_cz[[4, 2, 6]] - c_bg).abs() < 1e-18);
}

#[pollster::test]
async fn gpu_lumped_rc_matches_ohms_law_and_exponential_rise() {
    let ctx = get_test_context().await;
    let mut setup =
        DiscreteScene::uniform(Vector3::new(6, 6, 6), Vector3::new(1e-3, 1e-3, 1e-3)).unwrap();
    setup.mu_r.fill(1e12);

    let r_ohms = 50.0f32;
    let c_lump = 1.0e-12f32;
    let pos = Vector3::new(3, 3, 3);
    setup
        .add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            Some(r_ohms),
            Some(c_lump),
            None,
        ))
        .unwrap();

    let stream = ctx.stream(Some("lumped_rc_step"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = setup.bake_simulation(stream).unwrap();
    let _src = sim
        .add_source(SourceSpec::new(
            "rc_step_src",
            pos,
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();
    let probe = sim
        .add_probe(
            ProbeSpec::point("v_rc", FieldComponent::Voltage(Axis3D::Z), pos).with_batch_size(64),
        )
        .unwrap();

    let dt = sim.dt() as f32;
    let c_bg = ec_fdtd_3d::cpml::EPSILON_0 * 1e-3;
    let tau = r_ohms * (c_lump + c_bg);

    let steps = 400usize;
    for _ in 0..steps {
        sim.step();
        drop(sim.sample_probe(&probe).unwrap());
    }
    let _ = sim.flush_probes(&[&probe]).unwrap();
    let samples = probe.read_history().await.unwrap();
    assert_eq!(samples.len(), steps);

    let v_ss = samples[steps - 1].value;
    assert!((v_ss - r_ohms).abs() / r_ohms < 1e-3);

    let k_tau = (tau / dt).round() as usize;
    let t_tau = (k_tau as f32) * dt;
    let v_expected = r_ohms * (1.0 - (-t_tau / tau).exp());
    let v_measured = samples[k_tau - 1].value;
    let rel_err = (v_measured - v_expected).abs() / v_expected;
    assert!(rel_err < 0.03);
}

#[pollster::test]
async fn gpu_lumped_lc_oscillator_resonates_at_exact_frequency_and_resets_cleanly() {
    let ctx = get_test_context().await;
    let mut setup =
        DiscreteScene::uniform(Vector3::new(6, 6, 6), Vector3::new(1e-3, 1e-3, 1e-3)).unwrap();
    setup.mu_r.fill(1e12);

    let l_henries = 1.0e-9f32;
    let c_lump = 1.0e-12f32;
    let pos = Vector3::new(3, 3, 3);
    setup
        .add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            pos,
            Vector3::new(1, 1, 1),
            None,
            Some(c_lump),
            Some(l_henries),
        ))
        .unwrap();

    let stream = ctx.stream(Some("lumped_lc"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = setup.bake_simulation(stream).unwrap();
    let src = sim
        .add_source(SourceSpec::new(
            "lc_impulse",
            pos,
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();
    let probe = sim
        .add_probe(
            ProbeSpec::point("v_lc", FieldComponent::Voltage(Axis3D::Z), pos).with_batch_size(64),
        )
        .unwrap();

    let dt = sim.dt();
    let c_total = (c_lump + ec_fdtd_3d::cpml::EPSILON_0 * 1e-3) as f64;
    let f0_expected = 1.0 / (2.0 * std::f64::consts::PI * ((l_henries as f64) * c_total).sqrt());

    let steps = 1024usize;
    for t in 0..steps {
        if t == 0 {
            sim.update_source(src, 1.0).unwrap();
        } else if t == 1 {
            sim.update_source(src, 0.0).unwrap();
        }
        sim.step();
        drop(sim.sample_probe(&probe).unwrap());
    }
    let _ = sim.flush_probes(&[&probe]).unwrap();
    let samples = probe.read_history().await.unwrap();
    assert_eq!(samples.len(), steps);

    let mut crossings = Vec::new();
    for t in 1..steps {
        let prev = samples[t - 1].value as f64;
        let curr = samples[t].value as f64;
        if prev <= 0.0 && curr > 0.0 {
            let frac = -prev / (curr - prev);
            crossings.push((t - 1) as f64 + frac);
        }
    }
    assert!(crossings.len() >= 5);
    let avg_period_steps =
        (crossings.last().unwrap() - crossings.first().unwrap()) / ((crossings.len() - 1) as f64);
    let f0_measured = 1.0 / (avg_period_steps * dt);
    let rel_err = (f0_measured - f0_expected).abs() / f0_expected;
    assert!(rel_err < 0.01);

    // Verify reset_fields() clears inductor branch current AND probe history.
    sim.reset_fields();
    sim.update_source(src, 0.0).unwrap();
    for _ in 0..20 {
        sim.step();
        drop(sim.sample_probe(&probe).unwrap());
    }
    let _ = sim.flush_probes(&[&probe]).unwrap();
    let after_reset = probe.read_history().await.unwrap();
    assert_eq!(after_reset.len(), 20);
    let max_after_reset = after_reset
        .iter()
        .fold(0.0f32, |a, s| a.max(s.value.abs()));
    assert_eq!(max_after_reset, 0.0);
}

#[pollster::test]
async fn gpu_composable_energy_decay_and_lumped_elements_fit_webgpu_8_storage_buffer_limit() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    assert_eq!(ctx.device.limits().max_storage_buffers_per_shader_stage, 8);

    let mut pml = PmlConfig::uniform(8);
    pml.alpha_factor = 0.005;
    let mut setup = DiscreteScene::new(Vector3::new(28, 28, 28));
    setup.pml = pml;
    setup
        .add_pec_sheet(PecSheet::xy(10, 12..16, 12..16))
        .unwrap();
    setup
        .add_lumped_element(LumpedElement::parallel_rlc(
            Axis3D::Z,
            Vector3::new(16, 14, 14),
            Vector3::new(1, 1, 1),
            Some(500.0),
            Some(1e-12),
            Some(1e-5),
        ))
        .unwrap();

    let stream = ctx.stream(Some("lumped_decay_webgpu"));
    let mut sim = setup.bake_simulation(stream).unwrap();
    let src = sim
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(14, 14, 14),
            Vector3::new(1, 1, 1),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();
    let obs = sim
        .add_probe(
            ProbeSpec::point(
                "obs",
                FieldComponent::Voltage(Axis3D::Z),
                Vector3::new(17, 14, 14),
            )
            .with_batch_size(32),
        )
        .unwrap();
    // Composable eager energy vector probes (batch_size = 1, retain_history = false)
    let e_energy = sim
        .add_probe(
            VectorProbeSpec::domain_energy("e_energy", FieldVector::Voltage)
                .with_batch_size(1)
                .with_retain_history(false),
        )
        .unwrap();
    let h_energy = sim
        .add_probe(
            VectorProbeSpec::domain_energy("h_energy", FieldVector::Current)
                .with_batch_size(1)
                .with_retain_history(false),
        )
        .unwrap();

    // Zero-mean bipolar Gaussian pulse
    let pulse_len = 40usize;
    let mut wf = vec![0.0f32; pulse_len];
    let mut sum = 0.0f32;
    for (t, slot) in wf.iter_mut().enumerate() {
        let arg = (t as f32 - 19.5) / 3.0;
        let val = -arg * (-0.5 * arg * arg).exp();
        *slot = val;
        sum += val;
    }
    let mean = sum / (pulse_len as f32);
    for slot in &mut wf {
        *slot -= mean;
    }

    let threshold_ratio = 10.0f64.powf(-30.0 / 10.0);
    let mut peak_e = 0.0f64;
    let mut peak_h = 0.0f64;
    let mut converged = false;
    let mut steps_run = 0usize;

    while steps_run < 600 && !converged {
        let val = if steps_run < pulse_len {
            wf[steps_run]
        } else {
            0.0
        };
        sim.update_source(src, val).unwrap();
        sim.step();
        drop(sim.sample_probe(&obs).unwrap());
        steps_run += 1;

        if steps_run.is_multiple_of(32) {
            let te = sim.sample_probe(&e_energy).unwrap();
            let th = sim.sample_probe(&h_energy).unwrap();
            sim.flush();
            let ev = te.await.unwrap().unwrap()[0].value;
            let hv = th.await.unwrap().unwrap()[0].value;
            let e_tot = (ev.x + ev.y + ev.z) as f64;
            let h_tot = (hv.x + hv.y + hv.z) as f64;
            peak_e = peak_e.max(e_tot);
            peak_h = peak_h.max(h_tot);
            if steps_run >= pulse_len && peak_e > 0.0 && peak_h > 0.0 {
                let ratio = (e_tot / peak_e).max(h_tot / peak_h);
                if ratio <= threshold_ratio {
                    converged = true;
                }
            }
        }
    }

    assert!(converged, "expected dipole+CPML to decay by -30 dB before 600 steps");
    assert!(steps_run >= pulse_len && steps_run < 600);
    assert!(peak_e > 0.0);

    let _ = sim.flush_probes(&[&obs]).unwrap();
    let samples = obs.read_history().await.unwrap();
    assert_eq!(samples.len(), steps_run);
    assert!(samples.iter().all(|s| s.value.is_finite()));
}
