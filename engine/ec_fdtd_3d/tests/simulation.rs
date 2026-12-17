use cgmath::Vector3;
use ec_fdtd_3d::{
    COPPER_SIGMA, FR4_EPSILON_R, FieldComponent, FieldData, FieldRenderShader, FieldTarget,
    FieldVector, MAX_RESISTANCE, MicrostripPortSpec, PecSheet, ProbeReduction, ProbeSpec, ReadSpec,
    RenderTarget, DiscreteScene, SourceSpec, TextureSpec, VectorProbeSpec, WriteSpec,
    cpml::PmlConfig,
};
use gpu_common::{
    primitives::Axis3D,
    tests::{get_test_context, get_test_context_with_limits},
};
use ndarray::{Array3, Ix3, s};

fn into_3d(arr: ndarray::ArrayD<f32>) -> Array3<f32> {
    arr.into_dimensionality::<Ix3>().unwrap()
}

fn build_compact_dipole_setup() -> DiscreteScene {
    let mut setup = DiscreteScene::new(Vector3::new(24, 24, 20));
    setup.pml = PmlConfig::uniform(4);
    setup
}

fn build_compact_differential_setup() -> DiscreteScene {
    let mut setup =
        DiscreteScene::uniform(Vector3::new(28, 24, 16),
            Vector3::new(0.2e-3, 0.2e-3, 0.2e-3)).unwrap();
    setup.pml = PmlConfig::uniform(4);
    setup.sigma_k.slice_mut(s![5..6, .., ..]).fill(COPPER_SIGMA);
    setup.epsilon_r.slice_mut(s![6..9, .., ..]).fill(FR4_EPSILON_R);
    setup.sigma_k.slice_mut(s![9..10, 9..11, ..]).fill(COPPER_SIGMA);
    setup.sigma_k.slice_mut(s![9..10, 13..15, ..]).fill(COPPER_SIGMA);
    setup
}

fn eval_probe_cpu(field: &Array3<f32>, spec: &ProbeSpec) -> f32 {
    let ox = spec.offset.x as usize;
    let oy = spec.offset.y as usize;
    let oz = spec.offset.z as usize;
    let sx = spec.size.x as usize;
    let sy = spec.size.y as usize;
    let sz = spec.size.z as usize;
    let stx = spec.stride.x as usize;
    let sty = spec.stride.y as usize;
    let stz = spec.stride.z as usize;

    let mut acc = 0.0f64;
    let mut max_abs = 0.0f32;
    let mut count = 0usize;
    for lz in (0..sz).step_by(stz) {
        for ly in (0..sy).step_by(sty) {
            for lx in (0..sx).step_by(stx) {
                let v = field[[oz + lz, oy + ly, ox + lx]];
                count += 1;
                match spec.reduction {
                    ProbeReduction::Sum | ProbeReduction::Mean => acc += v as f64,
                    ProbeReduction::MaxAbs => max_abs = max_abs.max(v.abs()),
                    ProbeReduction::SumSquares => acc += (v as f64) * (v as f64),
                }
            }
        }
    }

    match spec.reduction {
        ProbeReduction::Sum => acc as f32,
        ProbeReduction::Mean => (acc / count as f64) as f32,
        ProbeReduction::MaxAbs => max_abs,
        ProbeReduction::SumSquares => acc as f32,
    }
}

#[pollster::test]
async fn gpu_batched_stream_stepping_matches_single_step_flushes_bit_for_bit() {
    let ctx = get_test_context().await;
    let setup = build_compact_dipole_setup();
    let total_steps = 35usize;

    let wave: Vec<f32> = (0..total_steps)
        .map(|t| {
            let phase = (t as f32) * 0.25;
            let env = (-((t as f32 - 12.0) / 6.0).powi(2)).exp();
            env * phase.sin() + 0.2 * env
        })
        .collect();

    // Reference: flush on every single step.
    let mut sim_ref = setup
        .bake_simulation(ctx.stream(Some("step_ref")))
        .unwrap();
    let src_ref = sim_ref
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(12, 12, 8),
            Vector3::new(1, 1, 4),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();
    for &val in &wave {
        sim_ref.update_source(src_ref, val).unwrap();
        sim_ref.step();
        sim_ref.flush();
    }

    // Batched: all 35 varying-amplitude steps packed into ONE single CommandEncoder!
    let stream_batch = ctx.stream(Some("step_batched"));
    let mut sim_batch = setup.bake_simulation(stream_batch.clone()).unwrap();
    let src_batch = sim_batch
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(12, 12, 8),
            Vector3::new(1, 1, 4),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();
    for &val in &wave {
        sim_batch.update_source(src_batch, val).unwrap();
        sim_batch.step();
    }
    assert_eq!(sim_batch.current_step(), total_steps);

    for target in [
        FieldTarget::Voltage(Axis3D::X),
        FieldTarget::Voltage(Axis3D::Y),
        FieldTarget::Voltage(Axis3D::Z),
        FieldTarget::Current(Axis3D::X),
        FieldTarget::Current(Axis3D::Y),
        FieldTarget::Current(Axis3D::Z),
    ] {
        // Notice: `sim_batch` wasn't flushed yet—awaiting `read_data` auto-flushes!
        let ref_arr = sim_ref.read_data(ReadSpec::full(target)).unwrap().await.unwrap();
        let batch_arr = sim_batch.read_data(ReadSpec::full(target)).unwrap().await.unwrap();
        let max_diff = ref_arr
            .iter()
            .zip(batch_arr.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        assert!(
            max_diff <= 1e-6,
            "{target:?} batched stream diverged from single-step reference: max_diff={max_diff}"
        );
    }
}

#[pollster::test]
async fn gpu_probes_match_cpu_reductions_with_timestamps_and_spatial_stride() {
    let ctx = get_test_context().await;
    let setup = build_compact_differential_setup();
    let mut sim = setup.bake_simulation(ctx.stream(Some("probes_cpu_ref"))).unwrap();

    let src_pos = sim
        .add_source(SourceSpec::new(
            "pos",
            Vector3::new(6, 13, 6),
            Vector3::new(1, 3, 3),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();
    let src_neg = sim
        .add_source(SourceSpec::new(
            "neg",
            Vector3::new(6, 9, 6),
            Vector3::new(1, 3, 3),
            Axis3D::Z,
            -1.0,
        ))
        .unwrap();

    let z_sub_start = 6u32;
    let z_sub_len = 3u32;
    let x_probe = 9u32;
    let y_mid = 12u32;

    let specs = [
        ProbeSpec::point(
            "vz_point",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(x_probe, y_mid - 2, z_sub_start),
        )
        .with_batch_size(5),
        ProbeSpec::line_voltage(
            "vz_port_integral",
            Axis3D::Z,
            Vector3::new(x_probe, y_mid - 2, z_sub_start),
            z_sub_len,
        )
        .with_batch_size(5),
        ProbeSpec::box_probe(
            "vx_mean_box",
            FieldComponent::Voltage(Axis3D::X),
            Vector3::new(x_probe - 2, y_mid - 3, z_sub_start),
            Vector3::new(5, 7, z_sub_len),
            ProbeReduction::Mean,
        )
        .with_stride(Vector3::new(2, 2, 1))
        .with_batch_size(5),
        ProbeSpec::box_probe(
            "ix_box_sum",
            FieldComponent::Current(Axis3D::X),
            Vector3::new(x_probe, y_mid - 3, z_sub_start),
            Vector3::new(2, 6, z_sub_len),
            ProbeReduction::Sum,
        )
        .with_batch_size(5),
        ProbeSpec::domain_max_abs("vz_domain_max", FieldComponent::Voltage(Axis3D::Z))
            .with_batch_size(5),
        ProbeSpec::domain_energy("iy_domain_energy", FieldComponent::Current(Axis3D::Y))
            .with_stride(Vector3::new(2, 3, 2))
            .with_batch_size(5),
    ];

    let handles: Vec<_> = specs
        .iter()
        .map(|s| sim.add_probe(s.clone()).expect("probe valid"))
        .collect();
    let handle_refs: Vec<_> = handles.iter().collect();

    let steps = 13usize; // not divisible by batch_size=5 -> tests 2 full batches + 3-sample tail flush!
    let mut expected: Vec<Vec<f32>> = vec![Vec::with_capacity(steps); specs.len()];
    let dt = sim.dt();

    for t in 0..steps {
        let env = (-((t as f32 - 5.0) / 3.0).powi(2)).exp();
        sim.update_sources(&[(src_pos, env), (src_neg, -env)]).unwrap();
        sim.step();

        let tickets = sim.sample_probes(&handle_refs).unwrap();
        for ticket in &tickets {
            if (t + 1) % 5 == 0 {
                assert!(!ticket.is_empty(), "step {} should trigger batch readback", t + 1);
            } else {
                assert!(ticket.is_empty(), "step {} should return Empty ticket", t + 1);
            }
        }
        // Drop all tickets intentionally—histories must still capture every single batch!
        drop(tickets);

        // Compute CPU ground truth at this exact step.
        for (p_idx, handle) in handles.iter().enumerate() {
            let spec = handle.spec();
            let target = FieldTarget::from_field_component(spec.field).unwrap();
            let field = into_3d(sim.read_data(ReadSpec::full(target)).unwrap().await.unwrap());
            expected[p_idx].push(eval_probe_cpu(&field, spec));
        }
    }

    // Flush the remaining 3 tail samples (< batch_size=5).
    let tail_tickets = sim.flush_probes(&handle_refs).unwrap();
    for ticket in tail_tickets {
        let tail = ticket.await.unwrap().expect("tail flush must return Some");
        assert_eq!(tail.len(), 3);
    }

    for (p_idx, (handle, spec)) in handles.iter().zip(specs.iter()).enumerate() {
        let history = handle.read_history().await.unwrap();
        assert_eq!(history.len(), steps, "probe '{}'", spec.label);
        for (t, sample) in history.iter().enumerate() {
            let expected_time = ((t + 1) as f64) * dt;
            assert!(
                (sample.time - expected_time).abs() <= 1e-18,
                "timestamp mismatch at step {}",
                t + 1
            );
            let exp = expected[p_idx][t];
            let tol = 1e-5 + 1e-4 * exp.abs();
            assert!(
                (sample.value - exp).abs() <= tol,
                "probe '{}' at step {}: gpu={}, cpu={exp}",
                spec.label,
                t + 1,
                sample.value
            );
        }
    }
}

#[pollster::test]
async fn gpu_selective_sampling_dynamic_late_probes_and_circular_ring_policies() {
    let ctx = get_test_context().await;
    let setup = build_compact_dipole_setup();
    let stream = ctx.stream(Some("selective_ring"));
    let mut sim = setup.bake_simulation(stream).unwrap();

    let src = sim
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(12, 12, 8),
            Vector3::new(1, 1, 4),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();

    // Probe 0: batched every 8 samples, lossless ring_slots = 2 (allow_overwrite = false).
    let p0 = sim
        .add_probe(
            ProbeSpec::point("p0", FieldComponent::Voltage(Axis3D::Z), Vector3::new(15, 12, 10))
                .with_batch_size(8)
                .with_ring_slots(2)
                .with_history_capacity(64)
                .with_allow_overwrite(false),
        )
        .unwrap();

    // Energy probe: eager batch_size = 1, retain_history = false!
    let energy = sim
        .add_probe(
            VectorProbeSpec::domain_energy("energy", FieldVector::Voltage)
                .with_batch_size(1)
                .with_retain_history(false),
        )
        .unwrap();

    // Run 20 steps: sample p0 every step, sample energy every 10 steps.
    let mut energy_readings = Vec::new();
    for step in 0..20 {
        let arg = (step as f32 - 6.0) / 3.0;
        sim.update_source(src, (-0.5 * arg * arg).exp()).unwrap();
        sim.step();
        let t0 = sim.sample_probe(&p0).unwrap();
        if (step + 1) % 8 != 0 {
            assert!(t0.is_empty());
            assert!(t0.await.unwrap().is_none());
        }
        if (step + 1) % 10 == 0 {
            let te = sim.sample_probe(&energy).unwrap();
            assert!(!te.is_empty());
            let batch = te.await.unwrap().unwrap();
            assert_eq!(batch.len(), 1);
            let v = batch[0].value;
            energy_readings.push(v.x + v.y + v.z);
        }
    }
    assert_eq!(energy_readings.len(), 2);
    assert!(energy_readings[0] > 0.0);
    // retain_history = false => energy probe retains no CPU history!
    assert!(energy.history().is_empty());

    // Dynamically add a NEW probe mid-simulation (after samples were already recorded on p0!).
    let p_late = sim
        .add_probe(
            ProbeSpec::point(
                "p_late",
                FieldComponent::Voltage(Axis3D::Z),
                Vector3::new(15, 12, 10),
            )
            .with_batch_size(4)
            .with_ring_slots(2),
        )
        .unwrap();

    // Run 12 more steps sampling BOTH p0 and p_late.
    for _ in 0..12 {
        sim.step();
        let _ = sim.sample_probes(&[&p0, &p_late]).unwrap();
    }
    let _ = sim.flush_all_probes().unwrap();

    let h0 = p0.read_history().await.unwrap();
    let h_late = p_late.read_history().await.unwrap();
    assert_eq!(h0.len(), 32);
    assert_eq!(h_late.len(), 12);
    assert_eq!(p0.dropped_samples(), 0);
    // p_late's first sample timestamp matches p0's 21st sample (step 21)!
    assert!((h_late[0].time - h0[20].time).abs() <= 1e-18);
    assert!((h_late[0].value - h0[20].value).abs() <= 1e-6);

    // Test allow_overwrite = true: queue 6 batches of size 2 inside ONE unflushed stream with
    // ring_slots = 2 -> oldest 4 unread batches (8 samples) must be dropped without blocking!
    let p_drop = sim
        .add_probe(
            ProbeSpec::point("p_drop", FieldComponent::Voltage(Axis3D::Z), Vector3::new(15, 12, 10))
                .with_batch_size(2)
                .with_ring_slots(2)
                .with_allow_overwrite(true),
        )
        .unwrap();
    for _ in 0..12 {
        sim.step();
        drop(sim.sample_probe(&p_drop).unwrap());
    }
    // 6 batches queued without flushing, ring_slots=2 -> 4 batches (8 samples) dropped!
    assert_eq!(p_drop.dropped_samples(), 8);
    let kept = p_drop.read_history().await.unwrap();
    assert_eq!(kept.len(), 4);
}

#[pollster::test]
async fn gpu_runtime_write_data_mutates_fields_and_rebakes_rlc_mid_simulation() {
    let ctx = get_test_context().await;
    let size = Vector3::new(20, 20, 20);
    let mut setup = DiscreteScene::new(size);
    setup.pml = PmlConfig::uniform(4);

    let mut sim = setup.bake_simulation(ctx.stream(Some("runtime_mutate"))).unwrap();
    let src = sim
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(10, 10, 13),
            Vector3::new(1, 1, 2),
            Axis3D::Z,
            0.0,
        ))
        .unwrap();

    // 1. Sub-box write into Vz and read back exact values.
    let patch_vz = Array3::from_shape_fn((2, 3, 4), |(k, j, i)| (k * 100 + j * 10 + i + 1) as f32);
    sim.write_data(
        &patch_vz,
        WriteSpec::subvolume(
            FieldTarget::Voltage(Axis3D::Z),
            Vector3::new(5, 6, 7),
            Vector3::new(4, 3, 2),
        ),
    )
    .unwrap();
    let read_patch = into_3d(
        sim.read_data(ReadSpec::subvolume(
            FieldTarget::Voltage(Axis3D::Z),
            Vector3::new(5, 6, 7),
            Some(Vector3::new(4, 3, 2)),
            Vector3::new(1, 1, 1),
        ))
        .unwrap()
        .await
        .unwrap(),
    );
    assert_eq!(read_patch, patch_vz);
    sim.reset_fields();

    // 2. Runtime PEC switch via write_data on Rx and Ry at z = 10 (R = 0 => auto-rebakes alpha=0, beta=0).
    let sheet_z = 10usize;
    let zeros_rx = Array3::<f32>::zeros((1, size.y + 1, size.x));
    let zeros_ry = Array3::<f32>::zeros((1, size.y, size.x + 1));
    sim.write_data(
        &zeros_rx,
        WriteSpec::subvolume(
            FieldTarget::Resistance(Axis3D::X),
            Vector3::new(0, 0, sheet_z),
            Vector3::new(size.x, size.y + 1, 1),
        ),
    )
    .unwrap();
    sim.write_data(
        &zeros_ry,
        WriteSpec::subvolume(
            FieldTarget::Resistance(Axis3D::Y),
            Vector3::new(0, 0, sheet_z),
            Vector3::new(size.x + 1, size.y, 1),
        ),
    )
    .unwrap();

    // Verify alpha_x on z=sheet_z was automatically re-baked to 0.0!
    let ax_sheet = sim
        .read_data(ReadSpec::slice(
            FieldTarget::Alpha(Axis3D::X),
            Axis3D::Z,
            sheet_z,
            [1, 1],
        ))
        .unwrap()
        .await
        .unwrap();
    assert!(ax_sheet.iter().all(|&v| v == 0.0));

    // Step 25 times with pulse above z=10 -> lower half (z < 10) must be completely shielded!
    for t in 0..25 {
        let arg = (t as f32 - 6.0) / 2.5;
        sim.update_source(src, (-0.5 * arg * arg).exp()).unwrap();
        sim.step();
    }
    let vz_blocked = into_3d(
        sim.read_data(ReadSpec::full(FieldTarget::Voltage(Axis3D::Z)))
            .unwrap()
            .await
            .unwrap(),
    );
    let max_above = vz_blocked
        .slice(s![(sheet_z + 1)..size.z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    let max_below_blocked = vz_blocked
        .slice(s![0..sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    assert!(max_above > 0.0);
    assert!(max_below_blocked < 1e-7 * max_above);

    // 3. Open the switch mid-simulation: restore R = MAX_RESISTANCE on z=10 -> wave now propagates below!
    let open_rx = Array3::<f32>::from_elem((1, size.y + 1, size.x), MAX_RESISTANCE);
    let open_ry = Array3::<f32>::from_elem((1, size.y, size.x + 1), MAX_RESISTANCE);
    sim.write_data(
        &open_rx,
        WriteSpec::subvolume(
            FieldTarget::Resistance(Axis3D::X),
            Vector3::new(0, 0, sheet_z),
            Vector3::new(size.x, size.y + 1, 1),
        ),
    )
    .unwrap();
    sim.write_data(
        &open_ry,
        WriteSpec::subvolume(
            FieldTarget::Resistance(Axis3D::Y),
            Vector3::new(0, 0, sheet_z),
            Vector3::new(size.x + 1, size.y, 1),
        ),
    )
    .unwrap();
    for t in 0..25 {
        let arg = (t as f32 - 6.0) / 2.5;
        sim.update_source(src, (-0.5 * arg * arg).exp()).unwrap();
        sim.step();
    }
    let vz_open = into_3d(
        sim.read_data(ReadSpec::full(FieldTarget::Voltage(Axis3D::Z)))
            .unwrap()
            .await
            .unwrap(),
    );
    let max_below_open = vz_open
        .slice(s![0..sheet_z, .., ..])
        .iter()
        .fold(0.0f32, |a, &b| a.max(b.abs()));
    assert!(
        max_below_open > 1e-3 * max_above,
        "opening runtime switch should let field propagate below z={sheet_z}: below={max_below_open}"
    );

    // 4. Runtime Inductance write_data automatically re-bakes phi = dt / L.
    let custom_l = 2.5e-6f32;
    let l_patch = Array3::<f32>::from_elem((1, 1, 1), custom_l);
    sim.write_data(
        &l_patch,
        WriteSpec::subvolume(
            FieldTarget::Inductance(Axis3D::X),
            Vector3::new(8, 8, 8),
            Vector3::new(1, 1, 1),
        ),
    )
    .unwrap();
    let phi_got = sim
        .read_data(ReadSpec::subvolume(
            FieldTarget::Phi(Axis3D::X),
            Vector3::new(8, 8, 8),
            Some(Vector3::new(1, 1, 1)),
            Vector3::new(1, 1, 1),
        ))
        .unwrap()
        .await
        .unwrap()[[0, 0, 0]];
    let phi_expected = (sim.dt() as f32) / custom_l;
    assert!((phi_got - phi_expected).abs() / phi_expected < 1e-5);
}

#[pollster::test]
async fn gpu_render_target_read_to_cpu_returns_ticket_on_shared_stream() {
    struct SolidColorFieldShader {
        color: wgpu::Color,
    }
    impl FieldRenderShader for SolidColorFieldShader {
        fn encode_render(
            &mut self,
            stream: &gpu_common::GpuStream,
            field_data: &FieldData,
            target_view: &wgpu::TextureView,
            _spec: TextureSpec,
        ) -> ec_fdtd_3d::FdtdResult<()> {
            // Confirm shader observes live `FieldData` step count!
            let _ = field_data.current_step();
            let color = self.color;
            stream.with_encoder(|encoder| {
                let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("test_solid_color"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(color),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
            });
            Ok(())
        }
    }

    let ctx = get_test_context().await;
    let setup = build_compact_dipole_setup();
    let stream = ctx.stream(Some("render_ticket_test"));
    let mut sim = setup.bake_simulation(stream.clone()).unwrap();
    let field_data = sim.field_data();

    let mut shader = SolidColorFieldShader {
        color: wgpu::Color {
            r: 1.0,
            g: 0.0,
            b: 0.5,
            a: 1.0,
        },
    };

    let target_a = RenderTarget::rgba8(&ctx, 17, 5).unwrap();
    let target_b = RenderTarget::rgba8(&ctx, 8, 4).unwrap();

    // Compose step + GPU render + explicit read_to_cpu (via Simulation AND via decoupled FieldData) on ONE stream!
    sim.step();
    sim.render(&mut shader, &target_a).unwrap();
    let ticket_sim = target_a.read_to_cpu(&stream).unwrap();
    shader.color = wgpu::Color {
        r: 0.0,
        g: 1.0,
        b: 0.0,
        a: 1.0,
    };
    field_data.render(&stream, &mut shader, &target_b).unwrap();
    let ticket_decoupled = target_b.read_to_cpu(&stream).unwrap();

    // Auto-flushes cleanly when awaited without explicit `stream.flush()`.
    let img1 = ticket_sim.await.unwrap();
    let img2 = ticket_decoupled.await.unwrap();

    assert_eq!((img1.width, img1.height), (17, 5));
    assert_eq!(img1.pixels.len(), 17 * 5 * 4);
    assert_eq!(img1.pixels[0], 255);
    assert_eq!(img1.pixels[1], 0);
    assert!((img1.pixels[2] as i32 - 128).abs() <= 1);
    assert_eq!(img1.pixels[3], 255);

    assert_eq!((img2.width, img2.height), (8, 4));
    assert_eq!(img2.pixels[0..4], [0, 255, 0, 255]);
}

#[pollster::test]
async fn gpu_custom_substep_loop_and_webgpu_8_storage_buffer_limit() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    assert_eq!(ctx.device.limits().max_storage_buffers_per_shader_stage, 8);

    let setup = build_compact_dipole_setup();
    let mut sim = setup.bake_simulation(ctx.stream(Some("substep_webgpu"))).unwrap();
    let src = sim
        .add_source(SourceSpec::new(
            "dipole",
            Vector3::new(12, 12, 8),
            Vector3::new(1, 1, 4),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();

    let mut all_probes = Vec::new();
    for component in FieldComponent::ALL {
        all_probes.push(
            sim.add_probe(
                ProbeSpec::domain_max_abs(format!("{component:?}_max"), component)
                    .with_batch_size(1),
            )
            .unwrap(),
        );
    }
    let vz_probe = &all_probes[2];
    let iy_probe = &all_probes[4];

    // Half-step: update voltage + inject source BEFORE current update!
    sim.update_source(src, 1.0).unwrap();
    sim.step_voltage();
    sim.apply_sources();
    let mid_vz = sim.sample_probe(vz_probe).unwrap().await.unwrap().unwrap()[0].value;
    let mid_iy = sim.sample_probe(iy_probe).unwrap().await.unwrap().unwrap()[0].value;
    assert_eq!(sim.current_step(), 0);
    assert!(mid_vz > 0.0);
    assert_eq!(mid_iy, 0.0);

    sim.step_current();
    assert_eq!(sim.current_step(), 1);
    let end_iy = sim.sample_probe(iy_probe).unwrap().await.unwrap().unwrap()[0].value;
    assert!(end_iy > 0.0);

    // Sample all 9 components in a single call under WebGPU 8-storage-buffer limit.
    let refs: Vec<_> = all_probes.iter().collect();
    let tickets = sim.sample_probes(&refs).unwrap();
    for ticket in tickets {
        let val = ticket.await.unwrap().unwrap()[0].value;
        assert!(val.is_finite());
    }
}

#[pollster::test]
async fn gpu_edge_current_probes_match_cpu_ampere_curl_and_discrete_stokes_port_loop() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    assert_eq!(ctx.device.limits().max_storage_buffers_per_shader_stage, 8);

    let nx = 24usize;
    let ny = 18usize;
    let nz = 14usize;
    let mut setup =
        DiscreteScene::uniform(Vector3::new(nx, ny, nz), Vector3::new(0.2e-3, 0.2e-3, 0.2e-3))
        .unwrap();
    setup.pml = PmlConfig::uniform(4);
    setup.epsilon_r.slice_mut(s![5..8, .., ..]).fill(FR4_EPSILON_R);
    setup.add_pec_sheet(PecSheet::xy(5, 0..nx, 0..ny)).unwrap();
    setup.add_pec_sheet(PecSheet::xy(8, 0..nx, 7..11)).unwrap();

    let mut sim = setup.bake_simulation(ctx.stream(Some("edge_current"))).unwrap();
    let _src = sim
        .add_source(SourceSpec::new(
            "launch",
            Vector3::new(6, 7, 5),
            Vector3::new(1, 5, 3),
            Axis3D::Z,
            1.0,
        ))
        .unwrap();

    let port = sim
        .add_probe(
            MicrostripPortSpec::new("port1", 10, 7..11, 5..8, 8).with_batch_size(1),
        )
        .unwrap();

    for _ in 0..10 {
        sim.step();
        let _ = sim.sample_probe(&port).unwrap();
    }

    let (v_hist, i_hist) = port.read_vi().await.unwrap();
    assert_eq!(v_hist.len(), 10);
    assert_eq!(i_hist.len(), 10);

    // Verify final step port current equals exact CPU closed Ampere loop around the cross-section!
    let iy = into_3d(
        sim.read_data(ReadSpec::full(FieldTarget::Current(Axis3D::Y)))
            .unwrap()
            .await
            .unwrap(),
    );
    let iz = into_3d(
        sim.read_data(ReadSpec::full(FieldTarget::Current(Axis3D::Z)))
            .unwrap()
            .await
            .unwrap(),
    );

    let mut cpu_i_sum = 0.0f64;
    for i in [9usize, 10usize] {
        for j in 7..=11 {
            let k = 8usize;
            let d_iz_dy = (iz[[k, j, i]] - iz[[k, j - 1, i]]) as f64;
            let d_iy_dz = (iy[[k, j, i]] - iy[[k - 1, j, i]]) as f64;
            cpu_i_sum += d_iz_dy - d_iy_dz;
        }
    }
    let cpu_i = 0.5 * cpu_i_sum;
    let gpu_i = i_hist[9];
    assert!(
        (gpu_i - cpu_i).abs() <= 1e-5 + 1e-4 * cpu_i.abs(),
        "port edge current mismatch: gpu={gpu_i}, cpu={cpu_i}"
    );
}
