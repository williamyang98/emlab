use cgmath::Vector3;
use ec_fdtd_3d::{
    cpml::PmlConfig,
    field_component::{FieldComponent, HasFieldComponents},
    grid::{COPPER_SIGMA, FR4_EPSILON_R},
    probes::{ProbeReduction, ProbeSpec},
    runner::{CurrentSource, Engine, GpuCurrentSource, Setup},
    simulation::Simulation,
};
use gpu_common::{
    primitives::Axis3D,
    tests::{get_test_context, get_test_context_with_limits, read_array},
};
use ndarray::{Array2, Array3, s};

fn build_compact_dipole(device: wgpu::Device) -> Setup {
    let size = Vector3::new(24, 24, 20);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_uniform_empty(Vector3::new(1.0, 1.0, 1.0));
    setup.grid.pml = PmlConfig::uniform(4);
    let mut src = GpuCurrentSource::new(device, Some("dipole"));
    src.cpu = CurrentSource {
        offset: Vector3::new(12, 12, 8),
        size: Vector3::new(1, 1, 4),
        direction: Axis3D::Z,
        value: 1.0,
    };
    setup.sources.push(src);
    setup
}

fn build_compact_differential(device: wgpu::Device) -> Setup {
    let size = Vector3::new(28, 24, 16);
    let mut setup = Setup::new(device.clone(), size);
    setup.grid.init_uniform_empty(Vector3::new(0.2e-3, 0.2e-3, 0.2e-3));
    setup.grid.pml = PmlConfig::uniform(4);
    setup.grid.sigma_k.cpu.slice_mut(s![5..6, .., ..]).fill(COPPER_SIGMA);
    setup.grid.epsilon_r.cpu.slice_mut(s![6..9, .., ..]).fill(FR4_EPSILON_R);
    setup.grid.sigma_k.cpu.slice_mut(s![9..10, 9..11, ..]).fill(COPPER_SIGMA);
    setup.grid.sigma_k.cpu.slice_mut(s![9..10, 13..15, ..]).fill(COPPER_SIGMA);

    let mut pos = GpuCurrentSource::new(device.clone(), Some("pos"));
    pos.cpu = CurrentSource {
        offset: Vector3::new(6, 13, 6),
        size: Vector3::new(1, 3, 3),
        direction: Axis3D::Z,
        value: 1.0,
    };
    let mut neg = GpuCurrentSource::new(device, Some("neg"));
    neg.cpu = CurrentSource {
        offset: Vector3::new(6, 9, 6),
        size: Vector3::new(1, 3, 3),
        direction: Axis3D::Z,
        value: -1.0,
    };
    setup.sources.push(pos);
    setup.sources.push(neg);
    setup
}

fn eval_probe_cpu(field: &Array3<f32>, spec: &ProbeSpec) -> f32 {
    let ox = spec.offset.x as usize;
    let oy = spec.offset.y as usize;
    let oz = spec.offset.z as usize;
    let sx = spec.size.x as usize;
    let sy = spec.size.y as usize;
    let sz = spec.size.z as usize;
    let count = (sx * sy * sz) as f32;

    let mut acc = 0.0f64;
    let mut max_abs = 0.0f32;
    for k in oz..oz + sz {
        for j in oy..oy + sy {
            for i in ox..ox + sx {
                let v = field[[k, j, i]];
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
async fn batched_waveforms_and_generator_match_step_by_step_reference() {
    let ctx = get_test_context().await;
    let device = ctx.device.clone();
    let queue = ctx.queue.clone();
    let total_steps = 35usize;

    let mut waveforms = Array2::<f32>::zeros((1, total_steps));
    for t in 0..total_steps {
        let phase = (t as f32) * 0.25;
        let env = (-((t as f32 - 12.0) / 6.0).powi(2)).exp();
        waveforms[[0, t]] = env * phase.sin() + 0.2 * env;
    }

    // Reference: step-by-step Engine::step_fdtd (1 submit per step)
    let mut ref_setup = build_compact_dipole(device.clone());
    let mut ref_engine = Engine::new(device.clone());
    ref_engine.bake_materials_to_gpu(&queue, &mut ref_setup);
    for t in 0..total_steps {
        ref_setup.sources[0].cpu.value = waveforms[[0, t]];
        ref_engine.step_fdtd(&queue, &mut ref_setup);
    }

    // Batched waveform table (batch_size = 16 -> 3 submits: 16 + 16 + 3)
    let wf_setup = build_compact_dipole(device.clone());
    let mut wf_sim = Simulation::new_baked(ctx.clone(), wf_setup);
    wf_sim
        .run_with_waveforms(&waveforms, 16, None)
        .expect("batched waveforms should succeed");
    assert_eq!(wf_sim.current_step(), total_steps);

    // Streaming generator (non-divisible batch_size = 11 -> 4 submits: 11 + 11 + 11 + 2)
    let gen_setup = build_compact_dipole(device.clone());
    let mut gen_sim = Simulation::new_baked(ctx, gen_setup);
    gen_sim.run_with_generator(total_steps, 11, None, |step, src_idx| {
        waveforms[[src_idx, step]]
    });
    assert_eq!(gen_sim.current_step(), total_steps);

    // Verify all 6 field components match bit-for-bit across all three runners.
    for component in FieldComponent::ALL {
        let Some(field) = ref_setup.grid.try_get_field_array(component) else {
            continue;
        };
        let ref_arr = read_array(&device, &queue, field).await;
        let wf_arr = wf_sim.read_field(component).await.unwrap();
        let gen_arr = gen_sim.read_field(component).await.unwrap();

        let max_diff_wf = ref_arr
            .iter()
            .zip(wf_arr.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
        let max_diff_gen = ref_arr
            .iter()
            .zip(gen_arr.iter())
            .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));

        assert!(
            max_diff_wf <= 1e-6,
            "{component:?} waveform batch diverged from reference: max_diff={max_diff_wf}"
        );
        assert!(
            max_diff_gen <= 1e-6,
            "{component:?} generator batch diverged from reference: max_diff={max_diff_gen}"
        );
    }
}

#[pollster::test]
async fn probes_match_cpu_reductions_across_all_modes_and_components() {
    let ctx = get_test_context().await;
    let setup = build_compact_differential(ctx.device.clone());
    let mut sim = Simulation::new_baked(ctx, setup);

    let grid = &sim.setup().grid;
    let z_sub_start = 6u32;
    let z_sub_len = 3u32;
    let x_probe = 9u32;
    let y_mid = 12u32;

    let specs = vec![
        ProbeSpec::point(
            "vz_point",
            FieldComponent::Voltage(Axis3D::Z),
            Vector3::new(x_probe, y_mid - 2, z_sub_start),
        ),
        ProbeSpec::line_voltage(
            "vz_port_integral",
            Axis3D::Z,
            Vector3::new(x_probe, y_mid - 2, z_sub_start),
            z_sub_len,
        ),
        ProbeSpec::box_probe(
            "vx_mean_box",
            FieldComponent::Voltage(Axis3D::X),
            Vector3::new(x_probe - 2, y_mid - 3, z_sub_start),
            Vector3::new(5, 7, z_sub_len),
            ProbeReduction::Mean,
        ),
        ProbeSpec::box_probe(
            "ix_box_sum",
            FieldComponent::Current(Axis3D::X),
            Vector3::new(x_probe, y_mid - 3, z_sub_start),
            Vector3::new(2, 6, z_sub_len),
            ProbeReduction::Sum,
        ),
        ProbeSpec::domain_max_abs(
            "vz_domain_max",
            FieldComponent::Voltage(Axis3D::Z),
            grid,
        ),
        ProbeSpec::domain_energy(
            "iy_domain_energy",
            FieldComponent::Current(Axis3D::Y),
            grid,
        ),
    ];

    for spec in &specs {
        sim.add_probe(spec.clone()).expect("probe should be valid");
    }

    let steps = 16usize;
    let mut expected = Array2::<f32>::zeros((steps, specs.len()));
    let base_vals: Vec<f32> = sim.setup().sources.iter().map(|s| s.cpu.value).collect();

    for t in 0..steps {
        let env = (-((t as f32 - 5.0) / 3.0).powi(2)).exp();
        let vals: Vec<f32> = base_vals.iter().map(|&b| b * env).collect();
        sim.set_source_values(&vals).unwrap();
        sim.step_once();
        let slot = sim.record_probes().expect("probes registered");
        assert_eq!(slot, t);

        // Compute CPU ground truth at this exact step.
        for (p_idx, spec) in specs.iter().enumerate() {
            let field = sim.read_field(spec.field).await.unwrap();
            expected[[t, p_idx]] = eval_probe_cpu(&field, spec);
        }
    }

    let gpu_probes = sim.read_probes().await;
    assert_eq!(gpu_probes.shape(), &[steps, specs.len()]);

    // Ensure the simulation actually produced nonzero energy so we aren't comparing all zeros.
    let peak_vz_max = gpu_probes
        .column(4)
        .iter()
        .fold(0.0f32, |acc, &v| acc.max(v));
    assert!(peak_vz_max > 0.0, "expected nonzero Vz field during probe test");

    for t in 0..steps {
        for (p_idx, spec) in specs.iter().enumerate() {
            let got = gpu_probes[[t, p_idx]];
            let exp = expected[[t, p_idx]];
            let tol = 1e-5 + 1e-4 * exp.abs();
            assert!(
                (got - exp).abs() <= tol,
                "probe '{}' at step {t}: gpu={got}, cpu={exp}, diff={}",
                spec.label,
                (got - exp).abs()
            );
        }
    }

    // Now verify batched recording with record_stride = Some(2) matches every 2nd row of `expected`.
    sim.reset_fields();
    let mut waveforms = Array2::<f32>::zeros((base_vals.len(), steps));
    for t in 0..steps {
        let env = (-((t as f32 - 5.0) / 3.0).powi(2)).exp();
        for (s, &b) in base_vals.iter().enumerate() {
            waveforms[[s, t]] = b * env;
        }
    }
    sim.run_with_waveforms(&waveforms, 8, Some(2))
        .expect("batched strided probe run");
    let strided = sim.read_probes().await;
    assert_eq!(strided.shape(), &[steps / 2, specs.len()]);

    for sample_row in 0..(steps / 2) {
        let full_row = sample_row * 2 + 1; // steps 2, 4, 6, ..., 16 -> 0-based rows 1, 3, ..., 15
        for (p_idx, spec) in specs.iter().enumerate() {
            let got = strided[[sample_row, p_idx]];
            let exp = gpu_probes[[full_row, p_idx]];
            let tol = 1e-6 + 1e-5 * exp.abs();
            assert!(
                (got - exp).abs() <= tol,
                "strided probe '{}' row {sample_row} (step {}): got={got}, expected={exp}",
                spec.label,
                full_row + 1
            );
        }
    }
}

#[pollster::test]
async fn probe_recorder_grows_capacity_preserving_earlier_samples() {
    let ctx = get_test_context().await;

    let mut sim_grow = Simulation::new_baked(
        ctx.clone(),
        build_compact_dipole(ctx.device.clone()),
    );
    let mut sim_reserved = Simulation::new_baked(
        ctx.clone(),
        build_compact_dipole(ctx.device.clone()),
    );

    let probe = ProbeSpec::domain_max_abs(
        "vx_max",
        FieldComponent::Voltage(Axis3D::X),
        &sim_grow.setup().grid,
    );
    sim_grow.add_probe(probe.clone()).unwrap();
    sim_reserved.add_probe(probe).unwrap();

    // 90 steps forces growth past initial default capacity of 64.
    let total_steps = 90usize;
    let mut waveforms = Array2::<f32>::zeros((1, total_steps));
    for t in 0..total_steps {
        waveforms[[0, t]] = ((t as f32) * 0.2).sin();
    }

    // Record incrementally in small chunks so ProbeRecorder grows mid-recording.
    for start in (0..total_steps).step_by(15) {
        let end = (start + 15).min(total_steps);
        let chunk = waveforms.slice(ndarray::s![.., start..end]).to_owned();
        sim_grow.run_with_waveforms(&chunk, 15, Some(1)).unwrap();
    }
    assert!(sim_grow.probes().capacity() >= total_steps);

    // Pre-reserved reference run in a single batch call.
    sim_reserved.reserve_probe_samples(total_steps);
    sim_reserved
        .run_with_waveforms(&waveforms, 32, Some(1))
        .unwrap();

    let grown = sim_grow.read_probes().await;
    let reference = sim_reserved.read_probes().await;
    assert_eq!(grown.shape(), &[total_steps, 1]);
    assert_eq!(reference.shape(), &[total_steps, 1]);

    let max_diff = grown
        .iter()
        .zip(reference.iter())
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_diff <= 1e-6,
        "probe grow copy lost or corrupted samples: max_diff={max_diff}"
    );
    assert!(grown[[10, 0]] > 0.0 && grown[[80, 0]] > 0.0);
}

#[pollster::test]
async fn custom_substep_loop_supports_midstep_probing_and_material_rebake() {
    let ctx = get_test_context().await;
    let setup = build_compact_dipole(ctx.device.clone());
    let mut sim = Simulation::new_baked(ctx, setup);

    // Default dipole source is oriented along Z, so apply_sources + step_voltage excites V_z
    // immediately while I_y remains 0 until step_current runs.
    let v_probe = ProbeSpec::domain_max_abs(
        "vz_max",
        FieldComponent::Voltage(Axis3D::Z),
        &sim.setup().grid,
    );
    let i_probe = ProbeSpec::domain_max_abs(
        "iy_max",
        FieldComponent::Current(Axis3D::Y),
        &sim.setup().grid,
    );
    sim.add_probe(v_probe).unwrap();
    sim.add_probe(i_probe).unwrap();

    // Custom half-step: inject source + update voltage, probe BEFORE updating current!
    sim.set_source_value(0, 1.0).unwrap();
    sim.apply_sources();
    sim.step_voltage();
    let mut custom_hook_ran = false;
    sim.encode_custom(|_device, _encoder, _setup| {
        custom_hook_ran = true;
    });
    assert!(custom_hook_ran);
    let mid_slot = sim.record_probes().unwrap();
    assert_eq!(mid_slot, 0);
    assert_eq!(sim.current_step(), 0); // current update hasn't run yet

    // Complete the Yee step, then probe again.
    sim.step_current();
    assert_eq!(sim.current_step(), 1);
    let end_slot = sim.record_probes().unwrap();
    assert_eq!(end_slot, 1);

    let samples = sim.read_probes().await;
    // Mid-step: voltage is already nonzero while current is still strictly 0.
    assert!(samples[[0, 0]] > 0.0, "expected nonzero V_z after step_voltage");
    assert_eq!(samples[[0, 1]], 0.0, "expected zero I_y before step_current");
    // End-of-step: current is now nonzero too.
    assert!(samples[[1, 1]] > 0.0, "expected nonzero I_y after step_current");

    // Edit materials mid-simulation (insert a dielectric slab) and re-bake on GPU.
    {
        let grid = &mut sim.setup_mut().grid;
        let mut slab = grid.epsilon_r.cpu.slice_mut(ndarray::s![6..14, 6..18, 6..18]);
        slab.fill(4.0);
    }
    sim.bake_materials();
    sim.run_steps(10, 5, Some(1));
    let after_rebake = sim.read_probes().await;
    assert_eq!(after_rebake.nrows(), 12);
    assert!(after_rebake.iter().all(|v| v.is_finite()));
}

#[pollster::test]
async fn simulation_and_probes_run_within_webgpu_8_storage_buffer_limit() {
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    assert_eq!(ctx.device.limits().max_storage_buffers_per_shader_stage, 8);

    let setup = build_compact_dipole(ctx.device.clone());
    let mut sim = Simulation::new_baked(ctx, setup);

    // Register one probe on every single FieldComponent
    let components = FieldComponent::ALL;
    for component in components {
        let probe = ProbeSpec::domain_max_abs(
            format!("{component:?}_max"),
            component,
            &sim.setup().grid,
        );
        sim.add_probe(probe).unwrap();
    }

    let total_steps = 12usize;
    let mut waveforms = Array2::<f32>::zeros((1, total_steps));
    for t in 0..total_steps {
        waveforms[[0, t]] = ((t as f32 + 1.0) * 0.3).sin();
    }

    sim.run_with_waveforms(&waveforms, 6, Some(1))
        .expect("full simulation + 6-component probes must fit WebGPU 8-storage-buffer limit");
    let probes = sim.read_probes().await;
    assert_eq!(probes.shape(), &[total_steps, components.len()]);
    assert!(probes.iter().all(|v| v.is_finite()));
    assert!(probes[[total_steps - 1, 0]] > 0.0);
}

#[pollster::test]
async fn probe_and_waveform_validation_returns_errors() {
    let ctx = get_test_context().await;
    let setup = build_compact_dipole(ctx.device.clone());
    let mut sim = Simulation::new_baked(ctx, setup);

    // Zero size rejected
    let zero_probe = ProbeSpec::box_probe(
        "zero",
        FieldComponent::Voltage(Axis3D::X),
        Vector3::new(0, 0, 0),
        Vector3::new(1, 0, 1),
        ProbeReduction::Sum,
    );
    assert!(sim.add_probe(zero_probe).is_err());

    // Out of bounds rejected
    let oob_probe = ProbeSpec::point(
        "oob",
        FieldComponent::Voltage(Axis3D::X),
        Vector3::new(999, 0, 0),
    );
    assert!(sim.add_probe(oob_probe).is_err());

    // Mismatched waveform source count rejected
    let bad_wf = Array2::<f32>::zeros((3, 5));
    assert!(sim.run_with_waveforms(&bad_wf, 4, None).is_err());

    // Adding a probe while samples are recorded is rejected until clear_probe_samples()
    sim.add_probe(ProbeSpec::point(
        "valid",
        FieldComponent::Voltage(Axis3D::X),
        Vector3::new(12, 12, 10),
    ))
    .unwrap();
    sim.step_once();
    sim.record_probes();
    assert!(
        sim.add_probe(ProbeSpec::point(
            "late",
            FieldComponent::Voltage(Axis3D::Y),
            Vector3::new(12, 12, 10),
        ))
        .is_err()
    );
    sim.clear_probe_samples();
    assert!(
        sim.add_probe(ProbeSpec::point(
            "after_clear",
            FieldComponent::Voltage(Axis3D::Y),
            Vector3::new(12, 12, 10),
        ))
        .is_ok()
    );
}

#[pollster::test]
async fn stop_condition_variants_and_run_until_stop() {
    use ec_fdtd_3d::simulation::StopCondition;

    let ctx = get_test_context().await;
    let setup = build_compact_dipole(ctx.device.clone());
    let mut sim = Simulation::new_baked(ctx, setup);
    let dt = sim.setup().grid.dt as f64;

    // 1. TransitTime & reflections math.
    let refl = StopCondition::reflections(0.01, 4.0, 2.0, 1e-10);
    let trans = StopCondition::transits(0.01, 4.0, 4.0, 1e-10);
    assert_eq!(refl.max_steps(dt), trans.max_steps(dt));
    assert!(refl.describe(dt).contains("refl"));

    // 2. AnyOf takes min upper bound; AllOf takes max upper bound.
    let any = StopCondition::AnyOf(vec![
        StopCondition::fixed_steps(20),
        StopCondition::fixed_steps(50),
    ]);
    let all = StopCondition::AllOf(vec![
        StopCondition::fixed_steps(20),
        StopCondition::fixed_steps(50),
    ]);
    assert_eq!(any.max_steps(dt), 20);
    assert_eq!(all.max_steps(dt), 50);

    // 3. Invalid conditions are rejected.
    assert!(StopCondition::transits(-1.0, 1.0, 1.0, 0.0).validate().is_err());
    assert!(StopCondition::transits(0.01, 0.5, 1.0, 0.0).validate().is_err());
    assert!(StopCondition::AnyOf(vec![]).validate().is_err());

    // 4. Execute FixedSteps via run_until_stop with waveforms + zero ringdown.
    let mut wf = Array2::<f32>::zeros((1, 10));
    for t in 0..10 {
        wf[[0, t]] = (-((t as f32 - 4.0) / 1.5).powi(2)).exp();
    }
    let res_fixed = sim
        .run_until_stop(&StopCondition::fixed_steps(25), Some(&wf), 8, None)
        .await
        .expect("fixed stop run");
    assert_eq!(res_fixed.steps_run, 25);
    assert_eq!(sim.current_step(), 25);

    // 5. Execute EnergyDecay via run_until_stop.
    sim.reset_fields();
    let decay = StopCondition::energy_decay(-10.0, 16, 128, 16);
    let res_decay = sim
        .run_until_stop(&decay, Some(&wf), 16, None)
        .await
        .expect("decay stop run");
    assert!(res_decay.steps_run >= 16 && res_decay.steps_run <= 128);
    assert!(res_decay.peak_energy > 0.0);
}

#[pollster::test]
async fn probe_spatial_and_temporal_stride_match_cpu_reference() {
    let ctx = get_test_context().await;
    let setup = build_compact_dipole(ctx.device.clone());
    let mut sim = Simulation::new_baked(ctx, setup);

    // Validation rejects zero spatial stride or zero sample_stride.
    assert!(
        sim.add_probe(
            ProbeSpec::interior_energy("bad_s", FieldComponent::Voltage(Axis3D::Z), &sim.setup().grid)
                .with_stride(Vector3::new(0, 1, 1))
        )
        .is_err()
    );
    assert!(
        sim.add_probe(
            ProbeSpec::interior_energy("bad_t", FieldComponent::Voltage(Axis3D::Z), &sim.setup().grid)
                .with_sample_stride(0)
        )
        .is_err()
    );

    let stride = Vector3::new(2u32, 3, 2);
    let int_full = ProbeSpec::interior_energy(
        "int_full",
        FieldComponent::Voltage(Axis3D::Z),
        &sim.setup().grid,
    );
    let int_spatial = int_full.clone().with_stride(stride);
    let int_mean = ProbeSpec::box_probe(
        "int_mean",
        FieldComponent::Voltage(Axis3D::Z),
        int_full.offset,
        int_full.size,
        ProbeReduction::Mean,
    )
    .with_stride(stride);
    let int_temporal = int_spatial.clone().with_sample_stride(4);

    let id_spatial = sim.add_probe(int_spatial.clone()).unwrap();
    let id_mean = sim.add_probe(int_mean).unwrap();
    let id_temporal = sim.add_probe(int_temporal).unwrap();

    // Run 13 steps, reading the full field on the final step (sample_index = 12, divisible by 4).
    let steps = 13usize;
    let mut wf = Array2::<f32>::zeros((1, steps));
    for t in 0..steps {
        wf[[0, t]] = (-((t as f32 - 4.0) / 2.0).powi(2)).exp();
    }
    sim.run_with_waveforms(&wf, 8, Some(1)).unwrap();

    let probes = sim.read_probes().await;
    assert_eq!(probes.nrows(), steps);

    // Check temporal sample_stride=4 holds previous value on non-multiples and updates on multiples.
    for s in 0..steps {
        if s % 4 == 0 {
            assert!(
                (probes[[s, id_temporal]] - probes[[s, id_spatial]]).abs() <= 1e-6,
                "sample {s}: temporal probe should match fresh spatial probe"
            );
        } else {
            let held = probes[[(s / 4) * 4, id_spatial]];
            assert_eq!(
                probes[[s, id_temporal]],
                held,
                "sample {s}: temporal probe should hold previous evaluated sample"
            );
        }
    }

    // Verify spatial stride matches exact CPU subsampled reduction on final step.
    let vz = sim.read_field(FieldComponent::Voltage(Axis3D::Z)).await.unwrap();
    let mut cpu_sum_sq = 0.0f64;
    let mut cpu_sum = 0.0f64;
    let mut count = 0usize;
    let ox = int_full.offset.x as usize;
    let oy = int_full.offset.y as usize;
    let oz = int_full.offset.z as usize;
    let sx = int_full.size.x as usize;
    let sy = int_full.size.y as usize;
    let sz = int_full.size.z as usize;
    for lz in (0..sz).step_by(stride.z as usize) {
        for ly in (0..sy).step_by(stride.y as usize) {
            for lx in (0..sx).step_by(stride.x as usize) {
                let v = vz[[oz + lz, oy + ly, ox + lx]] as f64;
                cpu_sum_sq += v * v;
                cpu_sum += v;
                count += 1;
            }
        }
    }
    let cpu_mean = cpu_sum / (count as f64);
    let gpu_sum_sq = probes[[steps - 1, id_spatial]] as f64;
    let gpu_mean = probes[[steps - 1, id_mean]] as f64;
    assert!(
        (gpu_sum_sq - cpu_sum_sq).abs() <= 1e-5 * cpu_sum_sq.abs() + 1e-6,
        "strided sum_squares mismatch: gpu={gpu_sum_sq}, cpu={cpu_sum_sq}"
    );
    assert!(
        (gpu_mean - cpu_mean).abs() <= 1e-5 * cpu_mean.abs() + 1e-6,
        "strided mean mismatch: gpu={gpu_mean}, cpu={cpu_mean}"
    );
}

#[pollster::test]
async fn single_gpu_stream_composes_varying_sources_probes_energies_and_slices() {
    let ctx = get_test_context().await;
    let steps = 12usize;

    let mut wf = Array2::<f32>::zeros((1, steps));
    for t in 0..steps {
        let env = (-((t as f32 - 5.0) / 2.5).powi(2)).exp();
        wf[[0, t]] = env * ((t as f32) * 0.4).sin() + 0.15 * env;
    }

    // Reference via `run_with_waveforms`.
    let mut sim_ref = Simulation::new_baked(
        ctx.clone(),
        build_compact_dipole(ctx.device.clone()),
    );
    let probe = ProbeSpec::domain_max_abs(
        "vz_max",
        FieldComponent::Voltage(Axis3D::Z),
        &sim_ref.setup().grid,
    );
    sim_ref.add_probe(probe.clone()).unwrap();
    sim_ref.run_with_waveforms(&wf, 4, Some(1)).unwrap();
    let ref_probes = sim_ref.read_probes().await;
    let ref_energy = sim_ref.sample_domain_energies().await;
    let ref_slice = sim_ref
        .begin_read_slice(FieldComponent::Voltage(Axis3D::Z), Axis3D::Z, 10, [1, 1])
        .unwrap()
        .await
        .unwrap();

    // Composed run: ALL 12 varying-amplitude steps + probe sampling + probe readback +
    // domain energy reduction + 2D slice extraction + completion event in ONE `GpuStream`!
    let mut sim = Simulation::new_baked(
        ctx.clone(),
        build_compact_dipole(ctx.device.clone()),
    );
    sim.add_probe(probe).unwrap();

    let mut stream = sim.stream(Some("composed_step3_stream"));
    for t in 0..steps {
        sim.encode_set_source_value(&mut stream, 0, wf[[0, t]])
            .unwrap();
        sim.encode_step_once(&mut stream);
        let slot = sim.encode_record_probes(&mut stream).unwrap();
        assert_eq!(slot, t);
    }
    let probes_rb = sim
        .encode_read_probes(&mut stream)
        .expect("probes recorded on stream");
    let energy_rb = sim.encode_sample_energies(&mut stream);
    let slice_rb = sim
        .encode_read_slice(
            &mut stream,
            FieldComponent::Voltage(Axis3D::Z),
            Axis3D::Z,
            10,
            [1, 1],
        )
        .unwrap();
    let done = stream.submit_with_event();

    let (done_res, got_probes, got_energy, got_slice) =
        futures::future::join4(done, probes_rb, energy_rb, slice_rb).await;
    done_res.unwrap();
    let got_probes = got_probes.unwrap();
    let got_energy = got_energy.unwrap();
    let got_slice = got_slice.unwrap();

    assert_eq!(got_probes.shape(), ref_probes.shape());
    let max_probe_diff = got_probes
        .iter()
        .zip(ref_probes.iter())
        .fold(0.0f32, |acc, (&a, &b)| acc.max((a - b).abs()));
    assert!(
        max_probe_diff <= 1e-6,
        "composed stream probes diverged: max_diff={max_probe_diff}"
    );
    assert!((got_energy.0 - ref_energy.0).abs() <= 1e-5 * ref_energy.0.abs() + 1e-6);
    assert!((got_energy.1 - ref_energy.1).abs() <= 1e-5 * ref_energy.1.abs() + 1e-6);
    assert_eq!(got_slice, ref_slice);
}

#[pollster::test]
async fn non_blocking_decay_stop_tracker_matches_run_until_decayed() {
    use ec_fdtd_3d::simulation::{DecayStepOutcome, DecayStopConfig, DecayStopTracker};

    let ctx = get_test_context().await;
    let mut wf = Array2::<f32>::zeros((1, 10));
    for t in 0..10 {
        wf[[0, t]] = (-((t as f32 - 4.0) / 1.5).powi(2)).exp();
    }
    let cfg = DecayStopConfig {
        decay_db: -10.0,
        min_steps: 16,
        max_steps: 128,
        check_every: 16,
        batch_size: 16,
        record_stride: None,
    };

    let mut sim_ref = Simulation::new_baked(
        ctx.clone(),
        build_compact_dipole(ctx.device.clone()),
    );
    let expected = sim_ref
        .run_with_waveforms_until_decayed(&wf, cfg)
        .await
        .unwrap();

    // Drive the exact same simulation via `DecayStopTracker` + `enqueue_decay_step`, verifying
    // `sim` is freely inspectable while `energy` is in flight (no `&mut Simulation` held across `.await`).
    let mut sim = Simulation::new_baked(
        ctx.clone(),
        build_compact_dipole(ctx.device.clone()),
    );
    let mut tracker = DecayStopTracker::new(cfg, Some(wf.ncols())).unwrap();
    let got = loop {
        match sim.enqueue_decay_step(&tracker, Some(&wf)).unwrap() {
            DecayStepOutcome::Finished(res) => break res,
            DecayStepOutcome::PendingEnergy {
                steps_encoded,
                energy,
            } => {
                // Borrow `sim` while `energy` readback is still in flight on GPU!
                assert_eq!(sim.current_step(), tracker.steps_run() + steps_encoded);
                let (e_v, e_i) = energy.await.unwrap();
                if let Some(res) = tracker.observe_energy(steps_encoded, e_v, e_i).unwrap() {
                    break res;
                }
            }
        }
    };

    assert_eq!(got.steps_run, expected.steps_run);
    assert_eq!(got.converged, expected.converged);
    assert!((got.peak_energy - expected.peak_energy).abs() <= 1e-5 * expected.peak_energy.abs() + 1e-6);
    assert!((got.final_decay_db - expected.final_decay_db).abs() <= 1e-4);
}

#[pollster::test]
async fn edge_current_probes_match_cpu_ampere_curl_and_discrete_stokes_port_loop() {
    use ec_fdtd_3d::probes::MicrostripPortSpec;

    // Also verifies `kernel_sample_edge_current_probe.wgsl` fits WebGPU's 8-storage-buffer limit.
    let ctx = get_test_context_with_limits(wgpu::Limits::default()).await;
    assert_eq!(ctx.device.limits().max_storage_buffers_per_shader_stage, 8);

    let setup = build_compact_differential(ctx.device.clone());
    let mut sim = Simulation::new_baked(ctx, setup);

    // Register point EdgeCurrent probes along all 3 axes (X, Y, Z) plus Mean/MaxAbs/SumSquares.
    let pt = Vector3::new(11u32, 10, 8);
    let id_ex = sim
        .add_probe(ProbeSpec::point("edge_ix_pt", FieldComponent::EdgeCurrent(Axis3D::X), pt))
        .unwrap();
    let id_ey = sim
        .add_probe(ProbeSpec::point("edge_iy_pt", FieldComponent::EdgeCurrent(Axis3D::Y), pt))
        .unwrap();
    let id_ez = sim
        .add_probe(ProbeSpec::point("edge_iz_pt", FieldComponent::EdgeCurrent(Axis3D::Z), pt))
        .unwrap();
    let id_box_max = sim
        .add_probe(ProbeSpec::box_probe(
            "edge_ix_max",
            FieldComponent::EdgeCurrent(Axis3D::X),
            Vector3::new(10, 8, 7),
            Vector3::new(3, 4, 4),
            ProbeReduction::MaxAbs,
        ))
        .unwrap();

    // Register the 2-probe Microstrip PortProbe (V + EdgeCurrent(X) cross-section) alongside an
    // explicit 4-strip magnetic-current Ampere ring to cross-check Discrete Stokes' Theorem.
    let port_spec = MicrostripPortSpec::new("port1", 12, 9..11, 6..9, 10);
    let port = sim.add_microstrip_port(&port_spec).unwrap();

    let j0 = port_spec.trace_y_range.start.saturating_sub(port_spec.loop_margin_y).max(1);
    let j1 = (port_spec.trace_y_range.end + port_spec.loop_margin_y).min(sim.setup().size.y - 1);
    let k0 = port_spec.sub_z_range.end;
    let k1 = (port_spec.trace_z_end + port_spec.loop_margin_z).min(sim.setup().size.z - 1);
    let ix_start = (port_spec.x_index - 1) as u32;
    let y_span = (j1 - j0 + 1) as u32;
    let z_span = (k1 - k0 + 1) as u32;
    let id_iy_top = sim
        .add_probe(ProbeSpec::box_probe(
            "ring:Iy_top",
            FieldComponent::Current(Axis3D::Y),
            Vector3::new(ix_start, j0 as u32, k1 as u32),
            Vector3::new(2, y_span, 1),
            ProbeReduction::Sum,
        ))
        .unwrap();
    let id_iy_bot = sim
        .add_probe(ProbeSpec::box_probe(
            "ring:Iy_bot",
            FieldComponent::Current(Axis3D::Y),
            Vector3::new(ix_start, j0 as u32, (k0 - 1) as u32),
            Vector3::new(2, y_span, 1),
            ProbeReduction::Sum,
        ))
        .unwrap();
    let id_iz_right = sim
        .add_probe(ProbeSpec::box_probe(
            "ring:Iz_right",
            FieldComponent::Current(Axis3D::Z),
            Vector3::new(ix_start, j1 as u32, k0 as u32),
            Vector3::new(2, 1, z_span),
            ProbeReduction::Sum,
        ))
        .unwrap();
    let id_iz_left = sim
        .add_probe(ProbeSpec::box_probe(
            "ring:Iz_left",
            FieldComponent::Current(Axis3D::Z),
            Vector3::new(ix_start, (j0 - 1) as u32, k0 as u32),
            Vector3::new(2, 1, z_span),
            ProbeReduction::Sum,
        ))
        .unwrap();

    // Drive differential sources for 20 steps and record every step.
    let steps = 20usize;
    let mut wf = Array2::<f32>::zeros((2, steps));
    for t in 0..steps {
        let g = (-((t as f32 - 6.0) / 2.5).powi(2)).exp();
        wf[[0, t]] = g;
        wf[[1, t]] = -g;
    }
    sim.run_with_waveforms(&wf, 10, Some(1)).unwrap();

    let probes = sim.read_probes().await;
    assert_eq!(probes.nrows(), steps);

    // 1. Discrete Stokes' Theorem: PortProbe's 0.5 * sum(EdgeCurrent(X)) == 4-strip Ampere ring!
    let (_v_port, i_port_edge) = port.extract_vi(&probes);
    let mut peak_i = 0.0f64;
    for t in 0..steps {
        let i_edge_avg = i_port_edge[t];
        let i_ring = -((probes[[t, id_iy_top]] as f64)
            - (probes[[t, id_iy_bot]] as f64)
            - (probes[[t, id_iz_right]] as f64)
            + (probes[[t, id_iz_left]] as f64))
            * 0.5;
        peak_i = peak_i.max(i_ring.abs());
        let diff = (i_edge_avg - i_ring).abs();
        assert!(
            diff <= 1e-5 * i_ring.abs().max(1.0) + 1e-6,
            "Step {t}: PortProbe EdgeCurrent ({i_edge_avg:.6e}) diverged from 4-strip Ampere ring ({i_ring:.6e}), diff={diff:.3e}"
        );
    }
    assert!(peak_i > 1e-4, "expected nonzero port current, got peak_i={peak_i:.3e}");

    // 2. Exact single-edge curl verification against full 3D Ix, Iy, Iz on the final step.
    let ix = sim.read_field(FieldComponent::Current(Axis3D::X)).await.unwrap();
    let iy = sim.read_field(FieldComponent::Current(Axis3D::Y)).await.unwrap();
    let iz = sim.read_field(FieldComponent::Current(Axis3D::Z)).await.unwrap();
    let (i, j, k) = (pt.x as usize, pt.y as usize, pt.z as usize);

    let cpu_ex = (iz[[k, j, i]] - iz[[k, j - 1, i]]) - (iy[[k, j, i]] - iy[[k - 1, j, i]]);
    let cpu_ey = (ix[[k, j, i]] - ix[[k - 1, j, i]]) - (iz[[k, j, i]] - iz[[k, j, i - 1]]);
    let cpu_ez = (iy[[k, j, i]] - iy[[k, j, i - 1]]) - (ix[[k, j, i]] - ix[[k, j - 1, i]]);

    let last = steps - 1;
    assert!(
        (probes[[last, id_ex]] - cpu_ex).abs() <= 1e-6,
        "EdgeCurrent(X) mismatch: gpu={}, cpu={cpu_ex}",
        probes[[last, id_ex]]
    );
    assert!(
        (probes[[last, id_ey]] - cpu_ey).abs() <= 1e-6,
        "EdgeCurrent(Y) mismatch: gpu={}, cpu={cpu_ey}",
        probes[[last, id_ey]]
    );
    assert!(
        (probes[[last, id_ez]] - cpu_ez).abs() <= 1e-6,
        "EdgeCurrent(Z) mismatch: gpu={}, cpu={cpu_ez}",
        probes[[last, id_ez]]
    );

    // 3. Verify box MaxAbs reduction on EdgeCurrent(X).
    let mut cpu_max = 0.0f32;
    for bk in 7..11 {
        for bj in 8..12 {
            for bi in 10..13 {
                let v = (iz[[bk, bj, bi]] - iz[[bk, bj - 1, bi]])
                    - (iy[[bk, bj, bi]] - iy[[bk - 1, bj, bi]]);
                cpu_max = cpu_max.max(v.abs());
            }
        }
    }
    assert!(
        (probes[[last, id_box_max]] - cpu_max).abs() <= 1e-6,
        "EdgeCurrent(X) MaxAbs mismatch: gpu={}, cpu={cpu_max}",
        probes[[last, id_box_max]]
    );
}
