//! Regression tests verifying CPML absorption on a single-ended FR-4 microstrip transmission line
//! oriented along each Cartesian axis (`X`, `Y`, `Z`) for both DC-coupled Gaussian and zero-DC
//! bipolar excitation pulses.

use cgmath::Vector3;
use ec_fdtd_3d::{
    FR4_EPSILON_R, FieldVector, PecSheet, Setup, SourceSpec, VectorProbeSpec, cpml::PmlConfig,
};
use gpu_common::{GpuContext, primitives::Axis3D, tests::get_test_context};
use ndarray::s;

struct AxisLineRun {
    peak_int_v: f64,
    peak_int_i: f64,
    final_int_v_db: f64,
    final_int_i_db: f64,
    late_max_int_v_db: f64,
    final_all_v_db: f64,
    all_finite: bool,
}

async fn run_line_along_axis(
    ctx: &GpuContext,
    axis: Axis3D,
    bipolar: bool,
    total_steps: usize,
) -> AxisLineRun {
    let (size, gnd_sheet, trace_sheet, sub_box, src_off, src_sz, src_dir) = match axis {
        Axis3D::X => (
            Vector3::new(64, 36, 28),
            PecSheet::xy(11, 0..64, 0..36),
            PecSheet::xy(15, 0..64, 16..20),
            s![11..15, .., ..],
            Vector3::new(32u32, 16, 11),
            Vector3::new(1u32, 5, 4),
            Axis3D::Z,
        ),
        Axis3D::Y => (
            Vector3::new(36, 64, 28),
            PecSheet::xy(11, 0..36, 0..64),
            PecSheet::xy(15, 16..20, 0..64),
            s![11..15, .., ..],
            Vector3::new(16u32, 32, 11),
            Vector3::new(5u32, 1, 4),
            Axis3D::Z,
        ),
        Axis3D::Z => (
            Vector3::new(28, 36, 64),
            PecSheet::yz(11, 0..36, 0..64),
            PecSheet::yz(15, 16..20, 0..64),
            s![.., .., 11..15],
            Vector3::new(11u32, 16, 32),
            Vector3::new(4u32, 5, 1),
            Axis3D::X,
        ),
    };

    let mut pml = PmlConfig::uniform(8);
    pml.epsilon_r_eff = 0.5 * (FR4_EPSILON_R + 1.0);

    let mut setup = Setup::uniform(size, Vector3::new(0.2e-3, 0.2e-3, 0.2e-3)).unwrap();
    setup.pml = pml;
    setup.epsilon_r.slice_mut(sub_box).fill(FR4_EPSILON_R);
    setup.add_pec_sheet(gnd_sheet).unwrap();
    setup.add_pec_sheet(trace_sheet).unwrap();

    let stream = ctx.stream(Some("cpml_axis"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = setup.bake_simulation(stream).unwrap();

    let src = sim
        .add_source(SourceSpec::new("line_src", src_off, src_sz, src_dir, 0.0))
        .unwrap();

    let fd = sim.field_data();
    let int_v = sim
        .add_vector_probe(
            VectorProbeSpec::interior_energy("int_v", FieldVector::Voltage, &fd).with_batch_size(64),
        )
        .unwrap();
    let int_i = sim
        .add_vector_probe(
            VectorProbeSpec::interior_energy("int_i", FieldVector::Current, &fd).with_batch_size(64),
        )
        .unwrap();
    let all_v = sim
        .add_vector_probe(
            VectorProbeSpec::domain_energy("all_v", FieldVector::Voltage, &fd).with_batch_size(64),
        )
        .unwrap();

    let sample_handles = [
        &int_v.x, &int_v.y, &int_v.z, &int_i.x, &int_i.y, &int_i.z, &all_v.x, &all_v.y, &all_v.z,
    ];

    let stride = 10usize;
    for step in 0..total_steps {
        let val = if step > 180 {
            0.0
        } else {
            let arg = (step as f32 - 90.0) / 18.0;
            if bipolar {
                -arg * (-0.5 * arg * arg).exp()
            } else {
                (-0.5 * arg * arg).exp()
            }
        };
        sim.update_source(src, val).unwrap();
        sim.step();
        if (step + 1) % stride == 0 {
            let _ = sim.sample_probes(&sample_handles).unwrap();
        }
    }
    let _ = sim.flush_probes(&sample_handles).unwrap();

    let hv = int_v.read_history().await.unwrap();
    let hi = int_i.read_history().await.unwrap();
    let ha = all_v.read_history().await.unwrap();
    let n = hv.len();
    assert_eq!(n, total_steps / stride);

    let sum_vec = |v: Vector3<f32>| (v.x as f64) + (v.y as f64) + (v.z as f64);
    let all_finite = hv.iter().chain(hi.iter()).chain(ha.iter()).all(|s| {
        s.value.x.is_finite() && s.value.y.is_finite() && s.value.z.is_finite()
    });

    let mut peak_int_v = 1e-30f64;
    let mut peak_int_i = 1e-30f64;
    let mut peak_all_v = 1e-30f64;
    for r in 0..n {
        peak_int_v = peak_int_v.max(sum_vec(hv[r].value));
        peak_int_i = peak_int_i.max(sum_vec(hi[r].value));
        peak_all_v = peak_all_v.max(sum_vec(ha[r].value));
    }

    let late_start = n / 2;
    let mut late_max_int_v = 1e-30f64;
    for sample in &hv[late_start..n] {
        late_max_int_v = late_max_int_v.max(sum_vec(sample.value));
    }

    let end = n - 1;
    let to_db = |val: f64, pk: f64| 10.0 * (val.max(1e-30) / pk).log10();

    AxisLineRun {
        peak_int_v,
        peak_int_i,
        final_int_v_db: to_db(sum_vec(hv[end].value), peak_int_v),
        final_int_i_db: to_db(sum_vec(hi[end].value), peak_int_i),
        late_max_int_v_db: to_db(late_max_int_v, peak_int_v),
        final_all_v_db: to_db(sum_vec(ha[end].value), peak_all_v),
        all_finite,
    }
}

#[pollster::test]
async fn single_ended_transmission_line_cpml_decays_along_x_y_and_z() {
    let ctx = get_test_context().await;
    let total_steps = 2000usize;

    for (pulse_name, bipolar, min_int_decay_db, min_late_max_db, min_all_decay_db) in [
        ("gaussian_dc", false, -55.0, -45.0, -40.0),
        ("bipolar_zero_dc", true, -85.0, -70.0, -75.0),
    ] {
        let mut results = Vec::new();
        for axis in Axis3D::ALL {
            let res = run_line_along_axis(&ctx, axis, bipolar, total_steps).await;
            assert!(res.all_finite, "{pulse_name} axis {axis:?}: non-finite values");
            assert!(
                res.final_int_v_db < min_int_decay_db,
                "{pulse_name} axis {axis:?}: final interior E decay {:.1} dB >= {min_int_decay_db:.1} dB",
                res.final_int_v_db
            );
            assert!(
                res.final_int_i_db < min_int_decay_db,
                "{pulse_name} axis {axis:?}: final interior H decay {:.1} dB >= {min_int_decay_db:.1} dB",
                res.final_int_i_db
            );
            assert!(
                res.late_max_int_v_db < min_late_max_db,
                "{pulse_name} axis {axis:?}: CPML rebounded (late max {:.1} dB >= {min_late_max_db:.1} dB)",
                res.late_max_int_v_db
            );
            assert!(
                res.final_all_v_db < min_all_decay_db,
                "{pulse_name} axis {axis:?}: residual energy in CPML ({:.1} dB >= {min_all_decay_db:.1} dB)",
                res.final_all_v_db
            );
            results.push((axis, res));
        }

        let ref_res = &results[0].1;
        for &(_axis, ref res) in &results[1..] {
            let peak_rel_diff =
                (res.peak_int_v - ref_res.peak_int_v).abs() / ref_res.peak_int_v.max(1e-30);
            assert!(peak_rel_diff < 1e-4);
            let peak_i_rel_diff =
                (res.peak_int_i - ref_res.peak_int_i).abs() / ref_res.peak_int_i.max(1e-30);
            assert!(peak_i_rel_diff < 1e-4);
            let decay_diff_db = (res.final_int_v_db - ref_res.final_int_v_db).abs();
            assert!(decay_diff_db < 0.5);
        }
    }
}
