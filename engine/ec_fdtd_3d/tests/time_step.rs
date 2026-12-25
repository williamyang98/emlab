//! The timestep is as long as the cells and the lumped coils allow, and not longer: a run with it stays stable, and one
//! with a slightly longer one doesn't.

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, FieldComponent, LumpedElement, ProbeSpec, SourceSpec, cpml::PmlConfig};
use gpu_common::{GpuContext, primitives::Axis3D, tests::get_test_context};
use ndarray::Array1;

const C0: f64 = 299_792_458.0;
const CELL_M: f32 = 1e-3;
const ONE_EDGE: Vector3<u32> = Vector3 { x: 1, y: 1, z: 1 };

fn cube(cells: usize) -> DiscreteScene {
    DiscreteScene::uniform(Vector3::new(cells, cells, cells), Vector3::new(CELL_M, CELL_M, CELL_M)).unwrap()
}

/// How many times larger the voltages in the middle are at the end than in the first steps, after a jolt that starts
/// every wave the cells can have.
async fn growth(ctx: &GpuContext, scene: &DiscreteScene, steps: usize) -> f32 {
    let stream = ctx.stream(Some("time_step"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = scene.bake_simulation(stream).unwrap();
    let middle = scene.size.map(|cells| cells as u32 / 2);
    let source = sim.add_source(SourceSpec::new("jolt", middle, ONE_EDGE, Axis3D::Z, 0.0)).unwrap();
    let probes = Axis3D::ALL.map(|axis| {
        let spec = ProbeSpec::point(axis.label(), FieldComponent::Voltage(axis), middle).with_batch_size(64);
        sim.add_probe(spec).unwrap()
    });
    for step in 0..steps {
        // Down again after a step, so that no charge is left
        sim.update_source(source, [1.0, -1.0].get(step).copied().unwrap_or(0.0)).unwrap();
        sim.step();
        for probe in &probes {
            drop(sim.sample_probe(probe).unwrap());
        }
    }
    drop(sim.flush_probes(&probes.each_ref()).unwrap());
    let mut largest = [0.0f32; 2];
    for probe in &probes {
        let history = probe.read_history().await.unwrap();
        for (k, sample) in history.iter().enumerate() {
            // One that isn't finite is as large as it gets
            let size = if sample.value.is_finite() { sample.value.abs() } else { f32::INFINITY };
            let part = if k < 20 { 0 } else { 1 };
            if k < 20 || k >= steps - 200 {
                largest[part] = largest[part].max(size);
            }
        }
    }
    largest[1] / largest[0]
}

#[test]
fn it_is_the_limit_of_the_smallest_cells() {
    let scene = cube(4);
    let limit = f64::from(CELL_M) / (C0 * 3f64.sqrt());
    assert!((scene.dt / (0.98 * limit) - 1.0).abs() < 1e-6);

    let mut uneven = cube(4);
    let cells = |smallest: f32| Array1::from_vec(vec![1e-3, smallest, 1e-3, 1e-3]);
    uneven.set_spacing(cells(5e-4), cells(1e-3), cells(1e-4)).unwrap();
    let limit = 1.0 / (C0 * (5e-4f64.powi(-2) + 1e-3f64.powi(-2) + 1e-4f64.powi(-2)).sqrt());
    assert!((uneven.dt / (0.98 * limit) - 1.0).abs() < 1e-6);
}

#[test]
fn a_coil_makes_it_shorter_unless_it_has_a_capacitor() {
    let at = Vector3::new(2, 2, 2);
    let cells_alone = cube(4).dt;
    let with = |elements: &[LumpedElement]| {
        let mut scene = cube(4);
        for element in elements {
            scene.add_lumped_element(element.clone()).unwrap();
        }
        assert!((scene.dt / scene.calculate_minimum_timestep() - 1.0).abs() < 1e-12);
        scene.dt
    };
    let coil = LumpedElement::inductor(Axis3D::Z, at, ONE_EDGE, 1e-10);
    // The edge has the capacitance of a cube of 1 mm
    let stiffness = 1.0 / (4.0 * 1e-10 * 8.854_187_8e-12 * 1e-3);
    let expected = 0.98 / ((0.98 / cells_alone).powi(2) + stiffness).sqrt();
    assert!((with(std::slice::from_ref(&coil)) / expected - 1.0).abs() < 1e-5);
    assert!(expected < 0.75 * cells_alone);

    let both = LumpedElement::parallel_rlc(Axis3D::Z, at, ONE_EDGE, None, Some(1e-12), Some(1e-10));
    assert!(with(&[both]) > 0.95 * cells_alone);
    assert_eq!(with(&[LumpedElement::resistor(Axis3D::Z, at, ONE_EDGE, 50.0)]), cells_alone);

    // One that was set shorter by hand stays
    let mut scene = cube(4);
    scene.dt = 1e-15;
    scene.add_lumped_element(coil).unwrap();
    assert_eq!(scene.dt, 1e-15);
}

#[pollster::test]
async fn gpu_waves_stay_as_large_as_they_are_below_the_limit_and_grow_above_it() {
    let ctx = get_test_context().await;
    let mut scene = cube(20);
    let stable = growth(&ctx, &scene, 6000).await;
    assert!(stable < 3.0, "{stable}");
    scene.dt *= 1.03 / 0.98;
    let unstable = growth(&ctx, &scene, 1000).await;
    assert!(unstable > 1e6, "{unstable}");
}

#[pollster::test]
async fn gpu_uneven_cells_materials_and_the_absorber_are_stable() {
    let ctx = get_test_context().await;
    let mut scene = cube(24);
    let cells = |fine: std::ops::Range<usize>, smallest: f32| {
        Array1::from_shape_fn(24, |i| if fine.contains(&i) { smallest } else { CELL_M })
    };
    scene.set_spacing(cells(8..14, 5e-4), cells(10..16, 7e-4), cells(11..13, 1e-4)).unwrap();
    scene.epsilon_r.slice_mut(ndarray::s![..12, .., ..]).fill(4.4);
    scene.mu_r.slice_mut(ndarray::s![.., 12.., ..]).fill(2.0);
    scene.sigma_k.slice_mut(ndarray::s![.., .., ..8]).fill(0.05);
    scene.add_lumped_element(LumpedElement::resistor(Axis3D::Z, Vector3::new(9, 12, 11), ONE_EDGE, 50.0)).unwrap();
    scene.add_lumped_element(LumpedElement::pec(Axis3D::X, Vector3::new(4, 4, 13), Vector3::new(8, 12, 1))).unwrap();
    for pml in [PmlConfig::disabled(), PmlConfig::uniform(6)] {
        scene.pml = pml;
        let growth = growth(&ctx, &scene, 6000).await;
        assert!(growth < 3.0, "{growth}");
    }
}

#[pollster::test]
async fn gpu_a_small_coil_is_stable_only_with_its_shorter_step() {
    let ctx = get_test_context().await;
    let mut scene = cube(12);
    let cells_alone = scene.dt;
    scene.add_lumped_element(LumpedElement::inductor(Axis3D::Z, Vector3::new(6, 6, 6), ONE_EDGE, 1e-10)).unwrap();
    let stable = growth(&ctx, &scene, 6000).await;
    assert!(stable < 3.0, "{stable}");
    scene.dt = cells_alone;
    let unstable = growth(&ctx, &scene, 1000).await;
    assert!(unstable > 1e6, "{unstable}");
}
