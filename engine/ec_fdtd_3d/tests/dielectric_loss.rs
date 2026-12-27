//! Dielectrics with a loss tangent: what is refused, that they are stable, and that they don't conduct. How much they
//! lose is compared with exact answers in the `metal_box` and `coax_line` cases of `ec_fdtd_scenarios`.

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FieldTarget, LumpedElement, Material, MeshGrid, Mesher, PecSheet, ReadSpec, Shape,
    SourceHandle, SourceSpec, WriteSpec,
    cpml::PmlConfig,
    mesher::FaceSpec,
    simulation::Simulation,
};
use gpu_common::{GpuContext, primitives::Axis3D, tests::get_test_context};
use ndarray::{Array3, ArrayD, s};
use rf_math::{LOSS_SHAPE_AT_INFINITY, LOSS_TERMS};

const CELL_M: f32 = 1e-3;
const ONE_EDGE: Vector3<u32> = Vector3 { x: 1, y: 1, z: 1 };

fn cube(cells: usize) -> DiscreteScene {
    DiscreteScene::uniform(Vector3::new(cells, cells, cells), Vector3::new(CELL_M, CELL_M, CELL_M)).unwrap()
}

async fn read(sim: &Simulation, target: FieldTarget) -> ArrayD<f32> {
    sim.read_data(ReadSpec::full(target)).unwrap().await.unwrap()
}

#[test]
fn a_loss_that_needs_a_shorter_time_step_is_refused() {
    let fr4 = |tan| Material::fr4().with_loss_tangent(tan);
    for ok in [0.0, 0.02, 0.46] {
        fr4(ok).validate().unwrap();
    }
    for bad in [-0.01, 0.48, f32::NAN, f32::INFINITY] {
        assert!(fr4(bad).validate().is_err(), "{bad}");
    }
    assert!(Material::air().with_loss_tangent(0.001).validate().is_err());

    let mut scene = cube(4);
    scene.loss_tangent[[1, 1, 1]] = 0.02;
    assert!(scene.has_loss() && scene.validate().is_err(), "air can't have loss");
    scene.epsilon_r[[1, 1, 1]] = 4.4;
    scene.validate().unwrap();
}

#[test]
fn a_cell_with_two_materials_has_the_loss_of_both_parts() {
    let mm = 1e-3;
    let mut scene = ContinuousScene::new();
    let half = |z: f64| Shape::cuboid([0.0, 0.0, z], [4.0 * mm, 4.0 * mm, z + 2.5 * mm]);
    scene.add(Material::fr4().with_loss_tangent(0.02), half(0.0));
    scene.add(Material::dielectric("Low loss", 3.0, 0.0, 1.0, [0.5; 4]).with_loss_tangent(0.004), half(2.5 * mm));
    let cell = Vector3::new(mm, mm, mm);
    let (origin, size) = (Vector3::new(0.0, 0.0, 0.0), Vector3::new(4, 4, 5));
    let grid = MeshGrid::uniform(origin, cell, size, FaceSpec::uniform(0)).unwrap();
    let (d, _) = Mesher::new(10e9).subcell_samples(4).mesh_onto(&scene, grid).unwrap();
    let at = |k: usize| (d.epsilon_r[[k, 1, 1]], d.loss_tangent[[k, 1, 1]]);
    assert_eq!(at(0), (4.4, 0.02));
    assert_eq!(at(4), (3.0, 0.004));
    let (epsilon_r, loss_tangent) = at(2);
    assert!((epsilon_r - 3.7).abs() < 1e-5, "{epsilon_r}");
    // The mean of the losses, not of the loss tangents
    assert!((loss_tangent * epsilon_r - 0.5 * (4.4 * 0.02 + 3.0 * 0.004)).abs() < 1e-6, "{loss_tangent}");
}

/// How many times larger the voltages in the middle are at the end than in the first steps, after a jolt.
async fn growth(ctx: &GpuContext, scene: &DiscreteScene, steps: usize) -> f32 {
    let stream = ctx.stream(Some("loss_growth"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = scene.bake_simulation(stream).unwrap();
    let middle = scene.size.map(|cells| cells as u32 / 2);
    let source = sim.add_source(SourceSpec::new("jolt", middle, ONE_EDGE, Axis3D::Z, 0.0)).unwrap();
    let mut largest = [0.0f32; 2];
    for step in 0..steps {
        sim.update_source(source, [1.0, -1.0].get(step).copied().unwrap_or(0.0)).unwrap();
        sim.step();
        let part = if step < 20 { 0 } else { 1 };
        if step == 10 || step + 1 == steps {
            for axis in Axis3D::ALL {
                for v in read(&sim, FieldTarget::Voltage(axis)).await {
                    largest[part] = largest[part].max(if v.is_finite() { v.abs() } else { f32::INFINITY });
                }
            }
        }
    }
    largest[1] / largest[0]
}

#[pollster::test]
async fn gpu_it_is_stable_with_the_time_step_of_the_cells() {
    let ctx = get_test_context().await;
    let mut scene = cube(20);
    scene.epsilon_r.slice_mut(s![..10, .., ..]).fill(4.4);
    // Close to the most that is allowed
    scene.loss_tangent.slice_mut(s![..10, .., ..]).fill(0.46);
    for pml in [PmlConfig::disabled(), PmlConfig::uniform(5)] {
        scene.pml = pml;
        let growth = growth(&ctx, &scene, 4000).await;
        assert!(growth < 1.0, "{growth}");
    }
}

/// Two sheets with a source of 50 ohms and a load of 100 ohms between them, all inside the material, and how large the
/// voltage of a constant current is in the end.
async fn end_voltage(ctx: &GpuContext, change: impl Fn(&mut DiscreteScene)) -> f32 {
    let mut scene = DiscreteScene::uniform(Vector3::new(16, 8, 4), Vector3::new(CELL_M, CELL_M, CELL_M)).unwrap();
    scene.epsilon_r.fill(4.4);
    change(&mut scene);
    for plane in [1, 3] {
        scene.add_pec_sheet(PecSheet { normal: Axis3D::Z, plane_index: plane, u_range: 2..14, v_range: 2..6 }).unwrap();
    }
    let across = Vector3::new(1, 1, 2);
    let (near, far) = (Vector3::new(4, 4, 1), Vector3::new(12, 4, 1));
    scene.add_lumped_element(LumpedElement::resistor(Axis3D::Z, near, across, 50.0)).unwrap();
    scene.add_lumped_element(LumpedElement::resistor(Axis3D::Z, far, across, 100.0)).unwrap();
    let stream = ctx.stream(Some("loss_end_voltage"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = scene.bake_simulation(stream).unwrap();
    let source = sim.add_source(SourceSpec::new("source", near, across, Axis3D::Z, 1.0)).unwrap();
    // It starts gently, over 3 ns, so that the box around it doesn't ring. The slower charges take 0.1 ns.
    for step in 0..4000 {
        let part = (step as f32 / 1500.0).min(1.0);
        sim.update_source(source, 0.5 - 0.5 * (std::f32::consts::PI * part).cos()).unwrap();
        sim.step();
    }
    let v = read(&sim, FieldTarget::Voltage(Axis3D::Z)).await;
    v[[1, 4, 12]] + v[[2, 4, 12]]
}

#[pollster::test]
async fn gpu_a_loss_tangent_does_not_conduct_and_a_source_may_be_inside() {
    let ctx = get_test_context().await;
    let without = end_voltage(&ctx, |_| {}).await;
    assert!((without.abs() / (100.0 / 3.0) - 1.0).abs() < 2e-3, "{without}");
    let with_loss = end_voltage(&ctx, |scene| scene.loss_tangent.fill(0.05)).await;
    assert!((with_loss / without - 1.0).abs() < 1e-3, "{with_loss} with loss, {without} without");
    // A conductivity with as much loss at 10 GHz does
    let conductive = end_voltage(&ctx, |scene| scene.sigma_k.fill(0.12)).await;
    assert!(conductive / without < 0.9, "{conductive}");
}

/// A block of copper, half of it in a dielectric, and a round one that cuts cells.
fn a_bit_of_everything() -> DiscreteScene {
    let mm = 1e-3;
    let mut scene = ContinuousScene::new();
    scene.add(Material::fr4(), Shape::cuboid([0.0; 3], [8.0 * mm, 8.0 * mm, 4.0 * mm]));
    scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [4.2 * mm, 4.1 * mm, 4.0 * mm], 1.3 * mm, 5.0 * mm));
    let (d, _) = Mesher::new(10e9).resolution(0.5 * mm).cut_copper(true).padding(2.0 * mm).pml(4).mesh(&scene).unwrap();
    d
}

async fn fields_after(ctx: &GpuContext, scene: &DiscreteScene, steps: usize) -> (Simulation, Vec<Vec<u32>>) {
    let mut sim = scene.bake_simulation(ctx.stream(Some("loss_fields"))).unwrap();
    let at = scene.size.map(|cells| cells as u32 / 3);
    let source = sim.add_source(SourceSpec::new("jolt", at, ONE_EDGE, Axis3D::Z, 0.0)).unwrap();
    let fields = run(&mut sim, source, steps).await;
    (sim, fields)
}

async fn run(sim: &mut Simulation, source: SourceHandle, steps: usize) -> Vec<Vec<u32>> {
    for step in 0..steps {
        sim.update_source(source, (0.2 * step as f32).sin()).unwrap();
        sim.step();
    }
    let mut fields = Vec::new();
    for axis in Axis3D::ALL {
        for target in [FieldTarget::Voltage(axis), FieldTarget::Current(axis)] {
            fields.push(read(sim, target).await.iter().map(|v| v.to_bits()).collect());
        }
    }
    fields
}

#[pollster::test]
async fn gpu_hardly_any_loss_gives_the_fields_without_it() {
    let ctx = get_test_context().await;
    let mut scene = a_bit_of_everything();
    assert!(!scene.has_loss());
    let (_, without) = fields_after(&ctx, &scene, 200).await;
    // This runs the other shader
    scene.loss_tangent.assign(&scene.epsilon_r.mapv(|er| if er > 4.0 { 1e-12 } else { 0.0 }));
    assert!(scene.has_loss());
    let (_, with) = fields_after(&ctx, &scene, 200).await;
    for (a, b) in without.iter().zip(&with) {
        let largest = a.iter().map(|&v| f32::from_bits(v).abs()).fold(0.0, f32::max);
        assert!(largest > 0.0);
        for (&a, &b) in a.iter().zip(b) {
            let (a, b) = (f32::from_bits(a), f32::from_bits(b));
            assert!((a - b).abs() < 1e-5 * largest, "{a} and {b} of {largest}");
        }
    }
}

#[pollster::test]
async fn gpu_a_reset_forgets_the_charges() {
    let ctx = get_test_context().await;
    let mut scene = a_bit_of_everything();
    scene.loss_tangent.assign(&scene.epsilon_r.mapv(|er| if er > 4.0 { 0.1 } else { 0.0 }));
    let mut sim = scene.bake_simulation(ctx.stream(Some("loss_reset"))).unwrap();
    let at = scene.size.map(|cells| cells as u32 / 3);
    let source = sim.add_source(SourceSpec::new("jolt", at, ONE_EDGE, Axis3D::Z, 0.0)).unwrap();
    let first = run(&mut sim, source, 100).await;
    sim.reset_fields();
    let again = run(&mut sim, source, 100).await;
    assert!(first == again);
}

#[pollster::test]
async fn gpu_an_edge_has_the_capacitance_of_one_step() {
    let ctx = get_test_context().await;
    let mut scene = cube(6);
    scene.epsilon_r.fill(4.4);
    let axis = Axis3D::Z;
    let capacitance = async |scene: &DiscreteScene| -> (Simulation, Array3<f32>) {
        let sim = scene.bake_simulation(ctx.stream(Some("loss_capacitance"))).unwrap();
        let read = read(&sim, FieldTarget::Capacitance(axis)).await;
        (sim, read.into_dimensionality().unwrap())
    };
    let (_, without) = capacitance(&scene).await;
    scene.loss_tangent.fill(0.1);
    let (mut sim, with) = capacitance(&scene).await;
    // The charges that follow within a step: @equation(7.3.3)
    let follow: f64 = LOSS_TERMS.iter().map(|term| term.weight * scene.dt / (2.0 * term.delay_s() + scene.dt)).sum();
    let expected = 1.0 + 0.1 * (LOSS_SHAPE_AT_INFINITY + follow);
    let ratio = f64::from(with[[3, 3, 3]] / without[[3, 3, 3]]);
    assert!((ratio - expected).abs() < 1e-6, "{ratio}, {expected}");

    // Written back, it gives the same update
    let before = read(&sim, FieldTarget::Alpha(axis)).await;
    sim.write_data(&with, WriteSpec::full(FieldTarget::Capacitance(axis))).unwrap();
    assert_eq!(before, read(&sim, FieldTarget::Alpha(axis)).await);
}
