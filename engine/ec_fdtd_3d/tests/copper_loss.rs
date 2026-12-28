//! Copper with a surface impedance: that it is stable, takes energy and nothing else, and forgets its currents. How much it
//! loses is compared with exact answers in the `coax_line` cases of `ec_fdtd_scenarios`.

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FieldTarget, Material, Mesher, ReadSpec, Shape, SourceHandle, SourceSpec,
    cpml::PmlConfig, scene::Profile2d, simulation::Simulation,
};
use gpu_common::{GpuContext, primitives::Axis3D, tests::get_test_context};
use rf_math::CopperSurface;

const MM: f64 = 1e-3;
const ONE_EDGE: Vector3<u32> = Vector3 { x: 1, y: 1, z: 1 };
const COPPER: CopperSurface = CopperSurface { conductivity_s_m: 5.8e7, roughness_m: 0.0 };
/// It loses 1000 times more, and its skin is still thinner than the cells at the frequencies that they carry.
const POOR: CopperSurface = CopperSurface { conductivity_s_m: 58.0, roughness_m: 0.0 };

/// A box, a round rod, a slanted bar and a sheet, half of them in a dielectric with loss.
fn all_kinds(surface: Option<CopperSurface>) -> DiscreteScene {
    let mut scene = ContinuousScene::new();
    scene.copper_surface = surface;
    let fr4 = Material::fr4().with_loss_tangent(0.02);
    scene.add(fr4, Shape::cuboid([0.0; 3], [8.0 * MM, 8.0 * MM, 4.0 * MM]));
    scene.add(Material::pec(), Shape::cuboid([1.0 * MM, 1.0 * MM, 2.0 * MM], [3.0 * MM, 2.5 * MM, 6.0 * MM]));
    scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [5.2 * MM, 4.1 * MM, 4.0 * MM], 1.3 * MM, 5.0 * MM));
    let vertices = vec![[1.1 * MM, 4.2 * MM], [2.9 * MM, 4.2 * MM], [2.4 * MM, 5.4 * MM], [1.6 * MM, 5.4 * MM]];
    let profile = Profile2d::Polygon { vertices };
    scene.add(Material::pec(), Shape::Extruded2d { axis: Axis3D::X, range: (0.0, 8.0 * MM), profile });
    scene.add(Material::pec(), Shape::sheet_xy(1.0 * MM, (0.0, 8.0 * MM), (0.0, 8.0 * MM)));
    Mesher::new(10e9).resolution(0.5 * MM).padding(2.0 * MM).pml(4).mesh(&scene).unwrap().0
}

async fn largest_voltage(sim: &Simulation) -> f32 {
    let mut largest = 0.0f32;
    for axis in Axis3D::ALL {
        let voltages = sim.read_data(ReadSpec::full(FieldTarget::Voltage(axis))).unwrap().await.unwrap();
        largest = voltages.iter().fold(largest, |max, v| max.max(if v.is_finite() { v.abs() } else { f32::INFINITY }));
    }
    largest
}

fn start(ctx: &GpuContext, scene: &DiscreteScene) -> (Simulation, SourceHandle) {
    let stream = ctx.stream(Some("copper_loss"));
    stream.set_auto_flush_threshold(Some(64));
    let mut sim = scene.bake_simulation(stream).unwrap();
    let at = scene.size.map(|cells| cells as u32 / 2);
    let source = sim.add_source(SourceSpec::new("jolt", at, ONE_EDGE, Axis3D::Z, 0.0)).unwrap();
    (sim, source)
}

/// A jolt has all frequencies that the cells can carry.
fn jolt(sim: &mut Simulation, source: SourceHandle, steps: usize) {
    for step in 0..steps {
        sim.update_source(source, [1.0, -1.0].get(step).copied().unwrap_or(0.0)).unwrap();
        sim.step();
    }
}

#[pollster::test]
async fn gpu_it_is_stable_with_the_time_step_of_the_cells() {
    let ctx = get_test_context().await;
    let without = all_kinds(None);
    for surface in [COPPER, CopperSurface { roughness_m: 20e-6, ..COPPER }, POOR] {
        let mut scene = all_kinds(Some(surface));
        assert_eq!(scene.dt, without.dt);
        for pml in [scene.pml.clone(), PmlConfig::disabled()] {
            let has_walls = pml == PmlConfig::disabled();
            scene.pml = pml;
            let (mut sim, source) = start(&ctx, &scene);
            jolt(&mut sim, source, 12);
            let early = largest_voltage(&sim).await;
            jolt_free(&mut sim, 5000);
            let late = largest_voltage(&sim).await;
            assert!(early > 0.0 && late < early, "{early} to {late} with {surface:?}, walls: {has_walls}");
        }
    }
}

fn jolt_free(sim: &mut Simulation, steps: usize) {
    for _ in 0..steps {
        sim.step();
    }
}

#[pollster::test]
async fn gpu_waves_in_a_box_fade_faster_the_poorer_the_copper() {
    let ctx = get_test_context().await;
    let mut left = Vec::new();
    for surface in [None, Some(COPPER), Some(POOR)] {
        let mut scene = all_kinds(surface);
        scene.pml = PmlConfig::disabled();
        scene.loss_tangent.fill(0.0);
        let (mut sim, source) = start(&ctx, &scene);
        jolt(&mut sim, source, 6000);
        left.push(largest_voltage(&sim).await);
    }
    assert!(left[0] > left[1] && left[1] > 2.0 * left[2], "{left:?}");
}

#[pollster::test]
async fn gpu_a_reset_forgets_the_currents() {
    let ctx = get_test_context().await;
    let (mut sim, source) = start(&ctx, &all_kinds(Some(POOR)));
    jolt(&mut sim, source, 200);
    let first = largest_voltage(&sim).await;
    sim.reset_fields();
    jolt(&mut sim, source, 200);
    assert_eq!(first, largest_voltage(&sim).await);
}

#[test]
fn a_surface_that_makes_no_sense_is_refused() {
    for bad in [
        CopperSurface { conductivity_s_m: 0.0, ..COPPER },
        CopperSurface { conductivity_s_m: f64::NAN, ..COPPER },
        CopperSurface { roughness_m: -1e-6, ..COPPER },
        CopperSurface { roughness_m: 1e-3, ..COPPER },
    ] {
        let mut scene = all_kinds(None);
        scene.copper_surface = Some(bad);
        assert!(scene.validate().is_err(), "{bad:?}");
    }
}
