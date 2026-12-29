//! The current update calculates `phi = dt / L` of most faces, and only has it stored for a few. These tests compare it with
//! the inductance of every face, and with what a step does.

use cgmath::Vector3;
use ec_fdtd_3d::{
    ContinuousScene, DiscreteScene, FieldTarget, Material, Mesher, ReadSpec, Shape, Simulation, WriteSpec, cpml::PmlConfig,
};
use gpu_common::{
    primitives::{Axis3D, HasAxis3D},
    tests::get_test_context,
};
use ndarray::{Array1, Array3, Ix3, s};
use rf_math::CopperSurface;

const MM: f64 = 1e-3;
const COPPER: CopperSurface = CopperSurface { conductivity_s_m: 5.8e7, roughness_m: 0.0 };

type Fields = Vector3<Array3<f32>>;

async fn read(sim: &Simulation, target: impl Fn(Axis3D) -> FieldTarget) -> Fields {
    let mut arrays = Vec::new();
    for axis in Axis3D::ALL {
        let values = sim.read_data(ReadSpec::full(target(axis))).unwrap().await.unwrap();
        arrays.push(values.into_dimensionality::<Ix3>().unwrap());
    }
    let [x, y, z] = arrays.try_into().unwrap();
    Vector3 { x, y, z }
}

fn faces(sim: &Simulation) -> usize {
    let shapes = Axis3D::ALL.map(|axis| sim.field_data().target_shape(FieldTarget::Current(axis)));
    shapes.iter().map(|shape| shape.x * shape.y * shape.z).sum()
}

/// Uneven cells of air, without a boundary.
fn air() -> DiscreteScene {
    let size = Vector3::new(37, 14, 11);
    let mut scene = DiscreteScene::new(size);
    let widths = |n: usize, by: f32| Array1::from_shape_fn(n, |i| 1e-3 * (1.0 + by * (i % 4) as f32));
    scene.set_spacing(widths(size.x, 0.1), widths(size.y, 0.3), widths(size.z, 0.2)).unwrap();
    scene
}

/// A round rod across all cells and a box.
fn round_copper(surface: Option<CopperSurface>) -> DiscreteScene {
    let mut scene = ContinuousScene::new();
    scene.copper_surface = surface;
    scene.add(Material::pec(), Shape::cylinder(Axis3D::Z, [5.2 * MM, 4.1 * MM, 4.0 * MM], 1.3 * MM, 5.0 * MM));
    scene.add(Material::pec(), Shape::cuboid([1.0 * MM, 1.0 * MM, 2.0 * MM], [3.0 * MM, 2.5 * MM, 6.0 * MM]));
    let (mut scene, _) = Mesher::new(10e9).resolution(0.5 * MM).padding(2.0 * MM).pml(0).mesh(&scene).unwrap();
    scene.pml = PmlConfig::disabled();
    scene
}

/// `phi` against the inductance, and the currents of one step against `phi`. Any fields of before are lost.
async fn check(sim: &mut Simulation) {
    let phi = read(sim, FieldTarget::Phi).await;
    let inductance = read(sim, FieldTarget::Inductance).await;
    for axis in Axis3D::ALL {
        for ((at, &phi), &inductance) in phi.get_axis(axis).indexed_iter().zip(inductance.get_axis(axis)) {
            let expected = sim.dt() as f32 / inductance;
            assert!((phi / expected - 1.0).abs() < 2e-6, "{axis:?} {at:?}: {phi:e} instead of {expected:e}");
        }
    }

    sim.reset_fields();
    let mut seed = 1u32;
    for axis in Axis3D::ALL {
        let shape = sim.field_data().target_shape(FieldTarget::Voltage(axis));
        let values = Array3::from_shape_simple_fn([shape.z, shape.y, shape.x], || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
        });
        sim.write_data(&values, WriteSpec::full(FieldTarget::Voltage(axis))).unwrap();
    }
    sim.step();
    let voltage = read(sim, FieldTarget::Voltage).await;
    let current = read(sim, FieldTarget::Current).await;
    for axis in Axis3D::ALL {
        let (next, prev) = axis.curl_axes();
        let above = |at: [usize; 3], along: Axis3D| {
            let mut at = at;
            at[2 - along as usize] += 1;
            at
        };
        let (a, b) = (voltage.get_axis(prev), voltage.get_axis(next));
        for ((k, j, i), &current) in current.get_axis(axis).indexed_iter() {
            let at = [k, j, i];
            let around = (a[above(at, next)] - a[at]) - (b[above(at, prev)] - b[at]);
            let phi = phi.get_axis(axis)[at];
            assert!((current - phi * around).abs() < 2e-6 * phi, "{axis:?} {at:?}: {current:e}, phi {phi:e}");
        }
    }
}

#[pollster::test]
async fn gpu_nothing_is_stored_for_cells_of_air_and_dielectric() {
    let ctx = get_test_context().await;
    let mut scene = air();
    scene.epsilon_r.slice_mut(s![4..7, .., 9..]).fill(4.0);
    let mut sim = scene.bake_simulation(ctx.stream(Some("air"))).unwrap();
    check(&mut sim).await;
    assert!(!sim.field_data().phi.has_stored());
}

#[pollster::test]
async fn gpu_only_the_faces_near_round_or_lossy_copper_are_stored() {
    let ctx = get_test_context().await;
    let mut counts = Vec::new();
    for surface in [None, Some(COPPER)] {
        let mut sim = round_copper(surface).bake_simulation(ctx.stream(Some("copper"))).unwrap();
        check(&mut sim).await;
        let stored = sim.field_data().phi.stored_count();
        assert!(stored > 0 && stored < faces(&sim) / 5, "{stored} of {}", faces(&sim));
        counts.push(stored);
    }
    // Those beside the flat sides too
    assert!(counts[1] > counts[0], "{counts:?}");
}

#[pollster::test]
async fn gpu_magnetic_cells_are_stored() {
    let ctx = get_test_context().await;
    // Up to the outside of the grid, and through round copper
    let mut in_air = air();
    in_air.mu_r.slice_mut(s![4.., 2..9, ..20]).fill(3.0);
    in_air.mu_r[[0, 0, 36]] = 50.0;
    let mut in_copper = round_copper(Some(COPPER));
    let half = in_copper.size.z / 2;
    in_copper.mu_r.slice_mut(s![..half, .., ..]).fill(2.0);
    let mut everywhere = air();
    everywhere.mu_r.fill(1e12);
    for (scene, is_everywhere) in [(in_air, false), (in_copper, false), (everywhere, true)] {
        let mut sim = scene.bake_simulation(ctx.stream(Some("magnetic"))).unwrap();
        check(&mut sim).await;
        let stored = sim.field_data().phi.stored_count();
        assert!(stored > 0 && (stored == faces(&sim)) == is_everywhere, "{stored} of {}", faces(&sim));
    }
}

#[pollster::test]
async fn gpu_a_changed_inductance_counts_from_the_next_step() {
    let ctx = get_test_context().await;
    for scene in [air(), round_copper(None)] {
        let mut sim = scene.bake_simulation(ctx.stream(Some("changed"))).unwrap();
        // Whoever has the fields already sees the change too
        let before = sim.field_data();
        check(&mut sim).await;
        for (axis, offset, size) in [
            (Axis3D::X, Vector3::new(3, 4, 5), Vector3::new(2, 3, 4)),
            (Axis3D::Z, Vector3::new(0, 0, 0), Vector3::new(9, 2, 1)),
            // Again, and past the first box
            (Axis3D::X, Vector3::new(2, 5, 5), Vector3::new(6, 1, 2)),
        ] {
            let mut henries = 1e-9f32;
            let values = Array3::from_shape_simple_fn([size.z, size.y, size.x], || {
                henries += 0.1e-9;
                henries
            });
            sim.write_data(&values, WriteSpec::subvolume(FieldTarget::Inductance(axis), offset, size)).unwrap();
            check(&mut sim).await;
        }
        assert_eq!(before.phi.stored_count(), sim.field_data().phi.stored_count());
    }
}
