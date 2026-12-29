//! The absorbing boundary only has memory for the layers at the ends of each axis. These tests compare it with the same
//! update on the CPU, which has memory for every cell.

use cgmath::Vector3;
use ec_fdtd_3d::{
    DiscreteScene, FieldTarget, ReadSpec, Simulation, WriteSpec,
    cpml::{CpmlCoefficients, PmlConfig, PmlFaceThickness, bake_cpml_axis},
};
use gpu_common::{
    primitives::{Axis3D, HasAxis3D},
    tests::get_test_context,
};
use ndarray::{Array1, Array3, Ix3};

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

/// Arrays are `[z, y, x]`.
fn dimension(axis: Axis3D) -> usize {
    match axis {
        Axis3D::X => 2,
        Axis3D::Y => 1,
        Axis3D::Z => 0,
    }
}

fn moved(mut index: [usize; 3], axis: Axis3D, by: isize) -> [usize; 3] {
    let i = &mut index[dimension(axis)];
    *i = i.checked_add_signed(by).unwrap();
    index
}

/// `(1 / kappa) d + psi` along one axis, where `psi` is what the boundary remembers for this value.
fn stretched(c: CpmlCoefficients, psi: &mut f32, d: f32) -> f32 {
    *psi = c.b * *psi + c.a * d;
    d * c.inv_kappa + *psi
}

struct Reference {
    alpha: Fields,
    beta: Fields,
    phi: Fields,
    at_edges: Vector3<Vec<CpmlCoefficients>>,
    at_faces: Vector3<Vec<CpmlCoefficients>>,
    voltage: Fields,
    current: Fields,
    /// Of every edge and face, along the two axes across it.
    psi_v: Vector3<[Array3<f32>; 2]>,
    psi_i: Vector3<[Array3<f32>; 2]>,
}

impl Reference {
    async fn new(scene: &DiscreteScene, sim: &Simulation, voltage: Fields, current: Fields) -> Self {
        let coefficients = Vector3::from_axes(|axis| {
            let lines = scene.grid_lines.get_axis(axis).to_vec();
            let n = lines.len() - 1;
            let mut at_edges = vec![CpmlCoefficients::IDENTITY; n + 1];
            let mut at_faces = vec![CpmlCoefficients::IDENTITY; n];
            let thickness = *scene.pml.thickness.get_axis(axis);
            bake_cpml_axis(&lines, thickness, scene.dt as f32, &scene.pml, &mut at_edges, &mut at_faces).unwrap();
            (at_edges, at_faces)
        });
        let zeros = |like: &Fields| {
            Vector3::from_axes(|axis| [(); 2].map(|()| Array3::zeros(like.get_axis(axis).raw_dim())))
        };
        Self {
            alpha: read(sim, FieldTarget::Alpha).await,
            beta: read(sim, FieldTarget::Beta).await,
            phi: read(sim, FieldTarget::Phi).await,
            at_edges: Vector3::from_axes(|axis| coefficients.get_axis(axis).0.clone()),
            at_faces: Vector3::from_axes(|axis| coefficients.get_axis(axis).1.clone()),
            psi_v: zeros(&voltage),
            psi_i: zeros(&current),
            voltage,
            current,
        }
    }

    fn step(&mut self) {
        for axis in Axis3D::ALL {
            let (next, prev) = axis.curl_axes();
            let (a, b) = (self.current.get_axis(prev), self.current.get_axis(next));
            let [psi_next, psi_prev] = self.psi_v.get_axis_mut(axis);
            for ((k, j, i), v) in self.voltage.get_axis_mut(axis).indexed_iter_mut() {
                let at = [k, j, i];
                let (n, p) = (at[dimension(next)], at[dimension(prev)]);
                let at_next = self.at_edges.get_axis(next);
                let at_prev = self.at_edges.get_axis(prev);
                // The outside of a grid with a boundary is copper
                if n == 0 || n + 1 == at_next.len() || p == 0 || p + 1 == at_prev.len() {
                    *v = 0.0;
                    continue;
                }
                let sum = stretched(at_next[n], &mut psi_next[at], a[at] - a[moved(at, next, -1)])
                    + stretched(at_prev[p], &mut psi_prev[at], b[moved(at, prev, -1)] - b[at]);
                *v = -self.alpha.get_axis(axis)[at] * sum + self.beta.get_axis(axis)[at] * *v;
            }
        }
        for axis in Axis3D::ALL {
            let (next, prev) = axis.curl_axes();
            let (a, b) = (self.voltage.get_axis(prev), self.voltage.get_axis(next));
            let [psi_next, psi_prev] = self.psi_i.get_axis_mut(axis);
            for ((k, j, i), current) in self.current.get_axis_mut(axis).indexed_iter_mut() {
                let at = [k, j, i];
                let c_next = self.at_faces.get_axis(next)[at[dimension(next)]];
                let c_prev = self.at_faces.get_axis(prev)[at[dimension(prev)]];
                let sum = stretched(c_next, &mut psi_next[at], a[moved(at, next, 1)] - a[at])
                    + stretched(c_prev, &mut psi_prev[at], b[at] - b[moved(at, prev, 1)]);
                *current += self.phi.get_axis(axis)[at] * sum;
            }
        }
    }
}

/// Uneven cells, two materials, and random fields everywhere, also inside the boundary.
async fn compare(thickness: Vector3<[usize; 2]>, loss_tangent: f32) {
    let ctx = get_test_context().await;
    let size = Vector3::new(37, 14, 11);
    let mut scene = DiscreteScene::new(size);
    let widths = |n: usize| Array1::from_shape_fn(n, |i| 1e-3 * (1.0 + 0.05 * (i % 4) as f32));
    scene.set_spacing(widths(size.x), widths(size.y), widths(size.z)).unwrap();
    scene.epsilon_r.slice_mut(ndarray::s![4..7, .., 9..]).fill(4.0);
    scene.loss_tangent.slice_mut(ndarray::s![4..7, .., 9..]).fill(loss_tangent);
    scene.pml = PmlConfig { kappa_max: 3.0, ..PmlConfig::disabled() };
    scene.pml.thickness = thickness.map(|[neg, pos]| PmlFaceThickness { neg, pos });

    let mut sim = scene.bake_simulation(ctx.stream(Some("cpml_memory"))).unwrap();
    let mut seed = 1u32;
    let mut random = |sim: &mut Simulation, target: FieldTarget, scale: f32| {
        let shape = sim.field_data().target_shape(target);
        let values = Array3::from_shape_simple_fn([shape.z, shape.y, shape.x], || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            scale * ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0)
        });
        sim.write_data(&values, WriteSpec::full(target)).unwrap();
        values
    };
    let voltage = Vector3::from_axes(|axis| random(&mut sim, FieldTarget::Voltage(axis), 1.0));
    let current = Vector3::from_axes(|axis| random(&mut sim, FieldTarget::Current(axis), 1.0 / 377.0));
    // The boundary has to forget these steps
    sim.step();
    sim.reset_fields();
    for axis in Axis3D::ALL {
        sim.write_data(voltage.get_axis(axis), WriteSpec::full(FieldTarget::Voltage(axis))).unwrap();
        sim.write_data(current.get_axis(axis), WriteSpec::full(FieldTarget::Current(axis))).unwrap();
    }
    let mut reference = Reference::new(&scene, &sim, voltage, current).await;

    for _ in 0..60 {
        sim.step();
        reference.step();
    }
    for (name, got, expected) in [
        ("voltage", read(&sim, FieldTarget::Voltage).await, &reference.voltage),
        ("current", read(&sim, FieldTarget::Current).await, &reference.current),
    ] {
        for axis in Axis3D::ALL {
            let (got, expected) = (got.get_axis(axis), expected.get_axis(axis));
            let largest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let error = got.iter().zip(expected).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(largest > 0.0 && error < 1e-5 * largest, "{name} along {axis:?}: {error:e} of {largest:e}");
        }
    }
}

#[pollster::test]
async fn gpu_a_boundary_of_another_thickness_on_every_side_is_as_on_the_cpu() {
    compare(Vector3::new([5, 9], [3, 2], [1, 4]), 0.0).await;
}

#[pollster::test]
async fn gpu_a_boundary_on_some_sides_only_is_as_on_the_cpu() {
    compare(Vector3::new([0, 0], [0, 6], [0, 0]), 0.0).await;
    compare(Vector3::new([4, 0], [0, 0], [0, 3]), 0.0).await;
}

/// Where the boundary meets itself, every cell is in it.
#[pollster::test]
async fn gpu_a_boundary_that_fills_the_grid_is_as_on_the_cpu() {
    compare(Vector3::new([20, 17], [7, 7], [5, 6]), 0.0).await;
}

/// Dielectrics with loss have another shader. The loss is too small to change the fields.
#[pollster::test]
async fn gpu_the_boundary_of_a_grid_with_loss_is_as_on_the_cpu() {
    compare(Vector3::new([5, 9], [3, 2], [1, 4]), 1e-9).await;
}
