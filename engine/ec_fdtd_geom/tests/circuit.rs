//! Equivalent-circuit readback: R, C, and L read back from a baked simulation match the bake
//! formulas on every element, PEC sheets short their edges, and lumped ports have their value.

use std::collections::BTreeSet;

use cgmath::Vector3;
use ec_fdtd_3d::{DiscreteScene, MAX_INDUCTANCE};
use ec_fdtd_geom::{
    CircuitArrays, CircuitQuantity, CompileConfig, CompiledScene, LoweredFeature, OPEN_RESISTANCE,
    PendingCircuit, format_circuit_value,
};
use em_geom::{
    Coord, Extent, FaceSpec, GeometryScene, Locus, Material, MeshConfig, Port, Primitive, Side,
};
use gpu_common::primitives::{Axis3D, HasAxis3D};

const MM: f64 = 1e-3;
const EPS0: f64 = 8.854_187_8e-12;
const MU0: f64 = 1.256_637_1e-6;

fn compiled_microstrip() -> (CompiledScene, em_geom::PortHandle) {
    let mut scene = GeometryScene::new();
    let fr4 = scene.add_material(Material::fr4()).unwrap();
    let pec = scene.add_material(Material::pec()).unwrap();
    let ground = scene.add(
        Primitive::sheet_xy(0.0, (0.0, 12.0 * MM), (0.0, 8.0 * MM)),
        pec,
    );
    scene.add(
        Primitive::cuboid([0.0, 0.0, 0.0], [12.0 * MM, 8.0 * MM, 1.6 * MM]),
        fr4,
    );
    let trace = scene.add(
        Primitive::sheet_xy(1.6 * MM, (2.0 * MM, 10.0 * MM), (3.2 * MM, 4.8 * MM)),
        pec,
    );
    let port = scene.add_feature(Port::new(
        "p1",
        Locus::new(
            Extent::At(Coord::face(trace, Side::Neg)),
            Extent::Op(trace),
            Extent::Between(
                Coord::face(ground, Side::Pos),
                Coord::face(trace, Side::Neg),
            ),
        ),
        Axis3D::Z,
        50.0,
    ));
    let mut mesh = MeshConfig::for_max_frequency(10e9);
    mesh.grid.padding = FaceSpec::uniform(2.0 * MM);
    mesh.policy.pml_cells = FaceSpec::uniform(3);
    let c = CompiledScene::compile(&scene, &mesh, &CompileConfig::default()).unwrap();
    (c, port)
}

/// Cell value with the bake's out-of-range rule.
fn cell(a: &ndarray::Array3<f32>, i: isize, j: isize, k: isize, outside: f64) -> f64 {
    let (nz, ny, nx) = a.dim();
    if i < 0 || j < 0 || k < 0 || i >= nx as isize || j >= ny as isize || k >= nz as isize {
        return outside;
    }
    a[[k as usize, j as usize, i as usize]] as f64
}

/// Spacing with the bake's clamped index.
fn d(setup: &DiscreteScene, axis: Axis3D, i: isize) -> f64 {
    let s = setup.grid_spacing.get_axis(axis);
    s[i.clamp(0, s.len() as isize - 1) as usize] as f64
}

/// `(R, C)` of the edge along `axis` at `(i, j, k)` by the bake formulas (no overrides).
fn reference_rc(setup: &DiscreteScene, axis: Axis3D, idx: Vector3<usize>) -> (f64, f64) {
    let (u, v) = axis.curl_axes();
    let p = idx.map(|x| x as isize);
    let len = d(setup, axis, *p.get_axis(axis));
    let (mut eps_a, mut sig_a) = (0.0, 0.0);
    for du in [-1isize, 0] {
        for dv in [-1isize, 0] {
            let mut q = p;
            *q.get_axis_mut(u) += du;
            *q.get_axis_mut(v) += dv;
            let area = d(setup, u, *q.get_axis(u)) * d(setup, v, *q.get_axis(v)) * 0.25;
            eps_a += cell(&setup.epsilon_r, q.x, q.y, q.z, 0.0) * area;
            sig_a += cell(&setup.sigma_k, q.x, q.y, q.z, 0.0) * area;
        }
    }
    let r = (len / sig_a).min(OPEN_RESISTANCE as f64);
    (r, eps_a * EPS0 / len)
}

/// `L` of the face normal to `axis` at `(i, j, k)` by the bake formula.
fn reference_l(setup: &DiscreteScene, axis: Axis3D, idx: Vector3<usize>) -> f64 {
    let (u, v) = axis.curl_axes();
    let p = idx.map(|x| x as isize);
    let area = d(setup, u, *p.get_axis(u)) * d(setup, v, *p.get_axis(v));
    let mut q = p;
    *q.get_axis_mut(axis) -= 1;
    let n = *p.get_axis(axis);
    let mu = |c: Vector3<isize>| cell(&setup.mu_r, c.x, c.y, c.z, 1e14);
    let l = 2.0 * area / (d(setup, axis, n) / mu(p) + d(setup, axis, n - 1) / mu(q)) * MU0;
    l.min(MAX_INDUCTANCE as f64)
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / a.abs().max(b.abs()).max(1e-300)
}

fn read(c: &CompiledScene) -> CircuitArrays {
    pollster::block_on(async {
        let ctx = gpu_common::tests::get_test_context().await;
        let sim = c
            .setup
            .bake_simulation(ctx.stream(Some("circuit_readback")))
            .unwrap();
        PendingCircuit::start(&sim).unwrap().wait().await.unwrap()
    })
}

#[test]
fn readback_matches_bake_formulas_and_overrides() {
    let (c, port) = compiled_microstrip();
    let setup = &c.setup;
    let circuit = read(&c);
    assert_eq!(circuit.size, setup.size);

    // Edges the overrides touch: PEC sheet edges and the port's lumped edges.
    let mut pec_edges: BTreeSet<(u8, [usize; 3])> = BTreeSet::new();
    for sheet in &setup.pec_sheets {
        let (u, v) = em_geom::sheet_tangential_axes(sheet.normal);
        for (along, across) in [(u, v), (v, u)] {
            let (ar, cr) = if along == u {
                (sheet.u_range.clone(), sheet.v_range.clone())
            } else {
                (sheet.v_range.clone(), sheet.u_range.clone())
            };
            for a in ar {
                for b in cr.start..=cr.end {
                    let mut idx = Vector3::new(0, 0, 0);
                    *idx.get_axis_mut(sheet.normal) = sheet.plane_index;
                    *idx.get_axis_mut(along) = a;
                    *idx.get_axis_mut(across) = b;
                    pec_edges.insert((along as u8, [idx.x, idx.y, idx.z]));
                }
            }
        }
    }
    let LoweredFeature::Port { edges, .. } = &c.port(port).unwrap().lowered else {
        panic!("port did not lower to a port");
    };
    let mut port_edges = BTreeSet::new();
    for k in 0..edges.size.z {
        for j in 0..edges.size.y {
            for i in 0..edges.size.x {
                let o = edges.offset;
                port_edges.insert([o.x + i, o.y + j, o.z + k]);
            }
        }
    }

    let (mut checked_r, mut checked_c, mut checked_l) = (0, 0, 0);
    for axis in Axis3D::ALL {
        let cap = circuit.array(CircuitQuantity::Capacitance, axis);
        let res = circuit.array(CircuitQuantity::Resistance, axis);
        for ((k, j, i), &got_c) in cap.indexed_iter() {
            let idx = Vector3::new(i, j, k);
            let (r_ref, c_ref) = reference_rc(setup, axis, idx);
            assert!(
                rel(got_c as f64, c_ref) < 1e-4,
                "C{axis:?}{idx:?}: {got_c} vs {c_ref}"
            );
            checked_c += 1;
            let got_r = res[[k, j, i]];
            if pec_edges.contains(&(axis as u8, [i, j, k])) {
                assert_eq!(got_r, 0.0, "PEC edge {axis:?}{idx:?} must be shorted");
            } else if axis == Axis3D::Z && port_edges.contains(&[i, j, k]) {
                // Checked as a whole below.
            } else {
                assert!(
                    rel(got_r as f64, r_ref) < 1e-4,
                    "R{axis:?}{idx:?}: {got_r} vs {r_ref}"
                );
                checked_r += 1;
            }
        }
        for ((k, j, i), &got_l) in circuit
            .array(CircuitQuantity::Inductance, axis)
            .indexed_iter()
        {
            let idx = Vector3::new(i, j, k);
            let l_ref = reference_l(setup, axis, idx);
            assert!(
                rel(got_l as f64, l_ref) < 1e-4,
                "L{axis:?}{idx:?}: {got_l} vs {l_ref}"
            );
            checked_l += 1;
        }
    }
    assert!(checked_r > 1000 && checked_c > 1000 && checked_l > 1000);
    assert!(!pec_edges.is_empty());

    // The port: identical edges, n_parallel columns of n_series in series, totalling 50 Ω.
    let n_series = edges.size.z;
    let n_parallel = port_edges.len() / n_series;
    let rs: Vec<f32> = port_edges
        .iter()
        .map(|&[i, j, k]| {
            circuit
                .value(
                    CircuitQuantity::Resistance,
                    Axis3D::Z,
                    Vector3::new(i, j, k),
                )
                .unwrap()
        })
        .collect();
    assert!(
        rs.iter().all(|&r| rel(r as f64, rs[0] as f64) < 1e-5),
        "{rs:?}"
    );
    let total = rs[0] as f64 * n_series as f64 / n_parallel as f64;
    assert!(rel(total, 50.0) < 1e-4, "port total {total} Ω");
}

#[test]
fn cell_and_slice_views_index_the_arrays() {
    let (c, _) = compiled_microstrip();
    let circuit = read(&c);
    let s = circuit.size;
    let cell = Vector3::new(s.x / 2, s.y / 2, s.z / 2);

    let cc = circuit.cell(cell);
    assert_eq!(cc.edges.len(), 12);
    assert_eq!(cc.faces.len(), 6);
    for e in &cc.edges {
        assert_eq!(
            e.capacitance,
            circuit.value(CircuitQuantity::Capacitance, e.axis, e.index)
        );
        assert!(e.resistance.is_some() && e.inductance.is_none());
        // Edges along `a` start at the cell's index on `a`.
        assert_eq!(e.index.get_axis(e.axis), cell.get_axis(e.axis));
    }
    for f in &cc.faces {
        assert!(f.inductance.is_some() && f.capacitance.is_none());
    }

    // A z-normal slice of Cx: rows along y (ny + 1 nodes), columns along x (nx cells).
    let sl = circuit.slice(CircuitQuantity::Capacitance, Axis3D::X, Axis3D::Z, cell.z);
    assert_eq!(sl.values.dim(), (s.y + 1, s.x));
    assert_eq!((sl.row_axis, sl.col_axis), (Axis3D::Y, Axis3D::X));
    assert_eq!(
        Some(sl.values[[cell.y, cell.x]]),
        circuit.value(
            CircuitQuantity::Capacitance,
            Axis3D::X,
            Vector3::new(cell.x, cell.y, cell.z)
        )
    );
    // Out-of-range planes clamp to the last one.
    let last = circuit.slice(
        CircuitQuantity::Inductance,
        Axis3D::Y,
        Axis3D::Y,
        usize::MAX,
    );
    assert_eq!(last.plane, s.y);
}

#[test]
fn circuit_values_format_with_si_prefixes() {
    let r = CircuitQuantity::Resistance;
    assert_eq!(format_circuit_value(r, OPEN_RESISTANCE), "open");
    assert_eq!(format_circuit_value(r, 0.0), "short (PEC)");
    assert_eq!(format_circuit_value(r, 1250.0), "1.250 kΩ");
    assert_eq!(
        format_circuit_value(CircuitQuantity::Capacitance, 3.2e-15),
        "3.200 fF"
    );
    assert_eq!(
        format_circuit_value(CircuitQuantity::Inductance, 1.5e-10),
        "150.000 pH"
    );
}
