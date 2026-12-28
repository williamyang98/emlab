//! What copper with loss adds to the grid. Current flows in a skin far thinner than a cell, so the copper stays as it is,
//! and its surface gets an impedance: a resistance that rises with the root of the frequency, and an inductance. In the
//! circuit of the grid, it is in series with each face beside the copper. For each of those faces there are a few
//! currents that follow that of the face with a delay.
//!
//! The surface is [`rf_math::copper`], and the update is derived in `web_app/docs/derivations/3d_ec_fdtd.md`.

use std::{
    collections::{BTreeMap, HashMap},
    f64::consts::{FRAC_PI_2, FRAC_PI_6},
};

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    GpuStream,
    memory::TrackedDevice as _,
    primitives::{Axis3D, HasAxis3D},
};
use ndarray::Array1;
use rf_math::{CopperSurface, SKIN_TERMS, SkinCircuit};

use crate::{
    cut_copper::{CutCopper, between, flatten, unflatten},
    shaders::{kernel_apply_cut_faces::FaceChange, kernel_apply_edge_overrides::EdgeOverride},
};

type At = Vector3<usize>;

/// A face beside copper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CopperFace {
    pub face_idx: u32,
    /// How many squares of the surface its current flows through, one after the other.
    pub squares: f64,
}

/// [`CopperFace`] for the GPU, with the index into the currents of all axes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub(crate) struct FaceInStep {
    current_idx: u32,
    squares: f32,
}

/// The numbers of the update that are the same for every face.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct SkinTerms {
    /// `2 b`: the part of its lag that the delayed current catches up in a step.
    catch_up: [f32; SKIN_TERMS],
    /// `1 - b`.
    rest: [f32; SKIN_TERMS],
    /// `H` (ohms).
    resistance: [f32; SKIN_TERMS],
    count: u32,
    _pad: [u32; 3],
}

impl SkinTerms {
    /// @equation(8.3.1), @equation(8.3.2)
    fn new(circuit: &SkinCircuit, dt: f64, count: u32) -> Self {
        let b = shares(circuit, dt);
        let resistance = std::array::from_fn(|p| {
            let term = circuit.terms[p];
            (2.0 * term.resistance_ohms * term.delay_s * b[p] / dt) as f32
        });
        Self {
            catch_up: b.map(|b| (2.0 * b) as f32),
            rest: b.map(|b| (1.0 - b) as f32),
            resistance,
            count,
            _pad: [0; 3],
        }
    }
}

/// `b` of each term: how much of a change of the current it follows within the step.
fn shares(circuit: &SkinCircuit, dt: f64) -> [f64; SKIN_TERMS] {
    circuit.terms.map(|term| dt / (2.0 * term.delay_s + dt))
}

/// What a square of the surface adds to the inductance of a face within a step (H).
///
/// @equation(8.3.3)
fn inductance_within_step(circuit: &SkinCircuit, dt: f64) -> f64 {
    let terms = circuit.terms.iter().zip(shares(circuit, dt));
    circuit.inductance_h + terms.map(|(term, b)| term.resistance_ohms * term.delay_s * b).sum::<f64>()
}

/// The part of a [`Grid`](crate::grid::Grid) that only copper with loss needs.
#[derive(Clone)]
pub struct CopperLoss {
    faces: Vector3<Vec<CopperFace>>,
    inductance_per_square: f64,
    count: u32,
    pub(crate) faces_in_step: wgpu::Buffer,
    /// `Q` of each face, for every term (A).
    pub(crate) delayed_current: wgpu::Buffer,
    pub(crate) terms: wgpu::Buffer,
}

impl CopperLoss {
    /// `offsets` is where the currents of each axis start. `None` if there are no faces beside copper.
    pub(crate) fn new(
        stream: &GpuStream,
        surface: &CopperSurface,
        dt: f64,
        faces: Vector3<Vec<CopperFace>>,
        offsets: Vector3<u32>,
    ) -> Option<Self> {
        gpu_common::profile_scope!("CopperLoss::new");
        let circuit = surface.circuit();
        let in_step: Vec<FaceInStep> = Axis3D::ALL
            .iter()
            .flat_map(|axis| {
                let offset = *offsets.get_axis(*axis);
                faces.get_axis(*axis).iter().map(move |face| FaceInStep {
                    current_idx: offset + face.face_idx,
                    squares: face.squares as f32,
                })
            })
            .collect();
        if in_step.is_empty() {
            return None;
        }
        let count = in_step.len() as u32;
        let buffer = |label, size: usize, usage| {
            stream.device().tracked_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as wgpu::BufferAddress,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let filled = |label, bytes: &[u8], usage| {
            let buffer = buffer(label, bytes.len(), usage);
            stream.queue().write_buffer(&buffer, 0, bytes);
            buffer
        };
        let terms = SkinTerms::new(&circuit, dt, count);
        let state_bytes = in_step.len() * std::mem::size_of::<[f32; SKIN_TERMS]>();
        Some(Self {
            faces,
            inductance_per_square: inductance_within_step(&circuit, dt),
            count,
            faces_in_step: filled("copper_faces", bytemuck::cast_slice(&in_step), wgpu::BufferUsages::STORAGE),
            delayed_current: buffer("delayed_current", state_bytes, wgpu::BufferUsages::STORAGE),
            terms: filled("skin_terms:uniform", bytemuck::bytes_of(&terms), wgpu::BufferUsages::UNIFORM),
        })
    }

    pub(crate) fn count(&self) -> u32 {
        self.count
    }
}

/// How the inductance of the faces near copper differs from that of whole faces, in the order of their index.
pub(crate) fn changed_faces(cuts: &CutCopper, loss: Option<&CopperLoss>) -> Vector3<Vec<FaceChange>> {
    Vector3::from_axes(|axis| {
        let of_cut = cuts.faces.get_axis(axis).iter().map(|cut| FaceChange {
            face_idx: cut.face_idx,
            free: cut.free,
            added_inductance: 0.0,
        });
        let Some(loss) = loss else { return of_cut.collect() };
        let mut changes: BTreeMap<u32, FaceChange> = of_cut.map(|change| (change.face_idx, change)).collect();
        for face in loss.faces.get_axis(axis) {
            let whole = FaceChange { face_idx: face.face_idx, free: 1.0, added_inductance: 0.0 };
            changes.entry(face.face_idx).or_insert(whole).added_inductance =
                (face.squares * loss.inductance_per_square) as f32;
        }
        changes.into_values().collect()
    })
}

/// How the loss at a corner is made up for.
///
/// At a corner of copper the current is crowded, and so close to the corner that no cell can show it. What the faces
/// there are short of only depends on the angle of the corner and its place in its cell, as the field near every corner
/// has the same shape. `turn` is by how much the surface turns there (radians), and `reach` how far the corner is from
/// the grid point inside it along both axes, in cells. The formula is fitted to corners of 45° to 150° with their exact
/// field.
///
/// Round copper also turns a little from edge to edge, but has no corner there. So turns below 30° don't count, and only
/// those above 60° do in full.
fn corner_factor(turn: f64, reach: [f64; 2]) -> f64 {
    let is_corner = ((turn - FRAC_PI_6) / FRAC_PI_6).clamp(0.0, 1.0);
    let (far, near) = (reach[0].max(reach[1]), reach[0].min(reach[1]));
    let missing = (1.0 - far.powf(1.6) - 0.45 * near * (1.0 - far)).max(0.0);
    1.0 + is_corner * (turn / FRAC_PI_2).powf(1.2) * missing
}

/// The most that a slanted surface counts (1 / cos). It is that of the sides of etched copper, at 70°. Where a surface is
/// almost along an edge, the few edges that it cuts would count for many, and the coarse field there isn't exact enough.
const MAX_SLANT: f64 = 3.0;

/// The copper of a scene, as the edges that are in it.
struct Surface<'a> {
    size: At,
    spacing: &'a Vector3<Array1<f32>>,
    /// Of each edge that isn't whole.
    free: Vector3<HashMap<u32, f64>>,
    normals: Vector3<HashMap<u32, Vector3<f64>>>,
    /// Whether each corner of the grid is in copper.
    nodes: Vec<bool>,
}

fn moved(mut at: At, axis: Axis3D, by: usize) -> At {
    *at.get_axis_mut(axis) += by;
    at
}

impl<'a> Surface<'a> {
    fn new(
        size: At,
        spacing: &'a Vector3<Array1<f32>>,
        overrides: &Vector3<Vec<EdgeOverride>>,
        cuts: &CutCopper,
    ) -> Self {
        let free = Vector3::from_axes(|axis| {
            let free_of = |edge: &EdgeOverride| if edge.is_pec != 0 { 0.0 } else { f64::from(edge.free) };
            let edges = overrides.get_axis(axis).iter().map(|edge| (edge.edge_idx, free_of(edge)));
            edges.filter(|&(_, free)| free < 1.0).collect()
        });
        let normals = Vector3::from_axes(|axis| {
            let edges = cuts.edges.get_axis(axis).iter().filter(|edge| edge.free > 0.0 && edge.free < 1.0);
            edges.map(|edge| (edge.edge_idx, edge.normal.map(f64::from))).collect()
        });
        let corners = size.map(|cells| cells + 1);
        let mut surface = Self { size, spacing, free, normals, nodes: vec![false; corners.x * corners.y * corners.z] };
        for axis in Axis3D::ALL {
            let shape = axis.edge_shape(size);
            let normals = surface.normals.get_axis(axis);
            let mut in_copper = Vec::new();
            for (&idx, &free) in surface.free.get_axis(axis) {
                let start = unflatten(shape, idx);
                let along = normals.get(&idx).map_or(0.0, |normal| *normal.get_axis(axis));
                if free == 0.0 || along > 0.0 {
                    in_copper.push(start);
                }
                if free == 0.0 || along < 0.0 {
                    in_copper.push(moved(start, axis, 1));
                }
            }
            for at in in_copper {
                surface.nodes[flatten(corners, at) as usize] = true;
            }
        }
        surface
    }

    fn is_copper(&self, node: At) -> bool {
        self.nodes[flatten(self.size.map(|cells| cells + 1), node) as usize]
    }

    fn width(&self, axis: Axis3D, cell: usize) -> f64 {
        f64::from(self.spacing.get_axis(axis)[cell])
    }

    fn free_part(&self, axis: Axis3D, at: At) -> f64 {
        self.free.get_axis(axis).get(&flatten(axis.edge_shape(self.size), at)).copied().unwrap_or(1.0)
    }

    /// The free part of the edge from `node` along `axis`, up or down, and which way the surface faces there. `None` if
    /// there is none, or it is all copper.
    fn leaving(&self, node: At, axis: Axis3D, is_up: bool) -> Option<(f64, Vector3<f64>)> {
        let line = *node.get_axis(axis);
        let mut at = node;
        *at.get_axis_mut(axis) = if is_up { line } else { line.checked_sub(1)? };
        if *at.get_axis(axis) >= *self.size.get_axis(axis) {
            return None;
        }
        let free = self.free_part(axis, at);
        let outwards = if is_up { 1.0 } else { -1.0 };
        let straight = Vector3::from_axes(|a| if a == axis { outwards } else { 0.0 });
        let normal = self.normals.get_axis(axis).get(&flatten(axis.edge_shape(self.size), at));
        let normal = normal.copied().filter(|normal| *normal.get_axis(axis) * outwards > 0.0).unwrap_or(straight);
        (free > 0.0).then_some((free, normal))
    }

    /// How fast the edge from `node` along `axis` gets longer when the copper recedes, and what a corner adds, for a
    /// current across both `axis` and `aside`. `None` if there is no free edge.
    fn recedes(&self, node: At, axis: Axis3D, is_up: bool, aside: Axis3D) -> Option<f64> {
        let (free, normal) = self.leaving(node, axis, is_up)?;
        let across = |normal: Vector3<f64>| {
            let (along, aside) = (*normal.get_axis(axis), *normal.get_axis(aside));
            let length = along.hypot(aside);
            [along / length, aside / length]
        };
        let own = across(normal);
        let corner = [false, true]
            .into_iter()
            .filter_map(|is_up| self.leaving(node, aside, is_up))
            .map(|(other_free, other)| {
                let other = across(other);
                let turn = (own[0] * other[0] + own[1] * other[1]).clamp(-1.0, 1.0).acos();
                corner_factor(turn, [1.0 - free, 1.0 - other_free])
            })
            .fold(1.0, f64::max);
        Some(corner * (1.0 / normal.get_axis(axis).abs()).min(MAX_SLANT))
    }

    /// How many squares of the surface the current of a face flows through. When all copper recedes by a little, the
    /// face grows by an area, and that area over the way of the magnetic field through it is the number.
    fn squares(&self, normal: Axis3D, at: At) -> f64 {
        let (u, v) = normal.curl_axes();
        let corner = |du: usize, dv: usize| moved(moved(at, u, du), v, dv);
        // The edge along `axis` on either side of the face, how long it is, and its free part
        let length = |axis: Axis3D| self.width(axis, *at.get_axis(axis));
        let free_u = [0, 1].map(|dv| self.free_part(u, corner(0, dv)));
        let free_v = [0, 1].map(|du| self.free_part(v, corner(du, 0)));
        if free_u.iter().chain(&free_v).all(|&free| free == 0.0) {
            return 0.0;
        }
        let copper = [0, 1].map(|du| [0, 1].map(|dv| self.is_copper(corner(du, dv))));
        let count = copper.iter().flatten().filter(|&&is_copper| is_copper).count();

        // From the corner of the face at `(du, dv)`, along `u` or along `v`
        let along_u = |du: usize, dv: usize| self.recedes(corner(du, dv), u, du == 0, normal);
        let along_v = |du: usize, dv: usize| self.recedes(corner(du, dv), v, dv == 0, normal);
        let corners = || [0, 1].into_iter().flat_map(|du| [0, 1].map(|dv| (du, dv)));
        // Cuts that go round a corner of the face take a triangle from it, or leave one
        let triangles = |of_copper: bool| -> f64 {
            corners()
                .filter(|&(du, dv)| copper[du][dv] == of_copper)
                .map(|(du, dv)| {
                    let (edge_u, edge_v) = (free_u[dv], free_v[du]);
                    if of_copper {
                        let [u_in, v_in] = [1.0 - edge_u, 1.0 - edge_v];
                        0.5 * length(u) * length(v)
                            * (v_in * along_u(du, dv).unwrap_or(0.0) / length(u)
                                + u_in * along_v(du, dv).unwrap_or(0.0) / length(v))
                    } else {
                        0.5 * length(u) * length(v)
                            * (edge_v * along_u(1 - du, dv).unwrap_or(0.0) / length(u)
                                + edge_u * along_v(du, 1 - dv).unwrap_or(0.0) / length(v))
                    }
                })
                .sum()
        };
        let has_copper_edge = free_u.iter().chain(&free_v).any(|&free| free == 0.0);
        let area = match count {
            0 => 0.0,
            3 if corners().any(|(du, dv)| !copper[du][dv] && (free_u[dv] < 1.0 || free_v[du] < 1.0)) => triangles(false),
            _ if !has_copper_edge => triangles(true),
            // Along each edge in copper, from half of it to either side
            _ => {
                let of_u = [0, 1].into_iter().filter(|&dv| free_u[dv] == 0.0);
                let of_v = [0, 1].into_iter().filter(|&du| free_v[du] == 0.0);
                let half = |sum: f64, recedes: Option<f64>| sum + 0.5 * recedes.unwrap_or(1.0);
                of_u.map(|dv| length(u) * [0, 1].into_iter().map(|du| along_v(du, dv)).fold(0.0, half)).sum::<f64>()
                    + of_v.map(|du| length(v) * [0, 1].into_iter().map(|dv| along_u(du, dv)).fold(0.0, half)).sum::<f64>()
            }
        };
        area / between(self.spacing.get_axis(normal), *at.get_axis(normal))
    }

    /// The faces that have an edge in copper, or partly in copper.
    fn faces(&self, normal: Axis3D) -> Vec<u32> {
        let (u, v) = normal.curl_axes();
        let shape = normal.face_shape(self.size);
        let mut found = Vec::new();
        for (along, across) in [(u, v), (v, u)] {
            let edges = along.edge_shape(self.size);
            for &idx in self.free.get_axis(along).keys() {
                let at = unflatten(edges, idx);
                let line = *at.get_axis(across);
                for cell in [line.checked_sub(1), Some(line)].into_iter().flatten() {
                    let mut face = at;
                    *face.get_axis_mut(across) = cell;
                    if cell < *self.size.get_axis(across) {
                        found.push(flatten(shape, face));
                    }
                }
            }
        }
        found.sort_unstable();
        found.dedup();
        found
    }
}

/// The faces beside the copper that `overrides` and `cuts` make, per axis and in the order of their index.
pub(crate) fn copper_faces(
    size: Vector3<usize>,
    spacing: &Vector3<Array1<f32>>,
    overrides: &Vector3<Vec<EdgeOverride>>,
    cuts: &CutCopper,
) -> Vector3<Vec<CopperFace>> {
    gpu_common::profile_scope!("copper_faces");
    let surface = Surface::new(size, spacing, overrides, cuts);
    Vector3::from_axes(|normal| {
        let shape = normal.face_shape(size);
        let faces = surface.faces(normal).into_iter();
        faces
            .map(|face_idx| CopperFace { face_idx, squares: surface.squares(normal, unflatten(shape, face_idx)) })
            .filter(|face| face.squares > 0.0)
            .collect()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DiscreteScene, LumpedElement, PecSheet, lumped::CompiledLumpedData};

    fn cube(cells: usize) -> DiscreteScene {
        DiscreteScene::uniform(Vector3::new(cells, cells, cells), Vector3::new(1e-3, 1e-3, 1e-3)).unwrap()
    }

    fn faces_of(scene: &DiscreteScene) -> Vector3<Vec<CopperFace>> {
        let compiled = CompiledLumpedData::compile(scene.size, 1e-13, &scene.pec_sheets, &scene.lumped_elements).unwrap();
        copper_faces(scene.size, &scene.grid_spacing, &compiled.edge_overrides, &CutCopper::default())
    }

    #[test]
    fn a_flat_plane_is_one_square_for_each_square_cell() {
        let mut scene = cube(6);
        let all = |normal| PecSheet { normal, plane_index: 3, u_range: 0..6, v_range: 0..6 };
        scene.add_pec_sheet(all(Axis3D::Z)).unwrap();
        let faces = faces_of(&scene);
        // Both sides of it have a face over each edge. There is none across it, as no field goes through copper
        assert!(faces.z.is_empty());
        for (axis, on_rim) in [(Axis3D::X, 12), (Axis3D::Y, 12)] {
            let faces = faces.get_axis(axis);
            assert_eq!(faces.len(), 2 * 6 * 7);
            // On the rim of the grid there is only half a cell
            let of = |squares: f64| faces.iter().filter(|f| (f.squares - squares).abs() < 1e-6).count();
            assert_eq!((of(1.0), of(2.0)), (faces.len() - 2 * on_rim, 2 * on_rim));
        }
    }

    #[test]
    fn only_the_corners_of_a_bar_count_more() {
        let mut scene = cube(9);
        // Along x, 3 by 3 cells
        for (axis, size) in [(Axis3D::X, [9, 4, 4]), (Axis3D::Y, [10, 3, 4]), (Axis3D::Z, [10, 4, 3])] {
            let element = LumpedElement::pec(axis, Vector3::new(0, 3, 3), Vector3::from(size));
            scene.add_lumped_element(element).unwrap();
        }
        let faces = faces_of(&scene);
        let shape = Axis3D::Y.face_shape(scene.size);
        let mut found = [0; 2];
        for face in &faces.y {
            let at = unflatten(shape, face.face_idx);
            // The magnetic field along y is above and below the bar
            if at.x != 4 || !(at.z == 2 || at.z == 6) {
                continue;
            }
            let is_corner = at.y == 3 || at.y == 6;
            assert!((face.squares - if is_corner { 2.0 } else { 1.0 }).abs() < 1e-6, "{at:?}: {}", face.squares);
            found[usize::from(is_corner)] += 1;
        }
        assert_eq!(found, [4, 4]);
    }

    #[test]
    fn a_corner_counts_less_the_further_it_is_from_its_grid_point() {
        let square = |reach| corner_factor(FRAC_PI_2, reach);
        assert_eq!(square([0.0, 0.0]), 2.0);
        assert_eq!(square([1.0, 0.0]), 1.0);
        assert!(square([0.3, 0.0]) > square([0.3, 0.3]) && square([0.3, 0.3]) > square([0.6, 0.3]));
        // Round copper has none
        assert_eq!(corner_factor(0.3, [0.0, 0.0]), 1.0);
        assert!(corner_factor(2.0, [0.0, 0.0]) > 2.0);
    }
}
