//! `phi = dt / L`, the factor of the current update, for the face of every cell.
//!
//! The inductance of a face follows from its widths, so in a grid without magnetic materials `phi` is one number for each
//! axis, multiplied. The shader does that instead of reading a number for each face. Few faces are different: those cut by
//! round copper, those beside copper with loss, those of magnetic cells, and those whose inductance was set by hand. They
//! have a mark, which is one bit for each face, and their `phi` is stored in a list.

use std::sync::{OnceLock, RwLock};

use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    GpuStream,
    memory::TrackedDevice as _,
    ndgpuarray::NdGpuArray,
    primitives::{AsNdArrayShape, Axis3D, HasAxis3D},
};
use ndarray::{Array1, Array3};

use crate::{
    cpml::MU_0,
    cut_copper::{between, flatten, unflatten},
    error::FdtdResult,
    grid::{VACUUM_MU_R, upload_cells},
    runner::MAX_INDUCTANCE,
    shaders::kernel_apply_cut_faces::FaceChange,
};

/// Of the outside of the grid, as in `kernel_bake_rlc.wgsl`.
const OUTSIDE_MU_R: f64 = 1.0e14;

/// What one cell and one line of an axis add to `phi`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct AxisFactors {
    /// For faces along this axis: `1 / width` of the cell. 0 after the last one.
    across: f32,
    /// For faces across this axis: `dt / mu_0` times the way from the middle of one cell to the next.
    normal: f32,
}

/// Which of 32 faces have a stored `phi`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct Marks {
    bits: u32,
    /// Where the `phi` of the first marked one is in the list.
    first: u32,
}

/// The marks and the list on the GPU, for `shaders/stored_phi.wgsl`.
pub(crate) struct StoredPhi {
    pub marks: wgpu::Buffer,
    pub values: wgpu::Buffer,
}

/// The factors of the current update of a simulation. See the [module](self).
#[derive(Debug)]
pub struct CurrentFactors {
    device: wgpu::Device,
    size: Vector3<usize>,
    /// Where the currents of each axis start in their buffer.
    offsets: Vector3<u32>,
    dt: f32,
    axes: Vector3<Vec<AxisFactors>>,
    /// The index into the currents and `phi` of each marked face, in the order of the index.
    stored: RwLock<Vec<(u32, f32)>>,
    /// `phi` of every face, once something reads it.
    all: OnceLock<Vector3<NdGpuArray<f32, 3>>>,
}

/// @equation(3.3.7), @equation(3.3.8), @equation(3.3.9)
fn phi_of(dt: f32, inductance: f32) -> f32 {
    if inductance < MAX_INDUCTANCE { dt / inductance } else { 0.0 }
}

/// The inductance of a whole face, from the materials of the cells on both sides.
///
/// @equation(3.1.10), @equation(3.1.11), @equation(3.1.12)
fn whole_inductance(spacing: &Vector3<Array1<f32>>, mu_r: &Array3<f32>, normal: Axis3D, at: Vector3<usize>) -> f64 {
    let width = |axis: Axis3D, i: usize| f64::from(spacing.get_axis(axis)[i]);
    let (u, v) = normal.curl_axes();
    let area = width(u, *at.get_axis(u)) * width(v, *at.get_axis(v));
    let line = *at.get_axis(normal);
    let last = spacing.get_axis(normal).len() - 1;
    let above = mu_of_cell(mu_r, normal, at, 0).map_or(OUTSIDE_MU_R, f64::from);
    let below = mu_of_cell(mu_r, normal, at, 1).map_or(OUTSIDE_MU_R, f64::from);
    let way = width(normal, line.min(last)) / above + width(normal, line.saturating_sub(1)) / below;
    (2.0 * area / way * f64::from(MU_0)).min(f64::from(MAX_INDUCTANCE))
}

/// Of the cell above the face, or the one `below` it. `None` outside of the grid.
fn mu_of_cell(mu_r: &Array3<f32>, normal: Axis3D, mut at: Vector3<usize>, below: usize) -> Option<f32> {
    let line = at.get_axis_mut(normal);
    *line = line.checked_sub(below)?;
    mu_r.get([at.z, at.y, at.x]).copied()
}

impl CurrentFactors {
    /// `offsets` is where the currents of each axis start in their buffer, and `changes` are in the order of their index.
    pub(crate) fn new(
        device: &wgpu::Device,
        dt: f64,
        spacing: &Vector3<Array1<f32>>,
        mu_r: &Array3<f32>,
        changes: &Vector3<Vec<FaceChange>>,
        offsets: Vector3<u32>,
    ) -> Self {
        gpu_common::profile_scope!("CurrentFactors::new");
        let size = Vector3::from_axes(|axis| spacing.get_axis(axis).len());
        let axes = Vector3::from_axes(|axis| {
            let widths = spacing.get_axis(axis);
            let factors = |line: usize| AxisFactors {
                across: widths.get(line).map_or(0.0, |&width| 1.0 / width),
                normal: (dt / f64::from(MU_0) * between(widths, line)) as f32,
            };
            (0..=widths.len()).map(factors).collect()
        });
        let is_magnetic = mu_r.iter().any(|&mu| mu != VACUUM_MU_R);
        let dt = dt as f32;
        let mut stored = Vec::new();
        for normal in Axis3D::ALL {
            let shape = normal.face_shape(size);
            let offset = *offsets.get_axis(normal);
            let mut store = |idx: u32, change: Option<&FaceChange>| {
                let mut inductance = whole_inductance(spacing, mu_r, normal, unflatten(shape, idx)) as f32;
                if let Some(change) = change.filter(|_| inductance < MAX_INDUCTANCE) {
                    inductance = inductance * change.free + change.added_inductance;
                }
                stored.push((offset + idx, phi_of(dt, inductance)));
            };
            let mut changes = changes.get_axis(normal).iter().peekable();
            if !is_magnetic {
                changes.for_each(|change| store(change.face_idx, Some(change)));
                continue;
            }
            for idx in 0..(shape.x * shape.y * shape.z) as u32 {
                let change = changes.next_if(|change| change.face_idx == idx);
                let at = unflatten(shape, idx);
                let is_magnetic = |below| mu_of_cell(mu_r, normal, at, below).is_some_and(|mu| mu != VACUUM_MU_R);
                if change.is_some() || is_magnetic(0) || is_magnetic(1) {
                    store(idx, change);
                }
            }
        }
        debug_assert!(stored.is_sorted_by_key(|&(idx, _)| idx));
        Self {
            device: device.clone(),
            size,
            offsets,
            dt,
            axes,
            stored: RwLock::new(stored),
            all: OnceLock::new(),
        }
    }

    /// Whether some faces have a mark, so that the shaders have to look for it.
    pub fn has_stored(&self) -> bool {
        !self.stored().is_empty()
    }

    /// How many faces have a mark.
    pub fn stored_count(&self) -> usize {
        self.stored().len()
    }

    fn stored(&self) -> std::sync::RwLockReadGuard<'_, Vec<(u32, f32)>> {
        self.stored.read().expect("nothing panics while it changes the list")
    }

    /// `phi` of the faces across `normal`, `[z, y, x]`.
    fn of_axis(&self, normal: Axis3D) -> Array3<f32> {
        let shape = normal.face_shape(self.size);
        let (u, v) = normal.curl_axes();
        let mut all = Array3::from_shape_fn(shape.into_ndarray_shape(), |(z, y, x)| {
            let at = Vector3::new(x, y, z);
            let of = |axis: Axis3D| self.axes.get_axis(axis)[*at.get_axis(axis)];
            of(normal).normal * (of(u).across * of(v).across)
        });
        let faces = all.as_slice_mut().expect("a new array is contiguous");
        let start = *self.offsets.get_axis(normal);
        let end = start + faces.len() as u32;
        for &(idx, phi) in self.stored().iter().filter(|(idx, _)| (start..end).contains(idx)) {
            faces[(idx - start) as usize] = phi;
        }
        all
    }

    /// `phi` of every face, for reading back and for the viewer. The first call makes it, and it stays as long as the
    /// simulation. No step reads it.
    pub fn on_gpu(&self) -> &Vector3<NdGpuArray<f32, 3>> {
        self.all.get_or_init(|| {
            Vector3::from_axes(|axis| upload_cells(&self.device, &format!("phi_{}", axis.label()), &self.of_axis(axis)))
        })
    }

    /// Stores `phi` for the faces of a box that starts at `offset` and has these inductances. A step that is encoded
    /// afterwards only sees it with new bind groups.
    pub(crate) fn set_inductance(
        &self,
        stream: &GpuStream,
        normal: Axis3D,
        offset: Vector3<usize>,
        inductances: &Array3<f32>,
    ) -> FdtdResult<()> {
        let shape = normal.face_shape(self.size);
        let start = *self.offsets.get_axis(normal);
        let changed = inductances.indexed_iter().map(|((z, y, x), &inductance)| {
            let idx = flatten(shape, offset + Vector3::new(x, y, z));
            (start + idx, phi_of(self.dt, inductance))
        });
        // In the order of their index, as the box is
        let changed: Vec<(u32, f32)> = changed.collect();
        {
            let mut stored = self.stored.write().expect("nothing panics while it changes the list");
            stored.retain(|(idx, _)| changed.binary_search_by_key(idx, |&(idx, _)| idx).is_err());
            stored.extend(changed);
            stored.sort_unstable_by_key(|&(idx, _)| idx);
        }
        if let Some(all) = self.all.get() {
            let faces = self.of_axis(normal);
            let faces = faces.as_slice().expect("a new array is contiguous");
            stream.stage_write(&all.get_axis(normal).data, 0, bytemuck::cast_slice(faces))?;
        }
        Ok(())
    }

    fn upload<T: Pod>(&self, label: &str, contents: &[T]) -> wgpu::Buffer {
        self.device.tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(contents),
            usage: wgpu::BufferUsages::STORAGE,
        })
    }

    /// The factors of the x axis, then those of y and z, each with one more than it has cells.
    pub(crate) fn upload_axes(&self) -> wgpu::Buffer {
        let axes: Vec<AxisFactors> = Axis3D::ALL.iter().flat_map(|&axis| self.axes.get_axis(axis)).copied().collect();
        self.upload("phi_axes", &axes)
    }

    /// `None` if no face has a mark.
    pub(crate) fn upload_stored(&self) -> Option<StoredPhi> {
        let stored = self.stored();
        if stored.is_empty() {
            return None;
        }
        let last = Axis3D::Z.face_shape(self.size);
        let faces = self.offsets.z as usize + last.x * last.y * last.z;
        let mut marks = vec![Marks::default(); faces.div_ceil(32)];
        for &(idx, _) in stored.iter() {
            marks[idx as usize / 32].bits |= 1 << (idx % 32);
        }
        let mut first = 0;
        for mark in &mut marks {
            mark.first = first;
            first += mark.bits.count_ones();
        }
        let values: Vec<f32> = stored.iter().map(|&(_, phi)| phi).collect();
        Some(StoredPhi { marks: self.upload("phi_marks", &marks), values: self.upload("stored_phi", &values) })
    }
}
