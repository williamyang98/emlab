//! The equivalent circuit the solver actually runs: per-edge resistance and capacitance and
//! per-face inductance, read back from a baked [`Simulation`] through [`FieldTarget`].
//!
//! These are the values *after* the GPU bake (subcell-averaged ε/σ/μ turned into R/C/L) and after
//! PEC sheets and lumped elements were applied as edge overrides, so they are ground truth for
//! "what did my geometry become". Index conventions follow `ec_fdtd_3d`: edges along `a` have
//! cells along `a` and nodes across it (shape [`Axis3D::edge_shape`]); faces normal to `n` have
//! nodes along `n` and cells across it (shape [`Axis3D::face_shape`]). Arrays are `[z, y, x]`.

use cgmath::Vector3;
use ec_fdtd_3d::{FieldTarget, MAX_RESISTANCE, ReadSpec, Simulation};
use gpu_common::{
    GpuReadback,
    primitives::{Axis3D, HasAxis3D},
};
use ndarray::{Array2, Array3, ArrayD, Axis as NdAxis, Ix3};

use crate::error::{FdtdGeomError, FdtdGeomResult};

/// Edge resistances at or above this are open circuits (the bake clamps `d / σA` here).
pub const OPEN_RESISTANCE: f32 = MAX_RESISTANCE;

/// One circuit element family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CircuitQuantity {
    /// Edge resistance `R = d / Σ σA` (Ω); `0` on PEC edges, [`OPEN_RESISTANCE`] when lossless.
    Resistance,
    /// Edge capacitance `C = ε0 Σ εr A / d` (F), plus any lumped capacitors.
    Capacitance,
    /// Face inductance (H), from the harmonic mean of μ across the face.
    Inductance,
}

impl CircuitQuantity {
    pub const ALL: [Self; 3] = [Self::Resistance, Self::Capacitance, Self::Inductance];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Resistance => "R (edges)",
            Self::Capacitance => "C (edges)",
            Self::Inductance => "L (faces)",
        }
    }

    /// Whether this quantity lives on faces (`L`) rather than edges (`R`, `C`).
    pub const fn on_faces(self) -> bool {
        matches!(self, Self::Inductance)
    }

    /// The `FieldTarget` holding this quantity for elements along (or normal to) `axis`.
    pub const fn target(self, axis: Axis3D) -> FieldTarget {
        match self {
            Self::Resistance => FieldTarget::Resistance(axis),
            Self::Capacitance => FieldTarget::Capacitance(axis),
            Self::Inductance => FieldTarget::Inductance(axis),
        }
    }

    /// Array shape `(x, y, z)` for elements along / normal to `axis` on a grid of `size` cells.
    pub fn shape(self, axis: Axis3D, size: Vector3<usize>) -> Vector3<usize> {
        if self.on_faces() {
            axis.face_shape(size)
        } else {
            axis.edge_shape(size)
        }
    }
}

/// Formats a circuit value with an SI prefix and its unit, `open` / `short` for clamped R.
pub fn format_circuit_value(q: CircuitQuantity, v: f32) -> String {
    if q == CircuitQuantity::Resistance {
        if v >= OPEN_RESISTANCE {
            return "open".to_owned();
        }
        if v <= 0.0 {
            return "short (PEC)".to_owned();
        }
    }
    let unit = match q {
        CircuitQuantity::Resistance => "Ω",
        CircuitQuantity::Capacitance => "F",
        CircuitQuantity::Inductance => "H",
    };
    let a = v.abs();
    let (scale, prefix) = [
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "µ"),
        (1e-9, "n"),
        (1e-12, "p"),
        (1e-15, "f"),
        (1e-18, "a"),
    ]
    .into_iter()
    .find(|&(s, _)| a >= s)
    .unwrap_or((1e-18, "a"));
    format!("{:.3} {prefix}{unit}", v / scale)
}

/// All R, C, and L arrays of a baked simulation (index `[axis][z, y, x]`).
#[derive(Clone, Debug, PartialEq)]
pub struct CircuitArrays {
    /// Grid size in cells.
    pub size: Vector3<usize>,
    pub resistance: [Array3<f32>; 3],
    pub capacitance: [Array3<f32>; 3],
    pub inductance: [Array3<f32>; 3],
}

/// One edge or face of a cell with its circuit values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircuitElement {
    /// Edge direction, or face normal.
    pub axis: Axis3D,
    /// Element index `(x, y, z)` in its family's array.
    pub index: Vector3<usize>,
    /// `R` (edges only).
    pub resistance: Option<f32>,
    /// `C` (edges only).
    pub capacitance: Option<f32>,
    /// `L` (faces only).
    pub inductance: Option<f32>,
}

/// The 12 edges and 6 faces bounding one cell.
#[derive(Clone, Debug, PartialEq)]
pub struct CellCircuit {
    pub edges: Vec<CircuitElement>,
    pub faces: Vec<CircuitElement>,
}

/// A 2D slice of one element family through a grid plane, for heatmaps.
#[derive(Clone, Debug, PartialEq)]
pub struct CircuitSlice {
    pub quantity: CircuitQuantity,
    /// Edge direction / face normal of the elements shown.
    pub axis: Axis3D,
    /// Normal of the slicing plane, and the plane's index along it (clamped to the array).
    pub normal: Axis3D,
    pub plane: usize,
    /// In-plane axes: rows run along `row_axis`, columns along `col_axis`.
    pub row_axis: Axis3D,
    pub col_axis: Axis3D,
    /// `values[[row, col]]`.
    pub values: Array2<f32>,
}

impl CircuitArrays {
    pub fn array(&self, q: CircuitQuantity, axis: Axis3D) -> &Array3<f32> {
        let a = axis as usize;
        match q {
            CircuitQuantity::Resistance => &self.resistance[a],
            CircuitQuantity::Capacitance => &self.capacitance[a],
            CircuitQuantity::Inductance => &self.inductance[a],
        }
    }

    /// The value of element `index` (`(x, y, z)`) along / normal to `axis`, if in range.
    pub fn value(&self, q: CircuitQuantity, axis: Axis3D, index: Vector3<usize>) -> Option<f32> {
        self.array(q, axis)
            .get([index.z, index.y, index.x])
            .copied()
    }

    /// The 12 edges and 6 faces of `cell`.
    pub fn cell(&self, cell: Vector3<usize>) -> CellCircuit {
        let mut edges = Vec::with_capacity(12);
        let mut faces = Vec::with_capacity(6);
        for axis in Axis3D::ALL {
            let (u, v) = axis.curl_axes();
            for (du, dv) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let mut index = cell;
                *index.get_axis_mut(u) += du;
                *index.get_axis_mut(v) += dv;
                edges.push(CircuitElement {
                    axis,
                    index,
                    resistance: self.value(CircuitQuantity::Resistance, axis, index),
                    capacitance: self.value(CircuitQuantity::Capacitance, axis, index),
                    inductance: None,
                });
            }
            for d in [0, 1] {
                let mut index = cell;
                *index.get_axis_mut(axis) += d;
                faces.push(CircuitElement {
                    axis,
                    index,
                    resistance: None,
                    capacitance: None,
                    inductance: self.value(CircuitQuantity::Inductance, axis, index),
                });
            }
        }
        CellCircuit { edges, faces }
    }

    /// Elements of family `(q, axis)` lying in grid plane `plane` normal to `normal` (the index
    /// is clamped to the family's extent along `normal`).
    pub fn slice(
        &self,
        q: CircuitQuantity,
        axis: Axis3D,
        normal: Axis3D,
        plane: usize,
    ) -> CircuitSlice {
        let arr = self.array(q, axis);
        // ndarray axis order is [z, y, x].
        let nd = |a: Axis3D| NdAxis(2 - a as usize);
        let extent = arr.len_of(nd(normal));
        let plane = plane.min(extent.saturating_sub(1));
        let (row_axis, col_axis) = match normal {
            Axis3D::X => (Axis3D::Z, Axis3D::Y),
            Axis3D::Y => (Axis3D::Z, Axis3D::X),
            Axis3D::Z => (Axis3D::Y, Axis3D::X),
        };
        // Removing `normal` leaves the remaining axes in [z, y, x] order, i.e. (row, col).
        let values = arr.index_axis(nd(normal), plane).to_owned();
        CircuitSlice {
            quantity: q,
            axis,
            normal,
            plane,
            row_axis,
            col_axis,
            values,
        }
    }
}

/// Readbacks of every R, C, and L array in flight; poll with [`try_take`](Self::try_take) from a
/// UI loop, or `.await` [`wait`](Self::wait). Keep the [`Simulation`] alive until done.
pub struct PendingCircuit {
    size: Vector3<usize>,
    tickets: Vec<GpuReadback<ArrayD<f32>>>,
    done: Vec<Option<ArrayD<f32>>>,
}

/// Order of `PendingCircuit::tickets`: quantity-major, then axis.
fn families() -> impl Iterator<Item = (CircuitQuantity, Axis3D)> {
    CircuitQuantity::ALL
        .into_iter()
        .flat_map(|q| Axis3D::ALL.into_iter().map(move |a| (q, a)))
}

impl PendingCircuit {
    /// Starts reading back every R, C, and L array of `sim` (stream-ordered after its bake).
    pub fn start(sim: &Simulation) -> FdtdGeomResult<Self> {
        let tickets = families()
            .map(|(q, a)| sim.read_data(ReadSpec::full(q.target(a))))
            .collect::<Result<Vec<_>, _>>()?;
        sim.flush();
        let done = vec![None; tickets.len()];
        Ok(Self {
            size: sim.size(),
            tickets,
            done,
        })
    }

    fn assemble(size: Vector3<usize>, arrays: Vec<ArrayD<f32>>) -> FdtdGeomResult<CircuitArrays> {
        let mut it = arrays.into_iter().zip(families());
        let mut take = || -> FdtdGeomResult<Array3<f32>> {
            let (arr, (q, axis)) = it.next().expect("nine families");
            let s = q.shape(axis, size);
            arr.into_dimensionality::<Ix3>()
                .ok()
                .filter(|a| a.dim() == (s.z, s.y, s.x))
                .ok_or_else(|| {
                    FdtdGeomError::Fdtd(ec_fdtd_3d::FdtdError::InvalidGrid(format!(
                        "{q:?} {axis:?} readback has an unexpected shape"
                    )))
                })
        };
        let mut three = || -> FdtdGeomResult<[Array3<f32>; 3]> { Ok([take()?, take()?, take()?]) };
        Ok(CircuitArrays {
            size,
            resistance: three()?,
            capacitance: three()?,
            inductance: three()?,
        })
    }

    /// Non-blocking: the arrays once every readback has landed, else `None`.
    pub fn try_take(&mut self) -> FdtdGeomResult<Option<CircuitArrays>> {
        for (ticket, slot) in self.tickets.iter_mut().zip(&mut self.done) {
            if slot.is_none() {
                *slot = ticket.try_take().map_err(FdtdGeomError::Gpu)?;
            }
        }
        if self.done.iter().all(Option::is_some) {
            let arrays = self.done.iter_mut().map(|a| a.take().unwrap()).collect();
            return Self::assemble(self.size, arrays).map(Some);
        }
        Ok(None)
    }

    /// Waits for every readback.
    pub async fn wait(self) -> FdtdGeomResult<CircuitArrays> {
        let mut arrays = Vec::with_capacity(self.tickets.len());
        for ticket in self.tickets {
            arrays.push(ticket.await.map_err(FdtdGeomError::Gpu)?);
        }
        Self::assemble(self.size, arrays)
    }
}
