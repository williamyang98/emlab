use gpu_common::memory::TrackedDevice as _;
use std::collections::BTreeMap;
use std::ops::Range;

use cgmath::Vector3;
use gpu_common::{
    ndgpuarray::GpuBufferBinding,
    primitives::{Axis3D, HasAxis3D},
};

use crate::{
    cut_copper::{CutCopper, MIN_FREE_EDGE},
    error::{FdtdError, FdtdResult},
    shaders::{
        kernel_apply_edge_overrides::EdgeOverride,
        kernel_lumped_inductor::{LumpedInductorEdge, Params as ParamsLumpedInductor},
    },
};

/// Zero-thickness 2D Perfect Electric Conductor (PEC) sheet lying on a Yee grid plane.
///
/// Forces both tangential voltage components (`alpha = 0, beta = 0`) to zero across the
/// rectangular sheet `[u_range, v_range]` on plane `plane_index` normal to `normal`.
///
/// Coordinate mapping `(u, v)` by `normal`:
/// - `Axis3D::X`: plane `i = plane_index` (`0..=size.x`), `u = y` (`0..=size.y`), `v = z` (`0..=size.z`)
/// - `Axis3D::Y`: plane `j = plane_index` (`0..=size.y`), `u = x` (`0..=size.x`), `v = z` (`0..=size.z`)
/// - `Axis3D::Z`: plane `k = plane_index` (`0..=size.z`), `u = x` (`0..=size.x`), `v = y` (`0..=size.y`)
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PecSheet {
    pub normal: Axis3D,
    pub plane_index: usize,
    pub u_range: Range<usize>,
    pub v_range: Range<usize>,
}

impl PecSheet {
    /// Creates an XY-plane zero-thickness PEC sheet at constant `z = z_plane`.
    pub fn xy(z_plane: usize, x_range: Range<usize>, y_range: Range<usize>) -> Self {
        Self {
            normal: Axis3D::Z,
            plane_index: z_plane,
            u_range: x_range,
            v_range: y_range,
        }
    }

    /// Creates an XZ-plane zero-thickness PEC sheet at constant `y = y_plane`.
    pub fn xz(y_plane: usize, x_range: Range<usize>, z_range: Range<usize>) -> Self {
        Self {
            normal: Axis3D::Y,
            plane_index: y_plane,
            u_range: x_range,
            v_range: z_range,
        }
    }

    /// Creates a YZ-plane zero-thickness PEC sheet at constant `x = x_plane`.
    pub fn yz(x_plane: usize, y_range: Range<usize>, z_range: Range<usize>) -> Self {
        Self {
            normal: Axis3D::X,
            plane_index: x_plane,
            u_range: y_range,
            v_range: z_range,
        }
    }

    /// Whether the sheet makes the edge along `axis` at `at` copper.
    pub(crate) fn covers_edge(&self, axis: Axis3D, at: Vector3<usize>) -> bool {
        let (u, v) = match self.normal {
            Axis3D::X => (Axis3D::Y, Axis3D::Z),
            Axis3D::Y => (Axis3D::X, Axis3D::Z),
            Axis3D::Z => (Axis3D::X, Axis3D::Y),
        };
        // An edge lies on one cell along itself, and on a line across, which the last cell also ends at
        let holds = |along: Axis3D, range: &Range<usize>| {
            let i = *at.get_axis(along);
            i >= range.start && (i < range.end || (along != axis && i == range.end))
        };
        axis != self.normal
            && *at.get_axis(self.normal) == self.plane_index
            && holds(u, &self.u_range)
            && holds(v, &self.v_range)
    }

    pub fn validate(&self, size: Vector3<usize>) -> FdtdResult<()> {
        let (max_plane, max_u, max_v, u_name, v_name) = match self.normal {
            Axis3D::X => (size.x, size.y, size.z, "y", "z"),
            Axis3D::Y => (size.y, size.x, size.z, "x", "z"),
            Axis3D::Z => (size.z, size.x, size.y, "x", "y"),
        };
        if self.plane_index > max_plane {
            return Err(FdtdError::InvalidGeometry(format!(
                "PEC sheet plane index {} exceeds {:?} bound ({max_plane})",
                self.plane_index, self.normal
            )));
        }
        if self.u_range.is_empty() || self.u_range.end > max_u {
            return Err(FdtdError::InvalidGeometry(format!(
                "PEC sheet {u_name} range ({}..{}) must be non-empty and within 0..={max_u}",
                self.u_range.start, self.u_range.end
            )));
        }
        if self.v_range.is_empty() || self.v_range.end > max_v {
            return Err(FdtdError::InvalidGeometry(format!(
                "PEC sheet {v_name} range ({}..{}) must be non-empty and within 0..={max_v}",
                self.v_range.start, self.v_range.end
            )));
        }
        Ok(())
    }
}

/// Kind of lumped circuit component placed across an axis-aligned box of Yee voltage edges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LumpedKind {
    /// Total resistance `R` in Ohms (must be finite and > 0).
    Resistor(f32),
    /// Total capacitance `C` in Farads (must be finite and > 0).
    Capacitor(f32),
    /// Total inductance `L` in Henries (must be finite and > 0).
    Inductor(f32),
    /// Parallel RLC combination (each `Some` value must be finite and > 0; at least one `Some`).
    ParallelRlc {
        r_ohms: Option<f32>,
        c_farads: Option<f32>,
        l_henries: Option<f32>,
    },
    /// Perfect Electric Conductor (`V = 0`, `alpha = 0`, `beta = 0`) across the selected edges.
    Pec,
}

impl LumpedKind {
    pub(crate) fn has_inductance(&self) -> bool {
        matches!(self, Self::Inductor(_) | Self::ParallelRlc { l_henries: Some(_), .. })
    }

    pub fn validate(&self) -> FdtdResult<()> {
        let check_pos = |name: &str, v: f32| -> FdtdResult<()> {
            if !v.is_finite() || v <= 0.0 {
                return Err(FdtdError::InvalidGeometry(format!(
                    "{name} must be finite and > 0 (got {v})"
                )));
            }
            Ok(())
        };
        match *self {
            Self::Resistor(r) => check_pos("Lumped resistance", r),
            Self::Capacitor(c) => check_pos("Lumped capacitance", c),
            Self::Inductor(l) => check_pos("Lumped inductance", l),
            Self::ParallelRlc {
                r_ohms,
                c_farads,
                l_henries,
            } => {
                if r_ohms.is_none() && c_farads.is_none() && l_henries.is_none() {
                    return Err(FdtdError::InvalidGeometry(
                        "ParallelRlc must specify at least one of R, C, or L".to_owned(),
                    ));
                }
                if let Some(r) = r_ohms {
                    check_pos("Lumped resistance", r)?;
                }
                if let Some(c) = c_farads {
                    check_pos("Lumped capacitance", c)?;
                }
                if let Some(l) = l_henries {
                    check_pos("Lumped inductance", l)?;
                }
                Ok(())
            }
            Self::Pec => Ok(()),
        }
    }
}

/// Axis-aligned lumped circuit element distributed across `[offset .. offset + size)` of the
/// Yee voltage edges oriented along `direction`.
///
/// Series/parallel scaling is computed automatically so the total port impedance equals the
/// requested value:
/// - `N_series` = extent along `direction`
/// - `N_parallel` = product of extents perpendicular to `direction`
/// - `R_edge = R_total * N_parallel / N_series`
/// - `L_edge = L_total * N_parallel / N_series`
/// - `C_edge = C_total * N_series / N_parallel`
#[derive(Clone, Debug, PartialEq)]
pub struct LumpedElement {
    pub direction: Axis3D,
    pub offset: Vector3<u32>,
    pub size: Vector3<u32>,
    pub kind: LumpedKind,
}

impl LumpedElement {
    pub fn resistor(
        direction: Axis3D,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        r_ohms: f32,
    ) -> Self {
        Self {
            direction,
            offset,
            size,
            kind: LumpedKind::Resistor(r_ohms),
        }
    }

    pub fn capacitor(
        direction: Axis3D,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        c_farads: f32,
    ) -> Self {
        Self {
            direction,
            offset,
            size,
            kind: LumpedKind::Capacitor(c_farads),
        }
    }

    pub fn inductor(
        direction: Axis3D,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        l_henries: f32,
    ) -> Self {
        Self {
            direction,
            offset,
            size,
            kind: LumpedKind::Inductor(l_henries),
        }
    }

    pub fn parallel_rlc(
        direction: Axis3D,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        r_ohms: Option<f32>,
        c_farads: Option<f32>,
        l_henries: Option<f32>,
    ) -> Self {
        Self {
            direction,
            offset,
            size,
            kind: LumpedKind::ParallelRlc {
                r_ohms,
                c_farads,
                l_henries,
            },
        }
    }

    pub fn pec(direction: Axis3D, offset: Vector3<u32>, size: Vector3<u32>) -> Self {
        Self {
            direction,
            offset,
            size,
            kind: LumpedKind::Pec,
        }
    }

    /// Whether the edge along [`direction`](Self::direction) at `at` is one of its edges.
    pub(crate) fn covers_edge(&self, at: Vector3<usize>) -> bool {
        Axis3D::ALL.iter().all(|&a| {
            let (start, size) = (*self.offset.get_axis(a) as usize, *self.size.get_axis(a) as usize);
            (start..start + size).contains(at.get_axis(a))
        })
    }

    pub fn validate(&self, grid_size: Vector3<usize>) -> FdtdResult<()> {
        self.kind.validate()?;
        if self.size.x == 0 || self.size.y == 0 || self.size.z == 0 {
            return Err(FdtdError::InvalidGeometry(format!(
                "LumpedElement size must be >= 1 on every axis (got {:?})",
                self.size
            )));
        }
        let voltage_size = voltage_edge_shape(grid_size, self.direction);
        let end = (self.offset + self.size).map(|v| v as usize);
        if end.x > voltage_size.x || end.y > voltage_size.y || end.z > voltage_size.z {
            return Err(FdtdError::InvalidGeometry(format!(
                "LumpedElement box ({}..{}, {}..{}, {}..{}) exceeds {:?} voltage shape {:?}",
                self.offset.x,
                end.x,
                self.offset.y,
                end.y,
                self.offset.z,
                end.z,
                self.direction,
                voltage_size,
            )));
        }
        Ok(())
    }
}

pub fn voltage_edge_shape(grid_size: Vector3<usize>, axis: Axis3D) -> Vector3<usize> {
    axis.edge_shape(grid_size)
}

fn flat_edge_index(shape: Vector3<usize>, i: usize, j: usize, k: usize) -> FdtdResult<u32> {
    let nx = shape.x;
    let ny = shape.y;
    let index = k
        .checked_mul(ny)
        .and_then(|v| v.checked_mul(nx))
        .and_then(|v| v.checked_add(j * nx + i))
        .ok_or_else(|| FdtdError::InvalidGeometry("Edge index overflowed usize".to_owned()))?;
    u32::try_from(index).map_err(|_| {
        FdtdError::InvalidGeometry(format!("Edge index {index} exceeds u32::MAX"))
    })
}

/// CPU-compiled, deduplicated per-axis edge overrides (PEC + R + C) and lumped inductors (L).
pub struct CompiledLumpedData {
    pub edge_overrides: Vector3<Vec<EdgeOverride>>,
    pub inductors: Vector3<Vec<LumpedInductorEdge>>,
}

impl CompiledLumpedData {
    pub fn compile(
        grid_size: Vector3<usize>,
        dt: f32,
        pec_sheets: &[PecSheet],
        lumped_elements: &[LumpedElement],
    ) -> FdtdResult<Self> {
        let mut ov_maps: Vector3<BTreeMap<u32, EdgeOverride>> =
            Vector3::from_axes(|_| BTreeMap::new());
        let mut ind_maps: Vector3<BTreeMap<u32, f32>> = Vector3::from_axes(|_| BTreeMap::new());

        let shapes = Vector3::from_axes(|axis| {
            voltage_edge_shape(grid_size, axis)
        });

        let mark_pec = |map: &mut BTreeMap<u32, EdgeOverride>, idx: u32| {
            let entry = map.entry(idx).or_insert(EdgeOverride {
                edge_idx: idx,
                added_conductance: 0.0,
                added_capacitance: 0.0,
                is_pec: 0,
                free: 1.0,
            });
            entry.is_pec = 1;
        };

        // 1. Expand 2D zero-thickness PEC sheets into their two tangential edge components.
        for sheet in pec_sheets {
            sheet.validate(grid_size)?;
            match sheet.normal {
                Axis3D::Z => {
                    let k = sheet.plane_index;
                    for j in sheet.v_range.start..=sheet.v_range.end {
                        for i in sheet.u_range.clone() {
                            mark_pec(&mut ov_maps.x, flat_edge_index(shapes.x, i, j, k)?);
                        }
                    }
                    for j in sheet.v_range.clone() {
                        for i in sheet.u_range.start..=sheet.u_range.end {
                            mark_pec(&mut ov_maps.y, flat_edge_index(shapes.y, i, j, k)?);
                        }
                    }
                }
                Axis3D::Y => {
                    let j = sheet.plane_index;
                    for k in sheet.v_range.start..=sheet.v_range.end {
                        for i in sheet.u_range.clone() {
                            mark_pec(&mut ov_maps.x, flat_edge_index(shapes.x, i, j, k)?);
                        }
                    }
                    for k in sheet.v_range.clone() {
                        for i in sheet.u_range.start..=sheet.u_range.end {
                            mark_pec(&mut ov_maps.z, flat_edge_index(shapes.z, i, j, k)?);
                        }
                    }
                }
                Axis3D::X => {
                    let i = sheet.plane_index;
                    for k in sheet.v_range.start..=sheet.v_range.end {
                        for j in sheet.u_range.clone() {
                            mark_pec(&mut ov_maps.y, flat_edge_index(shapes.y, i, j, k)?);
                        }
                    }
                    for k in sheet.v_range.clone() {
                        for j in sheet.u_range.start..=sheet.u_range.end {
                            mark_pec(&mut ov_maps.z, flat_edge_index(shapes.z, i, j, k)?);
                        }
                    }
                }
            }
        }

        // 2. Expand lumped elements with exact series/parallel scaling.
        for elem in lumped_elements {
            elem.validate(grid_size)?;
            let (n_series, n_parallel) = match elem.direction {
                Axis3D::X => (elem.size.x as f64, (elem.size.y as f64) * (elem.size.z as f64)),
                Axis3D::Y => (elem.size.y as f64, (elem.size.x as f64) * (elem.size.z as f64)),
                Axis3D::Z => (elem.size.z as f64, (elem.size.x as f64) * (elem.size.y as f64)),
            };
            let (r_opt, c_opt, l_opt, is_pec) = match elem.kind {
                LumpedKind::Resistor(r) => (Some(r), None, None, false),
                LumpedKind::Capacitor(c) => (None, Some(c), None, false),
                LumpedKind::Inductor(l) => (None, None, Some(l), false),
                LumpedKind::ParallelRlc {
                    r_ohms,
                    c_farads,
                    l_henries,
                } => (r_ohms, c_farads, l_henries, false),
                LumpedKind::Pec => (None, None, None, true),
            };

            let g_edge = r_opt.map(|r| (n_series / ((r as f64) * n_parallel)) as f32);
            let c_edge = c_opt.map(|c| ((c as f64) * n_series / n_parallel) as f32);
            let dt_over_l_edge = l_opt.map(|l| ((dt as f64) * n_series / ((l as f64) * n_parallel)) as f32);

            let shape = *shapes.get_axis(elem.direction);
            let ov_map = ov_maps.get_axis_mut(elem.direction);
            let ind_map = ind_maps.get_axis_mut(elem.direction);

            let ox = elem.offset.x as usize;
            let oy = elem.offset.y as usize;
            let oz = elem.offset.z as usize;
            let sx = elem.size.x as usize;
            let sy = elem.size.y as usize;
            let sz = elem.size.z as usize;

            for k in oz..oz + sz {
                for j in oy..oy + sy {
                    for i in ox..ox + sx {
                        let idx = flat_edge_index(shape, i, j, k)?;
                        if is_pec || g_edge.is_some() || c_edge.is_some() {
                            let entry = ov_map.entry(idx).or_insert(EdgeOverride {
                                edge_idx: idx,
                                added_conductance: 0.0,
                                added_capacitance: 0.0,
                                is_pec: 0,
                                free: 1.0,
                            });
                            if is_pec {
                                entry.is_pec = 1;
                            }
                            if let Some(g) = g_edge {
                                entry.added_conductance += g;
                            }
                            if let Some(c) = c_edge {
                                entry.added_capacitance += c;
                            }
                        }
                        if let Some(dt_over_l) = dt_over_l_edge {
                            *ind_map.entry(idx).or_insert(0.0) += dt_over_l;
                        }
                    }
                }
            }
        }

        let to_ind_vec = |map: BTreeMap<u32, f32>| -> Vec<LumpedInductorEdge> {
            map.into_iter()
                .map(|(edge_idx, dt_over_l)| LumpedInductorEdge {
                    edge_idx,
                    dt_over_l,
                    current: 0.0,
                    _pad_0: 0,
                })
                .collect()
        };

        Ok(Self {
            edge_overrides: Vector3 {
                x: ov_maps.x.into_values().collect(),
                y: ov_maps.y.into_values().collect(),
                z: ov_maps.z.into_values().collect(),
            },
            inductors: Vector3 {
                x: to_ind_vec(ind_maps.x),
                y: to_ind_vec(ind_maps.y),
                z: to_ind_vec(ind_maps.z),
            },
        })
    }

    /// Lets the edges near round copper replace what sheets and solid copper made of them. Resistors and capacitors on
    /// them stay.
    pub(crate) fn cut(&mut self, cuts: &CutCopper) {
        for axis in Axis3D::ALL {
            let cuts = cuts.edges.get_axis(axis);
            if cuts.is_empty() {
                continue;
            }
            let overrides = self.edge_overrides.get_axis_mut(axis);
            let mut by_edge: BTreeMap<u32, EdgeOverride> = overrides.drain(..).map(|o| (o.edge_idx, o)).collect();
            for cut in cuts {
                let entry = by_edge.entry(cut.edge_idx).or_default();
                entry.edge_idx = cut.edge_idx;
                entry.is_pec = u32::from(cut.free <= 0.0);
                entry.free = if cut.free > 0.0 { cut.free.max(MIN_FREE_EDGE) } else { 1.0 };
            }
            *overrides = by_edge.into_values().collect();
        }
    }
}

/// GPU-side storage for active lumped inductor branch currents on one axis.
#[derive(Clone)]
pub struct AxisInductorGpu {
    pub count: u32,
    pub params: GpuBufferBinding<ParamsLumpedInductor>,
    pub initial_edges: Vec<LumpedInductorEdge>,
    pub buffer: wgpu::Buffer,
}

/// Per-axis GPU buffers for active lumped inductors on a [`crate::runner::DiscreteScene`].
#[derive(Clone, Default)]
pub struct LumpedInductorGpuState {
    pub x: Option<AxisInductorGpu>,
    pub y: Option<AxisInductorGpu>,
    pub z: Option<AxisInductorGpu>,
}

impl LumpedInductorGpuState {
    pub fn get_axis(&self, axis: Axis3D) -> Option<&AxisInductorGpu> {
        match axis {
            Axis3D::X => self.x.as_ref(),
            Axis3D::Y => self.y.as_ref(),
            Axis3D::Z => self.z.as_ref(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.x.is_none() && self.y.is_none() && self.z.is_none()
    }

    pub fn upload_from_compiled(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        inductors: Vector3<Vec<LumpedInductorEdge>>,
    ) {
        let build_axis = |axis_name: &str, edges: Vec<LumpedInductorEdge>| -> Option<AxisInductorGpu> {
            if edges.is_empty() {
                return None;
            }
            let count = edges.len() as u32;
            let uniform_usage = Some(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
            let mut params = GpuBufferBinding::<ParamsLumpedInductor>::new(
                device.clone(),
                Some(&format!("lumped_inductor:{axis_name}:params")),
                uniform_usage,
                None,
            );
            params.cpu.count = count;
            params.write(queue);

            let bytes: &[u8] = bytemuck::cast_slice(&edges);
            let buffer = device.tracked_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("lumped_inductor:{axis_name}:edges")),
                size: bytes.len() as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&buffer, 0, bytes);
            Some(AxisInductorGpu {
                count,
                params,
                initial_edges: edges,
                buffer,
            })
        };

        self.x = build_axis("x", inductors.x);
        self.y = build_axis("y", inductors.y);
        self.z = build_axis("z", inductors.z);
    }

    /// Stream-ordered reset of all lumped inductor branch currents back to zero on GPU.
    pub fn stage_reset_currents(&self, stream: &gpu_common::GpuStream) -> FdtdResult<()> {
        for axis in [&self.x, &self.y, &self.z].into_iter().flatten() {
            stream.stage_write(&axis.buffer, 0, bytemuck::cast_slice(&axis.initial_edges))?;
        }
        Ok(())
    }
}
