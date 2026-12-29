//! Near-to-Far-Field (NTFF) Huygens-box GPU DFT accumulator probe and far-field post-processor.
//!
//! Architecture:
//! - **Stage 1 (On-GPU, in-stream):** [`NtffProbeSpec`] registers an [`NtffProbeHandle`] via the
//!   unified [`crate::Simulation::add_probe`] trait API. Calling `sim.sample_probe(&ntff)` enqueues the
//!   lightweight WGSL running-DFT kernel (`kernel_accumulate_ntff_dft.wgsl`) onto `sim.stream()`
//!   with zero CPU readback during stepping.
//! - **Stage 2 (Async snapshot readback):** Calling `sim.flush_probe(&ntff)` enqueues a
//!   non-destructive GPU-to-CPU copy and returns an [`NtffTicket`] backed by
//!   [`gpu_common::GpuReadback<NtffSurfaceData>`] (`await` / `.wait_blocking()` / `.try_take()` /
//!   `.on_ready()`).
//! - **Stage 3 (Post-processing):** Callers can either inspect the decoded SI tangential phasors
//!   directly on [`NtffSurfaceData`] (e.g. in NumPy/Python) OR call
//!   [`NtffSurfaceData::radiated_power`] / [`NtffSurfaceData::far_field`] /
//!   [`NtffSurfaceData::phi_cut`] / [`NtffSurfaceData::theta_cut`].

use gpu_common::memory::TrackedDevice as _;
use std::{
    f64::consts::PI,
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
};

use cgmath::Vector3;
use gpu_common::{
    GpuError, GpuReadback, GpuStream, ReadbackDecoder,
    primitives::{Axis3D, HasAxis3D},
};
use num_complex::Complex64;

use crate::{
    error::{FdtdError, FdtdResult},
    grid::FieldData,
    shaders::{
        kernel_accumulate_ntff_dft::{KernelAccumulateNtffDft, NtffFaceParams},
        kernel_eval_ntff_far_field::{
            KernelEvalNtffFarField, NtffAngleDesc, NtffCellGeom, NtffEvalParams, NtffFreqDesc,
        },
    },
};

const EPSILON_0_SI: f64 = 8.854_187_812_8e-12;
const MU_0_SI: f64 = 4.0 * PI * 1.0e-7;
pub(crate) const C0_SI: f64 = 299_792_458.0;
const ETA_0_SI: f64 = 376.730_313_668;
const _: () = {
    let _ = (EPSILON_0_SI, MU_0_SI);
};

static NEXT_NTFF_BANK_ID: AtomicU64 = AtomicU64::new(1);

/// One of the 6 axis-aligned faces of a closed Huygens box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NtffFace {
    NegX = 0,
    PosX = 1,
    NegY = 2,
    PosY = 3,
    NegZ = 4,
    PosZ = 5,
}

impl NtffFace {
    pub const ALL: [Self; 6] = [
        Self::NegX,
        Self::PosX,
        Self::NegY,
        Self::PosY,
        Self::NegZ,
        Self::PosZ,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::NegX => "neg_x",
            Self::PosX => "pos_x",
            Self::NegY => "neg_y",
            Self::PosY => "pos_y",
            Self::NegZ => "neg_z",
            Self::PosZ => "pos_z",
        }
    }

    pub fn normal_axis(self) -> Axis3D {
        match self {
            Self::NegX | Self::PosX => Axis3D::X,
            Self::NegY | Self::PosY => Axis3D::Y,
            Self::NegZ | Self::PosZ => Axis3D::Z,
        }
    }

    /// Outward normal sign (`-1.0` for `Neg*`, `+1.0` for `Pos*`).
    pub fn sign(self) -> f64 {
        match self {
            Self::NegX | Self::NegY | Self::NegZ => -1.0,
            Self::PosX | Self::PosY | Self::PosZ => 1.0,
        }
    }

    /// Outward unit normal vector `(nx, ny, nz)`.
    pub fn outward_normal(self) -> [f64; 3] {
        let s = self.sign();
        match self.normal_axis() {
            Axis3D::X => [s, 0.0, 0.0],
            Axis3D::Y => [0.0, s, 0.0],
            Axis3D::Z => [0.0, 0.0, s],
        }
    }

    /// Right-handed tangential unit axes `(t1, t2)` such that `t1 x t2 = +normal_axis`.
    pub fn tangent_axes(self) -> (Axis3D, Axis3D) {
        match self.normal_axis() {
            Axis3D::X => (Axis3D::Y, Axis3D::Z),
            Axis3D::Y => (Axis3D::Z, Axis3D::X),
            Axis3D::Z => (Axis3D::X, Axis3D::Y),
        }
    }
}

/// Spatial extent of an [`NtffProbeSpec`], either an explicit cell box or a PML-inset box
/// resolved automatically on registration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NtffRegion {
    /// Explicit cell box `[offset .. offset + size)` with `1 <= offset` and
    /// `offset + size <= grid_size - 1`.
    Box {
        offset: Vector3<u32>,
        size: Vector3<u32>,
    },
    /// Automatically inset by `margin` cells inside the non-PML interior on every axis.
    InsetFromPml { margin: u32 },
}

/// Far-field samples in a period of the highest frequency. A sum over samples can't tell `f` from
/// `f_s - f`, with `f_s` the sampling rate. At 8 per period only what lies above 7 times the
/// highest frequency lands in the band, and a pulse has nothing left there.
pub const SAMPLES_PER_PERIOD: f64 = 8.0;

/// Declarative descriptor for a 6-face Huygens-box GPU running-DFT probe registered via
/// `sim.add_probe(spec)`.
#[derive(Clone, Debug, PartialEq)]
pub struct NtffProbeSpec {
    pub label: String,
    pub region: NtffRegion,
    pub offset: Vector3<u32>,
    pub size: Vector3<u32>,
    pub freqs_hz: Vec<f64>,
    /// Enabled mask ordered as `[NegX, PosX, NegY, PosY, NegZ, PosZ]`.
    pub faces: [bool; 6],
    /// Timesteps between samples. `sample_probe` can be called after every step: it does nothing
    /// until this many have passed since the last sample. Use 1, or few enough steps for
    /// [`steps_between_samples`](Self::steps_between_samples).
    pub sample_stride: usize,
    /// Per-sample exponential decay factor `d` in `(0, 1]` applied to the running DFT accumulator
    /// (`accum = accum * d + sample * e^{-j w t}`). Default `1.0` gives an exact un-decayed DFT;
    /// values `< 1.0` implement a leaky moving-window DFT suitable for live beam steering.
    pub decay: f32,
}

impl NtffProbeSpec {
    /// Explicit Huygens box spanning `[offset .. offset + size)` in cell indices.
    pub fn box_region(
        label: impl Into<String>,
        offset: Vector3<u32>,
        size: Vector3<u32>,
        freqs_hz: impl Into<Vec<f64>>,
    ) -> Self {
        Self {
            label: label.into(),
            region: NtffRegion::Box { offset, size },
            offset,
            size,
            freqs_hz: freqs_hz.into(),
            faces: [true; 6],
            sample_stride: 1,
            decay: 1.0,
        }
    }

    /// Huygens box automatically inset by `margin` cells inside the CPML inner boundary on all
    /// six sides (resolved against [`FieldData`] on registration).
    pub fn inset_from_pml(
        label: impl Into<String>,
        margin: u32,
        freqs_hz: impl Into<Vec<f64>>,
    ) -> Self {
        Self {
            label: label.into(),
            region: NtffRegion::InsetFromPml { margin },
            offset: Vector3::new(0, 0, 0),
            size: Vector3::new(0, 0, 0),
            freqs_hz: freqs_hz.into(),
            faces: [true; 6],
            sample_stride: 1,
            decay: 1.0,
        }
    }

    /// Select which of the 6 faces `[neg_x, pos_x, neg_y, pos_y, neg_z, pos_z]` are accumulated.
    pub fn with_faces(mut self, faces: [bool; 6]) -> Self {
        self.faces = faces;
        self
    }

    /// Set the timesteps between samples. See [`sample_stride`](Self::sample_stride).
    pub fn with_sample_stride(mut self, sample_stride: usize) -> Self {
        self.sample_stride = sample_stride;
        self
    }

    /// The most timesteps of `dt` seconds between samples that still give
    /// [`SAMPLES_PER_PERIOD`] of them in a period of `f_max_hz`, the highest frequency in the
    /// fields.
    pub fn steps_between_samples(f_max_hz: f64, dt: f64) -> usize {
        ((1.0 / (SAMPLES_PER_PERIOD * f_max_hz * dt)) as usize).max(1)
    }

    /// Set the per-sample exponential decay factor `d` in `(0, 1]` for a leaky DFT accumulator.
    pub fn with_decay(mut self, decay: f32) -> Self {
        self.decay = decay.clamp(1.0e-6, 1.0);
        self
    }

    pub fn resolve(mut self, field_data: &FieldData) -> FdtdResult<Self> {
        match self.region {
            NtffRegion::Box { offset, size } => {
                self.offset = offset;
                self.size = size;
            }
            NtffRegion::InsetFromPml { margin } => {
                let gs = field_data.grid_size;
                let mut offset = Vector3::new(0u32, 0, 0);
                let mut size = Vector3::new(0u32, 0, 0);
                for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
                    let n = gs.get_axis(axis);
                    let (t_neg, t_pos) = if field_data.pml.is_enabled() {
                        let t = field_data.pml.thickness.get_axis(axis);
                        (t.neg, t.pos)
                    } else {
                        (0, 0)
                    };
                    let start = (t_neg + margin as usize).max(1);
                    let end = n.saturating_sub((t_pos + margin as usize).max(1));
                    if end <= start {
                        return Err(FdtdError::InvalidProbe(format!(
                            "NTFF probe '{}' inset margin {} leaves no interior room on {:?} axis (grid={n}, pml=({t_neg},{t_pos}))",
                            self.label, margin, axis
                        )));
                    }
                    *offset.get_axis_mut(axis) = start as u32;
                    *size.get_axis_mut(axis) = (end - start) as u32;
                }
                self.offset = offset;
                self.size = size;
            }
        }
        self.validate(field_data.grid_size)?;
        Ok(self)
    }

    pub fn validate(&self, grid_size: Vector3<usize>) -> FdtdResult<()> {
        if self.freqs_hz.is_empty() {
            return Err(FdtdError::InvalidProbe(format!(
                "NTFF probe '{}' must specify at least one frequency",
                self.label
            )));
        }
        for &f in &self.freqs_hz {
            if !f.is_finite() || f <= 0.0 {
                return Err(FdtdError::InvalidProbe(format!(
                    "NTFF probe '{}' frequencies must be finite and > 0 (got {f})",
                    self.label
                )));
            }
        }
        if !self.faces.iter().any(|&en| en) {
            return Err(FdtdError::InvalidProbe(format!(
                "NTFF probe '{}' must have at least one enabled face",
                self.label
            )));
        }
        if self.sample_stride == 0 {
            return Err(FdtdError::InvalidProbe(format!(
                "NTFF probe '{}' sample_stride must be >= 1",
                self.label
            )));
        }
        for axis in [Axis3D::X, Axis3D::Y, Axis3D::Z] {
            let off = *self.offset.get_axis(axis) as usize;
            let sz = *self.size.get_axis(axis) as usize;
            let n = grid_size.get_axis(axis);
            if sz == 0 {
                return Err(FdtdError::InvalidProbe(format!(
                    "NTFF probe '{}' size must be >= 1 on every axis (got {:?})",
                    self.label, self.size
                )));
            }
            if off < 1 || off + sz > n.saturating_sub(1) {
                return Err(FdtdError::InvalidProbe(format!(
                    "NTFF probe '{}' {:?} range {}..{} must lie strictly inside 1..={} for Yee H-plane averaging",
                    self.label,
                    axis,
                    off,
                    off + sz,
                    n.saturating_sub(1)
                )));
            }
        }
        Ok(())
    }
}

/// Lightweight, `Clone`-able handle to a registered GPU NTFF Huygens-box probe.
#[derive(Clone, Debug)]
pub struct NtffProbeHandle {
    bank_id: u64,
    id: usize,
    spec: Arc<NtffProbeSpec>,
}

impl NtffProbeHandle {
    pub fn id(&self) -> usize {
        self.id
    }

    pub fn label(&self) -> &str {
        &self.spec.label
    }

    pub fn spec(&self) -> &NtffProbeSpec {
        &self.spec
    }

    /// Center of this NTFF Huygens box in grid-cell coordinates (`offset + 0.5 * size`).
    pub fn center_cells(&self) -> [f32; 3] {
        [
            self.spec.offset.x as f32 + 0.5 * self.spec.size.x as f32,
            self.spec.offset.y as f32 + 0.5 * self.spec.size.y as f32,
            self.spec.offset.z as f32 + 0.5 * self.spec.size.z as f32,
        ]
    }
}

/// Async ticket returned by `sim.sample_probe(&ntff)` (`Empty`) and `sim.flush_probe(&ntff)`
/// (`Pending`), following the exact same contract as [`crate::ProbeTicket`].
pub enum NtffTicket {
    Empty,
    Pending(GpuReadback<NtffSurfaceData>),
}

impl NtffTicket {
    pub fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    pub fn is_consumed(&self) -> bool {
        match self {
            Self::Empty => false,
            Self::Pending(rb) => rb.is_consumed(),
        }
    }

    pub fn try_take(&mut self) -> Result<Option<NtffSurfaceData>, GpuError> {
        match self {
            Self::Empty => Ok(None),
            Self::Pending(rb) => rb.try_take(),
        }
    }

    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
        match self {
            Self::Empty => f(),
            Self::Pending(rb) => rb.on_ready(f),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(self) -> Result<Option<NtffSurfaceData>, GpuError> {
        match self {
            Self::Empty => Ok(None),
            Self::Pending(rb) => rb.wait_blocking().map(Some),
        }
    }
}

impl Future for NtffTicket {
    type Output = Result<Option<NtffSurfaceData>, GpuError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match self.get_mut() {
            Self::Empty => Poll::Ready(Ok(None)),
            Self::Pending(rb) => Pin::new(rb).poll(cx).map(|res| res.map(Some)),
        }
    }
}

/// Async ticket returned by `Simulation::eval_ntff_far_field` / `eval_ntff_phi_cut` /
/// `eval_ntff_theta_cut` backed directly by a GPU reduction readback (`GpuReadback<FarFieldResult>`).
pub struct FarFieldTicket {
    readback: GpuReadback<FarFieldResult>,
}

impl FarFieldTicket {
    pub fn is_consumed(&self) -> bool {
        self.readback.is_consumed()
    }

    pub fn try_take(&mut self) -> Result<Option<FarFieldResult>, GpuError> {
        self.readback.try_take()
    }

    pub fn on_ready(&self, f: impl FnOnce() + Send + 'static) {
        self.readback.on_ready(f);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn wait_blocking(self) -> Result<FarFieldResult, GpuError> {
        self.readback.wait_blocking()
    }
}

impl Future for FarFieldTicket {
    type Output = Result<FarFieldResult, GpuError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.readback).poll(cx)
    }
}

/// Decoded SI tangential field phasors on one face of a Huygens box.
///
/// Arrays `e1`, `e2`, `h1`, `h2` have shape `(num_freqs, v_len, u_len)` flattened in row-major
/// order `[f * (v_len * u_len) + lv * u_len + lu]`, already converted to physical SI units
/// (`V/m` and `A/m`) and Yee `dt / 2` time-aligned.
#[derive(Clone, Debug)]
pub struct FacePhasors {
    pub face: NtffFace,
    pub u_len: usize,
    pub v_len: usize,
    pub num_freqs: usize,
    /// Physical cell centers `[x, y, z]` in meters, length `v_len * u_len`.
    pub centers_m: Vec<[f64; 3]>,
    /// Physical cell areas `dS = du * dv` in `m^2`, length `v_len * u_len`.
    pub areas_m2: Vec<f64>,
    /// Tangential `E_t1` phasors (`V/m * s`), length `num_freqs * v_len * u_len`.
    pub e1: Vec<Complex64>,
    /// Tangential `E_t2` phasors (`V/m * s`), length `num_freqs * v_len * u_len`.
    pub e2: Vec<Complex64>,
    /// Tangential `H_t1` phasors (`A/m * s`), length `num_freqs * v_len * u_len`.
    pub h1: Vec<Complex64>,
    /// Tangential `H_t2` phasors (`A/m * s`), length `num_freqs * v_len * u_len`.
    pub h2: Vec<Complex64>,
}

/// Far-field radiation pattern evaluated from an [`NtffSurfaceData`] snapshot at arbitrary
/// observation angles `(theta_rad, phi_rad)` and all recorded frequencies.
///
/// All 2D arrays have shape `(num_freqs, num_angles)` flattened row-major `[f * num_angles + a]`.
#[derive(Clone, Debug)]
pub struct FarFieldResult {
    pub freqs_hz: Vec<f64>,
    pub theta_rad: Vec<f64>,
    pub phi_rad: Vec<f64>,
    /// Far-field `r * exp(+j*k0*r) * E_theta` (`V * s`), shape `(num_freqs, num_angles)`.
    pub e_theta: Vec<Complex64>,
    /// Far-field `r * exp(+j*k0*r) * E_phi` (`V * s`), shape `(num_freqs, num_angles)`.
    pub e_phi: Vec<Complex64>,
    /// Radiation intensity `U(theta, phi) = (|E_theta|^2 + |E_phi|^2) / (2 * eta_0)` (`W/sr * s^2`).
    pub u_intensity: Vec<f64>,
    /// Linear directivity `D(theta, phi) = 4*pi * U / P_rad`, shape `(num_freqs, num_angles)`.
    pub directivity: Vec<f64>,
    /// Directivity in dBi (`10 * log10(D)`), floored at `-60.0 dBi`, shape `(num_freqs, num_angles)`.
    pub directivity_dbi: Vec<f64>,
    /// Closed-surface Poynting radiated power `P_rad(f)` (`W * s^2`), length `num_freqs`.
    pub radiated_power: Vec<f64>,
}

impl FarFieldResult {
    /// Computes realized gain in dBi given the incident power spectrum `p_inc(f)` (`W * s^2`,
    /// e.g. `0.5 * |a1(f)|^2 * dt^2`) at each frequency.
    pub fn realized_gain_dbi(&self, p_inc: &[f64]) -> Vec<f64> {
        let nf = self.freqs_hz.len();
        let na = self.theta_rad.len();
        assert_eq!(p_inc.len(), nf, "p_inc length must match freqs_hz length");
        let mut out = vec![-60.0; nf * na];
        for f in 0..nf {
            let pin = p_inc[f];
            if pin <= 0.0 || !pin.is_finite() {
                continue;
            }
            for a in 0..na {
                let g = (4.0 * PI * self.u_intensity[f * na + a]) / pin;
                out[f * na + a] = if g > 1e-6 { 10.0 * g.log10() } else { -60.0 };
            }
        }
        out
    }
}

/// Decoded 6-face Huygens-surface DFT phasor snapshot produced by [`NtffTicket`].
///
/// Users can inspect `faces` directly for custom post-processing OR call [`Self::radiated_power`],
/// [`Self::far_field`], [`Self::phi_cut`], or [`Self::theta_cut`].
#[derive(Clone, Debug)]
pub struct NtffSurfaceData {
    pub label: String,
    pub freqs_hz: Vec<f64>,
    pub dt: f64,
    pub sample_stride: usize,
    pub num_samples: usize,
    pub box_center_m: [f64; 3],
    pub faces: Vec<FacePhasors>,
}

impl NtffSurfaceData {
    /// Looks up a decoded face by [`NtffFace`].
    pub fn face(&self, face: NtffFace) -> Option<&FacePhasors> {
        self.faces.iter().find(|f| f.face == face)
    }

    /// Closed-surface outward Poynting radiated power `P_rad(f) = 0.5 * Re ∫ (E x H*) · n dS`
    /// for every frequency in `self.freqs_hz`.
    pub fn radiated_power(&self) -> Vec<f64> {
        let nf = self.freqs_hz.len();
        let mut p_rad = vec![0.0f64; nf];
        for fp in &self.faces {
            let s = fp.face.sign();
            let n_cells = fp.u_len * fp.v_len;
            for (f, p_slot) in p_rad.iter_mut().enumerate() {
                let base = f * n_cells;
                let mut face_sum = 0.0f64;
                for c in 0..n_cells {
                    let e1 = fp.e1[base + c];
                    let e2 = fp.e2[base + c];
                    let h1 = fp.h1[base + c];
                    let h2 = fp.h2[base + c];
                    // (E x H*) · n = s * (E_t1 * H_t2* - E_t2 * H_t1*)
                    let cross_re = (e1 * h2.conj() - e2 * h1.conj()).re;
                    face_sum += s * cross_re * fp.areas_m2[c];
                }
                *p_slot += 0.5 * face_sum;
            }
        }
        p_rad
    }

    /// Evaluates the exact frequency-domain Huygens near-to-far-field transform at every pair
    /// `(theta_rad[a], phi_rad[a])` across all recorded frequencies.
    pub fn far_field(&self, theta_rad: &[f64], phi_rad: &[f64]) -> FarFieldResult {
        assert_eq!(
            theta_rad.len(),
            phi_rad.len(),
            "theta_rad and phi_rad must have identical length"
        );
        let nf = self.freqs_hz.len();
        let na = theta_rad.len();
        let p_rad = self.radiated_power();

        // Precompute spherical basis vectors (r_hat, theta_hat, phi_hat) for each angle
        let mut r_hat = Vec::with_capacity(na);
        let mut th_hat = Vec::with_capacity(na);
        let mut ph_hat = Vec::with_capacity(na);
        for a in 0..na {
            let (st, ct) = theta_rad[a].sin_cos();
            let (sp, cp) = phi_rad[a].sin_cos();
            r_hat.push([st * cp, st * sp, ct]);
            th_hat.push([ct * cp, ct * sp, -st]);
            ph_hat.push([-sp, cp, 0.0]);
        }

        let mut e_theta = vec![Complex64::ZERO; nf * na];
        let mut e_phi = vec![Complex64::ZERO; nf * na];
        let mut u_intensity = vec![0.0f64; nf * na];
        let mut directivity = vec![0.0f64; nf * na];
        let mut directivity_dbi = vec![-60.0f64; nf * na];

        let mut n_vec = vec![[Complex64::ZERO; 3]; na];
        let mut l_vec = vec![[Complex64::ZERO; 3]; na];

        let cx = self.box_center_m[0];
        let cy = self.box_center_m[1];
        let cz = self.box_center_m[2];

        for f in 0..nf {
            let k0 = 2.0 * PI * self.freqs_hz[f] / C0_SI;
            n_vec.fill([Complex64::ZERO; 3]);
            l_vec.fill([Complex64::ZERO; 3]);

            for fp in &self.faces {
                let s = fp.face.sign();
                let (t1_ax, t2_ax) = fp.face.tangent_axes();
                let t1_idx = axis_index(t1_ax);
                let t2_idx = axis_index(t2_ax);
                let n_cells = fp.u_len * fp.v_len;
                let base = f * n_cells;

                for c in 0..n_cells {
                    let area = fp.areas_m2[c];
                    let e1 = fp.e1[base + c];
                    let e2 = fp.e2[base + c];
                    let h1 = fp.h1[base + c];
                    let h2 = fp.h2[base + c];

                    // J_s = n x H = (-s * H_t2) t1 + (+s * H_t1) t2
                    let j1 = h2.scale(-s * area);
                    let j2 = h1.scale(s * area);
                    // M_s = -n x E = (+s * E_t2) t1 + (-s * E_t1) t2
                    let m1 = e2.scale(s * area);
                    let m2 = e1.scale(-s * area);

                    let rx = fp.centers_m[c][0] - cx;
                    let ry = fp.centers_m[c][1] - cy;
                    let rz = fp.centers_m[c][2] - cz;

                    for a in 0..na {
                        let r = r_hat[a];
                        let phase = k0 * (r[0] * rx + r[1] * ry + r[2] * rz);
                        let exp_p = Complex64::cis(phase);
                        n_vec[a][t1_idx] += j1 * exp_p;
                        n_vec[a][t2_idx] += j2 * exp_p;
                        l_vec[a][t1_idx] += m1 * exp_p;
                        l_vec[a][t2_idx] += m2 * exp_p;
                    }
                }
            }

            let pre = Complex64::new(0.0, -k0 / (4.0 * PI));
            let pr = p_rad[f];
            for a in 0..na {
                let nv = n_vec[a];
                let lv = l_vec[a];
                let th = th_hat[a];
                let ph = ph_hat[a];

                let n_th = nv[0].scale(th[0]) + nv[1].scale(th[1]) + nv[2].scale(th[2]);
                let n_ph = nv[0].scale(ph[0]) + nv[1].scale(ph[1]) + nv[2].scale(ph[2]);
                let l_th = lv[0].scale(th[0]) + lv[1].scale(th[1]) + lv[2].scale(th[2]);
                let l_ph = lv[0].scale(ph[0]) + lv[1].scale(ph[1]) + lv[2].scale(ph[2]);

                let eth = pre * (n_th.scale(ETA_0_SI) + l_ph);
                let eph = pre * (n_ph.scale(ETA_0_SI) - l_th);
                let u = (eth.norm_sqr() + eph.norm_sqr()) / (2.0 * ETA_0_SI);

                let idx = f * na + a;
                e_theta[idx] = eth;
                e_phi[idx] = eph;
                u_intensity[idx] = u;
                if pr > 0.0 && pr.is_finite() {
                    let d = (4.0 * PI * u) / pr;
                    directivity[idx] = d;
                    directivity_dbi[idx] = if d > 1e-6 { 10.0 * d.log10() } else { -60.0 };
                }
            }
        }

        FarFieldResult {
            freqs_hz: self.freqs_hz.clone(),
            theta_rad: theta_rad.to_vec(),
            phi_rad: phi_rad.to_vec(),
            e_theta,
            e_phi,
            u_intensity,
            directivity,
            directivity_dbi,
            radiated_power: p_rad,
        }
    }

    /// Convenience elevation cut at fixed azimuth `phi_rad` spanning `theta in [0, pi]`
    /// (`n_theta` evenly spaced samples).
    pub fn phi_cut(&self, phi_rad: f64, n_theta: usize) -> FarFieldResult {
        let n = n_theta.max(2);
        let theta: Vec<f64> = (0..n)
            .map(|i| PI * (i as f64) / ((n - 1) as f64))
            .collect();
        let phi = vec![phi_rad; n];
        self.far_field(&theta, &phi)
    }

    /// Convenience azimuth cut at fixed elevation `theta_rad` spanning `phi in [0, 2*pi]`
    /// (`n_phi` evenly spaced samples).
    pub fn theta_cut(&self, theta_rad: f64, n_phi: usize) -> FarFieldResult {
        let n = n_phi.max(2);
        let theta = vec![theta_rad; n];
        let phi: Vec<f64> = (0..n)
            .map(|i| 2.0 * PI * (i as f64) / ((n - 1) as f64))
            .collect();
        self.far_field(&theta, &phi)
    }
}

fn axis_index(axis: Axis3D) -> usize {
    match axis {
        Axis3D::X => 0,
        Axis3D::Y => 1,
        Axis3D::Z => 2,
    }
}

/// Precomputed per-face geometry metadata used when decoding the GPU DFT accumulator buffer.
#[derive(Clone)]
struct FaceLayout {
    face: NtffFace,
    u_len: usize,
    v_len: usize,
    accum_base_f32: usize,
    centers_m: Vec<[f64; 3]>,
    areas_m2: Vec<f64>,
    inv_du: Vec<f64>,
    inv_dv: Vec<f64>,
    inv_dual_du: Vec<f64>,
    inv_dual_dv: Vec<f64>,
}

struct RegisteredFaceGpu {
    layout: FaceLayout,
    _params_buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

struct RegisteredNtffProbe {
    spec: Arc<NtffProbeSpec>,
    faces: Vec<RegisteredFaceGpu>,
    trig_buffer: wgpu::Buffer,
    accum_buffer: wgpu::Buffer,
    cells_buffer: wgpu::Buffer,
    total_cells: usize,
    total_f32: usize,
    box_center_m: [f64; 3],
    dt: f64,
    num_samples: usize,
    last_sample_time: Option<f64>,
}

struct FarFieldGpuDecoder {
    freqs_hz: Vec<f64>,
    theta_rad: Vec<f64>,
    phi_rad: Vec<f64>,
}

impl ReadbackDecoder for FarFieldGpuDecoder {
    type Output = FarFieldResult;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let raw: &[f32] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("NTFF far-field cast failed: {err}")))?;
        let nf = self.freqs_hz.len();
        let na = self.theta_rad.len();
        let expected_f32 = nf + 4 * nf * na;
        if raw.len() != expected_f32 {
            return Err(GpuError::Validation(format!(
                "NTFF far-field readback length mismatch: expected {expected_f32} f32s, got {}",
                raw.len()
            )));
        }

        let radiated_power: Vec<f64> = raw[..nf].iter().map(|&v| v as f64).collect();
        let ff_raw = &raw[nf..];

        let mut e_theta = Vec::with_capacity(nf * na);
        let mut e_phi = Vec::with_capacity(nf * na);
        let mut u_intensity = Vec::with_capacity(nf * na);
        let mut directivity = Vec::with_capacity(nf * na);
        let mut directivity_dbi = Vec::with_capacity(nf * na);

        for (f, &pr) in radiated_power.iter().enumerate() {
            for a in 0..na {
                let idx = f * na + a;
                let base = idx * 4;
                let eth = Complex64::new(ff_raw[base] as f64, ff_raw[base + 1] as f64);
                let eph = Complex64::new(ff_raw[base + 2] as f64, ff_raw[base + 3] as f64);
                let u = (eth.norm_sqr() + eph.norm_sqr()) / (2.0 * ETA_0_SI);
                e_theta.push(eth);
                e_phi.push(eph);
                u_intensity.push(u);
                if pr > 0.0 && pr.is_finite() {
                    let d = (4.0 * PI * u) / pr;
                    directivity.push(d);
                    directivity_dbi.push(if d > 1e-6 { 10.0 * d.log10() } else { -60.0 });
                } else {
                    directivity.push(0.0);
                    directivity_dbi.push(-60.0);
                }
            }
        }

        Ok(FarFieldResult {
            freqs_hz: self.freqs_hz,
            theta_rad: self.theta_rad,
            phi_rad: self.phi_rad,
            e_theta,
            e_phi,
            u_intensity,
            directivity,
            directivity_dbi,
            radiated_power,
        })
    }
}

struct NtffSurfaceDecoder {
    label: String,
    freqs_hz: Vec<f64>,
    dt: f64,
    sample_stride: usize,
    num_samples: usize,
    box_center_m: [f64; 3],
    layouts: Vec<FaceLayout>,
}

impl ReadbackDecoder for NtffSurfaceDecoder {
    type Output = NtffSurfaceData;

    fn decode(self, mapped: &[u8]) -> Result<Self::Output, GpuError> {
        let raw: &[f32] = bytemuck::try_cast_slice(mapped)
            .map_err(|err| GpuError::Validation(format!("NTFF accumulator cast failed: {err}")))?;

        let nf = self.freqs_hz.len();
        let dt_eff = self.dt * (self.sample_stride as f64);
        // Align I(t + dt/2) back by dt/2 to t, and apply EC-FDTD minus sign (H = -I / dual_len).
        let h_phase_and_sign: Vec<Complex64> = self
            .freqs_hz
            .iter()
            .map(|&f| Complex64::cis(-PI * f * self.dt).scale(-dt_eff))
            .collect();

        let mut faces = Vec::with_capacity(self.layouts.len());
        for lay in self.layouts {
            let n_cells = lay.u_len * lay.v_len;
            let total = nf * n_cells;
            let mut e1 = Vec::with_capacity(total);
            let mut e2 = Vec::with_capacity(total);
            let mut h1 = Vec::with_capacity(total);
            let mut h2 = Vec::with_capacity(total);

            for (f, &h_scale) in h_phase_and_sign.iter().enumerate() {
                for c in 0..n_cells {
                    let base = lay.accum_base_f32 + (f * n_cells + c) * 8;
                    let v1 = Complex64::new(raw[base] as f64, raw[base + 1] as f64);
                    let v2 = Complex64::new(raw[base + 2] as f64, raw[base + 3] as f64);
                    let i1 = Complex64::new(raw[base + 4] as f64, raw[base + 5] as f64);
                    let i2 = Complex64::new(raw[base + 6] as f64, raw[base + 7] as f64);

                    e1.push(v1.scale(dt_eff * lay.inv_du[c]));
                    e2.push(v2.scale(dt_eff * lay.inv_dv[c]));
                    h1.push((i1 * h_scale).scale(lay.inv_dual_du[c]));
                    h2.push((i2 * h_scale).scale(lay.inv_dual_dv[c]));
                }
            }

            faces.push(FacePhasors {
                face: lay.face,
                u_len: lay.u_len,
                v_len: lay.v_len,
                num_freqs: nf,
                centers_m: lay.centers_m,
                areas_m2: lay.areas_m2,
                e1,
                e2,
                h1,
                h2,
            });
        }

        Ok(NtffSurfaceData {
            label: self.label,
            freqs_hz: self.freqs_hz,
            dt: self.dt,
            sample_stride: self.sample_stride,
            num_samples: self.num_samples,
            box_center_m: self.box_center_m,
            faces,
        })
    }
}

/// Manages all registered GPU NTFF Huygens-box probes for a [`crate::Simulation`].
pub struct NtffBank {
    bank_id: u64,
    device: wgpu::Device,
    kernel: Option<KernelAccumulateNtffDft>,
    eval_kernel: Option<KernelEvalNtffFarField>,
    probes: Vec<RegisteredNtffProbe>,
}

impl NtffBank {
    pub fn new(device: wgpu::Device) -> Self {
        Self {
            bank_id: NEXT_NTFF_BANK_ID.fetch_add(1, Ordering::Relaxed),
            device,
            kernel: None,
            eval_kernel: None,
            probes: Vec::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.probes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.probes.is_empty()
    }

    /// Returns resolved [`NtffProbeSpec`] metadata for every registered NTFF Huygens box.
    pub fn probe_specs(&self) -> Vec<NtffProbeSpec> {
        self.probes.iter().map(|p| (*p.spec).clone()).collect()
    }

    pub fn add_probe(
        &mut self,
        field_data: &FieldData,
        spec: NtffProbeSpec,
    ) -> FdtdResult<NtffProbeHandle> {
        gpu_common::profile_scope!("NtffBank::add_probe");
        let spec = spec.resolve(field_data)?;
        let kernel = self
            .kernel
            .get_or_insert_with(|| KernelAccumulateNtffDft::new(self.device.clone()));

        let nf = spec.freqs_hz.len();
        let x_lines = &field_data.x_lines_cpu;
        let y_lines = &field_data.y_lines_cpu;
        let z_lines = &field_data.z_lines_cpu;

        let x0 = spec.offset.x as usize;
        let x1 = x0 + spec.size.x as usize;
        let y0 = spec.offset.y as usize;
        let y1 = y0 + spec.size.y as usize;
        let z0 = spec.offset.z as usize;
        let z1 = z0 + spec.size.z as usize;

        let box_center_m = [
            0.5 * (x_lines[x0] as f64 + x_lines[x1] as f64),
            0.5 * (y_lines[y0] as f64 + y_lines[y1] as f64),
            0.5 * (z_lines[z0] as f64 + z_lines[z1] as f64),
        ];

        // Compute per-face layouts and total accumulator buffer size
        let mut layouts = Vec::new();
        let mut total_f32 = 0usize;
        for (face_idx, &face) in NtffFace::ALL.iter().enumerate() {
            if !spec.faces[face_idx] {
                continue;
            }
            let layout = build_face_layout(
                face,
                spec.offset,
                spec.size,
                x_lines,
                y_lines,
                z_lines,
                total_f32,
            );
            total_f32 += nf * layout.u_len * layout.v_len * 8;
            layouts.push(layout);
        }

        let accum_bytes = (total_f32.max(1) * std::mem::size_of::<f32>()) as u64;
        let accum_buffer = self.device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("ntff_accum:{}", spec.label)),
            size: accum_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let trig_bytes = (nf.max(1) * 2 * std::mem::size_of::<f32>()) as u64;
        let trig_buffer = self.device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some(&format!("ntff_trig:{}", spec.label)),
            size: trig_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Precompute static per-cell geometry buffer in VRAM once for GPU far-field reductions
        let mut cell_geoms = Vec::new();
        for lay in &layouts {
            let (t1_ax, t2_ax) = lay.face.tangent_axes();
            let t1_axis = axis_index(t1_ax) as u32;
            let t2_axis = axis_index(t2_ax) as u32;
            let face_sign = lay.face.sign() as f32;
            let face_cells = (lay.u_len * lay.v_len) as u32;
            let face_accum_base = lay.accum_base_f32 as u32;
            for c in 0..(lay.u_len * lay.v_len) {
                cell_geoms.push(NtffCellGeom {
                    rel_pos: [
                        (lay.centers_m[c][0] - box_center_m[0]) as f32,
                        (lay.centers_m[c][1] - box_center_m[1]) as f32,
                        (lay.centers_m[c][2] - box_center_m[2]) as f32,
                    ],
                    area_m2: lay.areas_m2[c] as f32,
                    inv_du: lay.inv_du[c] as f32,
                    inv_dv: lay.inv_dv[c] as f32,
                    inv_dual_du: lay.inv_dual_du[c] as f32,
                    inv_dual_dv: lay.inv_dual_dv[c] as f32,
                    t1_axis,
                    t2_axis,
                    face_sign,
                    face_accum_base,
                    face_cells,
                    local_cell: c as u32,
                    _pad0: 0,
                    _pad1: 0,
                });
            }
        }
        let total_cells = cell_geoms.len();
        let cells_buffer = self
            .device
            .tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&format!("ntff_cells:{}", spec.label)),
                contents: bytemuck::cast_slice(&cell_geoms),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let gs = field_data.grid_size;
        let mut faces_gpu = Vec::with_capacity(layouts.len());
        for layout in layouts {
            let (axis_u32, plane_index, u_start, v_start, vt1, vt2, it1, it2) = match layout.face {
                NtffFace::NegX => (
                    0u32,
                    spec.offset.x,
                    spec.offset.y,
                    spec.offset.z,
                    &field_data.voltage.y,
                    &field_data.voltage.z,
                    &field_data.current.y,
                    &field_data.current.z,
                ),
                NtffFace::PosX => (
                    0u32,
                    spec.offset.x + spec.size.x,
                    spec.offset.y,
                    spec.offset.z,
                    &field_data.voltage.y,
                    &field_data.voltage.z,
                    &field_data.current.y,
                    &field_data.current.z,
                ),
                NtffFace::NegY => (
                    1u32,
                    spec.offset.y,
                    spec.offset.z,
                    spec.offset.x,
                    &field_data.voltage.z,
                    &field_data.voltage.x,
                    &field_data.current.z,
                    &field_data.current.x,
                ),
                NtffFace::PosY => (
                    1u32,
                    spec.offset.y + spec.size.y,
                    spec.offset.z,
                    spec.offset.x,
                    &field_data.voltage.z,
                    &field_data.voltage.x,
                    &field_data.current.z,
                    &field_data.current.x,
                ),
                NtffFace::NegZ => (
                    2u32,
                    spec.offset.z,
                    spec.offset.x,
                    spec.offset.y,
                    &field_data.voltage.x,
                    &field_data.voltage.y,
                    &field_data.current.x,
                    &field_data.current.y,
                ),
                NtffFace::PosZ => (
                    2u32,
                    spec.offset.z + spec.size.z,
                    spec.offset.x,
                    spec.offset.y,
                    &field_data.voltage.x,
                    &field_data.voltage.y,
                    &field_data.current.x,
                    &field_data.current.y,
                ),
            };

            let params = NtffFaceParams {
                grid_size_x: gs.x as u32,
                grid_size_y: gs.y as u32,
                grid_size_z: gs.z as u32,
                axis: axis_u32,
                plane_index,
                u_start,
                u_len: layout.u_len as u32,
                v_start,
                v_len: layout.v_len as u32,
                num_freqs: nf as u32,
                accum_base_f32: layout.accum_base_f32 as u32,
                decay: spec.decay,
            };
            let params_buffer = self
                .device
                .tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(&format!("ntff_params:{}:{}", spec.label, layout.face.name())),
                    contents: bytemuck::bytes_of(&params),
                    usage: wgpu::BufferUsages::UNIFORM,
                });

            let bind_group = kernel.create_bind_group(
                &params_buffer,
                vt1,
                vt2,
                it1,
                it2,
                &trig_buffer,
                &accum_buffer,
            );
            faces_gpu.push(RegisteredFaceGpu {
                layout,
                _params_buffer: params_buffer,
                bind_group,
            });
        }

        let id = self.probes.len();
        let spec_arc = Arc::new(spec);
        self.probes.push(RegisteredNtffProbe {
            spec: Arc::clone(&spec_arc),
            faces: faces_gpu,
            trig_buffer,
            accum_buffer,
            cells_buffer,
            total_cells,
            total_f32,
            box_center_m,
            dt: field_data.dt,
            num_samples: 0,
            last_sample_time: None,
        });

        Ok(NtffProbeHandle {
            bank_id: self.bank_id,
            id,
            spec: spec_arc,
        })
    }

    fn validate_handle(&self, handle: &NtffProbeHandle) -> Result<usize, GpuError> {
        if handle.bank_id != self.bank_id || handle.id >= self.probes.len() {
            return Err(GpuError::Validation(format!(
                "NtffProbeHandle '{}' does not belong to this Simulation",
                handle.label()
            )));
        }
        Ok(handle.id)
    }

    /// Enqueues one running-DFT accumulation step at `time` onto `stream` (zero CPU readback).
    pub fn sample_probe(
        &mut self,
        stream: &GpuStream,
        handle: &NtffProbeHandle,
        time: f64,
    ) -> Result<NtffTicket, GpuError> {
        let id = self.validate_handle(handle)?;
        let kernel = self
            .kernel
            .as_ref()
            .expect("NTFF kernel initialized on add_probe");
        let probe = &mut self.probes[id];

        // Half a step of slack for rounding.
        let wait = (probe.spec.sample_stride as f64 - 0.5) * probe.dt;
        if probe.last_sample_time.is_some_and(|last| time - last < wait) {
            return Ok(NtffTicket::Empty);
        }
        probe.last_sample_time = Some(time);

        // Precompute exact f64 (cos(-2*pi*f*t), sin(-2*pi*f*t)) on CPU to eliminate f32 phase drift.
        let mut trig = Vec::with_capacity(probe.spec.freqs_hz.len() * 2);
        for &f in &probe.spec.freqs_hz {
            let phase = -2.0 * PI * f * time;
            let (s, c) = phase.sin_cos();
            trig.push(c as f32);
            trig.push(s as f32);
        }
        stream.stage_write(&probe.trig_buffer, 0, bytemuck::cast_slice(&trig))?;

        stream.with_encoder(|encoder| {
            let mut pass = gpu_common::profiler::begin_compute_pass(
                encoder,
                Some("ntff_accumulate_dft"),
            );
            for face_gpu in &probe.faces {
                kernel.dispatch(
                    &mut pass,
                    &face_gpu.bind_group,
                    face_gpu.layout.u_len as u32,
                    face_gpu.layout.v_len as u32,
                );
            }
        });
        probe.num_samples += 1;
        Ok(NtffTicket::Empty)
    }

    /// Enqueues a non-destructive async snapshot readback of the accumulated DFT phasors.
    pub fn flush_probe(
        &mut self,
        stream: &GpuStream,
        handle: &NtffProbeHandle,
    ) -> Result<NtffTicket, GpuError> {
        let id = self.validate_handle(handle)?;
        let probe = &self.probes[id];
        let byte_len = (probe.total_f32 * std::mem::size_of::<f32>()) as u64;
        let decoder = NtffSurfaceDecoder {
            label: probe.spec.label.clone(),
            freqs_hz: probe.spec.freqs_hz.clone(),
            dt: probe.dt,
            sample_stride: probe.spec.sample_stride,
            num_samples: probe.num_samples,
            box_center_m: probe.box_center_m,
            layouts: probe.faces.iter().map(|f| f.layout.clone()).collect(),
        };
        let rb = stream.read_buffer(&probe.accum_buffer, 0, byte_len, decoder)?;
        Ok(NtffTicket::Pending(rb))
    }

    /// Enqueues a full-GPU far-field reduction directly from the VRAM DFT accumulator buffer,
    /// returning an async [`FarFieldTicket`] that copies only `(P_rad, E_theta, E_phi)` to CPU.
    pub fn eval_far_field(
        &mut self,
        stream: &GpuStream,
        handle: &NtffProbeHandle,
        theta_rad: &[f64],
        phi_rad: &[f64],
        freq_indices: Option<&[usize]>,
    ) -> Result<FarFieldTicket, GpuError> {
        let id = self.validate_handle(handle)?;
        if theta_rad.is_empty() || theta_rad.len() != phi_rad.len() {
            return Err(GpuError::Validation(format!(
                "theta_rad ({}) and phi_rad ({}) must be non-empty and have identical length",
                theta_rad.len(),
                phi_rad.len()
            )));
        }

        let probe = &self.probes[id];
        let total_freqs = probe.spec.freqs_hz.len();
        let selected_indices: Vec<usize> = match freq_indices {
            Some(indices) => {
                if indices.is_empty() {
                    return Err(GpuError::Validation(
                        "freq_indices must be non-empty when specified".to_owned(),
                    ));
                }
                for &fi in indices {
                    if fi >= total_freqs {
                        return Err(GpuError::Validation(format!(
                            "freq_index {fi} out of bounds for NTFF probe '{}' ({total_freqs} frequencies)",
                            probe.spec.label
                        )));
                    }
                }
                indices.to_vec()
            }
            None => (0..total_freqs).collect(),
        };

        let nf = selected_indices.len();
        let na = theta_rad.len();
        if na > 65535 || nf > 65535 {
            return Err(GpuError::Validation(format!(
                "GPU far-field query ({na} angles, {nf} freqs) exceeds WebGPU workgroup dimension limit (65535)"
            )));
        }

        let eval_kernel = self
            .eval_kernel
            .get_or_insert_with(|| KernelEvalNtffFarField::new(self.device.clone()));

        let dt_eff = probe.dt * (probe.spec.sample_stride as f64);
        let mut selected_freqs_hz = Vec::with_capacity(nf);
        let mut freq_descs = Vec::with_capacity(nf);
        for &fi in &selected_indices {
            let f_hz = probe.spec.freqs_hz[fi];
            selected_freqs_hz.push(f_hz);
            let h_scale = Complex64::cis(-PI * f_hz * probe.dt).scale(-dt_eff);
            freq_descs.push(NtffFreqDesc {
                orig_freq_idx: fi as u32,
                k0: (2.0 * PI * f_hz / C0_SI) as f32,
                dt_eff: dt_eff as f32,
                h_cos: h_scale.re as f32,
                h_sin: h_scale.im as f32,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            });
        }

        let mut angle_descs = Vec::with_capacity(na);
        for a in 0..na {
            let (st, ct) = theta_rad[a].sin_cos();
            let (sp, cp) = phi_rad[a].sin_cos();
            angle_descs.push(NtffAngleDesc {
                r_hat: [(st * cp) as f32, (st * sp) as f32, ct as f32],
                _pad0: 0.0,
                th_hat: [(ct * cp) as f32, (ct * sp) as f32, (-st) as f32],
                _pad1: 0.0,
                ph_hat: [(-sp) as f32, cp as f32, 0.0],
                _pad2: 0.0,
            });
        }

        let params = NtffEvalParams {
            total_cells: probe.total_cells as u32,
            num_angles: na as u32,
            num_eval_freqs: nf as u32,
            _pad: 0,
        };
        let params_buf = self
            .device
            .tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntff_eval_params"),
                contents: bytemuck::bytes_of(&params),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let freqs_buf = self
            .device
            .tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntff_eval_freqs"),
                contents: bytemuck::cast_slice(&freq_descs),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let angles_buf = self
            .device
            .tracked_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("ntff_eval_angles"),
                contents: bytemuck::cast_slice(&angle_descs),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let p_rad_bytes = (nf * std::mem::size_of::<f32>()) as u64;
        let ff_bytes = (nf * na * 4 * std::mem::size_of::<f32>()) as u64;
        let p_rad_out = self.device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some("ntff_eval_p_rad_out"),
            size: p_rad_bytes.max(4),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let ff_out = self.device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some("ntff_eval_ff_out"),
            size: ff_bytes.max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let packed_bytes = p_rad_bytes + ff_bytes;
        let packed_out = self.device.tracked_buffer(&wgpu::BufferDescriptor {
            label: Some("ntff_eval_packed_out"),
            size: packed_bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bind_group = eval_kernel.create_bind_group(
            &params_buf,
            &probe.accum_buffer,
            &probe.cells_buffer,
            &freqs_buf,
            &angles_buf,
            &p_rad_out,
            &ff_out,
        );

        stream.with_encoder(|encoder| {
            {
                let mut pass = gpu_common::profiler::begin_compute_pass(
                    encoder,
                    Some("ntff_eval_far_field"),
                );
                eval_kernel.dispatch_all(&mut pass, &bind_group, na as u32, nf as u32);
            }
            encoder.copy_buffer_to_buffer(&p_rad_out, 0, &packed_out, 0, p_rad_bytes);
            encoder.copy_buffer_to_buffer(&ff_out, 0, &packed_out, p_rad_bytes, ff_bytes);
        });

        let decoder = FarFieldGpuDecoder {
            freqs_hz: selected_freqs_hz,
            theta_rad: theta_rad.to_vec(),
            phi_rad: phi_rad.to_vec(),
        };
        let readback = stream.read_buffer(&packed_out, 0, packed_bytes, decoder)?;
        Ok(FarFieldTicket { readback })
    }

    /// Zeroes all GPU DFT accumulators in stream order (called by `Simulation::reset_fields`).
    pub fn reset(&mut self, stream: &GpuStream) {
        if self.probes.is_empty() {
            return;
        }
        stream.with_encoder(|encoder| {
            for probe in &mut self.probes {
                encoder.clear_buffer(&probe.accum_buffer, 0, None);
                probe.num_samples = 0;
                probe.last_sample_time = None;
            }
        });
    }
}

fn cell_dx(lines: &[f32], idx: usize) -> f64 {
    (lines[idx + 1] as f64 - lines[idx] as f64).abs().max(1e-18)
}

/// Mean dual-edge length across the two dual nodes `idx` and `idx + 1` straddling cell `idx`:
/// `0.5 * (0.5*(d[idx-1] + d[idx]) + 0.5*(d[idx] + d[idx+1]))`.
fn mean_dual_dx(lines: &[f32], idx: usize) -> f64 {
    let n_cells = lines.len().saturating_sub(1);
    let d_prev = cell_dx(lines, idx.saturating_sub(1));
    let d_curr = cell_dx(lines, idx.min(n_cells - 1));
    let d_next = cell_dx(lines, (idx + 1).min(n_cells - 1));
    0.25 * (d_prev + 2.0 * d_curr + d_next)
}

fn build_face_layout(
    face: NtffFace,
    offset: Vector3<u32>,
    size: Vector3<u32>,
    x_lines: &[f32],
    y_lines: &[f32],
    z_lines: &[f32],
    accum_base_f32: usize,
) -> FaceLayout {
    let ox = offset.x as usize;
    let oy = offset.y as usize;
    let oz = offset.z as usize;
    let sx = size.x as usize;
    let sy = size.y as usize;
    let sz = size.z as usize;

    let (u_len, v_len) = match face.normal_axis() {
        Axis3D::X => (sy, sz),
        Axis3D::Y => (sz, sx),
        Axis3D::Z => (sx, sy),
    };

    let n_cells = u_len * v_len;
    let mut centers_m = Vec::with_capacity(n_cells);
    let mut areas_m2 = Vec::with_capacity(n_cells);
    let mut inv_du = Vec::with_capacity(n_cells);
    let mut inv_dv = Vec::with_capacity(n_cells);
    let mut inv_dual_du = Vec::with_capacity(n_cells);
    let mut inv_dual_dv = Vec::with_capacity(n_cells);

    for lv in 0..v_len {
        for lu in 0..u_len {
            let (center, du, dv, dual_du, dual_dv) = match face {
                NtffFace::NegX | NtffFace::PosX => {
                    let i = if matches!(face, NtffFace::NegX) {
                        ox
                    } else {
                        ox + sx
                    };
                    let j = oy + lu;
                    let k = oz + lv;
                    let cx = x_lines[i] as f64;
                    let cy = 0.5 * (y_lines[j] as f64 + y_lines[j + 1] as f64);
                    let cz = 0.5 * (z_lines[k] as f64 + z_lines[k + 1] as f64);
                    (
                        [cx, cy, cz],
                        cell_dx(y_lines, j),
                        cell_dx(z_lines, k),
                        mean_dual_dx(y_lines, j),
                        mean_dual_dx(z_lines, k),
                    )
                }
                NtffFace::NegY | NtffFace::PosY => {
                    let j = if matches!(face, NtffFace::NegY) {
                        oy
                    } else {
                        oy + sy
                    };
                    let k = oz + lu;
                    let i = ox + lv;
                    let cx = 0.5 * (x_lines[i] as f64 + x_lines[i + 1] as f64);
                    let cy = y_lines[j] as f64;
                    let cz = 0.5 * (z_lines[k] as f64 + z_lines[k + 1] as f64);
                    (
                        [cx, cy, cz],
                        cell_dx(z_lines, k),
                        cell_dx(x_lines, i),
                        mean_dual_dx(z_lines, k),
                        mean_dual_dx(x_lines, i),
                    )
                }
                NtffFace::NegZ | NtffFace::PosZ => {
                    let k = if matches!(face, NtffFace::NegZ) {
                        oz
                    } else {
                        oz + sz
                    };
                    let i = ox + lu;
                    let j = oy + lv;
                    let cx = 0.5 * (x_lines[i] as f64 + x_lines[i + 1] as f64);
                    let cy = 0.5 * (y_lines[j] as f64 + y_lines[j + 1] as f64);
                    let cz = z_lines[k] as f64;
                    (
                        [cx, cy, cz],
                        cell_dx(x_lines, i),
                        cell_dx(y_lines, j),
                        mean_dual_dx(x_lines, i),
                        mean_dual_dx(y_lines, j),
                    )
                }
            };
            centers_m.push(center);
            areas_m2.push(du * dv);
            inv_du.push(1.0 / du);
            inv_dv.push(1.0 / dv);
            inv_dual_du.push(1.0 / dual_du);
            inv_dual_dv.push(1.0 / dual_dv);
        }
    }

    FaceLayout {
        face,
        u_len,
        v_len,
        accum_base_f32,
        centers_m,
        areas_m2,
        inv_du,
        inv_dv,
        inv_dual_du,
        inv_dual_dv,
    }
}
