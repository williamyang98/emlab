use bytemuck::{Pod, Zeroable};
use cgmath::Vector3;
use gpu_common::{
    ndgpuarray::NdGpuArray,
    primitives::{AsNdArrayShape, Axis3D, HasAxis3D},
};

use crate::error::{FdtdError, FdtdResult};

pub const EPSILON_0: f32 = 8.854_188e-12;
pub const MU_0: f32 = 1.256_637_1e-6;
/// Default dimensionless CFS pole-shift ratio `alpha_max / sigma_max` (@pitfall(PIT-002)).
pub const DEFAULT_CPML_ALPHA_FACTOR: f32 = 0.0005;

/// Per-sample 1D CPML coefficients packed to match WGSL `CpmlCoefficients` (16 bytes, @pitfall(PIT-003)).
///
/// Stores `(1 / kappa, b, a)` from the partial-fraction and recursive-convolution
/// derivation in `proofs/cpml.py`:
/// - `inv_kappa = 1 / kappa` (@equation(5.1.4), @equation(5.1.5), @equation(5.1.6))
/// - `b = exp(-(sigma_pml/kappa + alpha_pml) * dt / eps_0)` (@equation(5.1.7), @equation(5.1.8), @equation(5.1.9))
/// - `a = sigma_pml / (sigma_pml*kappa + alpha_pml*kappa^2) * (b - 1)` (@equation(5.1.10), @equation(5.1.11), @equation(5.1.12))
///
/// `layer` counts the samples in the boundary along the axis, first those at the negative end. It is where [`CpmlMemory`]
/// has their values.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CpmlCoefficients {
    pub inv_kappa: f32,
    pub b: f32,
    pub a: f32,
    pub layer: u32,
}

const _: () = {
    assert!(std::mem::size_of::<CpmlCoefficients>() == 16);
};

impl CpmlCoefficients {
    pub const IDENTITY: Self = Self {
        inv_kappa: 1.0,
        b: 0.0,
        a: 0.0,
        layer: 0,
    };
}

/// The recursive convolution memory of the boundary (`Psi`), in circuit units:
/// - For voltage edges (`psi_v`, Amperes): @equation(5.2.1)–@equation(5.2.6), updated via @equation(5.3.13)–@equation(5.3.18)
/// - For current faces (`psi_i`, Volts): @equation(5.2.7)–@equation(5.2.12), updated via @equation(5.3.19)–@equation(5.3.24)
///
/// Every component has a block for each of the two axes across it, in the order of [`Axis3D::curl_axes`]. A block is as
/// large as the component, except that it only has the [layers](CpmlCoefficients::layer) of the boundary along its axis.
/// So cells inside need no memory, and those in a corner of the grid are in more than one block.
#[derive(Clone)]
pub struct CpmlMemory {
    /// All in one buffer
    blocks: [NdGpuArray<f32, 3>; 6],
    /// Along x and y. The shader doesn't need how many there are along z.
    layers: [u32; 2],
}

impl CpmlMemory {
    /// `shapes` is `(nx, ny, nz)` of each component.
    pub(crate) fn new(
        device: &wgpu::Device,
        label: &str,
        shapes: Vector3<Vector3<usize>>,
        thickness: &Vector3<PmlFaceThickness>,
    ) -> Self {
        let blocks = Axis3D::ALL.map(|component| {
            let (next, prev) = component.curl_axes();
            [next, prev].map(|axis| {
                let mut shape = *shapes.get_axis(component);
                *shape.get_axis_mut(axis) = thickness.get_axis(axis).layers();
                shape.into_ndarray_shape()
            })
        });
        let [[a, b], [c, d], [e, f]] = blocks;
        Self {
            blocks: NdGpuArray::new_packed(device.clone(), [a, b, c, d, e, f], Some(label), None),
            layers: [thickness.x.layers() as u32, thickness.y.layers() as u32],
        }
    }

    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        &self.blocks[0].data
    }

    /// Where the two blocks of each component start, for the uniforms of the update shaders.
    pub(crate) fn offsets(&self) -> [[u32; 2]; 3] {
        let at = |i: usize| self.blocks[i].elem_offset();
        [[at(0), at(1)], [at(2), at(3)], [at(4), at(5)]]
    }

    pub(crate) fn layers(&self) -> [u32; 2] {
        self.layers
    }
}

/// PML cell thickness on the negative and positive ends of a single axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PmlFaceThickness {
    pub neg: usize,
    pub pos: usize,
}

impl PmlFaceThickness {
    pub const fn uniform(cells: usize) -> Self {
        Self { neg: cells, pos: cells }
    }

    pub fn is_zero(self) -> bool {
        self.neg == 0 && self.pos == 0
    }

    /// At both ends together.
    pub fn layers(self) -> usize {
        self.neg + self.pos
    }

    /// The [`CpmlCoefficients::layer`] of sample `i` of `len` along the axis, or 0 for one inside.
    fn layer_of(self, i: usize, len: usize) -> u32 {
        let layer = if i < self.neg {
            i
        } else if i >= len - self.pos {
            self.neg + i - (len - self.pos)
        } else {
            0
        };
        layer as u32
    }
}

/// Configuration for the CFS-CPML absorbing boundary layer along each axis.
#[derive(Clone, Debug, PartialEq)]
pub struct PmlConfig {
    pub thickness: Vector3<PmlFaceThickness>,
    /// Polynomial grading exponent `m` for `sigma` and `kappa` (typically 3.0 to 4.0).
    pub polynomial_order: f32,
    /// Maximum coordinate stretching `kappa_max >= 1.0`.
    pub kappa_max: f32,
    /// CFS pole shift `alpha_max` expressed as a fraction of `sigma_max` (scale-invariant across grid spacings).
    pub alpha_factor: f32,
    /// Polynomial grading exponent for `alpha` from `alpha_max` at the interface to `0` at the outer wall.
    pub alpha_order: f32,
    /// Multiplier applied to the standard Roden-Gedney `sigma_opt`.
    pub sigma_factor: f32,
    /// Effective relative permittivity of the background medium at the PML interface.
    pub epsilon_r_eff: f32,
}

impl Default for PmlConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

impl PmlConfig {
    /// Disabled CPML (`0` cells on all six faces).
    pub const fn disabled() -> Self {
        Self {
            thickness: Vector3::new(
                PmlFaceThickness::uniform(0),
                PmlFaceThickness::uniform(0),
                PmlFaceThickness::uniform(0),
            ),
            polynomial_order: 3.0,
            kappa_max: 1.0,
            alpha_factor: DEFAULT_CPML_ALPHA_FACTOR,
            alpha_order: 1.0,
            sigma_factor: 1.0,
            epsilon_r_eff: 1.0,
        }
    }

    /// Uniform CPML thickness (in cells) on all six faces with standard CFS-CPML defaults.
    pub const fn uniform(cells: usize) -> Self {
        Self {
            thickness: Vector3::new(
                PmlFaceThickness::uniform(cells),
                PmlFaceThickness::uniform(cells),
                PmlFaceThickness::uniform(cells),
            ),
            polynomial_order: 3.0,
            kappa_max: 1.0,
            alpha_factor: DEFAULT_CPML_ALPHA_FACTOR,
            alpha_order: 1.0,
            sigma_factor: 1.0,
            epsilon_r_eff: 1.0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        !self.thickness.x.is_zero() || !self.thickness.y.is_zero() || !self.thickness.z.is_zero()
    }
}

fn eval_cpml_coefficients(
    rho: f32,
    sigma_max: f32,
    dt: f32,
    config: &PmlConfig,
) -> CpmlCoefficients {
    if rho <= 0.0 {
        return CpmlCoefficients::IDENTITY;
    }
    let m = config.polynomial_order;
    let m_alpha = config.alpha_order;
    let rho_m = rho.powf(m);
    let sigma = sigma_max * rho_m;
    let kappa = 1.0 + (config.kappa_max - 1.0) * rho_m;
    let alpha_max = config.alpha_factor * sigma_max;
    let alpha = alpha_max * (1.0 - rho).max(0.0).powf(m_alpha);

    let inv_kappa = 1.0 / kappa; // @equation(5.1.4), @equation(5.1.5), @equation(5.1.6)
    if sigma <= 0.0 {
        return CpmlCoefficients {
            inv_kappa,
            ..CpmlCoefficients::IDENTITY
        };
    }
    let b = (-(sigma / kappa + alpha) * dt / EPSILON_0).exp(); // @equation(5.1.7), @equation(5.1.8), @equation(5.1.9)
    let denom = sigma * kappa + alpha * kappa * kappa;
    let a = if denom > 0.0 {
        (sigma / denom) * (b - 1.0) // @equation(5.1.10), @equation(5.1.11), @equation(5.1.12)
    } else {
        0.0
    };
    CpmlCoefficients {
        inv_kappa,
        b,
        a,
        layer: 0,
    }
}

/// Evaluates 1D `(1/kappa, b, a)` CPML coefficients at both integer grid lines (`e`)
/// and half-integer cell centers (`m`) along a single axis.
pub fn bake_cpml_axis(
    grid_lines: &[f32],
    thickness: PmlFaceThickness,
    dt: f32,
    config: &PmlConfig,
    cpml_e_out: &mut [CpmlCoefficients],
    cpml_m_out: &mut [CpmlCoefficients],
) -> FdtdResult<()> {
    let n = grid_lines.len().checked_sub(1).ok_or_else(|| {
        FdtdError::InvalidPml("grid_lines must have at least 1 cell".to_owned())
    })?;
    if n == 0 {
        return Err(FdtdError::InvalidPml(
            "grid_lines must have at least 1 cell".to_owned(),
        ));
    }
    if cpml_e_out.len() != n + 1 {
        return Err(FdtdError::InvalidPml(format!(
            "cpml_e_out length {} does not match n + 1 ({})",
            cpml_e_out.len(),
            n + 1
        )));
    }
    if cpml_m_out.len() != n {
        return Err(FdtdError::InvalidPml(format!(
            "cpml_m_out length {} does not match n ({n})",
            cpml_m_out.len()
        )));
    }
    if thickness.neg + thickness.pos > n {
        return Err(FdtdError::InvalidPml(format!(
            "CPML thickness ({} + {}) exceeds grid size {n}",
            thickness.neg, thickness.pos
        )));
    }
    if !config.kappa_max.is_finite() || config.kappa_max < 1.0 {
        return Err(FdtdError::InvalidPml(format!(
            "kappa_max must be finite and >= 1.0 (got {})",
            config.kappa_max
        )));
    }
    if !config.epsilon_r_eff.is_finite() || config.epsilon_r_eff <= 0.0 {
        return Err(FdtdError::InvalidPml(format!(
            "epsilon_r_eff must be finite and > 0.0 (got {})",
            config.epsilon_r_eff
        )));
    }

    let eta_eff = (MU_0 / EPSILON_0).sqrt() / config.epsilon_r_eff.sqrt();

    let (u_neg_iface, d_neg, sigma_max_neg) = if thickness.neg > 0 {
        let u0 = grid_lines[0];
        let u_iface = grid_lines[thickness.neg];
        let d = u_iface - u0;
        if !d.is_finite() || d <= 0.0 {
            return Err(FdtdError::InvalidPml(format!(
                "negative PML physical thickness must be finite and > 0 (got {d})"
            )));
        }
        let du = d / (thickness.neg as f32);
        let sigma_opt = 0.8 * (config.polynomial_order + 1.0) / (eta_eff * du);
        (u_iface, d, config.sigma_factor * sigma_opt)
    } else {
        (grid_lines[0], 1.0, 0.0)
    };

    let (u_pos_iface, d_pos, sigma_max_pos) = if thickness.pos > 0 {
        let u_end = grid_lines[n];
        let u_iface = grid_lines[n - thickness.pos];
        let d = u_end - u_iface;
        if !d.is_finite() || d <= 0.0 {
            return Err(FdtdError::InvalidPml(format!(
                "positive PML physical thickness must be finite and > 0 (got {d})"
            )));
        }
        let du = d / (thickness.pos as f32);
        let sigma_opt = 0.8 * (config.polynomial_order + 1.0) / (eta_eff * du);
        (u_iface, d, config.sigma_factor * sigma_opt)
    } else {
        (grid_lines[n], 1.0, 0.0)
    };

    let sample = |u: f32| -> CpmlCoefficients {
        if thickness.neg > 0 && u < u_neg_iface {
            let rho = ((u_neg_iface - u) / d_neg).clamp(0.0, 1.0);
            eval_cpml_coefficients(rho, sigma_max_neg, dt, config)
        } else if thickness.pos > 0 && u > u_pos_iface {
            let rho = ((u - u_pos_iface) / d_pos).clamp(0.0, 1.0);
            eval_cpml_coefficients(rho, sigma_max_pos, dt, config)
        } else {
            CpmlCoefficients::IDENTITY
        }
    };

    for (i, out) in cpml_e_out.iter_mut().enumerate() {
        *out = CpmlCoefficients { layer: thickness.layer_of(i, n + 1), ..sample(grid_lines[i]) };
    }
    for (i, out) in cpml_m_out.iter_mut().enumerate() {
        let center = 0.5 * (grid_lines[i] + grid_lines[i + 1]);
        *out = CpmlCoefficients { layer: thickness.layer_of(i, n), ..sample(center) };
    }
    Ok(())
}
