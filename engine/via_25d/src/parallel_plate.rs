//! Parallel-plate radial waveguide impedance $Z_{\text{pp}}(f)$ between two solid ground planes
//! (Zhang & Fan / Rimolo–Donadio physics-based via model).
//!
//! Models radial $TM_z$ wave propagation and radiation loss between parallel ground planes with
//! short-circuit return vias via the 2D Helmholtz Green's function $H_0^{(2)}(kr)$ and Schur
//! complement elimination of the grounded return-via ports.
//!
//! Design overview: @design(via_25d_solver).

use serde::{Deserialize, Serialize};
use std::f64::consts::{FRAC_PI_4, PI};

use rf_math::{C0_SI, Complex64, MU_0_SI};

/// Bessel function of the first kind $J_0(x)$ for $x \ge 0$ (Abramowitz & Stegun 9.4.1 / 9.4.3,
/// max error $< 5 \times 10^{-8}$).
pub fn bessel_j0(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 3.0 {
        let t = ax / 3.0;
        let t2 = t * t;
        1.0 + t2
            * (-2.249_999_7
                + t2 * (1.265_620_8
                    + t2 * (-0.316_386_6
                        + t2 * (0.044_447_9 + t2 * (-0.003_944_4 + t2 * 0.000_210_0)))))
    } else {
        let t = 3.0 / ax;
        let f0 = 0.797_884_56
            + t * (-0.000_000_77
                + t * (-0.005_527_40
                    + t * (-0.000_095_12
                        + t * (0.001_372_37 + t * (-0.000_728_05 + t * 0.000_144_76)))));
        let theta0 = ax - FRAC_PI_4
            + t * (-0.041_663_97
                + t * (-0.000_039_54
                    + t * (0.002_625_73
                        + t * (-0.000_541_25 + t * (-0.000_293_33 + t * 0.000_135_58)))));
        f0 * theta0.cos() / ax.sqrt()
    }
}

/// Bessel function of the second kind $Y_0(x)$ for $x > 0$ (Abramowitz & Stegun 9.4.2 / 9.4.3,
/// max error $< 5 \times 10^{-8}$).
pub fn bessel_y0(x: f64) -> f64 {
    let ax = x.abs().max(1e-30);
    if ax < 3.0 {
        let t = ax / 3.0;
        let t2 = t * t;
        let poly = 0.367_466_91
            + t2 * (0.605_593_66
                + t2 * (-0.743_503_84
                    + t2 * (0.253_001_17
                        + t2 * (-0.042_612_14 + t2 * (0.004_279_16 - t2 * 0.000_248_46)))));
        (2.0 / PI) * (0.5 * ax).ln() * bessel_j0(ax) + poly
    } else {
        let t = 3.0 / ax;
        let f0 = 0.797_884_56
            + t * (-0.000_000_77
                + t * (-0.005_527_40
                    + t * (-0.000_095_12
                        + t * (0.001_372_37 + t * (-0.000_728_05 + t * 0.000_144_76)))));
        let theta0 = ax - FRAC_PI_4
            + t * (-0.041_663_97
                + t * (-0.000_039_54
                    + t * (0.002_625_73
                        + t * (-0.000_541_25 + t * (-0.000_293_33 + t * 0.000_135_58)))));
        f0 * theta0.sin() / ax.sqrt()
    }
}

/// Outgoing cylindrical Hankel function $H_0^{(2)}(x) = J_0(x) - j Y_0(x)$ for $e^{+j\omega t}$.
#[inline]
pub fn hankel_h0_2(x: f64) -> Complex64 {
    Complex64::new(bessel_j0(x), -bessel_y0(x))
}

/// Solves $A X = B$ for small dense complex matrices ($A$ is $n \times n$, $B$ is $n \times m$)
/// using Gaussian elimination with partial pivoting. Returns `None` if singular.
fn solve_complex_linear(
    mut a: Vec<Complex64>,
    mut b: Vec<Complex64>,
    n: usize,
    m: usize,
) -> Option<Vec<Complex64>> {
    for col in 0..n {
        // Partial pivoting
        let mut pivot_row = col;
        let mut max_norm = a[col * n + col].norm_sqr();
        for row in (col + 1)..n {
            let norm = a[row * n + col].norm_sqr();
            if norm > max_norm {
                max_norm = norm;
                pivot_row = row;
            }
        }
        if max_norm < 1e-30 {
            return None;
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            for k in 0..m {
                b.swap(col * m + k, pivot_row * m + k);
            }
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = Complex64::ZERO;
            for k in (col + 1)..n {
                let v = a[col * n + k];
                a[row * n + k] -= factor * v;
            }
            for k in 0..m {
                let v = b[col * m + k];
                b[row * m + k] -= factor * v;
            }
        }
    }
    // Back substitution
    let mut x = vec![Complex64::ZERO; n * m];
    for row in (0..n).rev() {
        let diag = a[row * n + row];
        for rhs in 0..m {
            let mut sum = b[row * m + rhs];
            for k in (row + 1)..n {
                sum -= a[row * n + k] * x[k * m + rhs];
            }
            x[row * m + rhs] = sum / diag;
        }
    }
    Some(x)
}

/// Parallel-plate cavity formed by two solid ground planes separated by `height_m` of dielectric
/// `epsilon_r`, pierced by signal barrel(s) and shorted by return via posts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ParallelPlateCavity {
    pub height_m: f64,
    pub epsilon_r: f64,
    pub barrel_radius_m: f64,
    /// Signal barrel `(x, y)` centres in metres (1 for single-ended, 2 for differential).
    pub signal_positions: Vec<(f64, f64)>,
    /// Shorting return-via `(x, y)` centres in metres that span both bounding planes.
    pub return_positions: Vec<(f64, f64)>,
    /// Equivalent circular radius of each return via (metres).
    pub return_radius_m: f64,
    /// Cached low-frequency inductance $L_{\text{pp},0}$ (Henries) for excess-impedance extraction. Less if return vias
    /// are missing or far away, see [`Self::without_return_vias`] and [`Self::with_inductance_at_most`].
    pub dc_inductance_h: f64,
}

impl ParallelPlateCavity {
    pub fn new(
        height_m: f64,
        epsilon_r: f64,
        barrel_radius_m: f64,
        signal_positions: Vec<(f64, f64)>,
        return_positions: Vec<(f64, f64)>,
        return_radius_m: f64,
    ) -> Self {
        let dc_inductance_h = exact_dc_inductance_h(
            height_m,
            barrel_radius_m,
            &signal_positions,
            &return_positions,
            return_radius_m,
        );
        Self {
            height_m,
            epsilon_r,
            barrel_radius_m,
            signal_positions,
            return_positions,
            return_radius_m,
            dc_inductance_h,
        }
    }

    /// Planes that no return via joins, around one barrel. The return current gets across as a wave that runs outwards, on
    /// planes without an end. It has no inductance at low frequency, as less and less of it does: that at `freq_hz` stands
    /// for it.
    pub fn without_return_vias(height_m: f64, epsilon_r: f64, barrel_radius_m: f64, freq_hz: f64) -> Self {
        let mut cavity = Self {
            height_m,
            epsilon_r,
            barrel_radius_m,
            signal_positions: vec![(0.0, 0.0)],
            return_positions: Vec::new(),
            return_radius_m: 0.0,
            dc_inductance_h: 0.0,
        };
        cavity.dc_inductance_h = (cavity.impedance(freq_hz).im / (2.0 * PI * freq_hz)).max(0.0);
        cavity
    }

    /// Counts no more than `henries` as the inductance, and what is above it as excess impedance. The impedance stays the
    /// same.
    pub fn with_inductance_at_most(self, henries: f64) -> Self {
        Self { dc_inductance_h: self.dc_inductance_h.min(henries), ..self }
    }

    /// Evaluates the reduced parallel-plate port impedance $Z_{\text{pp}}(f)$ seen by the signal
    /// barrel(s) after shorting all return vias (`V_G = 0`).
    ///
    /// For a single barrel this is $Z_{00}(f)$; for a differential pair this is
    /// $Z_{\text{pp,diff}}(f) = 2 (Z_{00}(f) - Z_{01}(f))$.
    pub fn impedance(&self, freq_hz: f64) -> Complex64 {
        if freq_hz <= 0.0 || self.height_m <= 0.0 || self.signal_positions.is_empty() {
            return Complex64::ZERO;
        }
        let omega = 2.0 * PI * freq_hz;
        let k = omega * self.epsilon_r.sqrt() / C0_SI;
        let scale = 0.25 * omega * MU_0_SI * self.height_m;
        let z_dist = |r: f64| hankel_h0_2((k * r).max(1e-12)) * scale;

        let ns = self.signal_positions.len();
        let ng = self.return_positions.len();

        // Z_SS (ns x ns)
        let mut z_ss = vec![Complex64::ZERO; ns * ns];
        for i in 0..ns {
            for j in 0..ns {
                let r = if i == j {
                    self.barrel_radius_m
                } else {
                    let (xi, yi) = self.signal_positions[i];
                    let (xj, yj) = self.signal_positions[j];
                    (xi - xj).hypot(yi - yj).max(self.barrel_radius_m)
                };
                z_ss[i * ns + j] = z_dist(r);
            }
        }

        if ng > 0 {
            // Z_GG (ng x ng)
            let mut z_gg = vec![Complex64::ZERO; ng * ng];
            for i in 0..ng {
                for j in 0..ng {
                    let r = if i == j {
                        self.return_radius_m
                    } else {
                        let (xi, yi) = self.return_positions[i];
                        let (xj, yj) = self.return_positions[j];
                        (xi - xj).hypot(yi - yj).max(self.return_radius_m)
                    };
                    z_gg[i * ng + j] = z_dist(r);
                }
            }

            // Z_GS (ng x ns), and Z_SG = Z_GS^T
            let mut z_gs = vec![Complex64::ZERO; ng * ns];
            for g in 0..ng {
                let (xg, yg) = self.return_positions[g];
                for s in 0..ns {
                    let (xs, ys) = self.signal_positions[s];
                    let r = (xg - xs).hypot(yg - ys).max(self.barrel_radius_m);
                    z_gs[g * ns + s] = z_dist(r);
                }
            }

            // Solve Z_GG * X = Z_GS  =>  Z_pp = Z_SS - Z_SG * X
            if let Some(x) = solve_complex_linear(z_gg, z_gs.clone(), ng, ns) {
                for i in 0..ns {
                    for j in 0..ns {
                        let mut corr = Complex64::ZERO;
                        for g in 0..ng {
                            // Z_SG[i, g] == Z_GS[g, i]
                            corr += z_gs[g * ns + i] * x[g * ns + j];
                        }
                        z_ss[i * ns + j] -= corr;
                    }
                }
            }
        }

        let z = if ns >= 2 {
            (z_ss[0] - z_ss[1]) * 2.0
        } else {
            z_ss[0]
        };
        // Clamp any tiny numerical negative resistance to 0 so the cascade is strictly passive.
        Complex64::new(z.re.max(0.0), z.im)
    }

    /// Frequency-dependent excess parallel-plate impedance relative to its DC inductance:
    /// $\Delta Z_{\text{pp}}(f) = Z_{\text{pp}}(f) - j\omega L_{\text{pp},0}$.
    ///
    /// With return vias, it vanishes at $f \to 0$. It has $\text{Re}[\Delta Z_{\text{pp}}(f)] \ge 0$ (radial radiation
    /// loss), and captures high-frequency inductive roll-off when return vias are sparse.
    pub fn excess_impedance(&self, freq_hz: f64) -> Complex64 {
        if freq_hz <= 0.0 {
            return Complex64::ZERO;
        }
        let z = self.impedance(freq_hz);
        let omega_l0 = 2.0 * PI * freq_hz * self.dc_inductance_h;
        Complex64::new(z.re.max(0.0), z.im - omega_l0)
    }
}

/// Exact $k \to 0$ closed-loop DC inductance of the signal barrel(s) and return vias using the
/// 2D logarithmic kernel $L_{ij} = -\frac{\mu_0 h}{2\pi} \ln(r_{ij})$ with net-zero total current.
fn exact_dc_inductance_h(
    height_m: f64,
    barrel_radius_m: f64,
    signal_positions: &[(f64, f64)],
    return_positions: &[(f64, f64)],
    return_radius_m: f64,
) -> f64 {
    if height_m <= 0.0 || signal_positions.is_empty() {
        return 0.0;
    }
    let coeff = MU_0_SI * height_m / (2.0 * PI);
    let log_l = |r: f64| -coeff * r.max(1e-12).ln();
    let ns = signal_positions.len();
    let ng = return_positions.len();

    // Differential pair with no return vias: exact 2-wire loop inductance
    if ns >= 2 && ng == 0 {
        let (x0, y0) = signal_positions[0];
        let (x1, y1) = signal_positions[1];
        let d = (x0 - x1).hypot(y0 - y1).max(barrel_radius_m);
        return 2.0 * coeff * (d / barrel_radius_m).ln();
    }
    if ng == 0 {
        return 0.0;
    }

    // Solve for return currents I_g and common reference potential phi_g:
    //   sum_j L_{g,j} I_j - phi_g = -sum_s L_{g,s} I_s
    //   sum_j I_j                 = -sum_s I_s
    let sig_i: Vec<f64> = if ns >= 2 { vec![1.0, -1.0] } else { vec![1.0] };
    let net_sig_i: f64 = sig_i.iter().sum();

    let n = ng + 1;
    let mut a = vec![Complex64::ZERO; n * n];
    let mut b = vec![Complex64::ZERO; n];
    for i in 0..ng {
        let (xi, yi) = return_positions[i];
        for j in 0..ng {
            let r = if i == j {
                return_radius_m
            } else {
                let (xj, yj) = return_positions[j];
                (xi - xj).hypot(yi - yj).max(return_radius_m)
            };
            a[i * n + j] = Complex64::new(log_l(r), 0.0);
        }
        a[i * n + ng] = Complex64::new(-1.0, 0.0);
        a[ng * n + i] = Complex64::new(1.0, 0.0);

        let mut rhs = 0.0;
        for (s, &(xs, ys)) in signal_positions.iter().enumerate() {
            let r = (xi - xs).hypot(yi - ys).max(barrel_radius_m);
            rhs -= log_l(r) * sig_i[s];
        }
        b[i] = Complex64::new(rhs, 0.0);
    }
    b[ng] = Complex64::new(-net_sig_i, 0.0);

    let Some(sol) = solve_complex_linear(a, b, n, 1) else {
        return 0.0;
    };
    let phi_g = sol[ng].re;

    // Evaluate signal potentials V_s = sum_s' L_{s,s'} I_s' + sum_g L_{s,g} I_g - phi_g
    let mut v_sig = vec![0.0; ns];
    for s in 0..ns {
        let (xs, ys) = signal_positions[s];
        let mut v = -phi_g;
        for (s2, &(xs2, ys2)) in signal_positions.iter().enumerate() {
            let r = if s == s2 {
                barrel_radius_m
            } else {
                (xs - xs2).hypot(ys - ys2).max(barrel_radius_m)
            };
            v += log_l(r) * sig_i[s2];
        }
        for (g, &(xg, yg)) in return_positions.iter().enumerate() {
            let r = (xs - xg).hypot(ys - yg).max(barrel_radius_m);
            v += log_l(r) * sol[g].re;
        }
        v_sig[s] = v;
    }

    let l = if ns >= 2 { v_sig[0] - v_sig[1] } else { v_sig[0] };
    l.max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bessel_j0_and_y0_match_known_zeros_and_values() {
        assert!((bessel_j0(0.0) - 1.0).abs() < 1e-7);
        assert!(bessel_j0(2.404_825_557_7).abs() < 1e-6);
        assert!(bessel_j0(5.520_078_110_3).abs() < 1e-6);
        assert!(bessel_y0(0.893_576_966_3).abs() < 1e-6);
        assert!(bessel_y0(3.957_678_419_3).abs() < 1e-6);
    }

    #[test]
    fn single_return_via_matches_exact_two_wire_dc_inductance() {
        let h = 1.2e-3;
        let rb = 0.15e-3;
        let rr = 0.15e-3;
        let rc = 1.15e-3;
        let cavity = ParallelPlateCavity::new(h, 4.4, rb, vec![(0.0, 0.0)], vec![(rc, 0.0)], rr);
        let exact_l = (MU_0_SI * h / (2.0 * PI)) * ((rc * rc) / (rb * rr)).ln();
        assert!(
            (cavity.dc_inductance_h - exact_l).abs() / exact_l < 1e-3,
            "got {:.4} nH vs exact {:.4} nH",
            cavity.dc_inductance_h * 1e9,
            exact_l * 1e9
        );
    }

    /// The farther a return via is away, the less it does. At 20 GHz, the wave has the inductance of a cable with a shield
    /// 1.3 mm away: `2 exp(-0.577) / k`.
    #[test]
    fn a_far_return_via_is_like_none() {
        let (h, er, rb, freq_hz) = (1.0e-3, 4.4, 0.15e-3, 20e9);
        let open = ParallelPlateCavity::without_return_vias(h, er, rb, freq_hz);
        assert!(open.excess_impedance(freq_hz).im.abs() < 1e-9);
        let apart = [1.0e-3, 4.0e-3, 40.0e-3].map(|away_m| {
            let with_via = ParallelPlateCavity::new(h, er, rb, vec![(0.0, 0.0)], vec![(away_m, 0.0)], rb);
            (with_via.impedance(freq_hz) - open.impedance(freq_hz)).norm() / open.impedance(freq_hz).norm()
        });
        assert!(apart[0] > 2.0 * apart[1] && apart[1] > 2.0 * apart[2] && apart[2] < 0.05, "{apart:?}");
        let shield_m = rb * (open.dc_inductance_h * 2.0 * PI / (MU_0_SI * h)).exp();
        assert!((shield_m - 1.3e-3).abs() < 0.05e-3, "{shield_m}");
        let far = ParallelPlateCavity::new(h, er, rb, vec![(0.0, 0.0)], vec![(4.0e-3, 0.0)], rb);
        let limited = far.clone().with_inductance_at_most(open.dc_inductance_h);
        assert_eq!((limited.dc_inductance_h, limited.impedance(5e9)), (open.dc_inductance_h, far.impedance(5e9)));
    }

    #[test]
    fn dense_return_cage_shields_radial_radiation_compared_to_sparse_vias() {
        let h = 1.2e-3;
        let rc = 1.15e-3;
        let sparse = ParallelPlateCavity::new(
            h,
            4.4,
            0.15e-3,
            vec![(0.0, 0.0)],
            vec![(0.0, rc), (0.0, -rc)],
            0.15e-3,
        );
        let dense_pos: Vec<(f64, f64)> = (0..8)
            .map(|k| {
                let a = 2.0 * PI * k as f64 / 8.0;
                (rc * a.cos(), rc * a.sin())
            })
            .collect();
        let dense = ParallelPlateCavity::new(h, 4.4, 0.15e-3, vec![(0.0, 0.0)], dense_pos, 0.15e-3);

        let z_sparse = sparse.impedance(15e9);
        let z_dense = dense.impedance(15e9);
        assert!(z_sparse.re > 0.0 && z_dense.re >= 0.0);
        assert!(
            z_dense.re < 0.05 * z_sparse.re,
            "8-via cage should strongly shield radiation: dense Re={:.3} Ω vs sparse Re={:.3} Ω",
            z_dense.re,
            z_sparse.re
        );
    }
}
