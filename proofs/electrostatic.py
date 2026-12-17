"""
3D and 2D electrostatic derivations from Maxwell's equations.

Derives:
  - Continuous inhomogeneous Gauss's law: div(epsilon * E) = rho, E = -grad(V)
  - Continuous 2D z-invariant reduction (d/dz = 0 => E_z = 0)
  - Discrete colocated 3D finite-volume stencil (V on corners, E on edges, eps in cells)
  - Discrete 2D finite-volume stencil in both divergence form and integrated flux form
  - Edge-averaged permittivities weighted by dual-cell face lengths
  - Flux weights of edges that a conductor surface cuts short
  - Matrix form A * v = b (free-node rows, charge-free RHS, Dirichlet forcing rows)
  - Damped Jacobi residual update equivalence
"""
from __future__ import annotations
import sympy as sp
from .primitives import Vector3, AXES
from . import maxwell as cont
from .yee_grid import (
    i, j, k, HALF, ijk,
    dx, dy, dz, dS,
    get_discrete_differential_along_axis,
)

# =============================================================================
# 1. Continuous electrostatic laws (3D and 2D z-invariant)
# =============================================================================

V_cont: sp.Expr = sp.Function("V")(cont.x, cont.y, cont.z)
eps_cont: sp.Expr = cont.epsilon
rho_cont: sp.Expr = sp.Function("\\rho")(cont.x, cont.y, cont.z)

# E = -grad(V)
E_cont: Vector3[sp.Expr] = Vector3(
    -sp.diff(V_cont, cont.x),
    -sp.diff(V_cont, cont.y),
    -sp.diff(V_cont, cont.z),
)

# Inhomogeneous Gauss's law: div(eps * E) - rho = 0  <=>  -div(eps * grad(V)) - rho = 0
# Written as div(eps * grad(V)) + rho = 0 so the Laplacian term has the same sign as A*v = -rho.
gauss_3d_cont: sp.Expr = (
    sp.diff(eps_cont * sp.diff(V_cont, cont.x), cont.x)
    + sp.diff(eps_cont * sp.diff(V_cont, cont.y), cont.y)
    + sp.diff(eps_cont * sp.diff(V_cont, cont.z), cont.z)
    + rho_cont
)

# 2D z-invariant reduction: V = V(x, y), eps = eps(x, y), rho = rho(x, y)
V_2d_cont: sp.Expr = sp.Function("V")(cont.x, cont.y)
eps_2d_cont: sp.Expr = sp.Function("\\varepsilon")(cont.x, cont.y)
rho_2d_cont: sp.Expr = sp.Function("\\rho")(cont.x, cont.y)

gauss_2d_cont: sp.Expr = (
    sp.diff(eps_2d_cont * sp.diff(V_2d_cont, cont.x), cont.x)
    + sp.diff(eps_2d_cont * sp.diff(V_2d_cont, cont.y), cont.y)
    + rho_2d_cont
)

# =============================================================================
# 2. Discrete 3D colocated electrostatic cell
# =============================================================================
# Voltage V[i, j, k] lives on cell corners.
# Electric field E_x[i+1/2, j, k] lives on x-directed cell edges, etc.
# Cell-centered permittivity eps[i+1/2, j+1/2, k+1/2] is uniform within each cell.
# Dual-cell spacing at node (i, j, k) is dx[i] = (dx[i-1/2] + dx[i+1/2]) / 2, etc.

V_3d: sp.Indexed = sp.IndexedBase("V")[i, j, k]
rho_3d: sp.Indexed = sp.IndexedBase("\\rho")[i, j, k]
eps_3d: sp.Indexed = sp.IndexedBase("\\varepsilon")[i, j, k]

# Edge-averaged permittivities on dual-cell faces (symbolic indexed forms)
eps_bar_3d: Vector3[sp.Indexed] = Vector3(
    sp.IndexedBase("\\bar{\\varepsilon}_x")[i, j, k],
    sp.IndexedBase("\\bar{\\varepsilon}_y")[i, j, k],
    sp.IndexedBase("\\bar{\\varepsilon}_z")[i, j, k],
)

# E = -grad(V) on cell edges: E_x[i+1/2, j, k] = -(V[i+1, j, k] - V[i, j, k]) / dx[i+1/2]
E_3d_edges: Vector3[sp.Expr] = Vector3(
    -(V_3d.subs(i, i + 1) - V_3d) / dx.subs(i, i + HALF),
    -(V_3d.subs(j, j + 1) - V_3d) / dy.subs(j, j + HALF),
    -(V_3d.subs(k, k + 1) - V_3d) / dz.subs(k, k + HALF),
)

# Edge-centered D = eps_bar * E (staggered on edges)
D_3d_edges: Vector3[sp.Expr] = Vector3(
    eps_bar_3d.x.subs(i, i + HALF) * E_3d_edges.x,
    eps_bar_3d.y.subs(j, j + HALF) * E_3d_edges.y,
    eps_bar_3d.z.subs(k, k + HALF) * E_3d_edges.z,
)

# Discrete divergence of (-D) = div(eps_bar * grad(V)) at node (i, j, k)
# Note: -D_x[i+1/2] = eps_bar_x[i+1/2] * (V[i+1] - V[i]) / dx[i+1/2]
div_eps_grad_V_3d: sp.Expr = (
    (
        eps_bar_3d.x.subs(i, i + HALF) * (V_3d.subs(i, i + 1) - V_3d) / dx.subs(i, i + HALF)
        - eps_bar_3d.x.subs(i, i - HALF) * (V_3d - V_3d.subs(i, i - 1)) / dx.subs(i, i - HALF)
    ) / dx
    + (
        eps_bar_3d.y.subs(j, j + HALF) * (V_3d.subs(j, j + 1) - V_3d) / dy.subs(j, j + HALF)
        - eps_bar_3d.y.subs(j, j - HALF) * (V_3d - V_3d.subs(j, j - 1)) / dy.subs(j, j - HALF)
    ) / dy
    + (
        eps_bar_3d.z.subs(k, k + HALF) * (V_3d.subs(k, k + 1) - V_3d) / dz.subs(k, k + HALF)
        - eps_bar_3d.z.subs(k, k - HALF) * (V_3d - V_3d.subs(k, k - 1)) / dz.subs(k, k - HALF)
    ) / dz
)

# 3D discrete Gauss's law residual: div(eps_bar * grad(V)) + rho = 0
gauss_3d_disc: sp.Expr = div_eps_grad_V_3d + rho_3d

# 3D matrix row coefficients (A * v = b, where b_m = -rho_m, or 0 in charge-free regions)
a_3d_xp: sp.Expr = eps_bar_3d.x.subs(i, i + HALF) / (dx * dx.subs(i, i + HALF))
a_3d_xm: sp.Expr = eps_bar_3d.x.subs(i, i - HALF) / (dx * dx.subs(i, i - HALF))
a_3d_yp: sp.Expr = eps_bar_3d.y.subs(j, j + HALF) / (dy * dy.subs(j, j + HALF))
a_3d_ym: sp.Expr = eps_bar_3d.y.subs(j, j - HALF) / (dy * dy.subs(j, j - HALF))
a_3d_zp: sp.Expr = eps_bar_3d.z.subs(k, k + HALF) / (dz * dz.subs(k, k + HALF))
a_3d_zm: sp.Expr = eps_bar_3d.z.subs(k, k - HALF) / (dz * dz.subs(k, k - HALF))
a_3d_diag: sp.Expr = -(a_3d_xp + a_3d_xm + a_3d_yp + a_3d_ym + a_3d_zp + a_3d_zm)

# =============================================================================
# 3. Discrete 2D z-invariant reduction (infinite extrusion along z)
# =============================================================================
# When V is invariant along z (V[i, j, k+1] = V[i, j, k-1] = V[i, j, k]),
# the z-flux terms vanish identically and the 7-point stencil collapses to 5 points.

V_2d: sp.Indexed = sp.IndexedBase("V")[i, j]
rho_2d: sp.Indexed = sp.IndexedBase("\\rho")[i, j]
Q_prime_2d: sp.Indexed = sp.IndexedBase("Q'")[i, j]  # free charge per unit length in dual cell
eps_2d: sp.Indexed = sp.IndexedBase("\\varepsilon")[i, j]

# Dual-cell widths at node (i, j)
dx_dual_expr: sp.Expr = (dx.subs(i, i - HALF) + dx.subs(i, i + HALF)) / 2
dy_dual_expr: sp.Expr = (dy.subs(j, j - HALF) + dy.subs(j, j + HALF)) / 2

# Edge-averaged permittivities weighted by dual-cell face segment lengths:
#   +x face of dual cell (i, j) spans (1/2)*dy[j-1/2] in cell (i, j-1) and (1/2)*dy[j+1/2] in cell (i, j).
eps_bar_2d_x_sym: sp.Indexed = sp.IndexedBase("\\bar{\\varepsilon}_x")[i, j]
eps_bar_2d_y_sym: sp.Indexed = sp.IndexedBase("\\bar{\\varepsilon}_y")[i, j]

eps_bar_2d_x_expr: sp.Expr = (
    eps_2d.subs({i: i + HALF, j: j + HALF}) * dy.subs(j, j + HALF)
    + eps_2d.subs({i: i + HALF, j: j - HALF}) * dy.subs(j, j - HALF)
) / (2 * dy)

eps_bar_2d_y_expr: sp.Expr = (
    eps_2d.subs({i: i + HALF, j: j + HALF}) * dx.subs(i, i + HALF)
    + eps_2d.subs({i: i - HALF, j: j + HALF}) * dx.subs(i, i - HALF)
) / (2 * dx)

# 2D discrete Gauss's law in divergence form
div_eps_grad_V_2d: sp.Expr = (
    (
        eps_bar_2d_x_sym.subs(i, i + HALF) * (V_2d.subs(i, i + 1) - V_2d) / dx.subs(i, i + HALF)
        - eps_bar_2d_x_sym.subs(i, i - HALF) * (V_2d - V_2d.subs(i, i - 1)) / dx.subs(i, i - HALF)
    ) / dx
    + (
        eps_bar_2d_y_sym.subs(j, j + HALF) * (V_2d.subs(j, j + 1) - V_2d) / dy.subs(j, j + HALF)
        - eps_bar_2d_y_sym.subs(j, j - HALF) * (V_2d - V_2d.subs(j, j - 1)) / dy.subs(j, j - HALF)
    ) / dy
)

gauss_2d_disc: sp.Expr = div_eps_grad_V_2d + rho_2d

# 2D integrated flux form: multiply divergence form by dual-cell area (dx[i] * dy[j])
#   w_x[i+1/2, j] = eps_bar_x[i+1/2, j] * dy[j] / dx[i+1/2]
#   w_y[i, j+1/2] = eps_bar_y[i, j+1/2] * dx[i] / dy[j+1/2]
w_x_sym: sp.Indexed = sp.IndexedBase("w_x")[i, j]
w_y_sym: sp.Indexed = sp.IndexedBase("w_y")[i, j]

w_x_expr: sp.Expr = eps_bar_2d_x_sym.subs(i, i + HALF) * dy / dx.subs(i, i + HALF)
w_y_expr: sp.Expr = eps_bar_2d_y_sym.subs(j, j + HALF) * dx / dy.subs(j, j + HALF)

flux_2d_lhs: sp.Expr = (
    w_x_sym.subs(i, i + HALF) * (V_2d.subs(i, i + 1) - V_2d)
    + w_x_sym.subs(i, i - HALF) * (V_2d.subs(i, i - 1) - V_2d)
    + w_y_sym.subs(j, j + HALF) * (V_2d.subs(j, j + 1) - V_2d)
    + w_y_sym.subs(j, j - HALF) * (V_2d.subs(j, j - 1) - V_2d)
)

# 2D matrix row coefficients in integrated flux form (A * v = -Q', or 0 in charge-free regions)
a_2d_xp: sp.Expr = w_x_sym.subs(i, i + HALF)
a_2d_xm: sp.Expr = w_x_sym.subs(i, i - HALF)
a_2d_yp: sp.Expr = w_y_sym.subs(j, j + HALF)
a_2d_ym: sp.Expr = w_y_sym.subs(j, j - HALF)
a_2d_diag: sp.Expr = -(a_2d_xp + a_2d_xm + a_2d_yp + a_2d_ym)

# =============================================================================
# 3b. Discrete 2D cylindrical axisymmetric (r, z) form
# =============================================================================
# Revolution by 2*pi around r = 0:
#   (1/r) * d/dr(r * eps * dV/dr) + d/dz(eps * dV/dz) + rho = 0
# Integrated over the annular dual control volume around node (i, j) at radius r[i]:
#   radial face at r[i+1/2] has circumference 2*pi*r[i+1/2] and height dz[j]
#   axial face spans [r[i-1/2], r[i+1/2]] with exact annular areas
#     pi*(r[i+1/2]^2 - r[i]^2) in cell (i, j) and pi*(r[i]^2 - r[i-1/2]^2) in cell (i-1, j).

r_cont: sp.Symbol = sp.Symbol("r", positive=True)
V_cyl_cont: sp.Expr = sp.Function("V")(r_cont, cont.z)
eps_cyl_cont: sp.Expr = sp.Function("\\varepsilon")(r_cont, cont.z)
rho_cyl_cont: sp.Expr = sp.Function("\\rho")(r_cont, cont.z)

gauss_cyl_cont: sp.Expr = (
    sp.diff(r_cont * eps_cyl_cont * sp.diff(V_cyl_cont, r_cont), r_cont) / r_cont
    + sp.diff(eps_cyl_cont * sp.diff(V_cyl_cont, cont.z), cont.z)
    + rho_cyl_cont
)

r_i: sp.Indexed = sp.IndexedBase("r")[i]
dr: sp.Indexed = sp.IndexedBase("\\Delta r")[i]
dz_j: sp.Indexed = sp.IndexedBase("\\Delta z")[j]
V_cyl: sp.Indexed = sp.IndexedBase("V")[i, j]
eps_cyl: sp.Indexed = sp.IndexedBase("\\varepsilon")[i, j]
rho_cyl: sp.Indexed = sp.IndexedBase("\\rho")[i, j]
eps_bar_cyl_r_sym: sp.Indexed = sp.IndexedBase("\\bar{\\varepsilon}_r")[i, j]
w_r_sym: sp.Indexed = sp.IndexedBase("w_r")[i, j]
w_z_sym: sp.Indexed = sp.IndexedBase("w_z")[i, j]

# Radial flux weight across face r[i+1/2]
w_r_expr: sp.Expr = 2 * sp.pi * r_i.subs(i, i + HALF) * eps_bar_cyl_r_sym.subs(i, i + HALF) * dz_j / dr.subs(i, i + HALF)

# Axial flux weight across face z[j+1/2] using exact annular ring areas
w_z_expr: sp.Expr = (
    sp.pi * (r_i.subs(i, i + HALF)**2 - r_i**2) * eps_cyl.subs({i: i + HALF, j: j + HALF})
    + sp.pi * (r_i**2 - r_i.subs(i, i - HALF)**2) * eps_cyl.subs({i: i - HALF, j: j + HALF})
) / dz_j.subs(j, j + HALF)

# Dual annular volume around node (i, j): pi * (r[i+1/2]^2 - r[i-1/2]^2) * dz[j]
vol_cyl_dual: sp.Expr = sp.pi * (r_i.subs(i, i + HALF)**2 - r_i.subs(i, i - HALF)**2) * dz_j

flux_cyl_lhs: sp.Expr = (
    w_r_sym.subs(i, i + HALF) * (V_cyl.subs(i, i + 1) - V_cyl)
    + w_r_sym.subs(i, i - HALF) * (V_cyl.subs(i, i - 1) - V_cyl)
    + w_z_sym.subs(j, j + HALF) * (V_cyl.subs(j, j + 1) - V_cyl)
    + w_z_sym.subs(j, j - HALF) * (V_cyl.subs(j, j - 1) - V_cyl)
)

# Divergence form for convergence verification: flux / dual_volume + rho = 0
eps_bar_cyl_r_expr: sp.Expr = (
    eps_cyl.subs({i: i + HALF, j: j + HALF}) * dz_j.subs(j, j + HALF)
    + eps_cyl.subs({i: i + HALF, j: j - HALF}) * dz_j.subs(j, j - HALF)
) / (2 * dz_j)

gauss_cyl_disc: sp.Expr = (
    flux_cyl_lhs.subs({
        w_r_sym.subs(i, i + HALF): w_r_expr,
        w_r_sym.subs(i, i - HALF): w_r_expr.subs(i, i - 1),
        w_z_sym.subs(j, j + HALF): w_z_expr,
        w_z_sym.subs(j, j - HALF): w_z_expr.subs(j, j - 1),
    }).subs({
        eps_bar_cyl_r_sym.subs(i, i + HALF): eps_bar_cyl_r_expr,
        eps_bar_cyl_r_sym.subs(i, i - HALF): eps_bar_cyl_r_expr.subs(i, i - 1),
    }) / vol_cyl_dual
    + rho_cyl
)

# =============================================================================
# 3c. Edges cut short by a conductor surface
# =============================================================================
# Where an edge joins a free node to a node in metal, the surface crosses it somewhere between.
# With theta the fraction of the edge outside metal, V falls over theta * dx rather than dx.
# In cylindrical form the radial face is at the middle of the open part, r_o, not of the edge.

theta_x_sym: sp.Indexed = sp.IndexedBase("\\theta_x")[i, j]
theta_y_sym: sp.Indexed = sp.IndexedBase("\\theta_y")[i, j]
r_open: sp.Indexed = sp.IndexedBase("r^o")[i]

w_x_cut_expr: sp.Expr = w_x_expr / theta_x_sym.subs(i, i + HALF)
w_y_cut_expr: sp.Expr = w_y_expr / theta_y_sym.subs(j, j + HALF)
w_r_cut_expr: sp.Expr = (
    w_r_expr.subs(r_i.subs(i, i + HALF), r_open.subs(i, i + HALF)) / theta_x_sym.subs(i, i + HALF)
)
w_z_cut_expr: sp.Expr = w_z_expr / theta_y_sym.subs(j, j + HALF)

# =============================================================================
# 4. Damped Jacobi equivalence (standard form vs residual form)
# =============================================================================
omega: sp.Symbol = sp.Symbol("\\omega", positive=True)
a_mm: sp.Symbol = sp.Symbol("a_{m,m}", nonzero=True)
b_m: sp.Symbol = sp.Symbol("b_m")
v_m_k: sp.Symbol = sp.Symbol("v_m^k")
off_diag_sum: sp.Symbol = sp.Symbol("S_m^k")  # sum_{n != m} a_{m,n} v_n^k

# Standard damped Jacobi: v^{k+1} = (omega / a_{m,m}) * (b_m - sum_{n!=m} a_{m,n} v_n^k) + (1 - omega) v_m^k
jacobi_standard: sp.Expr = (omega / a_mm) * (b_m - off_diag_sum) + (1 - omega) * v_m_k

# Residual form: r_m^k = b_m - (a_{m,m} v_m^k + sum_{n!=m} a_{m,n} v_n^k), v^{k+1} = v_m^k + omega * r_m^k / a_{m,m}
r_m_k_expr: sp.Expr = b_m - (a_mm * v_m_k + off_diag_sum)
jacobi_residual: sp.Expr = v_m_k + omega * r_m_k_expr / a_mm

# Keep unused imports referenced for downstream convenience
_ = (AXES, ijk, dS, get_discrete_differential_along_axis)
