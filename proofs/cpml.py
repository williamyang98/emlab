"""
Symbolic derivation of the Complex-Frequency-Shifted Convolutional Perfectly
Matched Layer (CFS-CPML) for both standard Yee-grid FDTD and Equivalent Circuit
FDTD (EC-FDTD).

Overview of the derivation stages in this module:
1. Frequency-domain stretched coordinate s_u(w) and partial-fraction split
   1/s_u(w) = 1/kappa_u + zeta_u(w).
2. Causal time-domain impulse response zeta_u(tau) and continuous stretched-
   coordinate Maxwell's equations (with auxiliary convolution ODEs).
3. Exact integration of zeta_u(tau) over a discrete time step [m*dt, (m+1)*dt]
   to obtain the Roden-Gedney (2000) recursive-convolution coefficients b_u, a_u
   and O(1) psi recurrences.
4. Staggered Yee-grid CPML discretisation (integer grid-line coefficients for E,
   half-integer cell-center coefficients for H).
5. Equivalent-circuit substitutions (E -> -V/dS, H -> I/dS, psi -> Psi/dA)
   showing that all cell spacings dx, dy, dz cancel out of both the V/I updates
   and the Psi recurrences implemented in the Rust/WGSL solver.

Sign convention note:
For every field axis `u` with cyclic perpendicular axes `(next, prev)`
(`x -> (y, z)`, `y -> (z, x)`, `z -> (x, y)`), the curl has a `+` derivative
along `next` and a `-` derivative along `prev`. Folding that minus sign into
the `prev` directional difference term makes both convolution terms add with
`+Psi_next + Psi_prev`, matching `apply_cpml_voltage` and `apply_cpml_current`
in the WGSL compute kernels 1-to-1.
"""

from __future__ import annotations
import sympy as sp
from .primitives import Vector3, Axis, AXES, get_perpendicular_axes
from .extras import replace_indexed_with_expr, expand_and_cancel, remove_common_denominator
from . import maxwell
from . import yee_grid
from . import fdtd
from . import ec_fdtd

# =============================================================================
# Stage 1: Frequency-domain CFS stretched coordinate and partial-fraction split
# =============================================================================

w = sp.Symbol("\\omega", real=True)
j = sp.I
tau = sp.Symbol("\\tau", real=True, nonnegative=True)
m_lag = sp.Symbol("m", integer=True, nonnegative=True)
epsilon_0 = sp.Symbol("\\varepsilon_0", positive=True)

# Positive scalar symbols per axis for clean symbolic integration / algebra
# (avoiding Piecewise guards in SymPy's definite integrals).
kappa_sym: Vector3[sp.Symbol] = Vector3.from_axes(
    lambda axis: sp.Symbol(f"\\kappa_{axis}", positive=True)
)
sigma_pml_sym: Vector3[sp.Symbol] = Vector3.from_axes(
    lambda axis: sp.Symbol(f"\\sigma_{{\\text{{pml}},{axis}}}", positive=True)
)
alpha_pml_sym: Vector3[sp.Symbol] = Vector3.from_axes(
    lambda axis: sp.Symbol(f"\\alpha_{{\\text{{pml}},{axis}}}", positive=True)
)

# CFS stretching factor along each axis u:
#   s_u(w) = kappa_u + sigma_{pml,u} / (alpha_{pml,u} + j * w * epsilon_0)
s_coord: Vector3[sp.Symbol] = Vector3.from_axes(lambda axis: sp.Symbol(f"s_{axis}"))
s_coord_expr: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: kappa_sym[axis] + sigma_pml_sym[axis] / (alpha_pml_sym[axis] + j * w * epsilon_0)
)

# Decay rate gamma_u = (sigma_{pml,u}/kappa_u + alpha_{pml,u}) / epsilon_0
gamma_sym: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (sigma_pml_sym[axis] / kappa_sym[axis] + alpha_pml_sym[axis]) / epsilon_0
)

# Partial-fraction decomposition of 1 / s_u(w) = 1 / kappa_u + zeta_u(w), where:
#   zeta_u(w) = -(sigma_{pml,u} / (epsilon_0 * kappa_u^2)) / (j*w + gamma_u)
zeta_freq_expr: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: -(sigma_pml_sym[axis] / (epsilon_0 * kappa_sym[axis]**2)) / (j * w + gamma_sym[axis])
)
inv_s_split_expr: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: 1 / kappa_sym[axis] + zeta_freq_expr[axis]
)

# =============================================================================
# Stage 2: Causal time-domain impulse response and discrete b_u, a_u derivation
# =============================================================================

# Inverse Fourier transform of 1 / (j*w + gamma_u) is exp(-gamma_u * tau) * u(tau),
# so for tau >= 0:
#   zeta_u(tau) = -(sigma_{pml,u} / (epsilon_0 * kappa_u^2)) * exp(-gamma_u * tau)
zeta_time_expr: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: -(sigma_pml_sym[axis] / (epsilon_0 * kappa_sym[axis]**2)) * sp.exp(-gamma_sym[axis] * tau)
)

# Piecewise-constant discrete convolution kernel over lag interval [m*dt, (m+1)*dt]:
#   Z_u(m) = integral_{m*dt}^{(m+1)*dt} zeta_u(tau) dtau
Z_m_integral: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: sp.simplify(
        sp.integrate(zeta_time_expr[axis], (tau, m_lag * yee_grid.dt, (m_lag + 1) * yee_grid.dt))
    )
)

# Closed-form Roden-Gedney CPML coefficients:
#   b_u = exp(-(sigma_{pml,u}/kappa_u + alpha_{pml,u}) * dt / epsilon_0)
#   a_u = (sigma_{pml,u} / (sigma_{pml,u}*kappa_u + alpha_{pml,u}*kappa_u^2)) * (b_u - 1)
# Notice Z_u(m) = b_u^m * a_u, which collapses the convolution sum into the O(1)
# recurrence: psi^n = b_u * psi^{n-1} + a_u * D^n.
b_coeff_expr: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: sp.exp(-gamma_sym[axis] * yee_grid.dt)
)
a_coeff_expr: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (
        sigma_pml_sym[axis]
        / (sigma_pml_sym[axis] * kappa_sym[axis] + alpha_pml_sym[axis] * kappa_sym[axis]**2)
    ) * (b_coeff_expr[axis] - 1)
)

# =============================================================================
# Stage 3: Continuous stretched-coordinate Maxwell equations & auxiliary ODEs
# =============================================================================

xyz: Vector3[sp.Symbol] = Vector3(maxwell.x, maxwell.y, maxwell.z)
kappa_cont: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: sp.Function(f"\\kappa_{axis}")(xyz[axis])
)
sigma_pml_cont: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: sp.Function(f"\\sigma_{{pml,{axis}}}")(xyz[axis])
)
alpha_pml_cont: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: sp.Function(f"\\alpha_{{pml,{axis}}}")(xyz[axis])
)

# Continuous signed directional derivatives for each curl component (axis -> (next, prev)):
#   curl_H[axis] = (+dH_{prev}/d(next)) + (-dH_{next}/d(prev))
#   curl_E[axis] = (+dE_{prev}/d(next)) + (-dE_{next}/d(prev))
type AxisPair = tuple[Axis, Axis]

psi_e_cont: dict[AxisPair, sp.Expr] = {}
psi_m_cont: dict[AxisPair, sp.Expr] = {}
diff_H_cont: dict[AxisPair, sp.Expr] = {}
diff_E_cont: dict[AxisPair, sp.Expr] = {}

for _axis in AXES:
    _next, _prev = get_perpendicular_axes(_axis)
    psi_e_cont[(_axis, _next)] = sp.Function(f"\\psi_{{e,{_axis}{_next}}}")(
        maxwell.x, maxwell.y, maxwell.z, maxwell.t
    )
    psi_e_cont[(_axis, _prev)] = sp.Function(f"\\psi_{{e,{_axis}{_prev}}}")(
        maxwell.x, maxwell.y, maxwell.z, maxwell.t
    )
    psi_m_cont[(_axis, _next)] = sp.Function(f"\\psi_{{m,{_axis}{_next}}}")(
        maxwell.x, maxwell.y, maxwell.z, maxwell.t
    )
    psi_m_cont[(_axis, _prev)] = sp.Function(f"\\psi_{{m,{_axis}{_prev}}}")(
        maxwell.x, maxwell.y, maxwell.z, maxwell.t
    )
    # Signed derivative terms matching curl_F[axis] = D_{axis, next} + D_{axis, prev}
    diff_H_cont[(_axis, _next)] = sp.diff(maxwell.H[_prev], maxwell.get_axis_variable(_next))
    diff_H_cont[(_axis, _prev)] = -sp.diff(maxwell.H[_next], maxwell.get_axis_variable(_prev))
    diff_E_cont[(_axis, _next)] = sp.diff(maxwell.E[_prev], maxwell.get_axis_variable(_next))
    diff_E_cont[(_axis, _prev)] = -sp.diff(maxwell.E[_next], maxwell.get_axis_variable(_prev))

# Continuous stretched curls (law = 0 residuals):
stretched_curl_H_cont: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (
        diff_H_cont[(axis, get_perpendicular_axes(axis)[0])] / kappa_cont[get_perpendicular_axes(axis)[0]]
        + psi_e_cont[(axis, get_perpendicular_axes(axis)[0])]
        + diff_H_cont[(axis, get_perpendicular_axes(axis)[1])] / kappa_cont[get_perpendicular_axes(axis)[1]]
        + psi_e_cont[(axis, get_perpendicular_axes(axis)[1])]
    )
)
stretched_curl_E_cont: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (
        diff_E_cont[(axis, get_perpendicular_axes(axis)[0])] / kappa_cont[get_perpendicular_axes(axis)[0]]
        + psi_m_cont[(axis, get_perpendicular_axes(axis)[0])]
        + diff_E_cont[(axis, get_perpendicular_axes(axis)[1])] / kappa_cont[get_perpendicular_axes(axis)[1]]
        + psi_m_cont[(axis, get_perpendicular_axes(axis)[1])]
    )
)

ampere_maxwell_cont: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (
        stretched_curl_H_cont[axis]
        - maxwell.epsilon * sp.diff(maxwell.E[axis], maxwell.t)
        - maxwell.sigma * maxwell.E[axis]
        - maxwell.J[axis]
    )
)
faraday_cont: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (
        stretched_curl_E_cont[axis]
        + maxwell.mu * sp.diff(maxwell.H[axis], maxwell.t)
    )
)

# Continuous 1st-order ODE satisfied by any convolution variable psi(t) = (zeta_u * D)(t):
#   d(psi)/dt + gamma_u * psi + (sigma_{pml,u} / (epsilon_0 * kappa_u^2)) * D = 0
def make_psi_ode_residual(psi_fn: sp.Expr, deriv_expr: sp.Expr, diff_axis: Axis) -> sp.Expr:
    gamma_u = (sigma_pml_cont[diff_axis] / kappa_cont[diff_axis] + alpha_pml_cont[diff_axis]) / epsilon_0
    coeff_u = sigma_pml_cont[diff_axis] / (epsilon_0 * kappa_cont[diff_axis]**2)
    return sp.diff(psi_fn, maxwell.t) + gamma_u * psi_fn + coeff_u * deriv_expr

# =============================================================================
# Stage 4: Staggered Yee-grid FDTD CPML discretisation
# =============================================================================

# 1D staggered CPML coefficients along each differentiation axis u:
# - Electric (voltage) updates differentiate H across integer grid lines (i, j, k).
# - Magnetic (current) updates differentiate E across half-integer cell centers (i+1/2, j+1/2, k+1/2).
# Here we index each 1D profile by the coordinate index of its differentiation axis.
axis_idx: Vector3[sp.Idx] = yee_grid.ijk

kappa_e: Vector3[sp.Indexed] = Vector3.from_axes(
    lambda axis: sp.IndexedBase(f"\\kappa_{{e,{axis}}}")[axis_idx[axis]]
)
b_e: Vector3[sp.Indexed] = Vector3.from_axes(
    lambda axis: sp.IndexedBase(f"b_{{e,{axis}}}")[axis_idx[axis]]
)
a_e: Vector3[sp.Indexed] = Vector3.from_axes(
    lambda axis: sp.IndexedBase(f"a_{{e,{axis}}}")[axis_idx[axis]]
)

kappa_m: Vector3[sp.Indexed] = Vector3.from_axes(
    lambda axis: sp.IndexedBase(f"\\kappa_{{m,{axis}}}")[axis_idx[axis]]
)
b_m: Vector3[sp.Indexed] = Vector3.from_axes(
    lambda axis: sp.IndexedBase(f"b_{{m,{axis}}}")[axis_idx[axis]]
)
a_m: Vector3[sp.Indexed] = Vector3.from_axes(
    lambda axis: sp.IndexedBase(f"a_{{m,{axis}}}")[axis_idx[axis]]
)

# Discrete FDTD auxiliary fields psi_e (edge-centered, half-integer time n-1/2)
# and psi_m (face-centered, integer time n).
psi_e_disc: dict[AxisPair, sp.Indexed] = {}
psi_m_disc: dict[AxisPair, sp.Indexed] = {}
for _axis in AXES:
    for _diff_axis in get_perpendicular_axes(_axis):
        psi_e_disc[(_axis, _diff_axis)] = fdtd.create_discretise_spacetime(
            f"\\psi_{{e,{_axis}{_diff_axis}}}"
        )
        psi_m_disc[(_axis, _diff_axis)] = fdtd.create_discretise_spacetime(
            f"\\psi_{{m,{_axis}{_diff_axis}}}"
        )

def _stagger_for_edge(expr: sp.Expr, axis: Axis) -> sp.Expr:
    return expr.subs(axis_idx[axis], axis_idx[axis] + yee_grid.HALF)

def _stagger_for_face(expr: sp.Expr, axis: Axis) -> sp.Expr:
    next_axis, prev_axis = get_perpendicular_axes(axis)
    return expr.subs({
        axis_idx[next_axis]: axis_idx[next_axis] + yee_grid.HALF,
        axis_idx[prev_axis]: axis_idx[prev_axis] + yee_grid.HALF,
    })

def _discrete_signed_curl_terms(
    field: Vector3[sp.Expr], axis: Axis
) -> tuple[sp.Expr, sp.Expr]:
    """
    Returns the two finite-difference terms `(d_next, d_prev)` whose sum equals
    the unstretched discrete curl `(nabla x field)[axis]` at the origin `(i,j,k)`:
        d_next = +(field[prev](+1/2) - field[prev](-1/2)) / dS[next]
        d_prev = -(field[next](+1/2) - field[next](-1/2)) / dS[prev]
    """
    next_axis, prev_axis = get_perpendicular_axes(axis)
    d_next = yee_grid.get_discrete_differential_along_axis(field[prev_axis], next_axis)
    d_prev = -yee_grid.get_discrete_differential_along_axis(field[next_axis], prev_axis)
    return d_next, d_prev

# Discrete directional differences in FDTD (staggered to edge/face & proper time step)
diff_H_fdtd: dict[AxisPair, sp.Expr] = {}
diff_E_fdtd: dict[AxisPair, sp.Expr] = {}
psi_e_staggered: dict[AxisPair, sp.Expr] = {}
psi_m_staggered: dict[AxisPair, sp.Expr] = {}

for _axis in AXES:
    _next, _prev = get_perpendicular_axes(_axis)
    _dH_next, _dH_prev = _discrete_signed_curl_terms(fdtd.H, _axis)
    diff_H_fdtd[(_axis, _next)] = _stagger_for_edge(_dH_next, _axis).subs(yee_grid.n, yee_grid.n - yee_grid.HALF)
    diff_H_fdtd[(_axis, _prev)] = _stagger_for_edge(_dH_prev, _axis).subs(yee_grid.n, yee_grid.n - yee_grid.HALF)
    psi_e_staggered[(_axis, _next)] = _stagger_for_edge(psi_e_disc[(_axis, _next)], _axis).subs(
        yee_grid.n, yee_grid.n - yee_grid.HALF
    )
    psi_e_staggered[(_axis, _prev)] = _stagger_for_edge(psi_e_disc[(_axis, _prev)], _axis).subs(
        yee_grid.n, yee_grid.n - yee_grid.HALF
    )

    _dE_next, _dE_prev = _discrete_signed_curl_terms(fdtd.E, _axis)
    diff_E_fdtd[(_axis, _next)] = _stagger_for_face(_dE_next, _axis)
    diff_E_fdtd[(_axis, _prev)] = _stagger_for_face(_dE_prev, _axis)
    psi_m_staggered[(_axis, _next)] = _stagger_for_face(psi_m_disc[(_axis, _next)], _axis)
    psi_m_staggered[(_axis, _prev)] = _stagger_for_face(psi_m_disc[(_axis, _prev)], _axis)

# Staggered 1D CPML coefficients at their exact evaluation points:
# - For electric update on edge `axis`: `next` and `prev` are integer indices (unchanged).
# - For magnetic update on face `axis`: `next` and `prev` are half-integer indices (+1/2).
def _m_coeff(vec: Vector3[sp.Indexed], diff_axis: Axis) -> sp.Expr:
    return vec[diff_axis].subs(axis_idx[diff_axis], axis_idx[diff_axis] + yee_grid.HALF)

# Stretched FDTD Ampère-Maxwell & Faraday laws (law = 0 residuals):
ampere_maxwell_fdtd_cpml: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (
        diff_H_fdtd[(axis, get_perpendicular_axes(axis)[0])] / kappa_e[get_perpendicular_axes(axis)[0]]
        + psi_e_staggered[(axis, get_perpendicular_axes(axis)[0])]
        + diff_H_fdtd[(axis, get_perpendicular_axes(axis)[1])] / kappa_e[get_perpendicular_axes(axis)[1]]
        + psi_e_staggered[(axis, get_perpendicular_axes(axis)[1])]
        - _stagger_for_edge(
            fdtd.epsilon * yee_grid.get_discrete_differential_along_axis(fdtd.E[axis], "t")
            + fdtd.sigma * ((fdtd.E[axis] + fdtd.E[axis].subs(yee_grid.n, yee_grid.n - 1)) / 2)
            + fdtd.J[axis].subs(yee_grid.n, yee_grid.n - yee_grid.HALF),
            axis,
        )
    )
)

faraday_fdtd_cpml: Vector3[sp.Expr] = Vector3.from_axes(
    lambda axis: (
        diff_E_fdtd[(axis, get_perpendicular_axes(axis)[0])] / _m_coeff(kappa_m, get_perpendicular_axes(axis)[0])
        + psi_m_staggered[(axis, get_perpendicular_axes(axis)[0])]
        + diff_E_fdtd[(axis, get_perpendicular_axes(axis)[1])] / _m_coeff(kappa_m, get_perpendicular_axes(axis)[1])
        + psi_m_staggered[(axis, get_perpendicular_axes(axis)[1])]
        + _stagger_for_face(
            fdtd.mu * yee_grid.get_discrete_differential_along_axis(fdtd.H[axis], "t"),
            axis,
        ).subs(yee_grid.n, yee_grid.n + yee_grid.HALF)
    )
)

# Discrete FDTD psi recurrences (law = 0 residuals):
#   psi^t - b * psi^{t-1} - a * D^t = 0
psi_e_recurrence_fdtd: dict[AxisPair, sp.Expr] = {}
psi_m_recurrence_fdtd: dict[AxisPair, sp.Expr] = {}
for _axis in AXES:
    for _diff_axis in get_perpendicular_axes(_axis):
        _psi_e = psi_e_staggered[(_axis, _diff_axis)]
        psi_e_recurrence_fdtd[(_axis, _diff_axis)] = (
            _psi_e
            - b_e[_diff_axis] * _psi_e.subs(yee_grid.n, yee_grid.n - 1)
            - a_e[_diff_axis] * diff_H_fdtd[(_axis, _diff_axis)]
        )
        _psi_m = psi_m_staggered[(_axis, _diff_axis)]
        psi_m_recurrence_fdtd[(_axis, _diff_axis)] = (
            _psi_m
            - _m_coeff(b_m, _diff_axis) * _psi_m.subs(yee_grid.n, yee_grid.n - 1)
            - _m_coeff(a_m, _diff_axis) * diff_E_fdtd[(_axis, _diff_axis)]
        )

# =============================================================================
# Stage 5: Equivalent-Circuit (EC-FDTD) CPML substitution
# =============================================================================

# Circuit-unit auxiliary convolution variables:
#   Psi_V (Amperes): psi_{e, u v} = +Psi_{V_u, v} / dA[u]
#   Psi_I (Volts):   psi_{m, u v} = -Psi_{I_u, v} / dA[u]
# The minus sign on Psi_I matches E = -V / dS so that Psi_I directly tracks the
# positive/signed voltage loop differences used in `kernel_update_current.wgsl`.
Psi_V: dict[AxisPair, sp.Indexed] = {}
Psi_I: dict[AxisPair, sp.Indexed] = {}
psi_e_subs: dict[AxisPair, sp.Expr] = {}
psi_m_subs: dict[AxisPair, sp.Expr] = {}

for _axis in AXES:
    for _diff_axis in get_perpendicular_axes(_axis):
        Psi_V[(_axis, _diff_axis)] = fdtd.create_discretise_spacetime(
            f"\\Psi_{{V_{_axis},{_diff_axis}}}"
        )
        Psi_I[(_axis, _diff_axis)] = fdtd.create_discretise_spacetime(
            f"\\Psi_{{I_{_axis},{_diff_axis}}}"
        )
        psi_e_subs[(_axis, _diff_axis)] = Psi_V[(_axis, _diff_axis)] / yee_grid.dA[_axis]
        psi_m_subs[(_axis, _diff_axis)] = -Psi_I[(_axis, _diff_axis)] / yee_grid.dA[_axis]

def replace_cpml_with_equivalent_circuit(expr: sp.Expr, material_axis: Axis) -> sp.Expr:
    """
    Applies the standard EC-FDTD substitutions plus the circuit-unit Psi_V / Psi_I
    substitutions, clears the common cell-area denominator, and cancels all dS.
    """
    for pair in psi_e_disc:
        expr = replace_indexed_with_expr(expr, psi_e_disc[pair], psi_e_subs[pair])
    for pair in psi_m_disc:
        expr = replace_indexed_with_expr(expr, psi_m_disc[pair], psi_m_subs[pair])
    expr = ec_fdtd.replace_with_equivalent_circuit(expr, material_axis)
    return expr

# EC-FDTD CPML laws (all dx, dy, dz factors cancel symbolically!)
ampere_maxwell_ec_cpml: Vector3[sp.Expr] = ampere_maxwell_fdtd_cpml.map(
    lambda axis, value: replace_cpml_with_equivalent_circuit(value, axis)
)
faraday_ec_cpml: Vector3[sp.Expr] = faraday_fdtd_cpml.map(
    lambda axis, value: replace_cpml_with_equivalent_circuit(value, axis)
)

# EC-FDTD CPML Psi recurrences (all dx, dy, dz factors cancel symbolically!)
Psi_V_recurrence_ec: dict[AxisPair, sp.Expr] = {
    pair: replace_cpml_with_equivalent_circuit(expr, pair[0])
    for pair, expr in psi_e_recurrence_fdtd.items()
}
Psi_I_recurrence_ec: dict[AxisPair, sp.Expr] = {
    pair: replace_cpml_with_equivalent_circuit(expr, pair[0])
    for pair, expr in psi_m_recurrence_fdtd.items()
}

# Staggered circuit-unit Psi targets and signed directional loop differences
Psi_V_staggered: dict[AxisPair, sp.Expr] = {
    (axis, diff_axis): _stagger_for_edge(Psi_V[(axis, diff_axis)], axis).subs(
        yee_grid.n, yee_grid.n - yee_grid.HALF
    )
    for axis in AXES
    for diff_axis in get_perpendicular_axes(axis)
}
Psi_I_staggered: dict[AxisPair, sp.Expr] = {
    (axis, diff_axis): _stagger_for_face(Psi_I[(axis, diff_axis)], axis)
    for axis in AXES
    for diff_axis in get_perpendicular_axes(axis)
}

def _signed_loop_diff(field: Vector3[sp.Expr], axis: Axis) -> tuple[sp.Expr, sp.Expr]:
    """
    Returns `(D_next, D_prev)` for the unweighted circuit loop sum around `axis`:
        D_next = +(field[prev](+1/2) - field[prev](-1/2))
        D_prev = -(field[next](+1/2) - field[next](-1/2))
    Their sum equals `yee_grid.get_loop_sum_around_axis(field, axis)`.
    """
    next_axis, prev_axis = get_perpendicular_axes(axis)
    idx_next = axis_idx[next_axis]
    idx_prev = axis_idx[prev_axis]
    d_next = (
        field[prev_axis].subs(idx_next, idx_next + yee_grid.HALF)
        - field[prev_axis].subs(idx_next, idx_next - yee_grid.HALF)
    )
    d_prev = (
        -field[next_axis].subs(idx_prev, idx_prev + yee_grid.HALF)
        + field[next_axis].subs(idx_prev, idx_prev - yee_grid.HALF)
    )
    return d_next, d_prev

diff_I_ec: dict[AxisPair, sp.Expr] = {}
diff_V_ec: dict[AxisPair, sp.Expr] = {}
for _axis in AXES:
    _next, _prev = get_perpendicular_axes(_axis)
    _dI_next, _dI_prev = _signed_loop_diff(ec_fdtd.I, _axis)
    diff_I_ec[(_axis, _next)] = _stagger_for_edge(_dI_next, _axis).subs(yee_grid.n, yee_grid.n - yee_grid.HALF)
    diff_I_ec[(_axis, _prev)] = _stagger_for_edge(_dI_prev, _axis).subs(yee_grid.n, yee_grid.n - yee_grid.HALF)

    _dV_next, _dV_prev = _signed_loop_diff(ec_fdtd.V, _axis)
    diff_V_ec[(_axis, _next)] = _stagger_for_face(_dV_next, _axis)
    diff_V_ec[(_axis, _prev)] = _stagger_for_face(_dV_prev, _axis)
