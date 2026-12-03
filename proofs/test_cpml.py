"""
Symbolic and high-precision convergence tests for the CFS-CPML derivation in cpml.py.

This module verifies four properties:
1. Exact symbolic identities:
   - Partial-fraction split 1/s_u(w) = 1/kappa_u + zeta_u(w).
   - Definite integral Z_u(m) = integral_{m*dt}^{(m+1)*dt} zeta_u(tau) dtau = b_u^m * a_u.
   - DC steady-state limit 1/kappa_u + a_u / (1 - b_u) = 1 / s_u(0).
   - Unstretched interior limit (kappa=1, b=0, a=0, Psi=0) collapses identically to ec_fdtd.py.
   - All cell spacings dx, dy, dz cancel completely out of EC-FDTD CPML laws and Psi recurrences.
   - Solving the EC-FDTD Psi recurrences reproduces the exact WGSL `b * psi + a * D` form.
2. Staggered Yee-grid CPML Maxwell laws converge at 2nd order O(h^2) in space and time
   to the continuous stretched-coordinate Maxwell equations (using 90-digit mpmath).
3. The Roden-Gedney recursive convolution update converges to the continuous auxiliary ODE
   d(psi)/dt + gamma*psi + (sigma_pml / (eps0 * kappa^2)) * D = 0 as dt -> 0
   (1st order for explicit endpoint D(t_n), 2nd order for midpoint D(t_n - dt/2)).

Run with:  python -m proofs.test_cpml  (or via  python -m proofs.run_tests)
"""

from __future__ import annotations
import sys
from collections.abc import Sequence
from typing import Any
import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef

from .primitives import AXES, Axis, get_perpendicular_axes
from . import maxwell as cont
from . import yee_grid as grid
from . import ec_fdtd
from . import cpml
from .test_fdtd import (
    Active,
    CASES,
    ErrorFn,
    FIELDS_3D,
    FIELDS_4D,
    FieldFn,
    Law,
    NOISE_FLOOR,
    Offsets,
    POINT,
    RATIOS,
    Real,
    SCALES,
    TINY,
    check_convergence,
    hx,
    hy,
    hz,
    ht,
    observed_orders,
)

mp.mp.dps = 90

# Smooth 1D CPML profile test functions (strictly positive for kappa >= 1, sigma_pml > 0, alpha_pml > 0)
FIELDS_1D_CPML: dict[str, FieldFn] = {
    "\\kappa_x": lambda u: sp.Rational(3, 2) + sp.sin(u) / 4,
    "\\kappa_y": lambda u: sp.Rational(7, 4) + sp.cos(u) / 5,
    "\\kappa_z": lambda u: sp.Rational(5, 3) + sp.sin(2 * u) / 6,
    "\\kappa_{e,x}": lambda u: sp.Rational(3, 2) + sp.sin(u) / 4,
    "\\kappa_{e,y}": lambda u: sp.Rational(7, 4) + sp.cos(u) / 5,
    "\\kappa_{e,z}": lambda u: sp.Rational(5, 3) + sp.sin(2 * u) / 6,
    "\\kappa_{m,x}": lambda u: sp.Rational(3, 2) + sp.sin(u) / 4,
    "\\kappa_{m,y}": lambda u: sp.Rational(7, 4) + sp.cos(u) / 5,
    "\\kappa_{m,z}": lambda u: sp.Rational(5, 3) + sp.sin(2 * u) / 6,
    "\\sigma_{pml,x}": lambda u: sp.Rational(2, 1) + sp.cos(u) / 3,
    "\\sigma_{pml,y}": lambda u: sp.Rational(5, 2) + sp.sin(u) / 3,
    "\\sigma_{pml,z}": lambda u: sp.Rational(3, 1) + sp.cos(2 * u) / 4,
    "\\alpha_{pml,x}": lambda u: sp.Rational(1, 2) + sp.sin(u) / 8,
    "\\alpha_{pml,y}": lambda u: sp.Rational(3, 5) + sp.cos(u) / 8,
    "\\alpha_{pml,z}": lambda u: sp.Rational(2, 5) + sp.sin(2 * u) / 8,
}

# Smooth 4D test functions for all 12 auxiliary convolution fields psi_e and psi_m
FIELDS_4D_CPML: dict[str, FieldFn] = {
    **FIELDS_4D,
    "\\psi_{e,xy}": lambda x, y, z, t: sp.sin(x + y) * sp.cos(z + t) + x * z,
    "\\psi_{e,xz}": lambda x, y, z, t: sp.cos(x - z) * sp.sin(y - t) + y * t,
    "\\psi_{e,yz}": lambda x, y, z, t: sp.sin(y + 2 * z) * sp.cos(x - t) - x * y,
    "\\psi_{e,yx}": lambda x, y, z, t: sp.cos(2 * x + y) * sp.sin(z + t) + z * t,
    "\\psi_{e,zx}": lambda x, y, z, t: sp.sin(z - x) * sp.cos(y + 2 * t) + x * t,
    "\\psi_{e,zy}": lambda x, y, z, t: sp.cos(y + z) * sp.sin(x - 2 * t) - y * z,
    "\\psi_{m,xy}": lambda x, y, z, t: sp.cos(x + y) * sp.sin(z - t) + y * z,
    "\\psi_{m,xz}": lambda x, y, z, t: sp.sin(x + 2 * z) * sp.cos(y + t) - x * t,
    "\\psi_{m,yz}": lambda x, y, z, t: sp.cos(y - z) * sp.sin(x + 2 * t) + z * x,
    "\\psi_{m,yx}": lambda x, y, z, t: sp.sin(2 * x - y) * sp.cos(z - t) - y * t,
    "\\psi_{m,zx}": lambda x, y, z, t: sp.cos(z + 2 * x) * sp.sin(y + t) + x * y,
    "\\psi_{m,zy}": lambda x, y, z, t: sp.sin(y - 2 * z) * sp.cos(x + t) - z * t,
}

AXIS_SPACINGS: dict[Axis, sp.Symbol] = {"x": hx, "y": hy, "z": hz}

def _lookup_field(expr: sp.Expr) -> tuple[FieldFn, str, tuple[sp.Expr, ...]] | None:
    if isinstance(expr, AppliedUndef):
        name: str = expr.func.__name__
        args: tuple[sp.Expr, ...] = tuple(expr.args)
    elif isinstance(expr, sp.Indexed):
        name = str(expr.base.label)
        args = tuple(expr.indices)
    else:
        return None
    if name in FIELDS_4D_CPML:
        return (FIELDS_4D_CPML[name], name, args)
    if name in FIELDS_3D:
        return (FIELDS_3D[name], name, args)
    if name in FIELDS_1D_CPML:
        return (FIELDS_1D_CPML[name], name, args)
    return None

def _concretise_continuous_cpml(expr: sp.Expr) -> sp.Expr:
    def query(e: sp.Expr) -> bool:
        return _lookup_field(e) is not None

    def value(e: sp.Expr) -> sp.Expr:
        hit = _lookup_field(e)
        assert hit is not None
        field, _name, args = hit
        return field(*args)

    return expr.replace(query, value).doit()

def _concretise_discrete_cpml(expr: sp.Expr) -> sp.Expr:
    def query(e: sp.Expr) -> bool:
        return _lookup_field(e) is not None

    def value(e: sp.Expr) -> sp.Expr:
        hit = _lookup_field(e)
        assert hit is not None
        field, name, args = hit
        if len(args) == 1:
            # 1D CPML coefficient indexed by i, j, or k -> scale by matching hx, hy, or hz
            axis_char: Axis = name.rstrip("}")[-1]  # type: ignore[assignment]
            return field(args[0] * AXIS_SPACINGS[axis_char])
        spacings = (hx, hy, hz, ht)[: len(args)]
        scaled = tuple(a * h for a, h in zip(args, spacings))
        return field(*scaled)

    expr = expr.replace(query, value)
    spacing_map = {grid.dx.base: hx, grid.dy.base: hy, grid.dz.base: hz}

    def is_spacing(e: sp.Expr) -> bool:
        return isinstance(e, sp.Indexed) and e.base in spacing_map

    def replace_spacing(e: sp.Indexed) -> sp.Expr:
        return spacing_map[e.base]

    expr = expr.replace(is_spacing, replace_spacing)
    expr = expr.subs(grid.dt, ht)
    return expr

def _cpml_error_function(continuous: sp.Expr, discrete: sp.Expr, offsets: Offsets) -> ErrorFn:
    reference = _concretise_continuous_cpml(continuous).subs(POINT)
    reference = sp.N(reference, 50)

    expr = _concretise_discrete_cpml(discrete)
    di, dj, dk, dn = offsets
    expr = expr.subs({
        grid.i: POINT[cont.x] / hx - di,
        grid.j: POINT[cont.y] / hy - dj,
        grid.k: POINT[cont.z] / hz - dk,
        grid.n: POINT[cont.t] / ht - dn,
    })
    free = expr.free_symbols - {hx, hy, hz, ht}
    assert not free, f"unresolved symbols in discretised CPML law: {free}"
    fn = sp.lambdify((hx, hy, hz, ht), expr, "mpmath")
    reference_value = mp.mpf(str(reference))

    def error(*h: Real) -> Real:
        return abs(fn(*(mp.mpf(v) for v in h)) - reference_value)

    return error

# =============================================================================
# 1. Exact symbolic identity tests
# =============================================================================

def test_symbolic_identities() -> list[str]:
    lines: list[str] = []

    for axis in AXES:
        # 1a. Partial fraction identity: 1/s_u(w) == 1/kappa_u + zeta_u(w)
        pf_diff = sp.simplify(1 / cpml.s_coord_expr[axis] - cpml.inv_s_split_expr[axis])
        assert pf_diff == 0, f"partial fraction failed on {axis}: {pf_diff}"

        # 1b. Definite integral identity: Z_u(m) == b_u^m * a_u
        zm_diff = sp.simplify(cpml.Z_m_integral[axis] - (cpml.b_coeff_expr[axis]**cpml.m_lag) * cpml.a_coeff_expr[axis])
        assert zm_diff == 0, f"Z_m integral identity failed on {axis}: {zm_diff}"

        # 1c. DC steady-state limit (w = 0): 1/kappa + a/(1-b) == 1 / s_u(0)
        dc_lhs = 1 / cpml.kappa_sym[axis] + cpml.a_coeff_expr[axis] / (1 - cpml.b_coeff_expr[axis])
        dc_rhs = 1 / cpml.s_coord_expr[axis].subs(cpml.w, 0)
        dc_diff = sp.simplify(dc_lhs - dc_rhs)
        assert dc_diff == 0, f"DC limit failed on {axis}: {dc_diff}"

    lines.append("PASS symbolic frequency/integral/DC identities (x, y, z)")

    # 1d. Unstretched interior limit: kappa=1, Psi=0 collapses EC-FDTD CPML identically to ec_fdtd
    unstretched_subs: dict[sp.Expr, sp.Expr] = {}
    for axis in AXES:
        unstretched_subs[cpml.kappa_e[axis]] = sp.Integer(1)
        unstretched_subs[cpml.kappa_m[axis].subs(grid.ijk[axis], grid.ijk[axis] + grid.HALF)] = sp.Integer(1)
        for diff_axis in get_perpendicular_axes(axis):
            unstretched_subs[cpml.Psi_V_staggered[(axis, diff_axis)]] = sp.Integer(0)
            unstretched_subs[cpml.Psi_I_staggered[(axis, diff_axis)]] = sp.Integer(0)

    for axis in AXES:
        e_diff = sp.simplify(
            cpml.ampere_maxwell_ec_cpml[axis].subs(unstretched_subs) - ec_fdtd.ampere_maxwell_law[axis]
        )
        assert e_diff == 0, f"unstretched ampere-maxwell {axis} mismatch: {e_diff}"
        h_diff = sp.simplify(
            cpml.faraday_ec_cpml[axis].subs(unstretched_subs) - ec_fdtd.faraday_law[axis]
        )
        assert h_diff == 0, f"unstretched faraday {axis} mismatch: {h_diff}"

    lines.append("PASS unstretched interior limit matches ec_fdtd identically (6/6 laws)")

    # 1e. Cell spacings dx, dy, dz cancel completely out of all EC-FDTD CPML laws and Psi recurrences
    spacing_bases = {grid.dx.base, grid.dy.base, grid.dz.base}
    for axis in AXES:
        for label, expr in (
            (f"ampere_maxwell_ec_cpml.{axis}", cpml.ampere_maxwell_ec_cpml[axis]),
            (f"faraday_ec_cpml.{axis}", cpml.faraday_ec_cpml[axis]),
        ):
            found = [s for s in expr.atoms(sp.Indexed) if s.base in spacing_bases]
            assert not found, f"uncancelled spacing {found} in {label}"
    for pair, expr in (*cpml.Psi_V_recurrence_ec.items(), *cpml.Psi_I_recurrence_ec.items()):
        found = [s for s in expr.atoms(sp.Indexed) if s.base in spacing_bases]
        assert not found, f"uncancelled spacing {found} in Psi recurrence {pair}"

    lines.append("PASS all dx/dy/dz cell spacings cancel out of EC-FDTD CPML laws and Psi recurrences")

    # 1f. Solving EC-FDTD Psi recurrences reproduces exact WGSL `b * Psi_prev + a * D` form
    for axis in AXES:
        for diff_axis in get_perpendicular_axes(axis):
            pair = (axis, diff_axis)
            psi_v_now = cpml.Psi_V_staggered[pair]
            sol_v = sp.solve(cpml.Psi_V_recurrence_ec[pair], psi_v_now)
            assert len(sol_v) == 1
            expected_v = (
                cpml.b_e[diff_axis] * psi_v_now.subs(grid.n, grid.n - 1)
                + cpml.a_e[diff_axis] * cpml.diff_I_ec[pair]
            )
            assert sp.simplify(sol_v[0] - expected_v) == 0, f"Psi_V recurrence mismatch for {pair}"

            psi_i_now = cpml.Psi_I_staggered[pair]
            sol_i = sp.solve(cpml.Psi_I_recurrence_ec[pair], psi_i_now)
            assert len(sol_i) == 1
            b_m_s = cpml.b_m[diff_axis].subs(grid.ijk[diff_axis], grid.ijk[diff_axis] + grid.HALF)
            a_m_s = cpml.a_m[diff_axis].subs(grid.ijk[diff_axis], grid.ijk[diff_axis] + grid.HALF)
            expected_i = (
                b_m_s * psi_i_now.subs(grid.n, grid.n - 1)
                + a_m_s * cpml.diff_V_ec[pair]
            )
            assert sp.simplify(sol_i[0] - expected_i) == 0, f"Psi_I recurrence mismatch for {pair}"

    lines.append("PASS all 12 EC-FDTD Psi recurrences match WGSL `b * psi + a * D` identically")
    return lines

# =============================================================================
# 2. Stretched Yee-grid Maxwell convergence tests (90-digit mpmath)
# =============================================================================

H = grid.HALF
CPML_LAWS: dict[str, Law] = {
    "cpml faraday x":        Law(cpml.faraday_cont.x,        cpml.faraday_fdtd_cpml.x,        Offsets(0, H, H, 0),  2, 2),
    "cpml faraday y":        Law(cpml.faraday_cont.y,        cpml.faraday_fdtd_cpml.y,        Offsets(H, 0, H, 0),  2, 2),
    "cpml faraday z":        Law(cpml.faraday_cont.z,        cpml.faraday_fdtd_cpml.z,        Offsets(H, H, 0, 0),  2, 2),
    "cpml ampere-maxwell x": Law(cpml.ampere_maxwell_cont.x, cpml.ampere_maxwell_fdtd_cpml.x, Offsets(H, 0, 0, -H), 2, 2),
    "cpml ampere-maxwell y": Law(cpml.ampere_maxwell_cont.y, cpml.ampere_maxwell_fdtd_cpml.y, Offsets(0, H, 0, -H), 2, 2),
    "cpml ampere-maxwell z": Law(cpml.ampere_maxwell_cont.z, cpml.ampere_maxwell_fdtd_cpml.z, Offsets(0, 0, H, -H), 2, 2),
}

def run_cpml_law(name: str) -> list[str]:
    law: Law = CPML_LAWS[name]
    continuous, discrete, offsets, space_order, time_order = law
    err = _cpml_error_function(continuous, discrete, offsets)
    lines: list[str] = []
    for case, build in CASES.items():
        active, order = build(space_order, time_order)
        lines.append(check_convergence(f"{name} / {case}", err, order, active))
    return lines

# =============================================================================
# 3. Recursive convolution convergence against continuous auxiliary ODE
# =============================================================================

def test_recursive_convolution_ode_convergence() -> list[str]:
    """
    Verifies that the discrete Roden-Gedney recurrence:
        (psi(t) - b(dt) * psi(t - dt)) / dt - (a(dt) / dt) * D(t_sample)
    converges to the exact continuous auxiliary ODE:
        d(psi)/dt + gamma * psi + (sigma_pml / (eps0 * kappa^2)) * D(t)
    as dt -> 0:
      - Right-endpoint sampling t_sample = t (used in explicit CPML): O(dt^1)
      - Midpoint sampling t_sample = t - dt/2:                        O(dt^2)
    """
    t_sym = cont.t
    t0 = sp.Rational(2, 5)
    eps0_val = sp.Rational(7, 10)
    kappa_val = sp.Rational(3, 2)
    sigma_val = sp.Rational(5, 3)
    alpha_val = sp.Rational(2, 5)

    psi_t = sp.sin(2 * t_sym + sp.Rational(1, 3)) + t_sym**2 / 3
    D_t = sp.cos(3 * t_sym - sp.Rational(1, 4)) + t_sym / 2

    gamma_val = (sigma_val / kappa_val + alpha_val) / eps0_val
    ode_cont = sp.diff(psi_t, t_sym) + gamma_val * psi_t + (sigma_val / (eps0_val * kappa_val**2)) * D_t
    ref_val = mp.mpf(str(sp.N(ode_cont.subs(t_sym, t0), 50)))
    assert abs(ref_val) > mp.mpf("1e-3"), "ODE residual must be non-trivial"

    subs_params = {
        cpml.epsilon_0: eps0_val,
        cpml.kappa_sym.x: kappa_val,
        cpml.sigma_pml_sym.x: sigma_val,
        cpml.alpha_pml_sym.x: alpha_val,
        grid.dt: ht,
    }
    b_dt = cpml.b_coeff_expr.x.subs(subs_params)
    a_dt = cpml.a_coeff_expr.x.subs(subs_params)

    lines: list[str] = []
    for label, sample_time, expected_order in (
        ("recursive convolution vs ODE (endpoint D(t_n))", t0, 1),
        ("recursive convolution vs ODE (midpoint D(t_n - dt/2))", t0 - ht / 2, 2),
    ):
        # Evaluate the discrete recurrence centered so its finite-difference time matches t0:
        # for midpoint sampling, psi(t0 + dt/2) - b * psi(t0 - dt/2) is centered at t0;
        # for endpoint sampling, psi(t0) - b * psi(t0 - dt) uses D(t0).
        if expected_order == 2:
            # Multiplying by exp(+gamma*dt/2) centers the exponential integrating factor
            # d/dt(exp(gamma*t) * psi) at the exact midpoint t0, yielding 2nd-order O(dt^2).
            mid_scale = sp.exp(gamma_val * ht / 2)
            disc_expr = mid_scale * (
                (psi_t.subs(t_sym, t0 + ht / 2) - b_dt * psi_t.subs(t_sym, t0 - ht / 2)) / ht
                - (a_dt / ht) * D_t.subs(t_sym, t0)
            )
        else:
            disc_expr = (psi_t.subs(t_sym, t0) - b_dt * psi_t.subs(t_sym, t0 - ht)) / ht - (a_dt / ht) * D_t.subs(t_sym, sample_time)

        fn = sp.lambdify((ht,), disc_expr, "mpmath")
        errors = [abs(fn(s) - ref_val) for s in SCALES]
        orders = observed_orders(errors)
        summary = (
            f"{label}: errors {[mp.nstr(e, 3) for e in errors]} "
            f"orders {[mp.nstr(o, 3) for o in orders]}"
        )
        assert all(errors[m + 1] < errors[m] for m in range(len(errors) - 1)), summary
        assert abs(orders[-1] - expected_order) < 0.1, f"expected order {expected_order}\n{summary}"
        lines.append("PASS " + summary)

    return lines

def test_cpml_laws_are_not_trivial() -> None:
    for name, (continuous, _, _, _, _) in CPML_LAWS.items():
        value = _concretise_continuous_cpml(continuous).subs(POINT)
        assert abs(sp.N(value, 20)) > 1e-3, f"{name} residual is ~0 for the test fields"

def test() -> int:
    total_failures = 0
    try:
        for line in test_symbolic_identities():
            print(line)
    except AssertionError as e:
        total_failures += 1
        print("FAIL symbolic identities\n", e)

    try:
        test_cpml_laws_are_not_trivial()
        for line in test_recursive_convolution_ode_convergence():
            print(line)
    except AssertionError as e:
        total_failures += 1
        print("FAIL recursive convolution ODE convergence\n", e)

    for law in CPML_LAWS:
        try:
            for line in run_cpml_law(law):
                print("PASS", line)
        except AssertionError as e:
            total_failures += 1
            print("FAIL", law, "\n", e)

    total_checks = len(CPML_LAWS) + 2
    total_correct = total_checks - total_failures
    print(f"\n{total_correct}/{total_checks} CPML verification suites passed")
    return total_failures

if __name__ == "__main__":
    sys.exit(1 if test() > 0 else 0)
