"""
Symbolic and high-precision convergence tests for the 3D and 2D electrostatic
derivations in electrostatic.py.

Verifies:
1. Exact symbolic identities:
   - 3D z-invariant reduction collapses identically to the 2D 5-point stencil.
   - 2D integrated flux form equals (dx_i * dy_j) * (2D divergence form).
   - Edge-averaged permittivity reduces identically to eps_0 for uniform media.
   - Zero row-sum / weak diagonal dominance for 3D and 2D free-node rows.
   - Damped Jacobi residual update is algebraically identical to standard damped Jacobi.
   - Cut-edge weights give the exact flux of a linear potential, and equal the plain ones uncut.
   - The cylindrical cut-edge weight gives the flux of a coaxial line to O(h^2).
2. High-precision (90-digit mpmath) O(h^2) spatial convergence of:
   - 3D inhomogeneous discrete Gauss's law div(eps * grad(V)) + rho = 0.
   - 2D inhomogeneous discrete Gauss's law with cell-centered permittivity
     averaged onto edges via dual-cell face length weighting.

Run with:  python -m proofs.test_electrostatic  (or via  python -m proofs.run_tests)
"""
from __future__ import annotations
import sys
from collections.abc import Callable, Sequence
from typing import Any
import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef

from . import maxwell as cont
from . import yee_grid as grid
from . import electrostatic as es
from .test_fdtd import (
    NOISE_FLOOR,
    POINT,
    SCALES,
    TINY,
    hx,
    hy,
    hz,
    observed_orders,
)

mp.mp.dps = 90

type Real = Any
type FieldFn = Callable[..., sp.Expr]

# Smooth, non-trivial test fields with spatially varying permittivity
FIELDS_3D_ES: dict[str, FieldFn] = {
    "V": lambda x, y, z: sp.sin(x + 2 * y) * sp.cos(z) + x**2 * y - y * z**2,
    "\\varepsilon": lambda x, y, z: 2 + sp.sin(x) * sp.cos(y + z) / 2,
    "\\bar{\\varepsilon}_x": lambda x, y, z: 2 + sp.sin(x) * sp.cos(y + z) / 2,
    "\\bar{\\varepsilon}_y": lambda x, y, z: 2 + sp.sin(x) * sp.cos(y + z) / 2,
    "\\bar{\\varepsilon}_z": lambda x, y, z: 2 + sp.sin(x) * sp.cos(y + z) / 2,
    "\\rho": lambda x, y, z: sp.cos(x + y * z) + x * y,
}

FIELDS_2D_ES: dict[str, FieldFn] = {
    "V": lambda x, y: sp.sin(x + 2 * y) + x**2 * y - y**3 / 3,
    "\\varepsilon": lambda x, y: 2 + sp.sin(x) * sp.cos(y) / 2,
    "\\rho": lambda x, y: sp.cos(x + y) + x * y,
}


def _concretise(expr: sp.Expr, fields: dict[str, FieldFn], spacings: tuple[sp.Symbol, ...] | None) -> sp.Expr:
    def lookup(e: sp.Expr) -> tuple[FieldFn, tuple[sp.Expr, ...]] | None:
        if isinstance(e, AppliedUndef):
            name = e.func.__name__
            args = tuple(e.args)
        elif isinstance(e, sp.Indexed):
            name = str(e.base.label)
            args = tuple(e.indices)
        else:
            return None
        if name in fields:
            return (fields[name], args)
        return None

    def query(e: sp.Expr) -> bool:
        return lookup(e) is not None

    def value(e: sp.Expr) -> sp.Expr:
        hit = lookup(e)
        assert hit is not None
        fn, args = hit
        if spacings is not None:
            args = tuple(a * h for a, h in zip(args, spacings))
        return fn(*args)

    res: sp.Expr = expr.replace(query, value)
    if spacings is None:
        return res.doit()

    spacing_map = {grid.dx.base: hx, grid.dy.base: hy, grid.dz.base: hz}

    def is_spacing(e: sp.Expr) -> bool:
        return isinstance(e, sp.Indexed) and e.base in spacing_map

    def replace_spacing(e: sp.Indexed) -> sp.Expr:
        return spacing_map[e.base]

    return res.replace(is_spacing, replace_spacing)


# =============================================================================
# 1. Exact symbolic identity tests
# =============================================================================

def test_symbolic_identities() -> list[str]:
    lines: list[str] = []

    # 1a. 3D -> 2D reduction when V is invariant along z
    v_z_inv = es.div_eps_grad_V_3d.subs({
        es.V_3d.subs(grid.k, grid.k + 1): es.V_2d,
        es.V_3d.subs(grid.k, grid.k - 1): es.V_2d,
        es.V_3d.subs(grid.i, grid.i + 1): es.V_2d.subs(grid.i, grid.i + 1),
        es.V_3d.subs(grid.i, grid.i - 1): es.V_2d.subs(grid.i, grid.i - 1),
        es.V_3d.subs(grid.j, grid.j + 1): es.V_2d.subs(grid.j, grid.j + 1),
        es.V_3d.subs(grid.j, grid.j - 1): es.V_2d.subs(grid.j, grid.j - 1),
        es.V_3d: es.V_2d,
        es.eps_bar_3d.x.subs(grid.i, grid.i + grid.HALF): es.eps_bar_2d_x_sym.subs(grid.i, grid.i + grid.HALF),
        es.eps_bar_3d.x.subs(grid.i, grid.i - grid.HALF): es.eps_bar_2d_x_sym.subs(grid.i, grid.i - grid.HALF),
        es.eps_bar_3d.y.subs(grid.j, grid.j + grid.HALF): es.eps_bar_2d_y_sym.subs(grid.j, grid.j + grid.HALF),
        es.eps_bar_3d.y.subs(grid.j, grid.j - grid.HALF): es.eps_bar_2d_y_sym.subs(grid.j, grid.j - grid.HALF),
    })
    diff_3d_2d = sp.simplify(v_z_inv - es.div_eps_grad_V_2d)
    assert diff_3d_2d == 0, f"3D -> 2D reduction failed: {diff_3d_2d}"
    lines.append("PASS 3D -> 2D z-invariant reduction matches 5-point stencil identically")

    # 1b. 2D integrated flux form == (dx_i * dy_j) * (2D divergence form)
    flux_sub = es.flux_2d_lhs.subs({
        es.w_x_sym.subs(grid.i, grid.i + grid.HALF): es.w_x_expr,
        es.w_x_sym.subs(grid.i, grid.i - grid.HALF): es.w_x_expr.subs(grid.i, grid.i - 1),
        es.w_y_sym.subs(grid.j, grid.j + grid.HALF): es.w_y_expr,
        es.w_y_sym.subs(grid.j, grid.j - grid.HALF): es.w_y_expr.subs(grid.j, grid.j - 1),
    })
    diff_flux = sp.simplify(flux_sub - grid.dx * grid.dy * es.div_eps_grad_V_2d)
    assert diff_flux == 0, f"2D flux vs divergence form mismatch: {diff_flux}"
    lines.append("PASS 2D integrated flux form equals (dx_i * dy_j) * divergence form identically")

    # 1c. Uniform permittivity reduces edge-averaged eps_bar to constant eps_0
    eps_const = sp.Symbol("\\varepsilon_0", positive=True)
    eps_bar_x_hom = es.eps_bar_2d_x_expr.subs({
        es.eps_2d.subs({grid.i: grid.i + grid.HALF, grid.j: grid.j + grid.HALF}): eps_const,
        es.eps_2d.subs({grid.i: grid.i + grid.HALF, grid.j: grid.j - grid.HALF}): eps_const,
        grid.dy: es.dy_dual_expr,
    })
    eps_bar_y_hom = es.eps_bar_2d_y_expr.subs({
        es.eps_2d.subs({grid.i: grid.i + grid.HALF, grid.j: grid.j + grid.HALF}): eps_const,
        es.eps_2d.subs({grid.i: grid.i - grid.HALF, grid.j: grid.j + grid.HALF}): eps_const,
        grid.dx: es.dx_dual_expr,
    })
    assert sp.simplify(eps_bar_x_hom - eps_const) == 0, f"eps_bar_x homogeneous failed: {eps_bar_x_hom}"
    assert sp.simplify(eps_bar_y_hom - eps_const) == 0, f"eps_bar_y homogeneous failed: {eps_bar_y_hom}"
    lines.append("PASS edge-averaged permittivities reduce to uniform eps_0 identically")

    # 1d. Zero row-sum (weak diagonal dominance) for 3D and 2D rows
    row_sum_3d = sp.simplify(
        es.a_3d_diag + es.a_3d_xp + es.a_3d_xm + es.a_3d_yp + es.a_3d_ym + es.a_3d_zp + es.a_3d_zm
    )
    row_sum_2d = sp.simplify(es.a_2d_diag + es.a_2d_xp + es.a_2d_xm + es.a_2d_yp + es.a_2d_ym)
    assert row_sum_3d == 0, f"3D row sum non-zero: {row_sum_3d}"
    assert row_sum_2d == 0, f"2D row sum non-zero: {row_sum_2d}"
    lines.append("PASS 3D and 2D interior matrix rows satisfy zero row-sum (weak diagonal dominance)")

    # 1e. Damped Jacobi residual form == standard damped Jacobi form
    jacobi_diff = sp.simplify(es.jacobi_standard - es.jacobi_residual)
    assert jacobi_diff == 0, f"Jacobi residual equivalence failed: {jacobi_diff}"
    lines.append("PASS damped Jacobi residual update matches standard damped Jacobi identically")

    # 1f. Cut edges: V = g * x between a free node and the surface, theta * dx away at V_s
    i, j, HALF = grid.i, grid.j, grid.HALF
    theta = sp.Symbol("theta", positive=True)
    gradient = sp.Symbol("g")
    theta_x, theta_y = es.theta_x_sym.subs(i, i + HALF), es.theta_y_sym.subs(j, j + HALF)
    for weight, cut, theta_sym, spacing, face in (
        (es.w_x_expr, es.w_x_cut_expr, theta_x, grid.dx.subs(i, i + HALF),
         es.eps_bar_2d_x_sym.subs(i, i + HALF) * grid.dy),
        (es.w_y_expr, es.w_y_cut_expr, theta_y, grid.dy.subs(j, j + HALF),
         es.eps_bar_2d_y_sym.subs(j, j + HALF) * grid.dx),
    ):
        flux = cut.subs(theta_sym, theta) * gradient * theta * spacing
        assert sp.simplify(flux - face * gradient) == 0, f"cut edge flux of a linear V: {flux}"
        assert sp.simplify(cut.subs(theta_sym, 1) - weight) == 0, "an uncut edge changed its weight"
    r_mid = es.r_i.subs(i, i + HALF)
    uncut = {theta_x: 1, theta_y: 1, es.r_open.subs(i, i + HALF): r_mid}
    assert sp.simplify(es.w_r_cut_expr.subs(uncut) - es.w_r_expr) == 0, "uncut w_r changed"
    assert sp.simplify(es.w_z_cut_expr.subs(uncut) - es.w_z_expr) == 0, "uncut w_z changed"
    lines.append("PASS cut-edge weights are exact for a linear potential and reduce to the uncut ones")

    # 1g. Between radii a and a * (1 + u), a coaxial line has flux 2*pi*eps*dz / ln(1 + u) per volt
    a, u = sp.symbols("a u", positive=True)
    coax = 2 * sp.pi * es.eps_bar_cyl_r_sym.subs(i, i + HALF) * es.dz_j / sp.log(1 + u)
    cut_r = es.w_r_cut_expr.subs({
        es.r_open.subs(i, i + HALF): a * (1 + u / 2),
        es.dr.subs(i, i + HALF): a * u / theta_x,
    })
    series = sp.series(sp.cancel(cut_r / coax), u, 0, 3).removeO()
    assert sp.simplify(series - (1 + u**2 / 12)) == 0, f"cylindrical cut edge: {series}"
    lines.append("PASS the cylindrical cut-edge weight matches a coaxial line to O(h^2)")

    return lines


# =============================================================================
# 2. High-precision spatial convergence tests (90-digit mpmath)
# =============================================================================

def _check_orders(label: str, errors: Sequence[Real], expected_order: int) -> str:
    summary = f"{label}: errors {[mp.nstr(e, 3) for e in errors]}"
    if max(errors) < NOISE_FLOOR:
        return summary + " (exact)"
    orders = observed_orders(errors)
    summary += f" orders {[mp.nstr(o, 3) for o in orders]}"
    assert all(errors[m + 1] < errors[m] for m in range(len(errors) - 1)), f"non-monotonic\n{summary}"
    assert abs(orders[-1] - expected_order) < 0.1, f"expected order {expected_order}\n{summary}"
    return summary


def test_3d_convergence() -> list[str]:
    ref_expr = _concretise(es.gauss_3d_cont, FIELDS_3D_ES, None).subs(POINT)
    ref_val = mp.mpf(str(sp.N(ref_expr, 50)))
    assert abs(ref_val) > mp.mpf("1e-3"), "3D electrostatic test residual must be non-trivial"

    disc_expr = _concretise(es.gauss_3d_disc, FIELDS_3D_ES, (hx, hy, hz)).subs({
        grid.i: POINT[cont.x] / hx,
        grid.j: POINT[cont.y] / hy,
        grid.k: POINT[cont.z] / hz,
    })
    free = disc_expr.free_symbols - {hx, hy, hz}
    assert not free, f"unresolved symbols in 3D electrostatic law: {free}"
    fn = sp.lambdify((hx, hy, hz), disc_expr, "mpmath")

    ratios = (mp.mpf(1), mp.mpf("1.5"), mp.mpf("0.7"))
    cases = [
        ("3D electrostatic / all (dx,dy,dz)", (True, True, True)),
        ("3D electrostatic / dx only", (True, False, False)),
        ("3D electrostatic / dy only", (False, True, False)),
        ("3D electrostatic / dz only", (False, False, True)),
    ]
    lines: list[str] = []
    for label, active in cases:
        errs = [
            abs(fn(*[s * r if a else TINY for a, r in zip(active, ratios)]) - ref_val)
            for s in SCALES
        ]
        lines.append("PASS " + _check_orders(label, errs, 2))
    return lines


def test_2d_convergence() -> list[str]:
    point_2d = {cont.x: POINT[cont.x], cont.y: POINT[cont.y]}
    ref_expr = _concretise(es.gauss_2d_cont, FIELDS_2D_ES, None).subs(point_2d)
    ref_val = mp.mpf(str(sp.N(ref_expr, 50)))
    assert abs(ref_val) > mp.mpf("1e-3"), "2D electrostatic test residual must be non-trivial"

    # Substitute cell-centered edge-averaged permittivities into 2D Gauss's law
    gauss_2d_cell_eps = es.gauss_2d_disc.subs({
        es.eps_bar_2d_x_sym.subs(grid.i, grid.i + grid.HALF): es.eps_bar_2d_x_expr,
        es.eps_bar_2d_x_sym.subs(grid.i, grid.i - grid.HALF): es.eps_bar_2d_x_expr.subs(grid.i, grid.i - 1),
        es.eps_bar_2d_y_sym.subs(grid.j, grid.j + grid.HALF): es.eps_bar_2d_y_expr,
        es.eps_bar_2d_y_sym.subs(grid.j, grid.j - grid.HALF): es.eps_bar_2d_y_expr.subs(grid.j, grid.j - 1),
    })

    disc_expr = _concretise(gauss_2d_cell_eps, FIELDS_2D_ES, (hx, hy)).subs({
        grid.i: point_2d[cont.x] / hx,
        grid.j: point_2d[cont.y] / hy,
    })
    free = disc_expr.free_symbols - {hx, hy}
    assert not free, f"unresolved symbols in 2D electrostatic law: {free}"
    fn = sp.lambdify((hx, hy), disc_expr, "mpmath")

    ratios = (mp.mpf(1), mp.mpf("1.5"))
    cases = [
        ("2D electrostatic (cell eps) / all (dx,dy)", (True, True)),
        ("2D electrostatic (cell eps) / dx only", (True, False)),
        ("2D electrostatic (cell eps) / dy only", (False, True)),
    ]
    lines: list[str] = []
    for label, active in cases:
        errs = [
            abs(fn(*[s * r if a else TINY for a, r in zip(active, ratios)]) - ref_val)
            for s in SCALES
        ]
        lines.append("PASS " + _check_orders(label, errs, 2))
    return lines


def test_cylindrical_convergence() -> list[str]:
    # Test axisymmetric cylindrical (r, z) discretisation at (r0, z0) with r0 > 0
    r0 = sp.Rational(7, 10)
    z0 = sp.Rational(1, 2)
    point_rz = {es.r_cont: r0, cont.z: z0}

    fields_rz: dict[str, FieldFn] = {
        "V": lambda r, z: sp.sin(r + 2 * z) + r**2 * z - z**3 / 3,
        "\\varepsilon": lambda r, z: 2 + sp.sin(r) * sp.cos(z) / 2,
        "\\rho": lambda r, z: sp.cos(r + z) + r * z,
    }

    ref_expr = _concretise(es.gauss_cyl_cont, fields_rz, None).subs(point_rz)
    ref_val = mp.mpf(str(sp.N(ref_expr, 50)))
    assert abs(ref_val) > mp.mpf("1e-3"), "Cylindrical electrostatic test residual must be non-trivial"

    hr, hz_s = sp.symbols("h_r h_z_cyl", positive=True)
    # Replace r[idx] -> idx * hr, dr[...] -> hr, dz[...] -> hz_s
    def is_r_coord(e: sp.Expr) -> bool:
        return isinstance(e, sp.Indexed) and e.base == es.r_i.base

    def repl_r_coord(e: sp.Indexed) -> sp.Expr:
        return e.indices[0] * hr

    def is_cyl_spacing(e: sp.Expr) -> bool:
        return isinstance(e, sp.Indexed) and e.base in {es.dr.base, es.dz_j.base}

    def repl_cyl_spacing(e: sp.Indexed) -> sp.Expr:
        return hr if e.base == es.dr.base else hz_s

    disc_expr = _concretise(es.gauss_cyl_disc, fields_rz, (hr, hz_s))
    disc_expr = disc_expr.replace(is_r_coord, repl_r_coord)
    disc_expr = disc_expr.replace(is_cyl_spacing, repl_cyl_spacing)
    disc_expr = disc_expr.subs({grid.i: r0 / hr, grid.j: z0 / hz_s})

    free = disc_expr.free_symbols - {hr, hz_s}
    assert not free, f"unresolved symbols in cylindrical electrostatic law: {free}"
    fn = sp.lambdify((hr, hz_s), disc_expr, "mpmath")

    ratios = (mp.mpf(1), mp.mpf("1.3"))
    cases = [
        ("2D cylindrical (r,z) / all (dr,dz)", (True, True)),
        ("2D cylindrical (r,z) / dr only", (True, False)),
        ("2D cylindrical (r,z) / dz only", (False, True)),
    ]
    lines: list[str] = []
    for label, active in cases:
        errs = [
            abs(fn(*[s * r if a else TINY for a, r in zip(active, ratios)]) - ref_val)
            for s in SCALES
        ]
        lines.append("PASS " + _check_orders(label, errs, 2))
    return lines


def test() -> int:
    total_failures = 0
    for suite_name, suite_fn in (
        ("symbolic identities", test_symbolic_identities),
        ("3D convergence", test_3d_convergence),
        ("2D convergence", test_2d_convergence),
        ("2D cylindrical convergence", test_cylindrical_convergence),
    ):
        try:
            for line in suite_fn():
                print(line)
        except AssertionError as e:
            total_failures += 1
            print(f"FAIL {suite_name}\n", e)

    total_suites = 4
    print(f"\n{total_suites - total_failures}/{total_suites} electrostatic verification suites passed")
    return total_failures


if __name__ == "__main__":
    sys.exit(1 if test() > 0 else 0)
