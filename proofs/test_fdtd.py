"""
Convergence tests for the Yee grid discretisation in fdtd.py

For smooth, arbitrary test fields and materials, the discretised form of each of
Maxwell's laws (fdtd.py) is evaluated at the stencil centre and compared against the
continuous form (maxwell.py) evaluated at the same physical point. Both are written as
"law = 0" residuals, so the difference must vanish as dt, dx, dy, dz -> 0.

Each check refines
    - all of dx, dy, dz, dt together (with different ratios between them), and
    - each of dx, dy, dz, dt on its own (the others held at a tiny fixed value),
and verifies that the error shrinks monotonically at the expected rate.
The temporal refinement is checked separately, so a spatial error can't hide a temporal one.

Run from the parent of this package with:  python -m <package>.test_fdtd
(or with pytest:  pytest <package>/test_fdtd.py)
"""

from __future__ import annotations
import sys
from collections.abc import Callable, Sequence
from typing import Any
import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef

# mpmath and sympy are untyped (ignore_missing_imports), so their types resolve to Any
type Real = Any                                  # mp.mpf
type Index = Any                                 # grid index offset: int or sp.Rational
type Offsets = tuple[Index, Index, Index, Index] # (di, dj, dk, dn)
type Active = tuple[bool, bool, bool, bool]      # which of (dx, dy, dz, dt) are refined
type ErrorFn = Callable[..., Real]               # (hx, hy, hz, ht) -> |discrete - continuous|
type FieldFn = Callable[..., sp.Expr]            # concrete field / material of x,y,z(,t)
type CaseBuilder = Callable[[int, int], tuple[Active, int]]  # (space order, time order) -> (active, expected order)

from . import maxwell as cont
from . import fdtd as disc
from . import yee_grid as grid

mp.mp.dps = 90

# physical point at which every law is compared
POINT = { cont.x: sp.Rational(3, 10), cont.y: sp.Rational(-1, 5), cont.z: sp.Rational(1, 2), cont.t: sp.Rational(2, 5) }

hx, hy, hz, ht = sp.symbols("h_x h_y h_z h_t", positive=True)

# ---------------------------------------------------------------------------------------
# concrete smooth fields / materials, with non-trivial cross derivatives
# ---------------------------------------------------------------------------------------
FIELDS_4D: dict[str, FieldFn] = {
    "E_x": lambda x, y, z, t: sp.sin(x + 2*y)*sp.cos(z - t) + x*y*t,
    "E_y": lambda x, y, z, t: sp.cos(2*x - z)*sp.sin(y + t) + y*z**2 - x*t,
    "E_z": lambda x, y, z, t: sp.sin(x*y + t)*sp.cos(z) + x**2*z + t**2*y,
    "H_x": lambda x, y, z, t: sp.cos(y - 2*z)*sp.sin(x + t) + z*x*t**2,
    "H_y": lambda x, y, z, t: sp.sin(z + x)*sp.cos(2*y - t) - x*y*z,
    "H_z": lambda x, y, z, t: sp.cos(x - y)*sp.sin(z*t + 1) + y**2*t,
    "J_x": lambda x, y, z, t: sp.sin(y + z - t) + x*t,
    "J_y": lambda x, y, z, t: sp.cos(x + z + 2*t) - y*z,
    "J_z": lambda x, y, z, t: sp.sin(x - y + t) + z*t**2,
    "\\rho": lambda x, y, z, t: sp.cos(x + y*z)*sp.sin(t) + x*y,
}
FIELDS_3D: dict[str, FieldFn] = {
    "\\varepsilon": lambda x, y, z: 2 + sp.sin(x)*sp.cos(y + z),
    "\\mu": lambda x, y, z: 3 + sp.cos(x - y)*sp.sin(z),
    "\\sigma": lambda x, y, z: 1 + sp.sin(x + y)*sp.cos(z)/2,
}

def _field_name_and_args(e: sp.Expr) -> tuple[str, tuple[sp.Expr, ...]] | None:
    """
    Name and coordinate arguments of a field/material reference, or None if e is not one.
    Continuous fields are undefined functions E_x(x,y,z,t); discrete ones are indexed E_x[i,j,k,n].
    """
    if isinstance(e, AppliedUndef):
        name: str = e.func.__name__
        args: tuple[sp.Expr, ...] = tuple(e.args)
    elif isinstance(e, sp.Indexed):
        name = str(e.base.label)
        args = tuple(e.indices)
    else:
        return None
    if name in FIELDS_4D or name in FIELDS_3D:
        return name, args
    return None

def _make_replacer(
    coord_scale: Callable[..., Sequence[sp.Expr]],
) -> tuple[Callable[[sp.Expr], bool], Callable[[sp.Expr], sp.Expr]]:
    """
    Replace the field references (E_x(...), E_x[...], epsilon(...), ...) by the concrete ones.
    coord_scale maps a reference's arguments (or indices) to physical coordinates.
    """
    def is_target(e: sp.Expr) -> bool:
        return _field_name_and_args(e) is not None
    def replacement(e: sp.Expr) -> sp.Expr:
        found = _field_name_and_args(e)
        assert found is not None
        name, raw_args = found
        args = coord_scale(*raw_args)
        return (FIELDS_4D[name] if name in FIELDS_4D else FIELDS_3D[name])(*args)
    return is_target, replacement

def concretise_continuous(expr: sp.Expr) -> sp.Expr:
    is_target, replacement = _make_replacer(lambda *a: a)
    result: sp.Expr = expr.replace(is_target, replacement).doit()
    return result

def concretise_discrete(expr: sp.Expr) -> sp.Expr:
    # grid index (a,b,c,d) sits at physical coordinate (a*dx, b*dy, c*dz, d*dt)
    def scale(*args: sp.Expr) -> tuple[sp.Expr, ...]:
        steps = (hx, hy, hz, ht)[:len(args)]
        return tuple(a*h for a, h in zip(args, steps))
    is_target, replacement = _make_replacer(scale)
    expr = expr.replace(is_target, replacement)
    # grid spacings dx[i], dy[j], dz[k], dt[n] (possibly with shifted index) -> uniform constants
    spacing = { grid.dx.base: hx, grid.dy.base: hy, grid.dz.base: hz }
    expr = expr.replace(lambda e: isinstance(e, sp.Indexed) and e.base in spacing, lambda e: spacing[e.base])
    expr = expr.subs(grid.dt, ht) # dt is a plain symbol, not indexed
    return expr

# ---------------------------------------------------------------------------------------
# where each law is centred on the Yee grid, as index offsets (di, dj, dk, dn)
# ---------------------------------------------------------------------------------------
H = grid.HALF
LAWS: dict[str, tuple[sp.Expr, sp.Expr, Offsets, int, int]] = {
    # name: (continuous, discrete, index offsets of the stencil centre, expected order in space, expected order in time)
    "faraday x":        (cont.faraday_law.x,        disc.faraday_law.x,        (0, H, H, 0),  2, 2),
    "faraday y":        (cont.faraday_law.y,        disc.faraday_law.y,        (H, 0, H, 0),  2, 2),
    "faraday z":        (cont.faraday_law.z,        disc.faraday_law.z,        (H, H, 0, 0),  2, 2),
    "ampere-maxwell x": (cont.ampere_maxwell_law.x, disc.ampere_maxwell_law.x, (H, 0, 0, -H), 2, 2),
    "ampere-maxwell y": (cont.ampere_maxwell_law.y, disc.ampere_maxwell_law.y, (0, H, 0, -H), 2, 2),
    "ampere-maxwell z": (cont.ampere_maxwell_law.z, disc.ampere_maxwell_law.z, (0, 0, H, -H), 2, 2),
    "gauss":            (cont.gauss_law,            disc.gauss_law,            (0, 0, 0, 0),  2, 2),
    "gauss magnetic":   (cont.gauss_magnetic_law,   disc.gauss_magnetic_law,   (H, H, H, 0),  2, 2),
}

def error_function(continuous: sp.Expr, discrete: sp.Expr, offsets: Offsets) -> ErrorFn:
    """Returns f(hx, hy, hz, ht) -> |discrete residual - continuous residual| as an mpf."""
    reference = concretise_continuous(continuous).subs(POINT)
    reference = sp.N(reference, 50)

    di, dj, dk, dn = offsets
    expr = concretise_discrete(discrete)
    # choose the (possibly fractional) base indices so the stencil centre lands on POINT
    expr = expr.subs({
        grid.i: POINT[cont.x]/hx - di,
        grid.j: POINT[cont.y]/hy - dj,
        grid.k: POINT[cont.z]/hz - dk,
        grid.n: POINT[cont.t]/ht - dn,
    })
    free = expr.free_symbols - {hx, hy, hz, ht}
    assert not free, f"unresolved symbols in discretised law: {free}"
    fn = sp.lambdify((hx, hy, hz, ht), expr, "mpmath")
    reference_value = mp.mpf(str(reference))
    def error(*h: Real) -> Real:
        return abs(fn(*(mp.mpf(v) for v in h)) - reference_value)
    return error

# ---------------------------------------------------------------------------------------
# convergence study
# ---------------------------------------------------------------------------------------
TINY: Real = mp.mpf("1e-30")           # value of the parameters that are not being refined
NOISE_FLOOR: Real = mp.mpf("1e-20")    # errors below this are round-off (90 digit arithmetic, 1e-30 spacings)
SCALES: list[Real] = [mp.mpf(2)**-m for m in range(3, 9)]   # 1/8 ... 1/256
RATIOS: tuple[Real, Real, Real, Real] = (mp.mpf(1), mp.mpf("1.5"), mp.mpf("0.7"), mp.mpf("0.8"))  # dx:dy:dz:dt in the joint refinement

def observed_orders(errors: Sequence[Real]) -> list[Real]:
    return [mp.log(errors[m]/errors[m+1], 2) for m in range(len(errors)-1)]

def check_convergence(label: str, err: ErrorFn, expected_order: int, active: Active) -> str:
    """active: tuple of 4 bools, which of (dx, dy, dz, dt) are refined; the rest are held at TINY"""
    errors: list[Real] = []
    for s in SCALES:
        h = [s*r if a else TINY for a, r in zip(active, RATIOS)]
        errors.append(err(*h))
    summary = f"{label}: errors {[mp.nstr(e, 3) for e in errors]}"

    # the law doesn't depend on the refined parameter(s) (e.g. faraday-x has no d/dx): zero error up to round-off
    if max(errors) < NOISE_FLOOR:
        return summary + " (exact, independent of the refined spacing)"

    orders = observed_orders(errors)
    summary += f" orders {[mp.nstr(o, 3) for o in orders]}"

    assert all(errors[m+1] < errors[m] for m in range(len(errors)-1)), f"error does not decrease monotonically\n{summary}"
    # error must fall at least ~ like scale^order over the whole refinement (factor 2 slack)
    assert errors[-1] < 2*errors[0]*(SCALES[-1]/SCALES[0])**expected_order, f"error did not drop enough\n{summary}"
    assert abs(orders[-1] - expected_order) < 0.1, f"expected order {expected_order}, observed {mp.nstr(orders[-1], 4)}\n{summary}"
    return summary

CASES: dict[str, CaseBuilder] = {
    "all (dx,dy,dz,dt)": lambda so, to: ((True, True, True, True), min(so, to)),
    "dx only":           lambda so, to: ((True, False, False, False), so),
    "dy only":           lambda so, to: ((False, True, False, False), so),
    "dz only":           lambda so, to: ((False, False, True, False), so),
    "dt only":           lambda so, to: ((False, False, False, True), to),
}

def run_law(name: str) -> list[str]:
    continuous, discrete, offsets, space_order, time_order = LAWS[name]
    err = error_function(continuous, discrete, offsets)
    lines: list[str] = []
    for case, build in CASES.items():
        active, order = build(space_order, time_order)
        lines.append(check_convergence(f"{name} / {case}", err, order, active))
    return lines

# ---------------------------------------------------------------------------------------
# tests (pytest compatible)
# ---------------------------------------------------------------------------------------
def test_faraday_x() -> None:        run_law("faraday x")
def test_faraday_y() -> None:        run_law("faraday y")
def test_faraday_z() -> None:        run_law("faraday z")
def test_ampere_maxwell_x() -> None: run_law("ampere-maxwell x")
def test_ampere_maxwell_y() -> None: run_law("ampere-maxwell y")
def test_ampere_maxwell_z() -> None: run_law("ampere-maxwell z")
def test_gauss() -> None:            run_law("gauss")
def test_gauss_magnetic() -> None:   run_law("gauss magnetic")

def test_discrete_laws_are_not_trivial() -> None:
    """Guard against vacuous passes: the test fields must give a non-zero residual."""
    for name, (continuous, _, _, _, _) in LAWS.items():
        value = concretise_continuous(continuous).subs(POINT)
        assert abs(sp.N(value, 20)) > 1e-3, f"{name} residual is ~0 for the test fields"

if __name__ == "__main__":
    failures = 0
    test_discrete_laws_are_not_trivial()
    for law in LAWS:
        try:
            for line in run_law(law):
                print("PASS", line)
        except AssertionError as e:
            failures += 1
            print("FAIL", law, "\n", e)
    print(f"\n{len(LAWS) - failures}/{len(LAWS)} laws converge")
    sys.exit(1 if failures else 0)