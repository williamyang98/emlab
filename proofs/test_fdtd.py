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
from typing import Any, NamedTuple
import mpmath as mp
import sympy as sp
from sympy.core.function import AppliedUndef
from dataclasses import dataclass

type Real = Any # mp.mpf
type Index = Any # grid index offset: int or sp.Rational

class Offsets(NamedTuple):
    di: Index
    dj: Index
    dk: Index
    dn: Index

# which of these components is being refined
class Active(NamedTuple):
    dx: bool
    dy: bool
    dz: bool
    dt: bool

type ErrorFn = Callable[..., Real]               # (hx, hy, hz, ht) -> |discrete - continuous|
type FieldFn = Callable[..., sp.Expr]            # concrete field / material of x,y,z(,t)

from . import maxwell as cont
from . import fdtd as disc
from . import yee_grid as grid

mp.mp.dps = 90

# substitute into discrete indexed symbol
hx, hy, hz, ht = sp.symbols("h_x h_y h_z h_t", positive=True)

# concrete smooth fields / materials, with non-trivial cross derivatives
# we use these periodic fields to test whether it is accurate up to the nth degree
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

def get_concrete_field_by_name(name: str) -> FieldFn | None:
    if name in FIELDS_4D:
        return FIELDS_4D[name]
    if name in FIELDS_3D:
        return FIELDS_3D[name]
    return None

# Return field name and its spatial and/or time arguments or None if nothing was found
# Continuous fields are undefined functions E_x(x,y,z,t) -> (E_x, (x,y,z,t))
# Discrete ones are indexed E_x[i,j,k,n] -> (E_x, (i,j,k,n))
def get_concrete_field_by_expression(expr: sp.Expr) -> tuple[FieldFn, str, tuple[sp.Expr, ...]] | None:
    if isinstance(expr, AppliedUndef):
        name: str = expr.func.__name__
        args: tuple[sp.Expr, ...] = tuple(expr.args)
    elif isinstance(expr, sp.Indexed):
        name = str(expr.base.label)
        args = tuple(expr.indices)
    else:
        return None
    field = get_concrete_field_by_name(name)
    if field == None:
        return None
    return (field, name, args)

# Returns a (query, value) tuple for sp.Expr.replace(query, value)
# Query checks if a sub-expression has a name and space/time arguments
# Value takes the sympy expression with non-defined arguments and returns the concrete expression
# map_args determines how field arguments are substituted into the concrete field, useful for remapping discrete index arguments to real positional arguments (i*dx = x)
type ReplaceQuery = Callable[[sp.Expr], bool]
type ReplaceValue = Callable[[sp.Expr], sp.Expr]
def make_replacer(map_args: Callable[..., Sequence[sp.Expr]]) -> tuple[ReplaceQuery, ReplaceValue]:
    def query(expr: sp.Expr) -> bool:
        return get_concrete_field_by_expression(expr) is not None
    def value(expr: sp.Expr) -> sp.Expr:
        result = get_concrete_field_by_expression(expr)
        assert result is not None
        field, name, raw_args = result
        args = map_args(*raw_args)
        return field(*args)
    return query, value

def concretise_continuous(expr: sp.Expr) -> sp.Expr:
    # keep original continuous arguments
    map_args = lambda *a: a
    is_field, replace_field = make_replacer(map_args)
    result: sp.Expr = expr.replace(is_field, replace_field).doit()
    return result

def concretise_discrete(expr: sp.Expr) -> sp.Expr:
    # substitute indexed field expressions containing arguments i,j,k,n to be i*hx,j*hy,k*hz,n*ht
    def scale_args(*args: sp.Expr) -> tuple[sp.Expr, ...]:
        total_dims = len(args)
        spacings = (hx, hy, hz, ht)[:total_dims]
        return tuple(a*h for a, h in zip(args, spacings))
    is_field, replace_field = make_replacer(scale_args)
    expr = expr.replace(is_field, replace_field)
    # now replace dx,dy,dz,dt with hx,hy,hz,ht
    spacing = { grid.dx.base: hx, grid.dy.base: hy, grid.dz.base: hz }
    def is_spacing(expr: sp.Expr) -> bool:
        if not isinstance(expr, sp.Indexed):
            return False
        return expr.base in spacing
    def replace_spacing(expr: sp.Indexed) -> sp.Expr:
        return spacing[expr.base]
    expr = expr.replace(is_spacing, replace_spacing)
    expr = expr.subs(grid.dt, ht) # dt is a plain symbol, not indexed
    return expr

# physical point in x,y,z,t at which every law is compared
POINT = {
    cont.x: sp.Rational(3, 10),
    cont.y: sp.Rational(-1, 5),
    cont.z: sp.Rational(1, 2),
    cont.t: sp.Rational(2, 5),
}

# Returns f(hx, hy, hz, ht) -> |discrete residual - continuous residual| as an mpf
def error_function(continuous: sp.Expr, discrete: sp.Expr, offsets: Offsets) -> ErrorFn:
    reference = concretise_continuous(continuous).subs(POINT)
    reference = sp.N(reference, 50)

    expr = concretise_discrete(discrete)
    # choose the (possibly fractional) base indices so the stencil centre lands on POINT
    di, dj, dk, dn = offsets # account for yee grid staggering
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

# check if everything convergences on staggered grid for each law
class Law(NamedTuple):
    continuous: sp.Expr
    discrete: sp.Expr
    offsets: Offsets
    order_spatial: int # expected error order in space
    order_temporal: int # expected error order in time 

H = grid.HALF
LAWS: dict[str, Law] = {
    "faraday x":        Law(cont.faraday_law.x,        disc.faraday_law.x,        Offsets(0, H, H, 0),  2, 2),
    "faraday y":        Law(cont.faraday_law.y,        disc.faraday_law.y,        Offsets(H, 0, H, 0),  2, 2),
    "faraday z":        Law(cont.faraday_law.z,        disc.faraday_law.z,        Offsets(H, H, 0, 0),  2, 2),
    "ampere-maxwell x": Law(cont.ampere_maxwell_law.x, disc.ampere_maxwell_law.x, Offsets(H, 0, 0, -H), 2, 2),
    "ampere-maxwell y": Law(cont.ampere_maxwell_law.y, disc.ampere_maxwell_law.y, Offsets(0, H, 0, -H), 2, 2),
    "ampere-maxwell z": Law(cont.ampere_maxwell_law.z, disc.ampere_maxwell_law.z, Offsets(0, 0, H, -H), 2, 2),
    "gauss":            Law(cont.gauss_law,            disc.gauss_law,            Offsets(0, 0, 0, 0),  2, 2),
    "gauss magnetic":   Law(cont.gauss_magnetic_law,   disc.gauss_magnetic_law,   Offsets(H, H, H, 0),  2, 2),
}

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

# (space order, time order) -> (active, expected order)
type CaseBuilder = Callable[[int, int], tuple[Active, int]]  
CASES: dict[str, CaseBuilder] = {
    "all (dx,dy,dz,dt)": lambda space_order, time_order: (Active(True, True, True, True), min(space_order, time_order)),
    "dx only":           lambda space_order, time_order: (Active(True, False, False, False), space_order),
    "dy only":           lambda space_order, time_order: (Active(False, True, False, False), space_order),
    "dz only":           lambda space_order, time_order: (Active(False, False, True, False), space_order),
    "dt only":           lambda space_order, time_order: (Active(False, False, False, True), space_order),
}

def run_law(name: str) -> list[str]:
    law: Law = LAWS[name]
    continuous, discrete, offsets, space_order, time_order = law
    err = error_function(continuous, discrete, offsets)
    lines: list[str] = []
    for case, build in CASES.items():
        active, order = build(space_order, time_order)
        lines.append(check_convergence(f"{name} / {case}", err, order, active))
    return lines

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

def test() -> int:
    total_failures = 0
    test_discrete_laws_are_not_trivial()
    for law in LAWS:
        try:
            for line in run_law(law):
                print("PASS", line)
        except AssertionError as e:
            total_failures += 1
            print("FAIL", law, "\n", e)

    total_correct = len(LAWS) - total_failures
    print(f"\n{total_correct}/{len(LAWS)} laws converge")
    return total_failures

if __name__ == "__main__":
    total_failures = test()
    sys.exit(1 if total_failures > 0 else 0)