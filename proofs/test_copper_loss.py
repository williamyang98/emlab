"""
Tests for the EC-FDTD update of a face beside copper with loss in copper_loss.py

Verifies:
1. The update equations solve the circuit of a face, and its state doesn't need the new current. So the part of the
   surface can be taken from the current before the usual update.
2. Without loss they are the update of ec_fdtd.py, along all three axes.
3. The steps make exactly the surface that was asked for, at a slightly higher frequency.
4. The surface only takes energy, and only adds inductance within a step. So the time step stays as it is.

Run with:  python -m proofs.test_copper_loss  (or via  python -m proofs.run_tests)
"""

from __future__ import annotations
import sys
from collections.abc import Callable
import sympy as sp

from . import copper_loss as loss
from . import ec_fdtd
from .extras import expand_and_cancel
from .primitives import AXES
from .yee_grid import HALF, get_discrete_loop_sum, n, stagger_indices_along_faces

TERMS = range(1, loss.TOTAL_TERMS + 1)

def check_updates_solve_the_circuit() -> None:
    assert loss.current_error() == 0
    for term in TERMS:
        assert loss.state_error(term) == 0, f"term {term}"
        assert loss.lag_error(term) == 0, f"term {term}"

def check_the_surface_goes_before_the_usual_update() -> None:
    for term in TERMS:
        stored = loss.Q_update(term).subs(loss.D[term, loss.OLD], loss.D_expr(term, loss.OLD))
        new_values = stored.atoms(sp.Indexed) & {loss.I[loss.NEW], loss.sum_V[n]}
        assert not new_values, f"term {term} needs {new_values}"
    usual = loss.A2*loss.sum_V[n]
    assert sp.simplify(loss.I_update - loss.I_update.subs(loss.sum_V[n], 0) - usual) == 0

def check_without_loss_it_is_the_plain_update() -> None:
    plain = loss.with_circuit_values(loss.I_update).subs(loss.N, 0)
    s_I = stagger_indices_along_faces(ec_fdtd.I)
    s_L = stagger_indices_along_faces(ec_fdtd.L)
    s_sum_V = stagger_indices_along_faces(get_discrete_loop_sum(ec_fdtd.V))
    for axis in AXES:
        new, old = (s_I[axis].subs(n, n+shift) for shift in (HALF, -HALF))
        solutions = sp.solve(ec_fdtd.faraday_law[axis], new)
        assert len(solutions) == 1
        here = plain.subs({loss.I[loss.OLD]: old, loss.sum_V[n]: s_sum_V[axis], loss.L: s_L[axis]})
        assert sp.simplify(expand_and_cancel(solutions[0]) - here) == 0, f"along {axis}"

def check_the_steps_make_the_surface() -> None:
    assert loss.surface_error() == 0

def check_it_only_takes_energy() -> None:
    w = sp.Symbol("w", positive=True)
    resistance = sp.re(loss.with_all_terms(loss.Z_s_expr).subs(loss.w, w))
    taken = sum(w**2*loss.tau[p]**2*loss.R[p] / (1 + w**2*loss.tau[p]**2) for p in TERMS)
    values = {loss.ell: sp.Rational(1, 7), w: sp.Rational(3, 2)}
    values |= {loss.R[p]: sp.Rational(p, 3) for p in TERMS} | {loss.tau[p]: sp.Rational(2, p + 2) for p in TERMS}
    assert sp.simplify((resistance - taken).subs(values)) == 0
    added = loss.with_all_terms(loss.L_step_expr) - loss.L
    assert sp.simplify(added.subs(loss.N, 0)) == 0
    numbers = values | {loss.b[p]: sp.Rational(1, p + 1) for p in TERMS} | {loss.N: 1}
    assert added.subs(numbers) > 0

CHECKS: dict[str, Callable[[], None]] = {
    "the updates solve the circuit of a face": check_updates_solve_the_circuit,
    "the surface can go before the usual update": check_the_surface_goes_before_the_usual_update,
    "without loss it is the update of ec_fdtd.py": check_without_loss_it_is_the_plain_update,
    "the steps make the surface, at a slightly higher frequency": check_the_steps_make_the_surface,
    "the surface only takes energy": check_it_only_takes_energy,
}

def test() -> int:
    total_failures = 0
    for name, check in CHECKS.items():
        try:
            check()
            print("PASS", name)
        except AssertionError as e:
            total_failures += 1
            print("FAIL", name, "\n", e)
    print(f"\n{len(CHECKS) - total_failures}/{len(CHECKS)} checks of the copper loss passed")
    return total_failures

if __name__ == "__main__":
    sys.exit(1 if test() > 0 else 0)
