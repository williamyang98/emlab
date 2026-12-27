"""
Tests for the EC-FDTD update of a dielectric with loss in dielectric_loss.py

Verifies:
1. The update equations solve the circuit of an edge, and its state doesn't need the new voltage, so that a source
   can be added after the update.
2. Without loss they are the update of ec_fdtd.py, along all three axes.
3. The steps make exactly the material that was asked for, at a slightly higher frequency. The difference falls with
   the square of the time step.
4. The fastest wave that the grid has only sees C_inf. So that is what limits the time step.

Run with:  python -m proofs.test_dielectric_loss  (or via  python -m proofs.run_tests)
"""

from __future__ import annotations
import sys
from collections.abc import Callable
import sympy as sp

from . import dielectric_loss as loss
from . import ec_fdtd
from .extras import expand_and_cancel
from .primitives import AXES
from .yee_grid import HALF, dt, get_discrete_loop_sum, n, stagger_indices_along_edges

def check_updates_solve_the_circuit() -> None:
    assert loss.voltage_error() == 0
    for term in range(1, loss.TOTAL_TERMS + 1):
        assert loss.state_error(term) == 0, f"term {term}"
        assert loss.lag_error(term) == 0, f"term {term}"

def check_a_source_can_be_added_afterwards() -> None:
    for term in range(1, loss.TOTAL_TERMS + 1):
        stored = loss.Q_update(term).subs(loss.D[term, n-1], loss.D_expr(term).subs(n, n-1))
        new_values = stored.atoms(sp.Indexed) & {loss.V[n], loss.Is[n-HALF], loss.sum_I[n-HALF]}
        assert not new_values, f"term {term} needs {new_values}"
    source = loss.Is[n-HALF]
    assert sp.simplify(loss.V_update - loss.V_update.subs(source, 0) - loss.A0*source) == 0

def check_without_loss_it_is_the_plain_update() -> None:
    plain = loss.with_circuit_values(loss.V_update).subs(loss.C_inf, loss.C_inf_expr).subs(loss.K, 0)
    s_V = stagger_indices_along_edges(ec_fdtd.V)
    s_Is = stagger_indices_along_edges(ec_fdtd.Is).map(lambda _, value: value.subs(n, n-HALF))
    s_sum_I = stagger_indices_along_edges(get_discrete_loop_sum(ec_fdtd.I))
    s_sum_I = s_sum_I.map(lambda _, value: value.subs(n, n-HALF))
    s_C, s_R = stagger_indices_along_edges(ec_fdtd.C), stagger_indices_along_edges(ec_fdtd.R)
    for axis in AXES:
        solutions = sp.solve(ec_fdtd.ampere_maxwell_law[axis], s_V[axis])
        assert len(solutions) == 1
        here = plain.subs({
            loss.V[n-1]: s_V[axis].subs(n, n-1),
            loss.Is[n-HALF]: s_Is[axis],
            loss.sum_I[n-HALF]: s_sum_I[axis],
            loss.C: s_C[axis],
            loss.R: s_R[axis],
        })
        assert sp.simplify(expand_and_cancel(solutions[0]) - here) == 0, f"along {axis}"

def check_the_steps_make_the_material() -> None:
    assert loss.material_error() == 0
    # The frequency is right up to the square of the time step
    ratio = sp.series(loss.w_step_expr / loss.w, dt, 0, 4).removeO()
    assert sp.simplify(ratio - 1 - (loss.w*dt)**2/12) == 0

def check_the_fastest_wave_sees_c_inf() -> None:
    at_infinity = sp.limit(loss.with_all_terms(loss.shape_expr).subs(loss.w, 1/loss.w_step), loss.w_step, 0)
    assert sp.simplify(loss.C + loss.K*at_infinity - loss.C_inf_expr) == 0

CHECKS: dict[str, Callable[[], None]] = {
    "the updates solve the circuit of an edge": check_updates_solve_the_circuit,
    "a source can be added after the update": check_a_source_can_be_added_afterwards,
    "without loss it is the update of ec_fdtd.py": check_without_loss_it_is_the_plain_update,
    "the steps make the material, at a slightly higher frequency": check_the_steps_make_the_material,
    "the fastest wave of the grid sees C_inf": check_the_fastest_wave_sees_c_inf,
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
    print(f"\n{len(CHECKS) - total_failures}/{len(CHECKS)} checks of the dielectric loss passed")
    return total_failures

if __name__ == "__main__":
    sys.exit(1 if test() > 0 else 0)
