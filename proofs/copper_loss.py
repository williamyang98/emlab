"""
Symbolic derivation of the EC-FDTD current update for a face beside copper with loss.

Overview of the derivation stages in this module:
1. The surface: Z_s(w) of one square, as a few resistors with an inductor beside each, and one more inductor. All are in
   series.
2. The circuit of a face: its L as before, and in series with it N squares of the surface. J_p is the current through the
   inductor of a term, which follows that of the face with a delay.
3. Solving both for the new current. What drives a term is its lag D_p = I - J_p. The state that is stored is
   Q_p = J_p - b_p*I, as its update doesn't need the new current.
4. What the steps make of the surface: exactly Z_s(w), at a frequency that is a little higher.

It is the dual of dielectric_loss.py, and the same for the faces across x, y and z. Without loss it is the current update
of ec_fdtd.py.
"""

from __future__ import annotations
from functools import cache
import sympy as sp
from .yee_grid import n, dt, HALF

# =============================================================================
# Stage 1: The surface
# =============================================================================

w = sp.Symbol("\\omega", real=True)
j = sp.I
p = sp.Symbol("p", integer=True, positive=True)
P = sp.Symbol("P", integer=True, positive=True)  # number of terms
TOTAL_TERMS = 2  # the solver has 8, and each works the same

R = sp.IndexedBase("R", positive=True)
tau = sp.IndexedBase("\\tau", positive=True)
ell = sp.Symbol("\\ell", nonnegative=True)

def sum_terms(term: sp.Expr) -> sp.Expr:
    return sp.Sum(term, (p, 1, P))

def with_all_terms(expr: sp.Expr) -> sp.Expr:
    """Writes out the sums, so that sympy can compare them."""
    result: sp.Expr = expr.subs(P, TOTAL_TERMS).doit()
    return result

Z_s = sp.Symbol("Z_s(\\omega)", complex=True)
Z_s_expr = j*w*ell + sum_terms(j*w*tau[p]*R[p] / (1 + j*w*tau[p]))

# =============================================================================
# Stage 2: The circuit of a face
# =============================================================================

L = sp.Symbol("L", positive=True)
N = sp.Symbol("N", nonnegative=True)  # squares of the surface, one after the other

I = sp.IndexedBase("I")
J = sp.IndexedBase("J")  # current through the inductor of a term
sum_V = sp.IndexedBase("\\sum V")

NEW, OLD = n+HALF, n-HALF

def term_voltage(term: sp.Expr | int) -> sp.Expr:
    """Across a term of one square, whose inductor has the inductance `R*tau`."""
    return R[term]*tau[term] * (J[term, NEW] - J[term, OLD])/dt

# "law = 0", with the sign that `\sum V` has in the current update of ec_fdtd.py
voltage_law = sum_V[n] - (L + N*ell)*(I[NEW] - I[OLD])/dt - N*sum_terms(term_voltage(p))

def delay_law(term: sp.Expr | int) -> sp.Expr:
    """The current through the resistor of a term is what the inductor lacks: tau*dJ/dt = I - J."""
    return tau[term]*(J[term, NEW] - J[term, OLD])/dt - (I[NEW] + I[OLD])/2 + (J[term, NEW] + J[term, OLD])/2

# =============================================================================
# Stage 3: The update equations
# =============================================================================

b = sp.IndexedBase("b", positive=True)
H = sp.IndexedBase("H", nonnegative=True)
A2 = sp.Symbol("A2", positive=True)
Q = sp.IndexedBase("Q")
D = sp.IndexedBase("D")  # how far a term is behind the current
L_step = sp.Symbol("L_\\Delta", positive=True)  # what the face has within one step

def b_expr(term: sp.Expr | int) -> sp.Expr:
    return dt / (2*tau[term] + dt)

def H_expr(term: sp.Expr | int) -> sp.Expr:
    return 2*R[term]*tau[term]*b[term] / dt

L_step_expr = L + N*(ell + sum_terms(R[p]*tau[p]*b[p]))
A2_expr = dt / L_step

def Q_def(term: sp.Expr | int, at: sp.Expr = NEW) -> sp.Expr:
    return J[term, at] - b[term]*I[at]

def D_def(term: sp.Expr | int, at: sp.Expr = NEW) -> sp.Expr:
    return I[at] - J[term, at]

def D_expr(term: sp.Expr | int, at: sp.Expr = NEW) -> sp.Expr:
    """From what is stored."""
    return (1 - b[term])*I[at] - Q[term, at]

I_update = I[OLD] + A2*(sum_V[n] - N*sum_terms(H[p]*D[p, OLD]))

def Q_update(term: sp.Expr | int) -> sp.Expr:
    return Q[term, OLD] + 2*b[term]*D[term, OLD]

def with_circuit_values(expr: sp.Expr) -> sp.Expr:
    """Replaces the coefficients by what they are made of."""
    expr = with_all_terms(expr).subs(A2, A2_expr).subs(L_step, with_all_terms(L_step_expr))
    for term in range(1, TOTAL_TERMS + 1):
        expr = expr.subs(H[term], H_expr(term))
    for term in range(1, TOTAL_TERMS + 1):
        expr = expr.subs(b[term], b_expr(term))
    return expr

@cache
def solve_laws() -> tuple[sp.Expr, dict[int, sp.Expr]]:
    """The new current and the new J of each term, straight from the laws."""
    terms = range(1, TOTAL_TERMS + 1)
    laws = [with_all_terms(voltage_law), *(delay_law(term) for term in terms)]
    unknowns = [I[NEW], *(J[term, NEW] for term in terms)]
    solution = sp.solve(laws, unknowns, dict=True)
    assert len(solution) == 1, f"Expected a single solution but got {len(solution)}"
    return solution[0][I[NEW]], {term: solution[0][J[term, NEW]] for term in terms}

def with_laws_state(expr: sp.Expr) -> sp.Expr:
    """Replaces the stored state of the step before by the currents of the laws."""
    for term in range(1, TOTAL_TERMS + 1):
        expr = expr.subs(D[term, OLD], D_expr(term, OLD)).subs(Q[term, OLD], Q_def(term, OLD))
    return expr

def current_error() -> sp.Expr:
    solved, _ = solve_laws()
    return sp.simplify(solved - with_circuit_values(with_laws_state(with_all_terms(I_update))))

def state_error(term: int) -> sp.Expr:
    solved_I, solved_J = solve_laws()
    solved = Q_def(term).subs({J[term, NEW]: solved_J[term], I[NEW]: solved_I})
    return sp.simplify(with_circuit_values(solved - with_laws_state(Q_update(term))))

def lag_error(term: int) -> sp.Expr:
    """What is stored gives the lag."""
    return sp.simplify(D_def(term) - D_expr(term).subs(Q[term, NEW], Q_def(term)))

# =============================================================================
# Stage 4: The surface that the steps make
# =============================================================================

w_step = sp.Symbol("\\tilde{\\omega}", real=True)  # the same as in dielectric_loss.py

def surface_error() -> sp.Expr:
    """
    For a current I = z**n with z = exp(j*w*dt), the voltage around a face divided by the mean of the old and the new
    current, less the impedance of L and N squares of the exact surface at w_step.
    """
    z = sp.Symbol("z")
    amplitudes = {term: sp.Symbol(f"j_{term}") for term in range(1, TOTAL_TERMS + 1)}
    wave = {I[NEW]: z, I[OLD]: 1, sum_V[n]: 0}
    for term, amplitude in amplitudes.items():
        wave |= {J[term, NEW]: amplitude*z, J[term, OLD]: amplitude}
    voltage = -with_all_terms(voltage_law).subs(wave)
    for term, amplitude in amplitudes.items():
        solutions = sp.solve(delay_law(term).subs(wave), amplitude)
        assert len(solutions) == 1
        voltage = voltage.subs(amplitude, solutions[0])
    # j*tan(w*dt/2) = (z - 1)/(z + 1)
    in_z = 2/(j*dt) * (z - 1)/(z + 1)
    exact = (j*w_step*L + N*with_all_terms(Z_s_expr).subs(w, w_step)).subs(w_step, in_z)
    return sp.simplify(voltage / ((z + 1)/2) - exact)
