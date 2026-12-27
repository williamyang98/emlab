"""
Symbolic derivation of the EC-FDTD voltage update for a dielectric with loss, as Debye terms.

Overview of the derivation stages in this module:
1. The material: epsilon(w) = epsilon_0 * epsilon_r * (1 + tan(delta) * s(w)), where s(w) is a constant
   plus one delayed term for each kind of charge.
2. The circuit of an edge: C_inf and R as before, and next to them a resistor and a capacitor in series
   for each term. U_p is the voltage on that capacitor.
3. Solving both for the new voltage. What drives a term is its lag D_p = V - U_p. The state that is stored is
   Q_p = U_p - b_p*V, as its update doesn't need the new voltage.
4. What the steps make of the material: exactly epsilon(w), at a frequency that is a little higher.

It is the same for the edges along x, y and z, so there are no indices for the place. Without loss it is the
voltage update of ec_fdtd.py.
"""

from __future__ import annotations
from functools import cache
import sympy as sp
from .yee_grid import n, dt, HALF

# =============================================================================
# Stage 1: The material
# =============================================================================

w = sp.Symbol("\\omega", real=True)
j = sp.I
p = sp.Symbol("p", integer=True, positive=True)
P = sp.Symbol("P", integer=True, positive=True)  # number of terms
TOTAL_TERMS = 2  # in the solver

epsilon_0 = sp.Symbol("\\varepsilon_0", positive=True)
epsilon_r = sp.Symbol("\\varepsilon_r", positive=True)
tan_delta = sp.Symbol("\\tan(\\delta)", nonnegative=True)
weight = sp.IndexedBase("w", positive=True)
weight_inf = sp.Symbol("w_\\infty", real=True)
tau = sp.IndexedBase("\\tau", positive=True)

def sum_terms(term: sp.Expr) -> sp.Expr:
    return sp.Sum(term, (p, 1, P))

def with_all_terms(expr: sp.Expr) -> sp.Expr:
    """Writes out the sums, so that sympy can compare them."""
    result: sp.Expr = expr.subs(P, TOTAL_TERMS).doit()
    return result

shape = sp.Symbol("s(\\omega)", complex=True)
shape_expr = weight_inf + sum_terms(weight[p] / (1 + j*w*tau[p]))
epsilon_expr = epsilon_0 * epsilon_r * (1 + tan_delta*shape)

# =============================================================================
# Stage 2: The circuit of an edge
# =============================================================================

area = sp.Symbol("A", positive=True)
length = sp.Symbol("d", positive=True)
C = sp.Symbol("C", positive=True)
R = sp.Symbol("R", positive=True)
K = sp.Symbol("K", nonnegative=True)
C_inf = sp.Symbol("C_\\infty", positive=True)
C_expr = epsilon_0 * epsilon_r * area / length
K_expr = epsilon_0 * epsilon_r * tan_delta * area / length
C_inf_expr = C + weight_inf*K

V = sp.IndexedBase("V")
U = sp.IndexedBase("U")  # voltage on the capacitor of a term
Is = sp.IndexedBase("\\bar{I}")
sum_I = sp.IndexedBase("\\sum I")

def term_current(term: sp.Expr | int) -> sp.Expr:
    """Into the capacitor of a term, which has the capacitance `weight*K`."""
    return weight[term]*K * (U[term, n] - U[term, n-1])/dt

# "law = 0", like ec_fdtd.ampere_maxwell_law
current_law = (
    -C_inf*(V[n] - V[n-1])/dt
    - (V[n] + V[n-1])/(2*R)
    - sum_terms(term_current(p))
    + Is[n-HALF] - sum_I[n-HALF]
)

def charge_law(term: sp.Expr | int) -> sp.Expr:
    """The voltage on the resistor of a term is what the capacitor lacks: tau*dU/dt = V - U."""
    return tau[term]*(U[term, n] - U[term, n-1])/dt - (V[n] + V[n-1])/2 + (U[term, n] + U[term, n-1])/2

# =============================================================================
# Stage 3: The update equations
# =============================================================================

b = sp.IndexedBase("b", positive=True)
G = sp.IndexedBase("G", nonnegative=True)
A0 = sp.Symbol("A0", positive=True)
A1 = sp.Symbol("A1", real=True)
Q = sp.IndexedBase("Q")
D = sp.IndexedBase("D")  # how far a term is behind the voltage
C_step = sp.Symbol("C_\\Delta", positive=True)  # what the edge has within one step

def b_expr(term: sp.Expr | int) -> sp.Expr:
    return dt / (2*tau[term] + dt)

def G_expr(term: sp.Expr | int) -> sp.Expr:
    return weight[term]*K*b[term] / dt

C_step_expr = C_inf + dt*sum_terms(G[p])
A0_expr = 1 / (C_step/dt + 1/(2*R))
A1_expr = A0 * (C_step/dt - 1/(2*R))

def Q_def(term: sp.Expr | int) -> sp.Expr:
    return U[term, n] - b[term]*V[n]

def D_def(term: sp.Expr | int) -> sp.Expr:
    return V[n] - U[term, n]

def D_expr(term: sp.Expr | int) -> sp.Expr:
    """From what is stored."""
    return (1 - b[term])*V[n] - Q[term, n]

V_update = A1*V[n-1] + A0*(Is[n-HALF] - sum_I[n-HALF] - 2*sum_terms(G[p]*D[p, n-1]))

def Q_update(term: sp.Expr | int) -> sp.Expr:
    return Q[term, n-1] + 2*b[term]*D[term, n-1]

def with_circuit_values(expr: sp.Expr) -> sp.Expr:
    """Replaces the coefficients by what they are made of."""
    expr = with_all_terms(expr).subs(A1, A1_expr).subs(A0, A0_expr).subs(C_step, with_all_terms(C_step_expr))
    for term in range(1, TOTAL_TERMS + 1):
        expr = expr.subs(G[term], G_expr(term))
    for term in range(1, TOTAL_TERMS + 1):
        expr = expr.subs(b[term], b_expr(term))
    return expr

@cache
def solve_laws() -> tuple[sp.Expr, dict[int, sp.Expr]]:
    """The new voltage and the new U of each term, straight from the laws."""
    terms = range(1, TOTAL_TERMS + 1)
    laws = [with_all_terms(current_law), *(charge_law(term) for term in terms)]
    unknowns = [V[n], *(U[term, n] for term in terms)]
    solution = sp.solve(laws, unknowns, dict=True)
    assert len(solution) == 1, f"Expected a single solution but got {len(solution)}"
    return solution[0][V[n]], {term: solution[0][U[term, n]] for term in terms}

def with_laws_state(expr: sp.Expr) -> sp.Expr:
    """Replaces the stored state of the step before by the voltages of the laws."""
    for term in range(1, TOTAL_TERMS + 1):
        expr = expr.subs(D[term, n-1], D_expr(term).subs(n, n-1)).subs(Q[term, n-1], Q_def(term).subs(n, n-1))
    return expr

def voltage_error() -> sp.Expr:
    solved, _ = solve_laws()
    return sp.simplify(solved - with_circuit_values(with_laws_state(with_all_terms(V_update))))

def state_error(term: int) -> sp.Expr:
    solved_V, solved_U = solve_laws()
    solved = Q_def(term).subs({U[term, n]: solved_U[term], V[n]: solved_V})
    return sp.simplify(with_circuit_values(solved - with_laws_state(Q_update(term))))

def lag_error(term: int) -> sp.Expr:
    """What is stored gives the lag."""
    return sp.simplify(D_def(term) - D_expr(term).subs(Q[term, n], Q_def(term)))

# =============================================================================
# Stage 4: The material that the steps make
# =============================================================================

w_step = sp.Symbol("\\tilde{\\omega}", real=True)
w_step_expr = 2/dt * sp.tan(w*dt/2)

def admittance_of(shape_at_step: sp.Expr) -> sp.Expr:
    """Of an edge that is made of the material at the frequency `w_step`."""
    return 1/R + j*w_step*(C + K*shape_at_step)

def material_error() -> sp.Expr:
    """
    For a wave V[n] = z**n with z = exp(j*w*dt), the current through an edge divided by the mean of the old and the new
    voltage, less the admittance of the exact material at w_step.
    """
    z = sp.Symbol("z")
    amplitudes = {term: sp.Symbol(f"u_{term}") for term in range(1, TOTAL_TERMS + 1)}
    wave = {V[n]: z, V[n-1]: 1, Is[n-HALF]: 0, sum_I[n-HALF]: 0}
    for term, amplitude in amplitudes.items():
        wave |= {U[term, n]: amplitude*z, U[term, n-1]: amplitude}
    current = -with_all_terms(current_law).subs(wave)
    for term, amplitude in amplitudes.items():
        solutions = sp.solve(charge_law(term).subs(wave), amplitude)
        assert len(solutions) == 1
        current = current.subs(amplitude, solutions[0])
    # j*tan(w*dt/2) = (z - 1)/(z + 1)
    in_z = 2/(j*dt) * (z - 1)/(z + 1)
    exact = admittance_of(with_all_terms(shape_expr).subs(w, w_step)).subs(w_step, in_z)
    return sp.simplify((current / ((z + 1)/2)).subs(C_inf, C_inf_expr) - exact)
