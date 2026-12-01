"""
Maxwell's equations discretised against Yee grid
"""

import sympy as sp
from .primitives import Vector3
from .yee_grid import (
    i, j, k, n, dS, HALF,
    get_discrete_differential_along_axis, get_discrete_curl, get_discrete_divergence,
    stagger_indices_along_edges, stagger_indices_along_faces,
)

def create_discretise_spacetime(name: str, has_time: bool = True) -> sp.Indexed:
    if has_time:
        return sp.IndexedBase(name)[i,j,k,n]
    else:
        return sp.IndexedBase(name)[i,j,k]

E: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"E_{axis}")) # Yee grid electric field
H: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"H_{axis}")) # Yee grid magnetic field
J: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"J_{axis}")) # Yee grid current density
rho: sp.Indexed = create_discretise_spacetime("\\rho") # Yee grid electrical charges
epsilon: sp.Indexed = create_discretise_spacetime("\\varepsilon", has_time=False)
mu: sp.Indexed = create_discretise_spacetime("\\mu", has_time=False)
sigma: sp.Indexed = create_discretise_spacetime("\\sigma", has_time=False)

curl_E: Vector3[sp.Expr] = get_discrete_curl(E)
curl_H: Vector3[sp.Expr] = get_discrete_curl(H)

# ∇xH = ε*dE/dt + σE + J
# ε*dE/dt = ∇xH - σE - J
ampere_maxwell_law: Vector3[sp.Expr] = Vector3.from_axes(lambda a: (
    curl_H[a].subs(n, n-HALF)
    - epsilon*get_discrete_differential_along_axis(E[a], "t")
    # Only first order accurate if we use E[n-1]
    # - sigma*E[a].subs(n, n-1)
    # To get 2nd order accuracy in a finite difference scheme the terms on the RHS have to be at the same time step n-1/2
    # Estimate E[n-1/2] through averaging (E[n]+E[n-1])/2 for equal time steps
    - sigma*((E[a]+E[a].subs(n, n-1))/2)
    - J[a].subs(n, n-HALF) # Define the current density to be sampled at half steps
))
ampere_maxwell_law = stagger_indices_along_edges(ampere_maxwell_law)
# ∇xE = -μ*dH/dt
faraday_law: Vector3[sp.Expr] = Vector3.from_axes(
    lambda a: curl_E[a].subs(n, n-HALF) + mu*get_discrete_differential_along_axis(H[a], "t") # shift to positive timestep
)
faraday_law = stagger_indices_along_faces(faraday_law)
faraday_law = faraday_law.map(lambda _, value: value.subs(n, n+HALF)) # shift to magnetic staggered timestep
# ε*(Δ·E) = ρ
gauss_law: sp.Expr = epsilon*get_discrete_divergence(E) - rho
# μ*(Δ·H) = 0
gauss_magnetic_law: sp.Expr = mu*get_discrete_divergence(H)
gauss_magnetic_law = gauss_magnetic_law.subs({ i: i+HALF, j: j+HALF, k: k+HALF }) # take div at cell center
