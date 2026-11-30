"""
Maxwell's equations discretised against Yee grid
"""

import sympy as sp
from .primitives import Vector3
from .maxwell import x, y, z, t, epsilon, mu, sigma, E, H, J, rho
from .yee_grid import (
    i, j, k, n, dS, HALF,
    get_discrete_differential_along_axis, get_discrete_curl, get_discrete_divergence,
    stagger_indices_along_edges, stagger_indices_along_faces,
)

def discretise_spacetime(expr: sp.Expr) -> sp.Expr:
    return expr.subs({ x: i, y: j, z: k, t: n })

y_E: Vector3[sp.Expr] = E.map(lambda _,value: discretise_spacetime(value)) # Yee grid electric field
y_H: Vector3[sp.Expr] = H.map(lambda _,value: discretise_spacetime(value)) # Yee grid magnetic field
y_J: Vector3[sp.Expr] = J.map(lambda _,value: discretise_spacetime(value)) # Yee grid current density
y_rho: sp.Expr = discretise_spacetime(rho) # Yee grid electrical charges
y_epsilon: sp.Expr = discretise_spacetime(epsilon)
y_mu: sp.Expr = discretise_spacetime(mu)
y_sigma: sp.Expr = discretise_spacetime(sigma)

y_curl_E: Vector3[sp.Expr] = get_discrete_curl(y_E)
y_curl_H: Vector3[sp.Expr] = get_discrete_curl(y_H)

# ∇xH = ε*dE/dt + σE + J
y_ampere_maxwell_law: Vector3[sp.Expr] = Vector3.from_axes(lambda a: (
    y_curl_H[a].subs(n, n-HALF)
    - y_epsilon*get_discrete_differential_along_axis(y_E[a], "t")
    # ε*dE/dt = ∇xH - σE - J
    # To get 2nd order accuracy in a finite difference scheme the terms on the RHS have to be at the same time step n-1/2
    - y_sigma*((y_E[a]+y_E[a].subs(n, n-1))/2) # Estimate E[n-1/2] through averaging (E[n]+E[n-1])/2 for equal time steps
    - y_J[a].subs(n, n-HALF) # Define the current density to be sampled at half steps
))
y_ampere_maxwell_law = stagger_indices_along_edges(y_ampere_maxwell_law)
# ∇xE = -μ*dH/dt
y_faraday_law: Vector3[sp.Expr] = Vector3.from_axes(
    lambda a: y_curl_E[a].subs(n, n-HALF) + y_mu*get_discrete_differential_along_axis(y_H[a], "t") # shift to positive timestep
)
y_faraday_law = stagger_indices_along_faces(y_faraday_law)
y_faraday_law = y_faraday_law.map(lambda _, value: value.subs(n, n+HALF)) # shift to magnetic staggered timestep
# ε*(Δ·E) = ρ
y_gauss_law: sp.Expr = y_epsilon*get_discrete_divergence(y_E) - y_rho
# μ*(Δ·H) = 0
y_gauss_magnetic_law: sp.Expr = y_mu*get_discrete_divergence(y_H)
y_gauss_magnetic_law = y_gauss_magnetic_law.subs({ i: i+HALF, j: j+HALF, k: k+HALF }) # take div at cell center

