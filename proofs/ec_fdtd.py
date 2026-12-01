"""
FDTD discretisation but substituted to get equivalent circuit representation
"""

import sympy as sp
from .primitives import Vector3, AXES, Axis
from .yee_grid import (
    i, j, k, n, dS, dA,
    stagger_indices_along_edges, stagger_indices_along_faces,
)
from .fdtd import (
    E, H, J, rho, epsilon, mu, sigma,
    create_discretise_spacetime,
)
from .extras import replace_indexed_with_expr, expand_and_cancel, remove_common_denominator
from . import fdtd
from dataclasses import dataclass

# equivalent circuit voltages and currents
V: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"V_{axis}")) # Yee grid electric field
I: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"I_{axis}")) # Yee grid magnetic field
Is: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"\\bar{{I}}_{axis}")) # Yee grid current sources

# definition of voltage along cell edge: V = -E*dl
# where dl is parallel and centered to edge's midpoint
E_subs: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: -V[axis]/dS[axis])
# definition of circular current induced by magnetic field on cell face: I = H*dn
# where dn is normal and centered to cell face's midpoint
H_subs: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: I[axis]/dS[axis])
# definition of current density: J = Is/A
J_subs: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: Is[axis]/dA[axis])

# equivalent circuit material properties
# capacitance: C = epsilon*A/d
# inductance: L = mu*A/d
# resistance: R = d/(sigma*A)
C: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"C_{axis}", has_time=False))
L: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"L_{axis}", has_time=False))
R: Vector3[sp.Indexed] = Vector3.from_axes(lambda axis: create_discretise_spacetime(f"R_{axis}", has_time=False))
# epsilon = C*d/A
epsilon_subs: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: C[axis]*dS[axis]/dA[axis])
# mu = L*d/A
mu_subs: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: L[axis]*dS[axis]/dA[axis])
# sigma = d/(R*A)
sigma_subs: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: dS[axis]/(R[axis]*dA[axis]))

def replace_materials_along_axis(expr: sp.Expr, axis: Axis) -> sp.Expr:
    expr = replace_indexed_with_expr(expr, epsilon, epsilon_subs[axis])
    expr = replace_indexed_with_expr(expr, mu, mu_subs[axis])
    expr = replace_indexed_with_expr(expr, sigma, sigma_subs[axis])
    return expr

def replace_fields_with_voltage_current(expr: sp.Expr) -> sp.Expr:
    for axis in AXES:
        expr = replace_indexed_with_expr(expr, E[axis], E_subs[axis]) 
        expr = replace_indexed_with_expr(expr, H[axis], H_subs[axis]) 
        expr = replace_indexed_with_expr(expr, J[axis], J_subs[axis]) 
    return expr

def replace_with_equivalent_circuit(expr: sp.Expr, material_axis: Axis) -> sp.Expr:
    expr = replace_materials_along_axis(expr, material_axis)
    expr = replace_fields_with_voltage_current(expr)
    expr = remove_common_denominator(expr) # simplify after substitutions
    expr = expand_and_cancel(expr)
    return expr

ampere_maxwell_law = fdtd.ampere_maxwell_law.map(lambda axis,value: replace_with_equivalent_circuit(value, axis))
faraday_law = fdtd.faraday_law.map(lambda axis,value: replace_with_equivalent_circuit(value, axis))