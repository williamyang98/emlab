"""
Continuous Maxwell equations with isotropic material that varies in x,y,z
"""

import sympy as sp
from .primitives import Vector3, Axis, get_perpendicular_axes

# define coordinate space
x, y, z, t = sp.symbols("x y z t", real=True)
def get_axis_variable(axis: Axis) -> sp.Expr:
    if   axis == "x": return x
    elif axis == "y": return y
    elif axis == "z": return z
    raise Exception(f"Unknown axis: {axis}")

def get_curl_around_axis(axis: Axis, field: Vector3[sp.Expr]) -> sp.Expr:
    axis_0, axis_1 = get_perpendicular_axes(axis)
    return sp.diff(field[axis_1], get_axis_variable(axis_0)) - sp.diff(field[axis_0], get_axis_variable(axis_1))

def get_curl_of_vec3(field: Vector3[sp.Expr]) -> Vector3[sp.Expr]:
    return field.map(lambda axis, _value: get_curl_around_axis(axis, field))

def get_divergence_of_vec3(field: Vector3[sp.Expr]) -> sp.Expr:
    return sp.diff(field.x, x) + sp.diff(field.y, y) + sp.diff(field.z, z)

# isotropic material
epsilon = sp.Function("\\varepsilon")(x, y, z) # electrical permittivity of medium
mu = sp.Function("\\mu")(x, y, z) # magnetic permeability of medium
sigma = sp.Function("\\sigma")(x, y, z) # electrical conductivity

E: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: sp.Function(f"E_{axis}")(x, y, z, t)) # electric field
H: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: sp.Function(f"H_{axis}")(x, y, z, t)) # magnetic field
J: Vector3[sp.Expr] = Vector3.from_axes(lambda axis: sp.Function(f"J_{axis}")(x, y, z, t)) # external current density

rho = sp.Function("\\rho")(x, y, z, t)

curl_E: Vector3[sp.Expr] = get_curl_of_vec3(E)
curl_H: Vector3[sp.Expr] = get_curl_of_vec3(H)
div_E: sp.Expr = get_divergence_of_vec3(E)
div_H: sp.Expr = get_divergence_of_vec3(H)

# laws equal 0
# ε*E = D
# μ*H = B
# ∇xH = ε*dE/dt + σE + J
ampere_maxwell_law: Vector3[sp.Expr] = Vector3.from_axes(
    lambda a: curl_H[a] - epsilon*sp.diff(E[a], t) - sigma*E[a] - J[a],
)
# ∇xE = -μ*dH/dt
faraday_law: Vector3[sp.Expr] = Vector3.from_axes(
    lambda a: curl_E[a] + mu*sp.diff(H[a], t),
)
# ε*(Δ·E) = ρ
gauss_law: sp.Expr = epsilon*div_E - rho
# μ*(Δ·H) = 0
gauss_magnetic_law: sp.Expr = mu*div_H
