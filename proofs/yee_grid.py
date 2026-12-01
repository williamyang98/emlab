"""
Staggered Yee grid with electric fields at edges and magnetic fields normal to center of faces
Time is also staggered between electric field and magnetic field updates
"""
from __future__ import annotations
import sympy as sp 
from .primitives import Vector3, Axis, AXES, get_perpendicular_axes
from .extras import expand_and_cancel
from typing import Literal, Tuple
from dataclasses import dataclass

# yee grid
size: Vector3[sp.Symbol] = Vector3(
    sp.Symbol("N_x", integer=True, positive=True),
    sp.Symbol("N_y", integer=True, positive=True),
    sp.Symbol("N_z", integer=True, positive=True),
)
total_cells = size.x*size.y*size.z
i: sp.Idx = sp.Idx("i") # x spatial index
j: sp.Idx = sp.Idx("j") # y spatial index
k: sp.Idx = sp.Idx("k") # z spatial index
n: sp.Idx = sp.Idx("n") # time step index

dx: sp.Indexed = sp.IndexedBase("\\Delta x", shape=(size.x,), positive=True)[i]
dy: sp.Indexed = sp.IndexedBase("\\Delta y", shape=(size.y,), positive=True)[j]
dz: sp.Indexed = sp.IndexedBase("\\Delta z", shape=(size.z,), positive=True)[k]
dt: sp.Symbol = sp.Symbol("\\Delta t", positive=True) # fixed timestep for second order central difference symmetry

dS: Vector3[sp.Indexed] = Vector3(dx, dy, dz) # S = spacing
dA: Vector3[sp.Indexed] = Vector3 ( # A = area of each grid cell along the plane normal to the axis
    dy*dz,
    dx*dz,
    dx*dy,
)
dV: sp.Indexed = dx*dy*dz

# index of the corner of the starting yee-grid cell is (i,j,k) = (0,0,0)
HALF: sp.Rational = sp.Rational(1,2) # 1/2
ijk: Vector3[sp.Idx] = Vector3(i, j, k)

# discrete time derivative taken between t=n and t=n-1
# discrete space derivative calculated between x=i+1/2 and x=i-1/2, across spacing dx[i], same for y and z
def get_discrete_differential_along_axis(expr: sp.Expr, axis: Axis | Literal["t"]) -> sp.Expr:
    # assumes expr is located at origin
    if axis == "t": # time axis
        return (expr - expr.subs(n, n-1))/dt
    else:
        index = ijk[axis]
        ds = dS[axis]
        return (expr.subs(index, index+HALF) - expr.subs(index, index-HALF)) / ds

def get_discrete_divergence(field: Vector3[sp.Expr]) -> sp.Expr:
    return sum(get_discrete_differential_along_axis(field[axis], axis) for axis in AXES)

def get_perpendicular_curl_axes(axis: Axis) -> Tuple[Axis, Axis]:
    # in correct order for discrete curl operator
    # first axis is the one that is in the correct clockwise direction from the origin coordinate axes
    # right hand thumb rule looking at same direction of normal
    if   axis == "x": return ("y", "z")
    elif axis == "y": return ("z", "x")
    elif axis == "z": return ("x", "y")
    raise Exception(f"Invalid axis provided: {axis}")

def get_discrete_curl_around_axis(field: Vector3[sp.Expr], axis: Axis) -> sp.Expr:
    # assumes field is located at origin
    # uses the finite volume edge form from Stoke's theorem for a cell's face
    # ∇xF ≈ 1/A ∲ F·dL
    axis_0, axis_1 = get_perpendicular_curl_axes(axis)

    field_0 = field[axis_0]
    field_1 = field[axis_1]

    index_0 = ijk[axis_0]
    index_1 = ijk[axis_1]
    # edge lengths are centered
    distance_0 = dS[axis_0]
    distance_1 = dS[axis_1]
    area = distance_0*distance_1

    # clockwise sum in same direction as normal using right hand thumb rule
    edge_integral = (
          field_0.subs(index_1, index_1-HALF)*distance_0
        + field_1.subs(index_0, index_0+HALF)*distance_1
        - field_0.subs(index_1, index_1+HALF)*distance_0
        - field_1.subs(index_0, index_0-HALF)*distance_1
    )
    curl = edge_integral/area
    return expand_and_cancel(curl)

def get_loop_sum_around_axis(field: Vector3[sp.Expr], axis: Axis) -> sp.Expr:
    axis_0, axis_1 = get_perpendicular_curl_axes(axis)

    field_0 = field[axis_0]
    field_1 = field[axis_1]

    index_0 = ijk[axis_0]
    index_1 = ijk[axis_1]

    # clockwise sum in same direction as normal using right hand thumb rule
    loop_sum = (
          field_0.subs(index_1, index_1-HALF)
        + field_1.subs(index_0, index_0+HALF)
        - field_0.subs(index_1, index_1+HALF)
        - field_1.subs(index_0, index_0-HALF)
    )
    return loop_sum

def get_discrete_curl(field: Vector3[sp.Expr]) -> Vector3[sp.Expr]:
    return Vector3.from_axes(lambda axis: get_discrete_curl_around_axis(field, axis))

def get_discrete_loop_sum(field: Vector3[sp.Expr]) -> Vector3[sp.Expr]:
    return Vector3.from_axes(lambda axis: get_loop_sum_around_axis(field, axis))

def stagger_indices_along_edges(field: Vector3[sp.Expr]) -> Vector3[sp.Expr]:
    return Vector3(
        field.x.subs(i, i+HALF),
        field.y.subs(j, j+HALF),
        field.z.subs(k, k+HALF),
    )

def stagger_indices_along_faces(field: Vector3[sp.Expr]) -> Vector3[sp.Expr]:
    return Vector3(
        field.x.subs({ j: j+HALF, k: k+HALF }),
        field.y.subs({ i: i+HALF, k: k+HALF }),
        field.z.subs({ i: i+HALF, j: j+HALF }),
    )
