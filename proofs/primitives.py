from __future__ import annotations
import sympy as sp
import typing
from typing import Callable, Literal, TypeAlias, TypedDict, Protocol, Self
from collections.abc import Iterator, Mapping
from dataclasses import dataclass

# axes
type Axis = Literal["x", "y", "z"]
AXES: tuple[Axis, ...] = typing.get_args(Axis.__value__)

def get_perpendicular_axes(axis: Axis) -> tuple[Axis, Axis]:
    if   axis == "x": return ("y", "z")
    elif axis == "y": return ("z", "x")
    elif axis == "z": return ("x", "y")
    raise Exception(f"Invalid axis provided: {axis}")

class HasAdd[T,U](Protocol):
    def __add__(self, other: T, /) -> U: ...

class HasSub[T,U](Protocol):
    def __sub__(self, other: T, /) -> U: ...

class HasMul[T,U](Protocol):
    def __mul__(self, other: T, /) -> U: ...

class HasTrueDiv[T,U](Protocol):
    def __truediv__(self, other: T, /) -> U: ...

# something that has x,y,z components
@dataclass(slots=True)
class Vector3[T](Mapping[Axis, T]):
    x: T
    y: T
    z: T

    def __getitem__(self, key: Axis) -> T:
        if key not in AXES:
            raise KeyError(key)
        value: T = getattr(self, key)
        return value

    def __setitem__(self, key: Axis, value: T) -> None:
        if key not in AXES:
            raise KeyError(key)
        setattr(self, key, value)

    def __iter__(self) -> Iterator[Axis]:
        return iter(AXES)

    def __len__(self) -> int:
        return 3

    def __repr__(self) -> str:
        return f"Vector3(x={repr(self.x)},y={repr(self.y)},z={repr(self.z)})"

    def __str__(self) -> str:
        return f"Vector3(x={str(self.x)},y={str(self.y)},z={str(self.z)})"
    
    def __add__[U,V](self: Vector3[HasAdd[U,V]], other: Vector3[U]) -> Vector3[V]:
        return Vector3(
            self.x + other.x,
            self.y + other.y,
            self.z + other.z,
        )

    def __sub__[U,V](self: Vector3[HasSub[U,V]], other: Vector3[U]) -> Vector3[V]:
        return Vector3(
            self.x - other.x,
            self.y - other.y,
            self.z - other.z,
        )

    def __mul__[U,V](self: Vector3[HasMul[U,V]], other: Vector3[U]) -> Vector3[V]:
        return Vector3(
            self.x * other.x,
            self.y * other.y,
            self.z * other.z,
        )

    def __truediv__[U,V](self: Vector3[HasTrueDiv[U,V]], other: Vector3[U]) -> Vector3[V]:
        return Vector3(
            self.x / other.x,
            self.y / other.y,
            self.z / other.z,
        )
    
    def map[U](self, callback: Callable[[Axis,T],U]) -> Vector3[U]:
        return Vector3(
            callback("x", self.x),
            callback("y", self.y),
            callback("z", self.z),
        )
    
    @staticmethod
    def from_axes(callback: Callable[[Axis],T]) -> Vector3[T]:
        return Vector3(
            callback("x"),
            callback("y"),
            callback("z"),
        )
    
    @staticmethod
    def from_matrix(matrix: sp.Matrix) -> Vector3[T]:
        assert sp.shape(matrix) == (3,1)
        return Vector3(matrix[0], matrix[1], matrix[2])
    
    def into_matrix(self) -> sp.Matrix:
        return sp.Matrix([
            [self.x],
            [self.y],
            [self.z],
        ])