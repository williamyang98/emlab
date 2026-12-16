"""Type stubs for the compiled `em_lab._native.via_2d`. Lengths are in metres."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, TypeAlias, overload

from .electrostatic_2d import (
    ContinuousScene2d,
    DiscreteScene2d,
    Mesher2d,
    MeshReport2d,
    Solution2d,
    TemResults2d,
)
from .pcb_stackup import PcbStackup
from .rf_math import DiffCoaxAnalytics

InductanceModel: TypeAlias = Literal[
    "howard_johnson", "grover", "goldfarb_pucel", "sapongin_prokopenko", "quasi_tem_vacuum"
]


class StitchingCage2d:
    """Ground vias around the signal via: `count` on a ring, or for a pair `count` on an arc around
    the outer side of each barrel."""

    def __new__(
        cls,
        count: int,
        cage_radius_m: float,
        rod_diameter_m: float,
        angle_offset_rad: float = 0.0,
    ) -> StitchingCage2d:
        """`cage_radius_m` is from the centre of a signal barrel to the centres of its ground vias.
        `angle_offset_rad` turns a single via's ring."""
    def replace(
        self,
        *,
        count: int = ...,
        cage_radius_m: float = ...,
        rod_diameter_m: float = ...,
        angle_offset_rad: float = ...,
    ) -> StitchingCage2d:
        """A copy with the given fields changed."""
    @property
    def count(self) -> int: ...
    @property
    def cage_radius_m(self) -> float: ...
    @property
    def rod_diameter_m(self) -> float: ...
    @property
    def angle_offset_rad(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class AntipadPlane2d:
    """A ground plane with a hole of `antipad_diameter_m` around each barrel."""

    def __new__(cls, antipad_diameter_m: float) -> AntipadPlane2d: ...
    @property
    def antipad_diameter_m(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class CoaxAnalytics:
    """Analytical parameters of a single via as a coaxial line."""

    @property
    def z0_ohms(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...
    def __eq__(self, other: object, /) -> bool: ...


class ViaTop2dConfig:
    """A slice across a via or differential via pair, in the plane of the board. Immutable, and
    always valid: an impossible geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        label: str = ...,
        barrel_diameter_m: float = ...,
        via_pitch_m: float | None = ...,
        ground_return: StitchingCage2d | AntipadPlane2d | None = ...,
        dielectric_er: float = ...,
        dielectric_material: str = ...,
        outer_margin_m: float = ...,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
    ) -> ViaTop2dConfig:
        """Fields left out are those of `single_ended_cage_50ohm_fr4()`.

        - `via_pitch_m` is the distance between the barrels of a differential pair (`None` for a
          single via).
        - `ground_return` can only be `None` for a pair.
        - `resolution_m` is the cell size around the barrels. Scale it with the geometry.
        """
    def replace(
        self,
        *,
        label: str = ...,
        barrel_diameter_m: float = ...,
        via_pitch_m: float | None = ...,
        ground_return: StitchingCage2d | AntipadPlane2d | None = ...,
        dielectric_er: float = ...,
        dielectric_material: str = ...,
        outer_margin_m: float = ...,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
    ) -> ViaTop2dConfig:
        """A copy with the given fields changed."""
    @staticmethod
    def single_ended_cage_50ohm_fr4() -> ViaTop2dConfig:
        """A single via in a ring of eight ground vias."""
    @staticmethod
    def single_ended_antipad_50ohm_fr4() -> ViaTop2dConfig:
        """A single via through a ground plane."""
    @staticmethod
    def diff_coax_cage_100ohm_fr4() -> ViaTop2dConfig:
        """A pair between two arcs of four ground vias."""
    @staticmethod
    def diff_unstitched_100ohm_fr4() -> ViaTop2dConfig:
        """A pair with no ground nearby."""
    @staticmethod
    def diff_antipad_100ohm_fr4() -> ViaTop2dConfig:
        """A pair through a ground plane."""
    @staticmethod
    def presets() -> list[ViaTop2dConfig]:
        """Every preset above."""
    @property
    def label(self) -> str: ...
    @property
    def barrel_diameter_m(self) -> float: ...
    @property
    def via_pitch_m(self) -> float | None:
        """Distance between the barrels of a pair, or `None` for a single via."""
    @property
    def ground_return(self) -> StitchingCage2d | AntipadPlane2d | None: ...
    @property
    def dielectric_er(self) -> float: ...
    @property
    def dielectric_material(self) -> str: ...
    @property
    def outer_margin_m(self) -> float: ...
    @property
    def resolution_m(self) -> float: ...
    @property
    def max_cell_m(self) -> float: ...
    @property
    def max_ratio(self) -> float: ...
    @property
    def is_differential(self) -> bool: ...
    def barrel_centres(self) -> list[tuple[float, float]]:
        """Centre of each signal barrel."""
    def stitching_rod_positions(self) -> list[tuple[float, float]]:
        """Centre of each ground via of a `StitchingCage2d`."""
    def analytics(self) -> CoaxAnalytics | DiffCoaxAnalytics | None:
        """The closed-form or boundary-element reference for this slice, or `None` for a pair
        through a ground plane, which has none."""
    def build(self) -> ContinuousScene2d:
        """The slice: net `gnd`, and `sig` or (for a pair) `sig_p` and `sig_n`."""
    def mesher(self) -> Mesher2d:
        """The mesher that `mesh` and `solve` use."""
    def mesh(self) -> tuple[ContinuousScene2d, DiscreteScene2d, MeshReport2d]: ...
    def __eq__(self, other: object, /) -> bool: ...


class ViaCopperSpec:
    """A via's pad and antipad on one copper layer."""

    @staticmethod
    def signal(pad_diameter_m: float) -> ViaCopperSpec:
        """The pad on a signal layer."""
    @staticmethod
    def plane(antipad_diameter_m: float, pad_diameter_m: float | None = None) -> ViaCopperSpec:
        """The hole in a plane layer, optionally with a pad inside it."""
    @property
    def pad_diameter_m(self) -> float | None: ...
    @property
    def antipad_diameter_m(self) -> float:
        """Ignored on a signal layer."""
    def __eq__(self, other: object, /) -> bool: ...


class ViaSide2dConfig:
    """A single via through a `PcbStackup`, revolved about its axis. Immutable, and always valid: an
    impossible geometry raises `ValueError` when it is made."""

    def __new__(
        cls,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        copper_specs: Sequence[ViaCopperSpec] = ...,
        barrel_diameter_m: float = ...,
        barrel_thickness_m: float = ...,
        barrel_fill_er: float = ...,
        board_radius_m: float = ...,
        air_vertical_m: float = ...,
        air_radial_m: float = ...,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        inductance_model: InductanceModel = ...,
    ) -> ViaSide2dConfig:
        """Fields left out are those of `standard_3layer_fr4()`.

        - `copper_specs` has one entry per copper layer of `stackup`, top to bottom, so change both
          together.
        - `barrel_thickness_m` is the copper plating, around a fill of permittivity
          `barrel_fill_er`.
        - `board_radius_m` is how far the planes and dielectrics reach.
        - `resolution_m` is the cell size around the via. Scale it with the geometry.
        """
    def replace(
        self,
        *,
        label: str = ...,
        stackup: PcbStackup = ...,
        copper_specs: Sequence[ViaCopperSpec] = ...,
        barrel_diameter_m: float = ...,
        barrel_thickness_m: float = ...,
        barrel_fill_er: float = ...,
        board_radius_m: float = ...,
        air_vertical_m: float = ...,
        air_radial_m: float = ...,
        resolution_m: float = ...,
        max_cell_m: float = ...,
        max_ratio: float = ...,
        inductance_model: InductanceModel = ...,
    ) -> ViaSide2dConfig:
        """A copy with the given fields changed."""
    @staticmethod
    def standard_3layer_fr4() -> ViaSide2dConfig:
        """Signal, ground, signal, with a 0.15 mm barrel."""
    @staticmethod
    def standard_4layer_fr4() -> ViaSide2dConfig:
        """Signal, two grounds, signal, with a 0.2 mm barrel."""
    @staticmethod
    def presets() -> list[ViaSide2dConfig]:
        """Every preset above."""
    @property
    def label(self) -> str: ...
    @property
    def stackup(self) -> PcbStackup: ...
    @property
    def copper_specs(self) -> list[ViaCopperSpec]:
        """One spec per copper layer of `stackup`, top to bottom."""
    @property
    def barrel_diameter_m(self) -> float: ...
    @property
    def barrel_thickness_m(self) -> float: ...
    @property
    def barrel_fill_er(self) -> float: ...
    @property
    def board_radius_m(self) -> float: ...
    @property
    def air_vertical_m(self) -> float: ...
    @property
    def air_radial_m(self) -> float: ...
    @property
    def resolution_m(self) -> float: ...
    @property
    def max_cell_m(self) -> float: ...
    @property
    def max_ratio(self) -> float: ...
    @property
    def inductance_model(self) -> InductanceModel: ...
    @property
    def barrel_height_m(self) -> float:
        """Length of the barrel, from the bottom of the lowest copper to the top of the highest."""
    def build(self) -> ContinuousScene2d:
        """The `(r, z)` section, with nets `gnd` and `via`. The bottom of the barrel is at
        `z = 0`."""
    def mesher(self) -> Mesher2d:
        """The mesher that `mesh` and `solve` use."""
    def mesh(self) -> tuple[ContinuousScene2d, DiscreteScene2d, MeshReport2d]: ...
    def __eq__(self, other: object, /) -> bool: ...


class ViaSide2dResults:
    """A solved `ViaSide2dConfig`: the via as one lumped capacitance and inductance."""

    @property
    def scene(self) -> ContinuousScene2d: ...
    @property
    def discrete(self) -> DiscreteScene2d: ...
    @property
    def mesh(self) -> MeshReport2d: ...
    @property
    def solution(self) -> Solution2d:
        """The potential with the via at 1 V."""
    @property
    def capacitance_f(self) -> float: ...
    @property
    def capacitance_vacuum_f(self) -> float:
        """The capacitance with every dielectric replaced by vacuum."""
    @property
    def inductance_h(self) -> float:
        """From the config's `inductance_model`, not from the field."""
    @property
    def z0_ohms(self) -> float:
        """`sqrt(L / C)`."""
    @property
    def propagation_delay_s(self) -> float:
        """`sqrt(L * C)`."""
    @property
    def resonant_freq_hz(self) -> float:
        """`1 / (2 pi sqrt(L * C))`."""
    @property
    def dc_resistance_ohms(self) -> float: ...
    @property
    def eps_eff(self) -> float: ...


@overload
def solve(
    config: ViaTop2dConfig,
    *,
    scene: ContinuousScene2d | None = None,
    mesher: Mesher2d | None = None,
) -> TemResults2d:
    """Meshes and solves a via's cross-section. Releases the GIL.

    Pass `scene` to solve your own version of `config.build()`, with shapes added or carved away.
    Connect added copper to one of its nets: another net would turn the via into a coupled one.
    `mesher` replaces `config.mesher()`, for example to refine around an added shape."""
@overload
def solve(
    config: ViaSide2dConfig,
    *,
    scene: ContinuousScene2d | None = None,
    mesher: Mesher2d | None = None,
) -> ViaSide2dResults:
    """Meshes and solves a via's cross-section. Releases the GIL.

    Pass `scene` to solve your own version of `config.build()`, with shapes added or carved away.
    The inductance and the DC resistance are still those of the barrel that `config` describes.
    `mesher` replaces `config.mesher()`, for example to refine around an added shape."""
