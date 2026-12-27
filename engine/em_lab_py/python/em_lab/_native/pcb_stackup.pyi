"""Type stubs for the compiled `em_lab._native.pcb_stackup`. Lengths are in metres."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

COPPER_CONDUCTIVITY_S_M: float
"""Conductivity of annealed copper."""
COPPER_OZ_M: float
"""Thickness of 1 oz copper, 35 um."""
DIELECTRIC_EPSILON_R: dict[str, float]
"""Relative permittivity of common board materials by name, such as `'FR-4'` and `'RO4350B'`."""
DIELECTRIC_LOSS_TANGENT: dict[str, float]
"""Their loss tangents at about 10 GHz. Those of FR-4 and solder mask are typical, as makers differ a lot."""


class StackupLayer:
    """One layer of a `PcbStackup`: a copper signal or plane layer, or a dielectric."""

    @staticmethod
    def signal(name: str, thickness_m: float, conductivity_s_m: float = ...) -> StackupLayer:
        """Copper carrying traces. A `thickness_m` of 0 is an ideal sheet."""
    @staticmethod
    def plane(name: str, thickness_m: float, conductivity_s_m: float = ...) -> StackupLayer:
        """A solid reference plane."""
    @staticmethod
    def poured_signal(name: str, thickness_m: float, conductivity_s_m: float = ...) -> StackupLayer:
        """Copper carrying traces with ground poured round them: ground for the layers beside it too."""
    @staticmethod
    def dielectric(
        name: str,
        thickness_m: float,
        epsilon_r: float,
        material: str | None = None,
        solder_mask: bool = False,
        loss_tangent: float | None = None,
    ) -> StackupLayer:
        """A dielectric of `material` (by default, `name`). A solder mask can only be the top or
        bottom layer, and is draped over the copper next to it. `loss_tangent` is the one at
        10 GHz. Only vias use it, in 2.5D and 3D."""
    @property
    def kind(self) -> Literal["signal", "poured_signal", "plane", "dielectric", "solder_mask"]:
        """`'signal'`, `'poured_signal'`, `'plane'`, `'dielectric'` or `'solder_mask'`."""
    @property
    def name(self) -> str: ...
    @property
    def thickness_m(self) -> float: ...
    @property
    def is_copper(self) -> bool: ...
    @property
    def conductivity_s_m(self) -> float | None:
        """`None` for a dielectric."""
    @property
    def epsilon_r(self) -> float | None:
        """`None` for copper."""
    @property
    def loss_tangent(self) -> float | None:
        """`None` for copper, and if it isn't known."""
    @property
    def material(self) -> str | None:
        """`None` for copper."""
    def replace(
        self,
        *,
        name: str = ...,
        thickness_m: float = ...,
        conductivity_s_m: float = ...,
        material: str = ...,
        epsilon_r: float = ...,
        loss_tangent: float | None = ...,
    ) -> StackupLayer:
        """A copy with the given fields changed. The kind of layer stays, so `conductivity_s_m` is only for
        copper, and `material`, `epsilon_r` and `loss_tangent` only for a dielectric."""
    def __eq__(self, other: object, /) -> bool: ...


class DielectricSummary:
    """The dielectric between two copper layers, as one slab."""

    @property
    def total_thickness_m(self) -> float: ...
    @property
    def effective_er(self) -> float:
        """Permittivity of the layers in series: `sum(h) / sum(h / er)`."""
    @property
    def max_er(self) -> float: ...
    @property
    def layer_count(self) -> int: ...
    @property
    def is_homogeneous(self) -> bool: ...
    def __eq__(self, other: object, /) -> bool: ...


class PcbStackup:
    """A board's layers from top (index 0) to bottom. Immutable, and always valid: an impossible
    stackup raises `ValueError` when it is made. Copper layers need a dielectric between them."""

    def __new__(cls, layers: Sequence[StackupLayer]) -> PcbStackup: ...
    @staticmethod
    def microstrip_2layer(
        substrate_height_m: float,
        epsilon_r: float,
        copper_thickness_m: float,
        coverlay: tuple[float, float] | None = None,
    ) -> PcbStackup:
        """Signal, substrate, ground. `coverlay = (thickness_m, epsilon_r)` adds a solder mask."""
    @staticmethod
    def stripline_3layer(
        height_below_m: float,
        er_below: float,
        height_above_m: float,
        er_above: float,
        copper_thickness_m: float,
    ) -> PcbStackup:
        """Ground, dielectric, signal, dielectric, ground."""
    @staticmethod
    def standard_4layer(
        prepreg_height_m: float,
        prepreg_er: float,
        core_height_m: float,
        core_er: float,
        copper_thickness_m: float,
    ) -> PcbStackup:
        """Signal, prepreg, ground, core, ground, prepreg, signal."""
    @staticmethod
    def standard_6layer(copper_thickness_m: float) -> PcbStackup:
        """Copper layers signal, ground, signal, ground, signal, ground, on FR-4."""
    @property
    def layers(self) -> tuple[StackupLayer, ...]:
        """The layers, top to bottom."""
    def __len__(self) -> int: ...
    def replace_layer(
        self,
        index: int,
        *,
        name: str = ...,
        thickness_m: float = ...,
        conductivity_s_m: float = ...,
        material: str = ...,
        epsilon_r: float = ...,
        loss_tangent: float | None = ...,
    ) -> PcbStackup:
        """A copy with fields of layer `index` changed, as by `StackupLayer.replace`."""
    def with_copper_thickness(self, thickness_m: float) -> PcbStackup:
        """A copy with every copper layer `thickness_m` thick."""
    @property
    def total_thickness_m(self) -> float: ...
    @property
    def max_epsilon_r(self) -> float: ...
    def z_spans_from_bottom(self) -> list[tuple[float, float]]:
        """`(bottom, top)` height of each layer above the bottom of the board, in `layers` order."""
    def signal_layer_indices(self) -> list[int]: ...
    def plane_layer_indices(self) -> list[int]: ...
    def broadside_layers(self) -> tuple[int, int]:
        """The upper and lower of exactly two signal layers with no plane between them, as
        broadside traces need. Raises `ValueError` for any other stackup."""
    def nearest_plane_above(self, index: int) -> int | None: ...
    def nearest_plane_below(self, index: int) -> int | None: ...
    def dielectric_between(self, top: int, bottom: int) -> DielectricSummary | None:
        """The dielectric between layers `top` and `bottom`, or `None` if there is none."""
    def coverlay_above(self, index: int) -> DielectricSummary | None:
        """The dielectric covering signal layer `index`, or `None` if it is bare or under a
        plane."""
    def __eq__(self, other: object, /) -> bool: ...
