"""Antennas made of traces on a board, simulated in 3D: patches, inverted-Fs, slots, and your own.

`simulate(GpuContext(), InvertedFConfig.bluetooth())` is the whole pipeline, from a config to S11, gain and
efficiency, and `tune` finds the length for a frequency. To stream the fields of a run or show it in a window,
make an `AntennaSimulation`: it exposes the live `em_lab.ec_fdtd_3d.Simulation`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from ._native.antenna_3d import (
    FAR_FIELD_LABEL,
    PORT_LABEL,
    SOURCE_LABEL,
    AntennaFarField,
    AntennaPower,
    AntennaResults,
    AntennaRunSettings,
    AntennaSimulation,
    InvertedFConfig,
    MeanderedArm,
    PatchConfig,
    Resonance,
    SlotConfig,
    SlotMicrostrip,
    StraightArm,
    simulate,
    tune,
)

if TYPE_CHECKING:
    from .ec_fdtd_3d import ContinuousScene, Mesher


class AntennaDesign(Protocol):
    """What `simulate` needs of an antenna. `PatchConfig`, `InvertedFConfig` and `SlotConfig` have it, and any class
    of your own can: it doesn't have to inherit from this one."""

    def build(self) -> ContinuousScene:
        """The antenna in metres, with these labels:

        - `PORT_LABEL`: the port that feeds the antenna, from `ContinuousScene.add_port`. S11 is measured at it. It can
          also be a plane on a line, from `add_line_port`. Then the port with the source is `SOURCE_LABEL`.
        - `FAR_FIELD_LABEL`: the far-field box around the antenna, from `add_far_field`. Its frequencies should lie
          around the resonance."""

    def mesher(self) -> Mesher:
        """A mesher with an absorbing layer on all sides, for the highest frequency of `run_settings`."""

    def run_settings(self) -> AntennaRunSettings:
        """What a run has to know about the antenna, besides its scene."""


__all__ = [
    "FAR_FIELD_LABEL",
    "PORT_LABEL",
    "SOURCE_LABEL",
    "AntennaDesign",
    "AntennaFarField",
    "AntennaPower",
    "AntennaResults",
    "AntennaRunSettings",
    "AntennaSimulation",
    "InvertedFConfig",
    "MeanderedArm",
    "PatchConfig",
    "Resonance",
    "SlotConfig",
    "SlotMicrostrip",
    "StraightArm",
    "simulate",
    "tune",
]
