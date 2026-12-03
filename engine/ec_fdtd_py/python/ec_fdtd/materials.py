"""Ergonomic context manager for editing 3D NumPy material grids on a Simulation."""

from __future__ import annotations

from types import TracebackType
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    from ._ec_fdtd import Simulation


class MaterialEditor:
    """Context manager for safe in-place NumPy editing of `Simulation` material arrays.

    `Simulation.epsilon_r`, `sigma_k`, and `mu_r` return copies when accessed directly, so
    `sim.epsilon_r[...] = 4.4` silently mutates a temporary array. Use `sim.edit_materials()`
    instead:

        with sim.edit_materials(bake=True) as m:
            m.epsilon_r[sub_z, :, :] = 4.4
            m.sigma_k[trace_z, trace_y, :] = ec_fdtd.COPPER_SIGMA

    Only arrays touched inside the `with` block are copied from and written back to the
    simulation. If an exception is raised inside the block, no changes are committed.
    """

    def __init__(self, sim: Simulation, bake: bool = True) -> None:
        self._sim = sim
        self._bake = bake
        self._epsilon_r: NDArray[np.float32] | None = None
        self._sigma_k: NDArray[np.float32] | None = None
        self._mu_r: NDArray[np.float32] | None = None
        self._closed = False

    def __enter__(self) -> MaterialEditor:
        if self._closed:
            raise RuntimeError("MaterialEditor cannot be re-entered after closing")
        return self

    @property
    def epsilon_r(self) -> NDArray[np.float32]:
        if self._epsilon_r is None:
            self._epsilon_r = self._sim.epsilon_r
        return self._epsilon_r

    @epsilon_r.setter
    def epsilon_r(self, arr: ArrayLike) -> None:
        self._epsilon_r = np.asarray(arr, dtype=np.float32)

    @property
    def sigma_k(self) -> NDArray[np.float32]:
        if self._sigma_k is None:
            self._sigma_k = self._sim.sigma_k
        return self._sigma_k

    @sigma_k.setter
    def sigma_k(self, arr: ArrayLike) -> None:
        self._sigma_k = np.asarray(arr, dtype=np.float32)

    @property
    def mu_r(self) -> NDArray[np.float32]:
        if self._mu_r is None:
            self._mu_r = self._sim.mu_r
        return self._mu_r

    @mu_r.setter
    def mu_r(self, arr: ArrayLike) -> None:
        self._mu_r = np.asarray(arr, dtype=np.float32)

    def fill_box(
        self,
        offset: tuple[int, int, int],
        size: tuple[int, int, int],
        *,
        epsilon_r: float | None = None,
        sigma_k: float | None = None,
        mu_r: float | None = None,
    ) -> None:
        """Fill an axis-aligned box `(ox..ox+sx, oy..oy+sy, oz..oz+sz)` in `(x, y, z)` order."""
        ox, oy, oz = offset
        sx, sy, sz = size
        nx, ny, nz = self._sim.size
        if ox < 0 or oy < 0 or oz < 0 or sx < 0 or sy < 0 or sz < 0:
            raise ValueError("Box offset and size must be non-negative")
        if ox + sx > nx or oy + sy > ny or oz + sz > nz:
            raise ValueError(
                f"Material box ({ox}..{ox + sx}, {oy}..{oy + sy}, {oz}..{oz + sz}) "
                f"exceeds grid size ({nx}, {ny}, {nz})"
            )
        sl = (slice(oz, oz + sz), slice(oy, oy + sy), slice(ox, ox + sx))
        if epsilon_r is not None:
            self.epsilon_r[sl] = np.float32(epsilon_r)
        if sigma_k is not None:
            self.sigma_k[sl] = np.float32(sigma_k)
        if mu_r is not None:
            self.mu_r[sl] = np.float32(mu_r)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self._closed = True
        if exc_type is not None:
            return
        if self._epsilon_r is not None:
            self._sim.epsilon_r = self._epsilon_r
        if self._sigma_k is not None:
            self._sim.sigma_k = self._sigma_k
        if self._mu_r is not None:
            self._sim.mu_r = self._mu_r
        if self._bake:
            self._sim.bake_materials()
