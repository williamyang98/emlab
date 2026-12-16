"""Type stubs for the compiled `em_lab._native.profiler`."""

from __future__ import annotations

from types import TracebackType


class ProfileSession:
    """RAII profiler session guard; use via `with em_lab.profiler.session("run"):`."""

    @property
    def name(self) -> str: ...
    @property
    def active(self) -> bool: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> ProfileSession: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


def session(name: str = "python") -> ProfileSession: ...
