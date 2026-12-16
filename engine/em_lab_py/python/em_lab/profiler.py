"""Named sessions in the process-wide CPU/GPU profiler."""

from ._native.profiler import ProfileSession, session

__all__ = ["ProfileSession", "session"]
