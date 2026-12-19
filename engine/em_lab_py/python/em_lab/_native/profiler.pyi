"""Type stubs for the compiled `em_lab._native.profiler`."""

from __future__ import annotations

from os import PathLike
from types import TracebackType
from typing import Literal


class ProfileSession:
    """RAII profiler session guard; use via `with em_lab.profiler.session("run"):`."""

    @property
    def name(self) -> str: ...
    @property
    def active(self) -> bool: ...
    def stop(self) -> None:
        """Ends the profiler session immediately. Idempotent."""
    def close(self) -> None:
        """Alias for `stop`."""
    def __enter__(self) -> ProfileSession: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


class ProfileScope:
    """A named CPU scope around Python code, recorded from `__enter__` to `__exit__`."""

    @property
    def name(self) -> str: ...
    def __enter__(self) -> ProfileScope: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


class ScopeStats:
    """Statistics of every occurrence of one scope or GPU pass, in nanoseconds."""

    @property
    def stream(self) -> str:
        """The `GpuStream` a GPU pass ran on; `""` for CPU scopes."""
    @property
    def name(self) -> str: ...
    @property
    def count(self) -> int: ...
    @property
    def total_ns(self) -> float: ...
    @property
    def mean_ns(self) -> float: ...
    @property
    def p50_ns(self) -> float: ...
    @property
    def p95_ns(self) -> float: ...
    @property
    def max_ns(self) -> float: ...


class GpuUsage:
    """How one GPU spent a recording, from its first work to its last, in nanoseconds."""

    @property
    def device(self) -> int: ...
    @property
    def measured_ns(self) -> float:
        """First work starting to last work ending: `busy_ns` plus the three idle times."""
    @property
    def busy_ns(self) -> float: ...
    @property
    def busy_fraction(self) -> float:
        """`busy_ns / measured_ns`."""
    @property
    def pass_ns(self) -> float:
        """The part of `busy_ns` inside timed passes; the rest is barriers, copies and other overhead."""
    @property
    def sync_stall_ns(self) -> float:
        """Idle because the CPU was waiting for a result instead of submitting more work."""
    @property
    def queued_ns(self) -> float:
        """Idle although the next submission was already queued."""
    @property
    def starved_ns(self) -> float:
        """Idle with nothing submitted and nothing waiting."""


class Profile:
    """A finished recording. `print(profile)` shows it as tables."""

    @property
    def name(self) -> str: ...
    @property
    def duration_ns(self) -> int:
        """How long the recording was open."""
    @property
    def cpu(self) -> list[ScopeStats]:
        """CPU scopes by total time, largest first. Nested scopes include their children."""
    @property
    def gpu(self) -> list[ScopeStats]:
        """GPU passes by total time, largest first. Empty on adapters without timestamp queries."""
    @property
    def gpu_usage(self) -> list[GpuUsage]:
        """How busy each GPU device was, and why it was idle."""
    @property
    def dropped(self) -> int:
        """Scopes, passes and submissions that were lost, so the numbers above leave them out."""
    def write_chrome_trace(self, path: str | PathLike[str]) -> None:
        """Writes a Chrome trace (JSON) to open in https://ui.perfetto.dev or `chrome://tracing`."""


class MemoryUsage:
    """What one scope holds on the CPU, or one line of code on the GPU."""

    @property
    def kind(self) -> Literal["cpu", "gpu"]: ...
    @property
    def scope(self) -> str:
        """The scopes open when it was allocated, outermost first, as `"outer > inner"`.

        `"unscoped"` for CPU memory outside every scope, `""` for GPU memory of other libraries."""
    @property
    def label(self) -> str:
        """The label of the largest GPU allocation; `""` for a CPU scope, the function for a CPU line."""
    @property
    def location(self) -> str | None:
        """`file:line` in the Rust code: where GPU memory was allocated, or where a CPU scope was opened."""
    @property
    def bytes(self) -> int:
        """Bytes in use. Scopes inside this one are not included: they have rows of their own."""
    @property
    def allocations(self) -> int: ...
    @property
    def peak_bytes(self) -> int | None:
        """The most bytes in use since the start or `reset_memory_peaks`. `None` on the GPU and for lines."""
    @property
    def stack(self) -> str | None:
        """The Rust functions that led to the largest allocation, one per line. Only for CPU lines."""


class MemoryChange:
    """How one row differs between two `Memory` snapshots."""

    @property
    def usage(self) -> MemoryUsage:
        """The later row, or the earlier one with nothing in use if it is gone."""
    @property
    def bytes_before(self) -> int: ...
    @property
    def change(self) -> int:
        """Bytes gained, negative if it shrank."""


class Memory:
    """The solvers' CPU and GPU memory at one moment, from `memory`. `print(memory)` shows it as a table.

    Python's own objects are not included, nor are NumPy arrays."""

    @property
    def cpu_bytes(self) -> int: ...
    @property
    def cpu_peak_bytes(self) -> int:
        """The most CPU memory in use at once since the start or `reset_memory_peaks`."""
    @property
    def gpu_bytes(self) -> int | None:
        """Bytes in live buffers and textures. `None` without a `GpuContext`, or if its driver can't list them."""
    @property
    def gpu_reserved_bytes(self) -> int | None:
        """What is held from the driver: `gpu_bytes` and room kept for later allocations."""
    @property
    def rows(self) -> list[MemoryUsage]:
        """Who holds it, largest first."""
    def by_line(self) -> Memory:
        """The same with CPU memory by line of Rust code instead of by scope, after `capture_memory_lines`.

        Memory that was not captured is one row labelled `"not captured"`."""
    def changes_since(self, before: Memory) -> list[MemoryChange]:
        """What grew or shrank since `before`, largest change first."""


class Recording:
    """A recording in progress, from `record`. Stops when its `with` block ends."""

    @property
    def name(self) -> str: ...
    @property
    def active(self) -> bool: ...
    @property
    def profile(self) -> Profile:
        """What was recorded, once stopped."""
    def stop(self) -> Profile:
        """Stops recording, waits for the GPU to finish what was submitted, and returns the profile.

        Later calls return the same one."""
    def __enter__(self) -> Recording: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...


def session(name: str = "python") -> ProfileSession:
    """Marks a named run in a `Window`'s profiler tab or a recording's Chrome trace.

    To record without a window, use `record`."""


def scope(name: str) -> ProfileScope:
    """Times a `with` block as a CPU scope of the current thread. Nearly free while nothing records.

    Use fixed names: every distinct one is kept for the life of the process."""


def record(name: str = "python") -> Recording:
    """Starts recording CPU scopes and GPU passes, until `.stop()` or the end of its `with` block.

    Only one recording can be open at a time. Don't record while a `Window` is open: its profiler
    tab takes the records it sees first, so each would hold only part of the run."""


def memory() -> Memory:
    """Lists the memory the solvers hold now, on the CPU and on the GPU of every live `GpuContext`.

    Compare two with `changes_since` to find what a run leaves behind. GPU memory is freed a moment
    after its last use, once the device is polled: call `GpuContext.poll` first."""


def capture_memory_lines(on: bool = True) -> None:
    """Starts or stops capturing which lines of Rust code allocate CPU memory, for `Memory.by_line`.

    Only what is allocated while this is on is captured: all of the large blocks and a sample of the
    small ones, from which the rest is estimated. Line numbers need a debug build, or
    `maturin develop --profile profiling`; a release build has function names at best."""


def reset_memory_peaks() -> None:
    """Restarts every CPU peak from what is allocated now, for example before a run to measure."""
