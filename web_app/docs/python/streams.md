# Streams and async

The GPU works through a queue while Python carries on. If you have used CUDA streams, the model will be
familiar.

```python
import numpy as np
from em_lab import gpu
from em_lab.ec_fdtd_3d import DiscreteScene, FieldStreamer, ProbeSpec, stream_frames_async

context = gpu.GpuContext()
stream = context.stream()
sim = DiscreteScene(size=(64, 64, 32), cell_spacing=(1e-3, 1e-3, 1e-3), pml=6).bake_simulation(stream)
source = sim.add_source((32, 32, 16), direction="z")
```

- A [`GpuContext`](./api/gpu.md#gpucontext) is the GPU. Make one and share it. It uses Vulkan or Metal, and looks for a DirectX 12 or OpenGL GPU only if they have none.
- A [`GpuStream`](./api/gpu.md#gpustream) is an ordered queue on it. Everything put on one stream
  happens in the order you wrote it, so you never synchronise steps, writes and reads yourself.
- A [`Simulation`](./api/ec_fdtd_3d.md#simulation) puts its work on the stream it was baked on.
  `bake_simulation()` without arguments makes a context and stream of its own.

## Calls that queue, and calls that wait

`step`, `update_source`, `sample_probes` and `read_data` only queue work. This returns long before the
GPU has finished:

```python
for step in range(200):
    sim.update_source(source, float(np.sin(0.2 * step)))
    sim.step()
event = stream.flush_with_event()
```

Anything that gives you data back returns a handle first, and you choose how to wait for it:

| | |
| --- | --- |
| `handle.wait()` | Block until it is ready |
| `await handle` | Let other `asyncio` tasks run meanwhile |
| `handle.try_take()` | Take it if it is ready, or get `None` |
| `handle.on_ready(callback)` | Be called from another thread when it is ready |

```python
event.wait()
vz = sim.read_data(field="Vz", axis="z", index=16).wait()
print(vz.shape)
# (64, 64)
```

Waiting on a handle submits whatever it depends on, so it cannot deadlock. `flush()` is only needed to
start the GPU early, and `sync()` to wait for everything.

## Read less, and read later

Waiting inside the loop makes the GPU idle while Python catches up. To keep it busy:

- **Sample with probes instead of reading fields.** A probe reduces a region to one number on the GPU,
  and sends 64 samples at a time.
- **Read after the loop,** or use a `FieldStreamer`, below.
- **Update several sources with one `update_sources` call.**

```python
probe = sim.add_probe(ProbeSpec.point("vz", "vz", (40, 32, 16)))
for step in range(200):
    sim.update_source(source, float(np.sin(0.2 * step)))
    sim.step()
    sim.sample_probe(probe)

sim.flush_probe(probe)  # send the last, partly filled batch too
times, values = probe.wait_history()
print(len(values))
# 200
```

Without `flush_probe`, `wait_history` returns only the full batches: 192 samples here.

## Streaming fields while it runs

A [`FieldStreamer`](./api/ec_fdtd_3d.md#fieldstreamer) copies slices or volumes out of a running
simulation. It keeps a fixed number of frames in flight, and `overflow` decides what gives way when
your code is slower than the GPU:

| `overflow` | When the buffer is full |
| --- | --- |
| `"drop_oldest"` | Drop the oldest frame: for a live view |
| `"drop_newest"` | Skip the new frame |
| `"block"` | Wait: for recording every frame |

With `asyncio`, one task steps the simulation and another handles the frames:

```python
import asyncio

async def record() -> list[float]:
    streamer = FieldStreamer(sim, max_in_flight=8, overflow="block")
    streamer.add_slice("board", "Vz", axis="z", index=16)

    async def produce() -> None:
        for frame in range(20):
            for _ in range(5):
                sim.step()
            streamer.capture()
            sim.flush()
            await asyncio.sleep(0)  # let the consumer run
        streamer.finish()

    async def consume() -> list[float]:
        return [float(np.abs(f["board"]).max()) async for f in stream_frames_async(streamer)]

    _, peaks = await asyncio.gather(produce(), consume())
    return peaks

print(len(asyncio.run(record())))
# 20
```

## Threads

Calls that take long release Python's global lock, so other threads keep running. The simplest way to
run a whole design without blocking an `asyncio` program is a thread:

```python
from em_lab.transmission_line_3d import TransmissionLineConfig, TransmissionLineSimulation

async def main() -> None:
    line = TransmissionLineConfig(width_m=1.5e-3, resolution_m=0.4e-3)
    run = TransmissionLineSimulation(context.stream(), line)
    results = await asyncio.to_thread(run.run)
    print(results.complete)

asyncio.run(main())
# True
```

A simulation can move between threads, but only one may use it at a time: while a call on it runs,
another thread that touches it gets a `RuntimeError`. Give each simulation that runs at the same time
its own stream.

Ctrl-C works during the long calls of the design modules.
