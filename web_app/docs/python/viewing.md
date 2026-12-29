# Viewing and profiling

[`em_lab.ui`](./api/ui.md) draws a running simulation, in a window or to an image. It has to be imported
by name, as a build without its `ui` feature does not have it.

The examples on this page use one of the ready-made lines:

```python
from em_lab import gpu
from em_lab.line_design import LineConfig
from em_lab.transmission_line_3d import TransmissionLineSimulation

line = LineConfig.microstrip_50ohm_fr4()
run = TransmissionLineSimulation(gpu.GpuContext().stream(), line)
sim = run.simulation
```

## In a window

`run_visualiser` opens the workbench on a simulation and blocks until you close it. The window has the
play, step and reset buttons, and calls your function to advance:

```python no-run
from em_lab import ui

ui.run_visualiser(
    sim,
    on_step=lambda sim, steps: run.step(steps),
    geometry=(run.scene, run.discrete, run.mesh),
)
```

`geometry` is optional. It adds the shapes, the mesh and the inspector.

If your own loop should stay in charge, make a [`Window`](./api/ui.md#window) and call `poll` regularly.
It returns `False` once the window is closed:

```python no-run
with ui.Window(sim, title="Microstrip") as window:
    while window.poll(sim):
        run.step(16)
```

Windows must be used from the main thread.

## To an image

Renderers also work without a window, for reports and videos. Drawing happens on the GPU, and the
image comes back as a `(height, width, 4)` array:

```python
from em_lab import ui

run.step(400)
target = ui.RenderTarget(sim.context(), width=640, height=360)
camera = ui.Camera3D.fit_to_grid(sim.size)

target.clear(sim.stream())
ui.render(sim, ui.VolumeRenderer(camera=camera, quantity="voltage", axis="z"), target)
ui.render(sim, ui.OverlayRenderer(camera=camera, labels=False), target)
image = target.read_to_cpu(sim.stream()).wait()
print(image.shape, image.dtype)
# (360, 640, 4) uint8
```

Each `render` draws over the one before, so clear the target between frames.
`examples/demo_headless_video.py` turns this into a video.

## From a plot of the app

Every plot of the desktop and web app has a button in its lower left corner. **Copy JSON** there copies all that the plot
shows. Save it to a file, and read it with any Python:

```python no-run
import json

import numpy as np

plot = json.load(open("tdr.json", "rb"))
x, y = (np.array(plot["curves"][0][axis], float) for axis in "xy")
core = next(s for s in plot["sections"] if s["name"] == "Via core")
print(f"{core['min']:.1f} to {core['max']:.1f} ohm")
```

`plot["context"]` says what was solved, and how. The target and other helper lines are in `plot["lines"]`, and shaded areas in
`plot["bands"]`. Each curve has its own `x` values, so interpolate one before you subtract two: `np.interp(x, x2, y2)`.

## Finding out where the time goes

[`em_lab.profiler`](./api/profiler.md) times the GPU passes and the solver's CPU work, along with any
part of your code you name:

```python
from em_lab import profiler

run.reset()
with profiler.record("line") as recording:
    with profiler.scope("stepping"):
        run.step(500)

profile = recording.profile
print(any(stats.name == "stepping" for stats in profile.cpu))
# True
```

`print(profile)` shows everything as tables. `profile.gpu_usage` says how busy the GPU was and why it
was idle: a large `sync_stall_ns` means that your code waited for results too often.
`profile.write_chrome_trace("trace.json")` saves a timeline to open in
[Perfetto](https://ui.perfetto.dev).

`profiler.memory()` lists the CPU and GPU memory the solvers hold, by the part of the code that allocated
it. Compare two to see what a run leaves behind:

```python
before = profiler.memory()
run.step(500)
after = profiler.memory()
print(after.cpu_bytes > 0, all(change.change != 0 for change in after.changes_since(before)))
# True True
```

Build with `--release` before you measure anything.
