# 3D Solver

Known problems of the 3D solver itself, `ec_fdtd_3d`.

## Speed

- **A simulation can suddenly run at half speed after others on the same GPU connection.** The results stay the same. The
  voltage and current updates take up to twice as long, usually until the program opens a new connection (`GpuContext`). The cause
  is unknown, and finding it isn't urgent.
  - **When it starts:** it can be in the middle of a run. In one trace, `coax_via/cells_100um` ran at normal speed for 82 % of its
    steps, and then each voltage pass went from 174 to 363 µs at once. Every later simulation is slow from its first step.
  - **It can also be short:** in a few runs, after only one other scene or with another workgroup size for each scene, the via was
    slow for 500 to 1000 steps and then recovered by itself. We never saw that in the sequence below.
  - **How to see it:** run these six scenes in one go. Alone, `coax_via/cells_50um` takes about 920 µs per step. As the last of
    the six, it takes 1150 to 1750 µs in most runs, but not in all.

    ```bash
    cargo run --release -p bench_scenarios -- --reps 1 -s microstrip/fr4_50ohm phased_array/planar_broadside \
      antenna/patch_10ghz antenna/slot_10ghz coax_via/cells_100um coax_via/cells_50um
    ```

  - **Who it can affect:** a small program without the benchmark's own code has it too. The app runs all its simulations on one
    connection, and so does a Python script that passes the same `GpuContext` to each. We haven't seen it in either, but haven't
    looked.
  - **What doesn't help:** waiting for the GPU to finish, a pause of 3 s, or a new simulation with new buffers and newly created
    pipelines.
  - **What helps:** a new connection, in 14 of 14 runs. The same shader with another workgroup size also runs at full speed on the
    slow connection, and the original size is slow again right after.
  - **What we think:** the graphics driver swaps the compiled shader for a slower version, and gives that to every later pipeline
    with the same shader. We can't see inside the driver to check. All of this is with Vulkan on an RTX 5060 Ti with driver 621.47.
  - **Another hint:** the first run of a program under a new file name is the fastest. With `coax_via/cells_50um`, the current
    pass takes about 405 µs in the first run and 437 µs from the third on, with the same results. The driver keeps compiled
    shaders on the disk for each program, so the later runs may get theirs from there. The slot and phased array antennas don't
    have this.
  - **What to try next:** DirectX 12, another driver version, and another graphics card.
  - **Where:** `Engine::new` in `ec_fdtd_3d/src/runner.rs` creates the pipelines, once for each simulation.
  - **Done when** the last of the six scenes is as fast as alone in ten runs, or the driver is shown to be the cause and we have a
    workaround.
