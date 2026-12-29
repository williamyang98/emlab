# Fast Shaders

What makes our WebGPU code fast, as rules for the next shader. The examples are mostly from the 3D solver, as it runs the same
few shaders tens of thousands of times. [What it gave us](#what-it-gave-us) has the measurements.

## In short

1. **[Measure first.](#measure-first)** The shader may not be what is slow.
2. **[Do less for each cell.](#do-less-for-each-cell)** Work out before the run what doesn't change during it.
3. **[Leave out what a scene doesn't need.](#leave-out-what-a-scene-doesn-t-need)** Choose the shader and its buffers when the scene is set up.
4. **[Read less memory.](#read-less-memory)** Keep together what is read together, and don't read what isn't used.
5. **[Use few passes.](#use-few-passes)** The GPU waits between them.
6. **[Keep the CPU out of the loop.](#keep-the-cpu-out-of-the-loop)** Queue many steps at once, and never wait for an answer before queueing more.

## Measure first

`bench_scenarios` [says what limits a run](./benchmark#bottlenecks), and each answer needs something else:

| It says | So |
| --- | --- |
| GPU | Make the shaders do or read less |
| pass gaps | Use fewer passes |
| submit | Queue more in one go, or upload less |
| sync stalls | Don't wait for results |

- **Measure a small and a large scene.** Small ones are limited by the CPU and the gaps between passes, and large ones by
  memory. The same change made one scene 34 % faster and others not at all.
- **Repeat, and alternate old and new.** Single runs of the same code differ by a few percent, and sometimes by 10 %.
- **Time a large scene by itself.** After other scenes in the same run, it can take up to twice as long, because of
  [a slowdown we can't explain yet](../todo/solver_3d#speed).
- **Compare first runs with first runs.** The first run of a program under a new file name can be up to 10 % faster than its later
  runs, and two versions can switch at different times. So copy each version to a new name, run it a few times, and compare the
  first runs with each other and the last ones with each other. We think it is
  [the driver's store of compiled shaders](../todo/solver_3d#speed).
- **Write the numbers into the commit message.** The commits in the table below had none, so we had to build and time them again.

## Do less for each cell

**Bake what stays the same.** Each step needs a few numbers per edge that follow from its materials and size. A shader works
them out once, before the run. Then a step is a few additions and multiplications, whatever the materials are. The buffers that
only the bake needs are freed after it, the materials too. If the viewer shows one of those, `CellValues::on_gpu` uploads it again.

**Merge what is alike.** Copper is given to the GPU as boxes instead of cells. For one via that is 357 entries instead of 13,782.

**Take fewer steps.** This isn't about shaders, but it often gives more than they do. The
[longest stable time step](../derivations/3d_ec_fdtd#time-step) saved 39 % of the time of all 3D scenarios.

## Leave out what a scene doesn't need

Most scenes don't use every feature. There are three ways not to pay for those, from best to worst:

| How | When it fits | Example |
| --- | --- | --- |
| **Don't record the pass**, or make its buffers | The feature is a step of its own | Copper with loss, coils, sources |
| **Another version of the shader** | It changes the main update, for many cells | Dielectrics with loss |
| **An `if` in the shader** | It depends on the cell | The absorbing boundary, and air beside a dielectric with loss |

- **Decide once, when the scene is set up**, from the data itself: is any loss tangent above zero? In the code, the feature is an
  `Option`, such as `Grid::loss`. `None` means no buffers, no pass and the plain shader.
- **WGSL has no `#ifdef`.** We add one of two short files to the end of the shader, `update_edge_with_loss.wgsl` or
  `update_edge_without_loss.wgsl`. Both have a function with the same name, so the rest is written only once. For a single number,
  such as the workgroup size, use an `override` constant.
- **Keep the number of versions small.** Two features of this kind already make four versions to test. A pass of its own can be
  combined with anything.
- **Test that the version without the feature gives the same numbers as before.**

### A list or the whole grid

| | A list of the cells that matter | A value for every cell |
| --- | --- | --- |
| **Fits** | Few cells: copper surfaces, coils, probes | Many cells: the fields, dielectrics |
| **Costs** | An index for each entry, a pass of its own, and reads from all over the memory | Memory and reads for cells that don't use it |
| **Example** | Copper with loss: 40 bytes for each face beside copper | Dielectrics with loss: 37 bytes for each cell |

**Blocks are better than both, if the cells are in layers.** The absorbing boundary is 8 to 10 cells at each end of an axis, which
is 35 to 57 % of the cells of our scenes. That is too many for a list. So it has [a block for each axis](../derivations/3d_ec_fdtd_cpml#memory),
with only those layers. The place of a cell follows from its position, without an index to store or read.

## Read less memory

For a large grid, the GPU mostly waits for memory, not for its arithmetic.

- **Put values that are read together into one element.** The two baked numbers of an edge are a `vec2<f32>`, and not in two
  buffers.
- **Pack arrays of the same kind into one buffer.** The x, y and z parts of a field are one buffer, with the start of each in the
  uniform. This is what lets one shader update all three. It also keeps us within the
  [8 storage buffers](../pitfalls/PIT-001) that browsers guarantee. `NdGpuArray::new_packed` makes such a buffer.
- **Check before you read.** The absorbing boundary needs extra values, but only near the edges of the grid. The shader looks at
  a short list per axis first. It says whether the cell is in the boundary, and in which layer.
- **Read a value once.** The update of the x, y and z parts shares its reads.
- **Calculate what is cheaper to calculate than to read.** The current update needs the inductance of each face, which follows from
  the widths of its cell. So the shader multiplies [three numbers from short tables](../derivations/3d_ec_fdtd#deriving-current-update-equations),
  one for each axis. The few faces that are different have a bit set, and their values are in a list. In a scene without such
  faces, the shader doesn't look for them.
- **Small changes in the text can matter.** That multiplication made the pass 7 % slower when it was done once at the top,
  instead of in the branches that use it. So time the final text of a shader, and not only the first try.
- **Handle the inside and the edges apart.** Cells inside the grid have all neighbours, so they skip the checks for a missing one.
- **Follow the order of the memory.** Workgroups are 32 × 4 × 1 cells, long in x, as neighbours in x are next to each other in
  memory. They were 16 × 16 × 1.

## Use few passes

The GPU has to finish one pass before the next can read its results. For a small grid, these gaps take longer than the shaders.

- **One pass for x, y and z**, instead of three.
- **One pass for all probes of a field**, instead of one for each.
- **Only the cells that change.** A source runs over its own few cells, not over the grid.
- **Only the steps that matter.** The time step is short to keep the fields stable, so it is far shorter than a wave needs. The far
  field of an antenna is a sum over time, and 8 samples in a period of the highest frequency are enough. That is every 25th step
  of the patch antenna. `NtffProbeSpec::steps_between_samples` works it out.
- **A small pass can cost a lot.** Adding up the far field took 4 µs by the GPU's own timer, but leaving most of them out saved
  over 400 µs per step of the patch antenna. The rest was in the gaps. So time a run with and without the pass.

## Keep the CPU out of the loop

- **Queue many steps, then submit once.** `GpuStream` collects commands until `flush`.
- **Make pipelines, bind groups and labels once**, before the first step. `StepBindGroups` has all that a step needs.
- **Write uniforms once.** Sizes and offsets don't change during a run. If one number does, such as the value of a source, upload
  those 4 bytes and not the struct.
- **Upload in the order of the stream.** `GpuStream::stage_write` copies at that point of the queue, so each step can have its own
  value. `queue.write_buffer` acts before everything in the submission, so only the last value would be left. Upload buffers are
  used again, see `UploadArenaPool`.
- **Let the GPU count.** A probe writes its sample and then moves its own index on, so nothing is uploaded for it.
- **Read back in batches, without waiting.** A probe keeps 64 samples before it copies them. Three buffers take turns, so the next
  steps are queued while the last samples are on their way.
- **Leave large data on the GPU.** The far field of an antenna is added up there, and only the result comes back.

## Starting up

- **Don't let `wgpu` clear workgroup arrays** that are written before they are read. One shader took
  [11 s to compile](../pitfalls/PIT-015) on DirectX 12, and now takes 0.2 s.
- **Ask Vulkan and Metal for a GPU first.** DirectX 12 takes over a second to answer. Connecting went from 1.7 s to between
  0.1 and 0.4 s.

## What must still hold

- **It has to run in a browser.** That means at most [8 storage buffers](../pitfalls/PIT-001) for a shader and 256 threads in a
  workgroup, and [the right padding](../pitfalls/PIT-003) in structs. Check the size of a buffer against the limits of the device
  before making it, as `DiscreteScene::bake_simulation` does.
- **The results stay right.** The scenarios check them in the same run that measures the time. A `FAIL` means that it isn't an
  optimisation.

## What it gave us

Seven commits from 21 December 2026, each built and timed again on an RTX 5060 Ti. The numbers are µs per step, as the mean of two
runs. Differences below 5 to 10 % can be noise.

| After | Microstrip, 0.09 million cells | Via, 1.0 million | Patch antenna, 1.1 million |
| --- | ---: | ---: | ---: |
| Before | 199 | 649 | 1347 |
| One pass for x, y and z, and boundary values only read where needed (`90d8b45`) | 133 | 570 | 1259 |
| Long workgroups, and no checks for neighbours inside (`1838d89`) | 134 | 501 | 1139 |
| Packed buffers, and x, y and z in one dispatch (`a94f2a5`) | 133 | 503 | 1062 |
| One pass for all probes of a field (`b6491e8`) | 114 | 459 | 1001 |
| The two numbers of an edge in one buffer (`e7875ae`) | 102 | 454 | 1018 |
| Probes that count for themselves, and no waiting for the energy (`b0a79b4`) | 68 | 458 | 950 |
| Buffers of the bake freed (`6672369`) | 68 | 455 | 1112 |
| **In all** | **2.9 times as fast** | **1.4 times** | **1.2 times** |

- **Larger grids gained more than the via above.** With 5.8 million cells, a step of the via went from 3423 to 2029 µs, which is
  1.7 times as fast (one run each).
- **Freeing the buffers of the bake is for memory**, and saves about a fifth of it. The patch antenna got slower, by 2 to 20 % from
  run to run, and we don't know why. A slot antenna and the via didn't.
- **The packed buffers gave little by themselves**, except for the patch antenna. But they are what leaves room for the two extra
  buffers of dielectrics with loss.

**Later, the absorbing boundary got memory only where it is.** Before that, it was 48 of the 121 bytes of every cell. The fields
stayed the same to the last bit. Old and new ran in turns, and the times are the middle of three runs:

| Scene | GPU memory | | µs per step | |
| --- | ---: | ---: | ---: | ---: |
| Microstrip, 0.09 million cells | 12.3 → 9.6 MB | −22 % | 73.8 → 76.2 | +3 % |
| Phased array, 0.7 million | 91 → 64 MB | −29 % | 549 → 499 | −9 % |
| Slot antenna, 0.7 million | 108 → 80 MB | −26 % | 729 → 736 | +1 % |
| Patch antenna, 1.1 million | 165 → 120 MB | −28 % | 1153 → 1122 | −3 % |
| Via, 0.9 million | 110 → 75 MB | −32 % | 418 → 395 | −6 % |
| Via, 2.4 million | 292 → 192 MB | −34 % | 958 → 908 | −5 % |
| Via, 5.6 million (one run) | 683 → 440 MB | −36 % | 2035 → 1935 | −5 % |

The antennas are within the noise. The microstrip is really a little slower, by 2.4 µs in 8 more rounds, which are the ones in the
table. Its two updates only take 0.2 µs longer, so most of it is between the passes, and we don't know why.

What the losses cost, for the 4-layer via with cells of 0.08 mm: 15 % for copper, 18 % for dielectrics, and 33 % for both.
Without them, a run has none of that.

**Then the far field was sampled less often.** The table has the median of three runs each, old and new in turns:

| µs per step | Every step | 8 samples per period | |
| --- | ---: | ---: | ---: |
| Patch antenna | 1174 | 690 | −41 % |
| Slot antenna | 715 | 444 | −38 % |
| Phased array, 4 × 4 | 547 | 519 | −5 % |

The recorded fields differ by 2 parts per million in a test with a dipole. No result of the three scenes changed by more than
0.02 dB.

**Then the materials left the GPU after the bake.** No step reads them, but they were 12 bytes of every cell. The time is the same
to within 1 %, except for the smallest scene, where the noise is larger. The results are the same in all digits:

| Scene | GPU memory | |
| --- | ---: | ---: |
| Microstrip, 0.09 million cells | 9.6 → 8.5 MB | −11 % |
| Phased array, 0.7 million | 64 → 56 MB | −13 % |
| Slot antenna, 0.7 million | 80 → 71 MB | −11 % |
| Patch antenna, 1.1 million | 120 → 106 MB | −11 % |
| Via, 0.9 million | 75 → 64 MB | −14 % |
| Via, 2.4 million | 192 → 164 MB | −15 % |
| Via, 5.6 million | 440 → 373 MB | −15 % |

**Then the shader calculated the inductances of the faces**, instead of reading 12 bytes for every cell. Old and new ran in turns,
three runs each under two new file names. The times are the mean of the last runs of both names. All results are the same in all digits:

| Scene | GPU memory | | Most at once | µs per step | |
| --- | ---: | ---: | ---: | ---: | ---: |
| Microstrip, 0.09 million cells | 8.5 → 7.4 MB | −13 % | 15 → 12 MB | 79 → 77 | noise |
| Phased array, 0.7 million | 56 → 47 MB | −15 % | 102 → 80 MB | 439 → 406 | −8 % |
| Slot antenna, 0.7 million | 71 → 62 MB | −12 % | 117 → 94 MB | 412 → 376 | −9 % |
| Patch antenna, 1.1 million | 106 → 92 MB | −13 % | 178 → 141 MB | 687 → 647 | −6 % |
| Via, 0.9 million | 64 → 54 MB | −16 % | 121 → 93 MB | 429 → 380 | −11 % |
| Via, 2.4 million | 163 → 136 MB | −17 % | 315 → 241 MB | 982 → 961 | −2 % |
| Coaxial cable, 3.1 million | 191 → 158 MB | −18 % | 515 → 417 MB | 1156 → 1110 | −4 % |
| Via, 5.6 million (one run of 500 steps) | 373 → 309 MB | −17 % | 729 → 556 MB | 1940 → 1864 | −4 % |

- **The microstrip** varies by 8 µs from run to run, so its 2 µs mean nothing. The time in its table row is the median of six runs.
- **Magnetic materials don't make it slower.** Their faces need a stored value each. With all of 2.4 million cells magnetic, a step
  still went from 731 to 721 µs. Setting up that scene takes 0.16 s longer, and it saves no memory.

## What is left

Ideas that we haven't tried, so their gain is a guess:

- **Dielectrics with loss often fill only some layers of the grid.** One such layer now switches the whole grid to the slower
  shader. The air above and below a board could keep the fast one.
- **The gaps between passes** still take more than half of the time of the microstrip, and a third of that of the patch antenna.
  Vias of the same size have hardly any.
- **The bake needs about twice the memory of the run.** Baking one axis after the other would need less, so larger scenes would
  fit.
