# EC-FDTD 3D

A GPU-accelerated 3D **Equivalent-Circuit Finite-Difference Time-Domain (EC-FDTD)** electromagnetic solver built in Rust and WebGPU for RF, microwave, and high-speed PCB signal-integrity analysis.

## RF & Electromagnetic Analysis Capabilities

### Full-Wave 3D Time-Domain Simulation
- **Equivalent-Circuit Yee Formulation**: Solves Maxwell's equations directly in terms of edge voltages and face currents on 3D rectilinear grids, naturally mapping distributed EM fields onto per-edge $R, C$ and per-face $L$ circuit parameters.
- **Arbitrary 3D Materials, 2D PEC Sheets & Lumped RLC Elements**: Supports spatially varying permittivity ($\varepsilon_r$), conductivity ($\sigma$), and permeability ($\mu_r$) across uniform or non-uniform graded meshes, zero-thickness 2D PEC sheets (thin copper traces and ground planes), and lumped resistors, capacitors, inductors, parallel RLC combinations, and resistive ports (`50 Ω`, mismatched loads, PEC shorts).
- **Open-Boundary Radiation & Termination (CFS-CPML)**: Includes Complex Frequency-Shifted Convolutional Perfectly Matched Layers configurable independently on all six domain faces to absorb outgoing waves and terminate transmission lines with minimal reflection.

### Built-In RF Validation Suite (`ec_fdtd_scenarios`)
A single source of truth (28 built-in scenarios) shared between headless Rust integration tests and the interactive `visualise_tests` workbench:
- **Core Verification**: Free-space dipole radiation with interior CPML absorption, single-ended & differential microstrip propagation, and X/Y/Z transmission-line CPML decay & anti-rebound benchmarks.
- **Microstrip Impedance & Dispersion**: Volumetric copper and zero-thickness 2D PEC microstrips across low-$Z$ (`33 Ω`), standard (`50 Ω`), high-$Z$ (`80–85 Ω`), Rogers, and air-substrate geometries validated against Hammerstad-Jensen and Wheeler formulas.
- **Differential Pairs**: Edge-coupled FR-4 differential pairs (`85 Ω` tight, `100 Ω` standard, `120 Ω` loose, and pure odd-mode) validating even/odd impedances ($Z_{0e}, Z_{0o}$), $Z_{\text{diff}}$, $Z_{\text{comm}}$, coupling coefficient $k$, modal $\varepsilon_{\text{eff}}$, and velocity skew against Kirschning & Jansen (1984).
- **2-Port S-Parameters**: Stepped-impedance microstrips with thru de-embedding validated against the analytical lossless 2-port ABCD cascade formula ($|S_{11}|$, $|S_{21}|$, passivity, and quarter/half-wave resonances).
- **Lumped Elements & Terminations**: Matched `50 Ω`, mismatched `150 Ω`, and PEC-short microstrip reflection coefficients ($|\Gamma(f)|$), plus lumped parallel RC step-response (Ohm's law & $\tau = RC$) and lossless LC resonator frequency ($f_0 = 1 / (2\pi\sqrt{LC})$) benchmarks.
- **Phased Array Antennas**: 5 canonical Uniform Linear Array (ULA) benchmarks (broadside, `+30°` electronically steered, unidirectional `λ/4` end-fire, zero-sidelobe binomial `[1,3,3,1]`, and sparse `d = λ` grating-lobe) validated against far-field Balanis Array Factor & exact finite-distance 3D Hertzian-dipole superposition.

### Probing, Excitation & Post-Processing
- **Flexible Excitations, CFL Control & Composable Stop Conditions**: Drive single or multi-port structures with Gaussian, bipolar Gaussian, sine-modulated, sinusoidal, or arbitrary NumPy waveforms, configure the CFL Courant number (default `0.98`), and terminate runs using composable `StopCondition` rules (`fixed_steps`, physical wave `transits` / `reflections`, `energy_decay`, and `any_of` / `all_of` combinations via `run_until_stop`).
- **Zero-Stall GPU Probes & Co-Located `(V, I)` Ports**: Record point fields, line-integral port voltages ($\sum V$), Ampere-loop port currents (`PortProbe` / `add_microstrip_port`), peak field monitors, and full-domain or non-PML interior energy (`interior_energy`, with optional spatial and temporal subsampling strides) directly on the GPU for broadband FFT, $Z_0(f)$, $\varepsilon_{\text{eff}}(f)$, and S-parameter extraction.
- **CUDA-Style Async Execution, Composable GPU Rendering & Streaming**: Composable `GpuContext` / `GpuStream` / `GpuEvent` / pooled `GpuReadback` execution across Rust, Python `asyncio` (direct `await` with event-driven wakeups), and browser WASM (`Promise`s). Supports detached zero-copy `FieldData` handles, mid-step hooks, pluggable `FieldRenderShader` 3D/2D rendering (`VolumeRenderer` / `SliceRenderer` into a reusable `RenderTarget` or `<canvas>` swapchain view with explicit `target.read_to_cpu`), and pipelined multi-channel slice/subvolume streaming (`FieldStreamer`).

### Interactive 2D/3D Field & Live RF Validation Workbench
- **3D Volume, 2D Slice & Setup Overlays**: Real-time ray-marched 3D volume visualization (orbit camera, axis clipping planes, dB dynamic range) alongside 2D Z-slice views of voltages, currents, and materials, with toggleable 3D/2D bounding-box overlays for field probes, current sources, PEC sheets, lumped RLC elements, and CPML bounds.
- **Validation Workbench (`visualise_tests`) — Desktop & Browser WebGPU**: Run all 28 validation scenarios with one click, edit scenario parameters live, and inspect non-blocking `egui_plot` waveforms, $Z_0(f)$, $|S_{11}|/|S_{21}|$, $|\Gamma(f)|$, and energy-decay charts against analytical references with real-time PASS/FAIL metrics — either natively (`cargo run -p visualise_tests`) or directly in a WebGPU browser (`trunk serve` in `engine/visualise_tests/`).
- **Live Scripted Visualiser (`visualise_running`)**: Attach a dedicated native window (`ec_fdtd.Window` / `sim.inspect()`) zero-copy to any running Rust or Python/NumPy `Simulation` to inspect geometry, overlays, and wave propagation alongside async probe readbacks.

### Portability & Mathematical Verification
- **Portable WebGPU Backend**: Runs across Vulkan, DirectX 12, Metal, OpenGL, and browser WebGPU within WebGPU's strict 8-storage-buffer-per-stage limit, sharing one solver core across native desktop apps, Python/NumPy workflows (`ec_fdtd_py`), TypeScript/JavaScript WASM apps (`ec_fdtd_wasm`, with zero-copy `<canvas>` `CanvasRenderer`), and the browser `eframe` workbench (`visualise_tests`).
- **Symbolically Verified Equations**: Core EC-FDTD and CFS-CPML discrete update equations are symbolically derived and verified to zero residual using SymPy (`proofs/`), with direct `@equation(...)` cross-references between the generated LaTeX document and the GPU shader code.

## Development, Building & Testing

For environment setup, Rust/Python build commands, running tests, type-checking, and regenerating the symbolic proofs, see [CONTRIBUTING.md](CONTRIBUTING.md).
