# EC-FDTD 3D

A GPU-accelerated 3D **Equivalent-Circuit Finite-Difference Time-Domain (EC-FDTD)** electromagnetic solver built in Rust and WebGPU for RF, microwave, and high-speed PCB signal-integrity analysis.

## RF & Electromagnetic Analysis Capabilities

### Full-Wave 3D Time-Domain Simulation
- **Equivalent-Circuit Yee Formulation**: Solves Maxwell's equations directly in terms of edge voltages and face currents on 3D rectilinear grids, naturally mapping distributed EM fields onto per-edge $R, C$ and per-face $L$ circuit parameters.
- **Arbitrary 3D Materials, 2D PEC Sheets & Lumped RLC Elements**: Supports spatially varying permittivity ($\varepsilon_r$), conductivity ($\sigma$), and permeability ($\mu_r$) across uniform or non-uniform graded meshes, zero-thickness 2D PEC sheets (thin copper traces and ground planes), and lumped resistors, capacitors, inductors, parallel RLC combinations, and resistive ports (`50 Ω`, mismatched loads, PEC shorts).
- **Open-Boundary Radiation & Termination (CFS-CPML)**: Includes Complex Frequency-Shifted Convolutional Perfectly Matched Layers configurable independently on all six domain faces to absorb outgoing waves and terminate transmission lines with minimal reflection.

### Built-In RF Validation Suite (`ec_fdtd_scenarios`)
A single source of truth (32 built-in scenarios) shared between headless Rust integration tests and the interactive `workbench_app` (`page_tests`) workbench:
- **Core Verification**: Free-space dipole radiation with interior CPML absorption, single-ended & differential microstrip propagation, and X/Y/Z transmission-line CPML decay & anti-rebound benchmarks.
- **Microstrip Impedance & Dispersion**: Volumetric copper and zero-thickness 2D PEC microstrips across low-$Z$ (`33 Ω`), standard (`50 Ω`), high-$Z$ (`80–85 Ω`), Rogers, and air-substrate geometries validated against Hammerstad-Jensen and Wheeler formulas.
- **Differential Pairs**: Edge-coupled FR-4 differential pairs (`85 Ω` tight, `100 Ω` standard, `120 Ω` loose, and pure odd-mode) validating even/odd impedances ($Z_{0e}, Z_{0o}$), $Z_{\text{diff}}$, $Z_{\text{comm}}$, coupling coefficient $k$, modal $\varepsilon_{\text{eff}}$, and velocity skew against Kirschning & Jansen (1984).
- **2-Port S-Parameters**: Stepped-impedance microstrips with thru de-embedding validated against the analytical lossless 2-port ABCD cascade formula ($|S_{11}|$, $|S_{21}|$, passivity, and quarter/half-wave resonances).
- **Lumped Elements & Terminations**: Matched `50 Ω`, mismatched `150 Ω`, and PEC-short microstrip reflection coefficients ($|\Gamma(f)|$), plus lumped parallel RC step-response (Ohm's law & $\tau = RC$) and lossless LC resonator frequency ($f_0 = 1 / (2\pi\sqrt{LC})$) benchmarks.
- **Phased Array & Planar Antennas**: 5 canonical 1D Uniform Linear Array (ULA) benchmarks (broadside, `+30°` steered, `λ/4` end-fire, zero-sidelobe binomial `[1,3,3,1]`, and `d = λ` grating-lobe), 2D `4×4` planar microstrip patch phased arrays on Rogers RO4350B + ground plane (broadside & 2D diagonally steered `θ₀ = 30°, φ₀ = 45°` validated via GPU NTFF elevation/azimuth/3D cuts), a `10 GHz` inset-fed microstrip patch antenna (`|S11|` & NTFF directivity), and a `10 GHz` Babinet half-wave slot antenna.

### Probing, Excitation & Post-Processing
- **Flexible Excitations, CFL Control & Composable Stop Conditions**: Drive single or multi-port structures with Gaussian, bipolar Gaussian, sine-modulated, sinusoidal, or arbitrary NumPy waveforms, configure the CFL Courant number (default `0.98`), and terminate runs using composable `StopCondition` rules (`fixed_steps`, physical wave `transits` / `reflections`, `energy_decay`, and `any_of` / `all_of` combinations via `run_until_stop`).
- **Zero-Stall GPU Probes, `(V, I)` Ports & Full-GPU NTFF Far-Field**: Record point fields, line-integral port voltages ($\sum V$), Ampere-loop port currents (`PortProbe` / `add_microstrip_port`), peak field monitors, non-PML interior energy (`interior_energy`), and closed 6-face **Near-to-Far-Field (NTFF) Huygens-box** DFT accumulators (`NtffProbeSpec`) with 100%-GPU far-field reductions (`eval_ntff_full_phi_cut`, `eval_ntff_theta_cut`, `eval_ntff_sphere`).
- **CUDA-Style Async Execution, Composable GPU Rendering & Streaming**: Composable `GpuContext` / `GpuStream` / `GpuEvent` / pooled `GpuReadback` execution across Rust and Python `asyncio` (direct `await` with event-driven wakeups). Supports detached zero-copy `FieldData` handles, camera-agnostic composable `FieldRenderShader` passes (`VolumeRenderer`, single-slice X/Y/Z `SliceRenderer`, hardware-depth-buffered `LobeRenderer`, and headless `egui` `OverlayRenderer` sharing a `Camera3D`, composited onto a `RenderTarget` with `target.clear(...)`), and pipelined multi-channel slice/subvolume streaming (`FieldStreamer`).

### Interactive 2D/3D Field & Live RF Validation Workbench
- **Photoshop-Style Layered 3D Scene, 2D Slice & Dedicated 3D Lobe Viewers**: Reorderable painter's-order 3D scene stack (`3D Volume`, `2D X-Ray Slice`, `3D Radiation Lobe`, and `Geometry & Labels` with per-layer visibility and opacity), alongside a dedicated hardware-depth-buffered `3D Lobe` tab (Turbo colormap, Blinn-Phong + Fresnel shading, anti-aliased iso-dB contours), a physical-coordinate 2D Z-slice viewer, and toggleable 3D/2D overlays for field probes, NTFF Huygens boxes, current sources, PEC sheets, lumped RLC elements, CPML bounds, and a screen-anchored X/Y/Z orientation triad.
- **Validation Workbench (`workbench_app` / `page_tests`) — Desktop & Browser WebGPU**: Run all 32 validation scenarios with one click, edit scenario parameters live, and inspect non-blocking `egui_plot` waveforms, $Z_0(f)$, $|S_{11}|/|S_{21}|$, $|\Gamma(f)|$, 2D polar radiation plots (dBi / Linear Power), and live periodic 3D radiation lobe updates against analytical references with real-time PASS/FAIL metrics — either natively (`cargo run -p workbench_app`) or directly in a WebGPU browser (`trunk serve` in `engine/workbench_app/`).
- **Live Scripted Visualiser (`visualise_running`)**: Attach a dedicated native window (`ec_fdtd.Window` / `sim.inspect()`) zero-copy to any running Rust or Python/NumPy `Simulation` to inspect geometry, overlays, polar plots, and live 3D radiation lobes alongside async probe readbacks.

### Portability, Documentation & Mathematical Verification
- **Portable WebGPU Backend**: Runs across Vulkan, DirectX 12, Metal, OpenGL, and browser WebGPU within WebGPU's strict 8-storage-buffer-per-stage limit, sharing one solver core across native desktop apps, Python/NumPy workflows (`ec_fdtd_py`), and the browser `eframe` workbench (`workbench_app`).
- **Symbolically Verified Equations & Web Docs**: Core 3D FDTD, EC-FDTD, and CFS-CPML discrete update equations are symbolically derived and verified to zero residual using SymPy (`proofs/equations.tex`), documented with step-by-step MathJax derivations in VitePress (`web_app/docs/`), and automatically cross-checked against both `\tag{X.Y.Z}` doc tags and `@equation(X.Y.Z)` Rust/WGSL shader annotations via `python -m proofs.run_tests`.

## Development, Building & Testing

For environment setup, Rust/WASM/Python build commands, the Vue + VitePress static site (`web_app/`), running tests, type-checking, and regenerating the symbolic proofs, see [CONTRIBUTING.md](CONTRIBUTING.md).
