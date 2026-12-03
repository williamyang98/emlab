# EC-FDTD 3D

A GPU-accelerated 3D **Equivalent-Circuit Finite-Difference Time-Domain (EC-FDTD)** electromagnetic solver built in Rust and WebGPU for RF, microwave, and high-speed PCB signal-integrity analysis.

## RF & Electromagnetic Analysis Capabilities

### Full-Wave 3D Time-Domain Simulation
- **Equivalent-Circuit Yee Formulation**: Solves Maxwell's equations directly in terms of edge voltages and face currents on 3D rectilinear grids, naturally mapping distributed EM fields onto per-edge $R, C$ and per-face $L$ circuit parameters.
- **Arbitrary 3D Materials, 2D PEC Sheets & Lumped RLC Elements**: Supports spatially varying permittivity ($\varepsilon_r$), conductivity ($\sigma$), and permeability ($\mu_r$) across uniform or non-uniform graded meshes, zero-thickness 2D PEC sheets (thin copper traces and ground planes), and lumped resistors, capacitors, inductors, parallel RLC combinations, and resistive ports (`50 Ω`, mismatched loads, PEC shorts).
- **Open-Boundary Radiation & Termination (CFS-CPML)**: Includes Complex Frequency-Shifted Convolutional Perfectly Matched Layers configurable independently on all six domain faces to absorb outgoing waves and terminate transmission lines with minimal reflection.

### Built-In RF Validation Suite (`ec_fdtd_scenarios`)
A single source of truth shared between headless Rust integration tests and the interactive visualiser workbench:
- **Core Verification**: Free-space dipole radiation with CPML absorption, single-ended microstrip propagation, and coupled differential microstrip pairs.
- **Microstrip Impedance & Dispersion**: Volumetric copper and zero-thickness 2D PEC microstrips across low-$Z$ (`33 Ω`), standard (`50 Ω`), high-$Z$ (`80–85 Ω`), Rogers, and air-substrate geometries validated against Hammerstad-Jensen and Wheeler formulas.
- **2-Port S-Parameters**: Stepped-impedance microstrips with thru de-embedding validated against the analytical lossless 2-port ABCD cascade formula ($|S_{11}|$, $|S_{21}|$, passivity, and quarter/half-wave resonances).
- **Lumped Elements & Terminations**: Matched `50 Ω`, mismatched `150 Ω`, and PEC-short microstrip reflection coefficients ($|\Gamma(f)|$), plus lumped parallel RC step-response (Ohm's law & $\tau = RC$) and lossless LC resonator frequency ($f_0 = 1 / (2\pi\sqrt{LC})$) benchmarks.

### Probing, Excitation & Post-Processing
- **Flexible Excitations & Auto-Stop**: Drive single or multi-port structures with Gaussian, bipolar Gaussian, sine-modulated, sinusoidal, or arbitrary NumPy waveforms, with optional energy-decay auto-stop (`run_until_decayed`) to terminate runs once domain energy drops below a target threshold (e.g. `-50 dB`).
- **Zero-Stall GPU Probes & Co-Located `(V, I)` Ports**: Record point fields, line-integral port voltages ($\sum V$), Ampere-loop port currents (`PortProbe` / `add_microstrip_port`), peak field monitors, and domain energy directly on the GPU for broadband FFT, characteristic impedance $Z_0(f)$, $\varepsilon_{\text{eff}}(f)$, and S-parameter extraction.
- **Custom Update Loops**: Run high-throughput batched headless sweeps at full GPU speed or hook directly into individual voltage/current half-steps to inject custom sources, modify materials mid-run, or inspect intermediate field states.

### Interactive 2D/3D Field & Live RF Validation Workbench
- **3D Volume & 2D Slice Inspection**: Real-time ray-marched 3D volume visualization (orbit camera, axis clipping planes, dB dynamic range) alongside 2D Z-slice views of edge voltages, face currents, reconstructed currents, and materials ($\varepsilon_r, \sigma, \mu_r$).
- **Live `egui_plot` Charts & Error Metrics**: Run any built-in validation scenario directly in the visualiser with live non-blocking time-domain waveforms, $Z_0(f)$, $|S_{11}|/|S_{21}|$, and $|\Gamma(f)|$ plots overlaid against analytical reference curves, setup parameters, and real-time PASS/FAIL error metrics.
- **Live Debugging for Scripted Runs**: Attach the interactive 3D/2D visualiser directly to any headless Rust or Python/NumPy `Simulation` zero-copy to verify geometry, inspect wave propagation, or step through custom callbacks.

### Portability & Mathematical Verification
- **Portable WebGPU Backend**: Runs across Vulkan, DirectX 12, Metal, and OpenGL within WebGPU's strict 8-storage-buffer-per-stage limit, sharing one solver core across native desktop apps, Python/NumPy workflows, future KiCad integration, and browser WASM targets.
- **Symbolically Verified Equations**: Core EC-FDTD and CFS-CPML discrete update equations are symbolically derived and verified to zero residual using SymPy (`proofs/`), with direct `@equation(...)` cross-references between the generated LaTeX document and the GPU shader code.

## Development, Building & Testing

For environment setup, Rust/Python build commands, running tests, type-checking, and regenerating the symbolic proofs, see [CONTRIBUTING.md](CONTRIBUTING.md).
