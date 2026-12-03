# EC-FDTD 3D

A GPU-accelerated 3D **Equivalent-Circuit Finite-Difference Time-Domain (EC-FDTD)** electromagnetic solver built in Rust and WebGPU for RF, microwave, and high-speed PCB signal-integrity analysis.

## RF & Electromagnetic Analysis Capabilities

### Full-Wave 3D Time-Domain Simulation
- **Equivalent-Circuit Yee Formulation**: Solves Maxwell's equations directly in terms of edge voltages and face currents on 3D rectilinear grids, naturally mapping distributed EM fields onto per-edge $R, C$ and per-face $L$ circuit parameters.
- **Arbitrary 3D Materials & Structures**: Supports spatially varying permittivity ($\varepsilon_r$), conductivity ($\sigma$), and permeability ($\mu_r$) across uniform or non-uniform graded meshes—making it straightforward to model dielectric substrates (e.g., FR-4), copper traces, ground planes, vias, cavities, and antennas.
- **Open-Boundary Radiation & Termination (CFS-CPML)**: Includes Complex Frequency-Shifted Convolutional Perfectly Matched Layers configurable independently on all six domain faces to absorb outgoing waves and terminate transmission lines with minimal reflection.

### Built-In RF & Signal-Integrity Setups
- **Free-Space Dipole Antenna**: Centered current-fed dipole radiating in 3D open space for radiation and boundary-absorption studies.
- **Single-Ended Microstrip Transmission Line**: Copper signal trace over a dielectric substrate and ground return plane for guided-wave propagation and impedance/dispersion studies.
- **Coupled Differential Microstrip Pair**: Anti-symmetrically driven coupled traces over a shared ground plane for differential-mode propagation, coupling, and crosstalk analysis.

### Probing, Excitation & Post-Processing
- **Flexible Excitations**: Drive single or multi-port structures with Gaussian pulses, sine-modulated Gaussian wavepackets, continuous sinusoids, or arbitrary user-supplied NumPy waveforms.
- **Zero-Stall GPU Probes**: Record time-domain signals directly on the GPU—including point fields, line-integral port voltages ($\sum V$), sheet/loop currents ($\sum I$), peak field monitors, and total domain energy decay—for downstream FFT, impedance, and S-parameter analysis in Python/NumPy.
- **Custom Update Loops**: Run high-throughput batched headless sweeps at full GPU speed or hook directly into individual voltage/current half-steps to inject custom sources, modify materials mid-run, or inspect intermediate field states.

### Interactive 2D & 3D Field Visualization
- **3D Volume Rendering**: Real-time ray-marched 3D field visualization with orbit camera, axis clipping planes, dynamic range (dB) scaling, and bounding-box overlay.
- **2D Z-Slice Inspection**: High-resolution cross-sectional views of edge voltages, face currents, reconstructed edge currents, and material distributions ($\varepsilon_r$, $\sigma$, $\mu_r$) with pan, zoom, and slice scrubbing.
- **Live Debugging for Scripted Runs**: Attach the interactive 3D/2D visualiser directly to any headless Rust or Python/NumPy simulation zero-copy to verify geometry, inspect wave propagation, or step through custom update callbacks.

### Portability & Mathematical Verification
- **Portable WebGPU Backend**: Runs across Vulkan, DirectX 12, Metal, and OpenGL within WebGPU's strict 8-storage-buffer-per-stage limit, designed to share one solver core across native desktop apps, Python/NumPy workflows, future KiCad integration, and browser WASM targets.
- **Symbolically Verified Equations**: Core EC-FDTD and CFS-CPML discrete update equations are symbolically derived and verified to zero residual using SymPy (`proofs/`), with direct `@equation(...)` cross-references between the generated LaTeX document and the GPU shader code.

## Development, Building & Testing

For environment setup, Rust/Python build commands, running tests, type-checking, and regenerating the symbolic proofs, see [CONTRIBUTING.md](CONTRIBUTING.md).
