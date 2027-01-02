# em_lab

Electromagnetic solvers for PCB traces, vias and antennas, written in Rust and used from Python with
NumPy arrays in and out.

- **3D, on the GPU:** an equivalent-circuit FDTD solver with ports, probes, far fields and live
  field streaming. It runs on any GPU with Vulkan, DirectX 12 or Metal, without CUDA.
- **2D, on the CPU:** an electrostatic solver for the impedance of any cross-section, and a planar one for what hatched
  ground planes change.
- **Designs:** transmission lines, differential pairs, vias, antennas and patch arrays, from a short config to
  impedances, TDR, S-parameters, gain and radiation patterns.
- **Power:** the voltage drop, the current in the vias and the temperature of an imported board, on the CPU.
- **Helpers:** textbook RF formulas, pulses, TDR and S-parameter extraction, a CPU/GPU profiler, and
  a native window that shows a run live.

## Install

You need Python 3.10 or later. There is no release on PyPI yet, so build a wheel with
[Rust](https://rustup.rs) 1.95+ and [maturin](https://www.maturin.rs), from the repository root:

```bash
pip install maturin
maturin build --release --manifest-path engine/em_lab_py/Cargo.toml --out dist
pip install --find-links dist em-lab
```

## Example

The differential impedance of two 0.2 mm traces, 0.2 mm apart, on a 4-layer board:

```python
from em_lab import transmission_line_2d
from em_lab.line_design import LineConfig, Settings2d
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup

board = PcbStackup.standard_4layer(0.2e-3, 4.2, 1.0e-3, 4.4, COPPER_OZ_M)
pair = LineConfig(
    stackup=board, width_m=0.2e-3, gap_m=0.2e-3, settings_2d=Settings2d(resolution_m=0.015e-3)
)
print(f"{transmission_line_2d.solve(pair).tem.z_diff_ohms:.1f} ohm")
# 108.9 ohm
```

The guide and the API reference are in `web_app/docs/python/` in the repository, and complete
scripts are in `engine/em_lab_py/examples/`.

## Licence

MIT. The fonts built into `em_lab.ui`, Inter and JetBrains Mono, are under the SIL Open Font License 1.1.
