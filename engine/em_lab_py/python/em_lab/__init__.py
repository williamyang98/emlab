"""CPU and GPU accelerated electromagnetic solvers with NumPy interop.

- `em_lab.gpu`: the GPU context and command streams the GPU solvers share.
- `em_lab.ec_fdtd_3d`: the 3D EC-FDTD solver.
- `em_lab.rf_math`: analytical RF formulas, pulses and S-parameter extraction.
- `em_lab.profiler`: named CPU/GPU profiler sessions.
- `em_lab.testbenches`: ready-made microstrip boards for `em_lab.ec_fdtd_3d`.
- `em_lab.ui`: offscreen renderers and the native window. Import it explicitly: a headless build
  does not have it.
"""

from . import ec_fdtd_3d, gpu, profiler, rf_math, testbenches

__all__ = ["ec_fdtd_3d", "gpu", "profiler", "rf_math", "testbenches"]
