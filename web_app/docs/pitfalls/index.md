# Engineering Pitfalls & Invariants

Hard-won constraints and non-obvious failure modes across the solver, WebGPU shaders, WASM targets, and build tooling.

In source code, enforcement points carry a concise inline annotation such as `// @pitfall(PIT-002)` (automatically verified by `python -m proofs.run_tests -n pitfalls`). Read the linked `PIT-NNN` entry whenever you modify code near that constraint.

## Index

| ID | Category | Summary |
| --- | --- | --- |
| [PIT-001](./PIT-001) | WebGPU / WGSL | Keep every shader stage within WebGPU's 8-storage-buffer limit |
| [PIT-002](./PIT-002) | Physics / CPML | Keep `DEFAULT_CPML_ALPHA_FACTOR` small (`0.0005`) to avoid low-frequency stalling & rebound |
| [PIT-003](./PIT-003) | WebGPU / WGSL | Enforce `#[repr(C)]`, `bytemuck::Pod`/`Zeroable`, and compile-time size assertions on GPU structs |
| [PIT-004](./PIT-004) | Build / Rust | Optimize `naga` (`opt-level = 2`) in dev profile to prevent Windows 1 MiB stack overflow |
| [PIT-005](./PIT-005) | WASM / UI | Keep `visualiser_ui` platform-agnostic and store `wgpu` handles in `callback_resources` |
| [PIT-006](./PIT-006) | Build / Web | Build Trunk with `--no-sri` and ignore `public/app/**` in ESLint to prevent SRI failures |
| [PIT-007](./PIT-007) | Physics / Meshing | Always $\lambda_{\min}/15$ sizing and $\le 2\times$ grading; opt-in per-face $\lambda_{\max}/4$ PML clearance and Thirds Rule on 2D metal outline edges |
| [PIT-008](./PIT-008) | Build / Web / WASM | Find the Web Worker script beside Trunk's hashed module, with cache-busting, send workers the compiled program, and handle their async errors |
| [PIT-009](./PIT-009) | Build / Vulkan | Run the GPU `catalog` test on one thread by default: validation layers before Vulkan SDK 1.3.275 can crash multi-threaded debug runs |
| [PIT-010](./PIT-010) | Python / Threading | Never take the Python GIL on the GPU poller thread: freeing the last GPU handle joins it with the GIL held |
| [PIT-011](./PIT-011) | GPU / wgpu | Never tell devices apart with `==`: `wgpu` handles from different instances compare equal |
| [PIT-012](./PIT-012) | GPU / wgpu | Never give `device.poll` a wait with a timeout while another thread uses the device |
| [PIT-013](./PIT-013) | UI / Testing | Only attach `wgpu` in `gpu_`-prefixed `egui_kittest` rendering tests, rank all native backends, and share or serialise GPU devices |
| [PIT-014](./PIT-014) | GPU / wgpu | Create every native `wgpu::Instance` from `gpu_common::instance_descriptor()` |
| [PIT-015](./PIT-015) | GPU / wgpu | Turn off `zero_initialize_workgroup_memory` for shaders that write a `var<workgroup>` array before they read it |
