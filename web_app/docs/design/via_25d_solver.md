# 2.5D Via Solver

How `engine/via_25d` approximates a full 3D PCB via transition in ~50–300 ms (80–1,400× faster than 3D FDTD) while sharing geometry, presets, 3D preview, and result types with `via_3d`. Code that this page describes carries `@design(via_25d_solver)`.

## What it does

Given a `ViaConfig` (`engine/via_design/src/config.rs`), the 2.5D solver predicts the via's **TDR impedance profile**, **2-port S-parameters ($S_{11}, S_{21}$)**, **core characteristic impedance**, **per-layer excess discontinuity capacitances**, and **2D electrostatic field maps** without running a 3D FDTD mesh.

It serves two roles:

1. **Interactive design & fast optimisation (`Via 2.5D` workbench page)**: Sweeps and jointly optimises return ring, differential pitch, antipad, pad, and trace widths in 1–2 seconds, then hands the tuned `ViaConfig` straight to `Via 3D` for final full-wave verification.
2. **Warm start for `Via 3D` (`ViaOptimiser::with_25d_warm_start`)**: Before running 3D FDTD probes, `via_3d`'s optimiser calls `warm_start_via_3d` so the first FDTD run starts close to the target impedance across both the core and the transitions.

## Crate layout

Dependencies strictly point downward (see [Architecture](../guide/architecture)):

```text
  via_design  ◄──  via_25d  ◄──  via_3d
  (shared config,   (2D slices,   (3D EC-FDTD,
   presets, 3D       ABCD cascade,  3D optimiser
   preview, feed2d,  Z_pp cavity,   with 2.5D
   TDR fit, results) fast optimiser) warm start)
```

`via_3d` re-exports `via_design::*`, so downstream crates and Python bindings see one unified `ViaConfig` and `ViaPreset` across both solvers.

The `Via 2.5D` and `Via 3D` pages share their calculator as well: `ViaDesigner` (`engine/via_design/src/ui/designer.rs`) has the Stackup column, the parameter panels, and the trace widths solved in the background. Each page adds its results, its solver settings and what it runs.

## Pipeline overview

```text
                        Via25dConfig (wraps ViaConfig)
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
   Feed 2D (cached)            Top Core (X–Y)             Side Axisymmetric (R–Z)
   entry & exit Z0, vp       2D TEM -> Z_core, er        cylindrical 2D -> node_charge
   (+ optional Top Antipad)                                -> ΔC_layer per copper layer
          │                           │                           │
          └───────────────────────────┼───────────────────────────┘
                                      ▼
                     build_network_model -> ViaNetworkModel
              (feeds + open stubs + bend L + BarrelLine / ParallelPlateBarrel)
                                      │
                                      ▼
                 evaluate_tdr_and_sparams -> Via25dResults
                   (S11, S21 over f_max + synthetic Gaussian-pulse TDR)
```

`Via25dConfig::prepare` builds a composable `Solve2d<Via25dResults>` (run synchronously via `run_sync` or asynchronously on worker threads in `Via25dPage`).

## The 2D electrostatic slices

All 2D cross-sections are built in `engine/via_25d/src/slices.rs` and solved by `electrostatic_2d`:

| Slice | Coordinates | Solver mode | What it extracts |
| --- | --- | --- | --- |
| **Entry & exit feeds** | Cartesian `(x, y)` | `via_design::feed2d` (cached) | Feed trace $Z_0$ (or $Z_{\text{diff}}$) and phase velocity $v_p$ |
| **Top Core** (`mesh_top_core`) | Cartesian `(x, y)` | `SolveTem` | Core vertical TEM characteristic impedance $Z_{\text{core}}$ (single-ended or differential) and electric field map |
| **Side Axisymmetric** (`mesh_side`) | Cylindrical `(r, z)` | `SolveNets` | Per-layer excess shunt capacitance $\Delta C_k$ of pads, antipad rims, NFPs, pads inside antipads (`plane_pads`), and stub tips |
| **Top Antipad** (`mesh_top_antipad`, optional) | Cartesian `(x, y)` | `SolveTem` | Antipad plane clearance field visualisation (when `via.has_antipad()`) |

### Equivalent return cylinder for the axisymmetric side slice

The `(r, z)` side solver is rotationally symmetric around a single signal barrel, whereas a real via has discrete return vias (and possibly a second differential barrel). `initial_return_cyl_r` in `engine/via_25d/src/runner.rs` converts `via.coax_z0_2d()` (fast 2D BEM) into an equivalent coaxial return radius $r_{\text{cyl}}$:

$$
r_{\text{cyl}} = r_b \exp\!\left(\frac{2\pi \varepsilon_0 \varepsilon_r}{C'_{\text{single}}}\right),
\qquad
C'_{\text{single}} = \frac{\sqrt{\varepsilon_r}}{c_0 \, Z_{\text{single}}}
$$

where $Z_{\text{single}} = Z_{\text{core}}$ for single-ended vias and $Z_{\text{core}} / 2$ for differential pairs. Ground planes and pours terminate cleanly at the antipad radius; dielectric layers keep their true stackup $\varepsilon_r$.

### Per-layer excess capacitance de-embedding

A naive electrostatic solve of the side cross-section includes **both** the uniform barrel-to-return capacitance (which is already inside the vertical transmission line) **and** the local discontinuity capacitance at pads, antipads, NFPs, and stub tips. Adding the total side capacitance to the cascade would double-count the barrel.

`extract_side_excess_capacitances` in `engine/via_25d/src/cascade.rs` avoids double-counting in a **single** 2D solve:

1. Partition the vertical $z$-axis into one bin per copper layer, split at the midpoints between adjacent copper layers.
2. Sum `Solution2d::node_charge(i, j)` over all nodes belonging to the `"via"` net in each bin to obtain the total simulated capacitance $C_{\text{bin}, k}$.
3. Subtract the analytical uniform coaxial capacitance integrated over the overlap of the barrel, the return cylinder, and each dielectric inside bin $k$:
   $$
   \Delta C_k = \max\!\left(0,\; C_{\text{bin}, k} - \sum_{d \in \text{bin } k} \frac{2\pi \varepsilon_0 \varepsilon_{r,d}}{\ln(r_{\text{cyl}} / r_b)} \, \Delta z_d\right)
   $$

For a bare coaxial barrel with no pads or planes, $\Delta C_k \to 0$ (verified by `side_excess_capacitance_vanishes_for_bare_coaxial_barrel`).

For a **differential pair**, each barrel has excess capacitance $\Delta C_{\text{gnd}}$ to the planes/ground. Because the two barrels are driven differentially ($+V/2$ and $-V/2$), the two ground capacitances sit in series across the differential port, so:

$$
\Delta C_{\text{diff}} = \frac{\Delta C_{\text{gnd}}}{2}
$$

## The 2-port ABCD cascade

`build_network_model` in `engine/via_25d/src/cascade.rs` assembles an inspectable `ViaNetworkModel` from Port 1 to Port 2:

```text
  Port 1 ──[ Entry Feed ]──┬──[ C_entry ]──[ L_bend ]──[ Barrel / Cavity ... ]──[ L_bend ]──[ C_exit ]──┬──[ Exit Feed ]── Port 2
                           │                                                                             │
                      [ Top Stub ]                                                                 [ Bottom Stub ]
                      (if present)                                                                  (if present)
```

Every section is represented by a $2 \times 2$ complex ABCD chain matrix (`Abcd`):

- **Feed segments (`FeedSegment`)**: Lossless transmission lines using the cached 2D feed $(Z_0, v_p)$ and total length `entry_length_m` / `exit_length_m` (including differential dogbone path length).
- **Discontinuity capacitances (`CascadeElement::ShuntCap`)**: $\Delta C_k$ placed at each copper layer along the main path and stubs.
- **Pad-to-barrel bend inductance (`CascadeElement::SeriesInd`)**: A modest series inductance at the entry and exit junctions modelling the horizontal-to-vertical current turn across the pad and antipad rim (doubled for differential pairs).
- **Vertical barrel (`CascadeElement::BarrelLine`)**: For each dielectric layer of thickness $h$ and permittivity $\varepsilon_r$, a transmission line with $Z_0(\varepsilon_r) = Z_{\text{core}} \sqrt{\varepsilon_{r,\text{core}} / \varepsilon_r}$ and $v_p(\varepsilon_r) = c_0 / \sqrt{\varepsilon_r}$.
- **Open-ended stubs (`StubCascade`)**: Any portion of the barrel extending above the entry layer or below the exit layer is cascaded outward from the junction to the open tip (including its own dielectric sections and NFP/tip $\Delta C_k$) and attached in shunt as:
  $$
  Y_{\text{stub}}(f) = \frac{C_{\text{stub}}(f)}{A_{\text{stub}}(f)}
  $$
  This naturally captures quarter-wave $S_{21}$ notches and the extra low-frequency capacitance seen in the TDR window, and vanishes cleanly when backdrilled.

### Parallel-plate radial waveguide impedance ($Z_{\text{pp}}$)

When a **single-ended** barrel traverses a dielectric layer bounded above and below by solid ground planes, the unbalanced vertical current excites a radial $TM_{z0}$ wave in the parallel-plate waveguide. `ParallelPlateCavity` in `engine/via_25d/src/parallel_plate.rs` models this using the Zhang & Fan / Rimolo–Donadio physics-based formulation:

1. **2D Helmholtz Green's function**: Between any two via posts separated by $r$ in a cavity of height $h$ and wavenumber $k = \omega \sqrt{\varepsilon_r} / c_0$:
   $$
   Z_{ij}(f) = \frac{\omega \mu_0 h}{4} H_0^{(2)}(k r_{ij}),
   \qquad
   H_0^{(2)}(x) = J_0(x) - j Y_0(x)
   $$
   evaluated in pure Rust via Abramowitz & Stegun 9.4.1–9.4.3 polynomial approximations (`bessel_j0`, `bessel_y0`, `hankel_h0_2`).
2. **Schur-complement elimination of return vias**: Shorting all return vias that span both bounding planes ($V_G = 0$) reduces the multi-port matrix to the signal barrel port:
   $$
   Z_{\text{pp}}(f) = Z_{SS}(f) - Z_{SG}(f) \, Z_{GG}(f)^{-1} \, Z_{GS}(f)
   $$
3. **Causal excess impedance without double-counting**: The DC inductance $L_{\text{pp},0}$ is computed analytically (`exact_dc_inductance_h`) from the closed-loop logarithmic kernel $L_{ij} = -\frac{\mu_0 h}{2\pi}\ln r_{ij}$ subject to $\sum I_g = -I_s$. Subtracting it yields:
   $$
   \Delta Z_{\text{pp}}(f) = Z_{\text{pp}}(f) - j\omega L_{\text{pp},0}
   $$
   which vanishes as $f \to 0$, is strictly passive ($\text{Re}[\Delta Z_{\text{pp}}(f)] \ge 0$), and is sandwiched between two half-length `BarrelLine` sections (`CascadeElement::ParallelPlateBarrel`). This preserves exact distributed vertical propagation through thick cores while adding causal radial radiation loss when return vias are sparse.

Differential pairs carry zero net monopole current, so their radial parallel-plate excitation is dipole-suppressed; they stay on `CascadeElement::BarrelLine` so vertical/radial dispersion is never double-counted.

## Synthetic Gaussian-pulse TDR and S-parameters

`ViaNetworkModel::evaluate_tdr_and_sparams` converts the cascaded ABCD matrix directly into the same `SParamResult` and `TdrResult` types that `via_3d` produces:

1. Build the same Gaussian test pulse as `via_3d` (`rf_math::recommended_gaussian_pulse` from `via.f_max_hz`), sampled on a uniform grid long enough to cover the full round-trip trace + via + stub delay without wrap-around.
2. Evaluate $(S_{11}(f), S_{21}(f))$ at every FFT frequency bin up to Nyquist.
3. Multiply the incident pulse spectrum by $S_{11}(f)$ and inverse-FFT (`irfft_real`) to obtain the reflected time-domain waveform $v_{\text{ref}}(t)$.
4. Integrate the reflected pulse into a step response $\rho(t)$ and map to impedance $Z(t) = Z_{\text{port}} \frac{1 + \rho(t)}{1 - \rho(t)}$ via `rf_math::TdrProfile`.

Because `ViaConfig::transitions` and `ViaConfig::tdr_margin_s` live in `via_design`, both `via_25d` and `via_3d` read the exact same via window and trace medians.

## Fast Joint TDR Optimiser and `via_3d` warm start

`Via25dOptimiser` (`engine/via_25d/src/optimiser.rs`) uses the same damped Gauss–Newton + Broyden Jacobian fit as `via_3d`'s `ViaOptimiser` (`engine/via_design/src/optimise.rs`, see [3D Via Optimiser](./via_3d_optimiser)), running over the synthetic 2.5D TDR via window:

1. **Trace auto-sizing**: Entry and exit trace widths are solved directly with `via_design::feed2d` to hit `target_ohms`.
2. **Body probing & refinement**: Return ring radius, differential pitch, antipad radius, and (optionally) pad diameter are probed once each and then jointly refined until `MIN_STEP`, `MAX_STALLS`, or `max_runs` is reached.

Because each 2.5D evaluation takes ~50–250 ms, a full 8–10 run optimisation finishes in **~1–2 seconds**.

`warm_start_via_3d` wraps `optimise_via_25d` (capped at 6 runs) so `via_3d`'s `ViaOptimiser::with_25d_warm_start` starts from a 2.5D-matched design instead of only scaling the 2D core impedance.

## Benchmark vs 3D FDTD

Measured across all 10 `ViaPreset`s against `via_3d` GPU FDTD at 0.1 mm resolution (`cargo test --release -p via_3d --test via_25d_benchmark -- --ignored --nocapture`):

| Preset | 2.5D time | 3D time | Speedup | Via-window TDR RMS | $S_{21}$ (2.5D / 3D) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6-layer, backdrilled | 50 ms | 69,716 ms | 1,394× | **0.56 Ω** | −0.48 / −0.26 dB |
| 6-layer, stripline to stripline | 109 ms | 19,451 ms | 179× | **1.83 Ω** | −1.28 / −1.77 dB |
| 4-layer, top to inner, differential | 185 ms | 32,261 ms | 174× | **2.36 Ω** | −0.17 / −0.24 dB |
| 6-layer, through via with stub | 170 ms | 23,714 ms | 140× | **2.51 Ω** | −24.45 / −28.08 dB |
| 4-layer, through-hole, differential | 261 ms | 29,290 ms | 112× | **2.67 Ω** | −0.08 / −0.22 dB |
| 4-layer, return ring without pour (6 ret. vias) | 144 ms | 12,431 ms | 86× | **3.00 Ω** | −0.30 / −0.10 dB |
| 2-layer, through-hole, differential | 304 ms | 31,355 ms | 103× | **3.16 Ω** | −0.03 / −3.46 dB |
| 4-layer, through-hole (2 ret. vias + RF fence) | 193 ms | 14,824 ms | 77× | **4.04 Ω** | −1.87 / −0.12 dB |
| 4-layer, top to inner (2 ret. vias + RF fence) | 112 ms | 16,555 ms | 148× | **4.24 Ω** | −1.91 / −0.13 dB |
| 2-layer, through-hole (0 planes) | 175 ms | 14,243 ms | 81× | **8.94 Ω** | −4.61 / −7.42 dB |

## Known limits and caveats

`build_caveats` in `engine/via_25d/src/runner.rs` surfaces these directly in the UI whenever they apply:

- **2-layer boards without internal ground planes**: Return current loops through the coplanar pour and discrete return vias in full 3D; there is no true coaxial or parallel-plate reference, so single-ended 2-layer TDR can diverge by ~9 Ω.
- **Open-plane $Z_{\text{pp}}$ vs RF stitching fences**: `ParallelPlateCavity` uses the infinite open-plane Green's function $H_0^{(2)}(kr)$ with the return-via ring. It intentionally omits the outer RF stitching fence (whose lossless image vias would create sharp artificial high-Q box resonances without dielectric/copper loss) and finite board-edge reflections. On fenced 4-layer presets with only 2 return vias, the 2.5D model conservatively over-predicts radial radiation loss compared to 3D FDTD.
- **Above parallel-plate cutoff**: When `f_max_hz` exceeds `via.core_cutoff_hz()`, higher-order vertical cavity modes dominate in 3D.
- **Lossless conductors & dielectrics**: Feed traces, barrels, and stubs have no skin-effect or $\tan\delta$ attenuation; only radial parallel-plate radiation contributes insertion loss.

## Extending it

| To add | Where |
| --- | --- |
| A new 2D slice or field view | Add a builder in `engine/via_25d/src/slices.rs`, append a `SolveJob` in `runner.rs`, and store it in `Via25dResults::slices` |
| A new network element in the vertical path | Add a variant to `CascadeElement` in `engine/via_25d/src/cascade.rs` and handle it in `CascadeElement::abcd` |
| Dielectric or conductor loss | Replace lossless `Abcd::tline` with complex $\gamma = \alpha + j\beta$ and complex $k$ in `ParallelPlateCavity::impedance` |
| A new tuned parameter | Add it to `ViaSearchParam` in `via_design`, then include it in `via_design::optimise::body_params`, which the 3D optimiser shares |

Update this page in the same commit when changing the model.

## Tests

| Tests | Cover |
| --- | --- |
| Unit tests in `engine/via_25d/src/parallel_plate.rs` | Bessel $J_0/Y_0$ accuracy, exact 2-wire DC inductance $L_{\text{pp},0}$, and dense-cage radiation shielding |
| `engine/via_25d/tests/via_25d_pipeline.rs` | Bare-coax excess-capacitance de-embedding, stub vs backdrill $S_{21}$ notch and TDR dip, and passivity + validity across all 10 presets |
| `engine/via_3d/tests/via_25d_benchmark.rs` (`#[ignore]`) | Full 10-preset GPU benchmark comparing `via_25d` directly against `via_3d` FDTD |
| `python/tests/test_pcb_2d.py` | Python `em_lab.via_25d` bindings, presets, slices, and TDR/S-parameter outputs |
