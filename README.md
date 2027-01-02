<p align="center">
  <a href="https://github.com/williamyang98/emlab/actions/workflows/native_app.yml"><img src="https://github.com/williamyang98/emlab/actions/workflows/native_app.yml/badge.svg" alt="native_app_workflow_status"></a>
  <a href="https://github.com/williamyang98/emlab/actions/workflows/github_pages.yml"><img src="https://github.com/williamyang98/emlab/actions/workflows/github_pages.yml/badge.svg" alt="github_pages_workflow_status"></a>
  <a href="https://github.com/williamyang98/emlab/actions/workflows/linter.yml"><img src="https://github.com/williamyang98/emlab/actions/workflows/linter.yml/badge.svg" alt="linter_workflow_status"></a>
</p>

**DISCLOSURE**: Most of this code was written or at least heavily co-written with AI agents

# Impedance Lab

Calculates the impedance of traces and vias on circuit boards, how a current heats a board, and where an antenna radiates to. At its
core is a 3D electromagnetic field solver (EC-FDTD) that runs on the GPU, with faster 2D and 2.5D solvers beside it. It is written in
Rust on WebGPU, and runs on the desktop, in the browser and from Python.

<p align="center">
  <a href="https://williamyang98.github.io/emlab/"><strong>Try it in your browser</strong></a>
  ·
  <a href="https://williamyang98.github.io/emlab/docs/">Docs</a>
  ·
  <a href="https://williamyang98.github.io/emlab/docs/python/">Python library</a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/dc_power_dark.png">
  <img alt="A four-layer board in 3D, coloured by the current in its copper and vias, with the loads and the results beside it" src="web_app/docs/public/screenshots/dc_power_light.png">
</picture>

## What it does

- **Transmission lines**: design a microstrip, stripline, pair or coplanar line, over solid or hatched planes. A 2D solver follows
  every edit, and a 3D simulation checks it.
- **Vias**: design single and differential vias with their return vias, and let the optimiser tune them until the TDR curve is at the
  target.
- **Boards from KiCad or Gerber files**: see the impedance along any trace, and the voltage drop, the current in each via and the
  temperature from supply to load.
- **Antennas**: design an inverted-F for Bluetooth, straight or folded, a patch or a slot, tune its length to a frequency, and see how well it
  matches, how much it loses and where it radiates to. Or steer the beam of a phased array live.
- **Tests**: run more than 150 scenarios in the app, each checked against a known answer.

<table>
  <tr>
    <td width="50%">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/trace_impedance_dark.png">
        <img alt="A USB pair on an imported board, with its impedance along the way" src="web_app/docs/public/screenshots/trace_impedance_light.png">
      </picture>
      <p align="center">Impedance along a pair of an imported board</p>
    </td>
    <td width="50%">
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/via_dark.png">
        <img alt="The via designer with a stackup, a 3D preview, and the results of both solvers" src="web_app/docs/public/screenshots/via_light.png">
      </picture>
      <p align="center">Via designer</p>
    </td>
  </tr>
  <tr>
    <td>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/workbench_3d_dark.png">
        <img alt="The electric field of a pulse on its way through a via" src="web_app/docs/public/screenshots/workbench_3d_light.png">
      </picture>
      <p align="center">A pulse on its way through a via, in 3D</p>
    </td>
    <td>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/transmission_line_dark.png">
        <img alt="The transmission line designer with a stackup, its sizes, and the results of both solvers" src="web_app/docs/public/screenshots/transmission_line_light.png">
      </picture>
      <p align="center">Transmission line designer</p>
    </td>
  </tr>
  <tr>
    <td>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/antenna_dark.png">
        <img alt="The antenna designer with an inverted-F, its sizes, and how well it matches" src="web_app/docs/public/screenshots/antenna_light.png">
      </picture>
      <p align="center">Antenna designer</p>
    </td>
    <td>
      <picture>
        <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/phased_array_dark.png">
        <img alt="An array of 4 x 4 patches, and the lobe of its steered beam in 3D" src="web_app/docs/public/screenshots/phased_array_light.png">
      </picture>
      <p align="center">Phased array with a steered beam</p>
    </td>
  </tr>
</table>

## Run the desktop app

Needs [Rust](https://rustup.rs) 1.95+ and a GPU with Vulkan, DirectX 12, Metal or OpenGL:

```bash
cargo run --release -p workbench_app
```

Or use the same app [in your browser](https://williamyang98.github.io/emlab/), if it has WebGPU.

## Connect an AI agent

Your own AI agent can see the desktop app over MCP, show you where to click, and suggest values that you apply or not:

1. Start the app with `cargo run --release -p workbench_app`. The robot at the top right shows if an agent is connected.
2. Add it to your agent, once. Click the robot to copy this for Claude Code, with the full path of the app:
   ```bash
   claude mcp add impedance-lab -- "<repository>/target/release/workbench_app" mcp
   ```
3. Ask it something, such as "How do I get 50 ohm?"

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="web_app/docs/public/screenshots/ai_agents_dark.png">
  <img width="590" alt="The robot at the top right of the app with a ring around it, and its window with the command that connects Claude Code" src="web_app/docs/public/screenshots/ai_agents_light.png">
</picture>

[Connect an AI Agent](https://williamyang98.github.io/emlab/docs/guide/connect_an_agent.html) has the steps for other programs, what
the agent can see, and what to do if it doesn't connect. The version in the browser can't connect to one.

## Use it from Python

```python
from em_lab import transmission_line_2d
from em_lab.line_design import LineConfig
from em_lab.pcb_stackup import COPPER_OZ_M, PcbStackup

board = PcbStackup.microstrip_2layer(0.8e-3, 4.4, COPPER_OZ_M)
trace = LineConfig(stackup=board, width_m=1.5e-3)
print(f"{transmission_line_2d.solve(trace).tem.z0_ohms:.1f} ohm")
# 50.9 ohm
```

- [Guide](https://williamyang98.github.io/emlab/docs/python/): how to install it, and what it can do
- [API reference](https://williamyang98.github.io/emlab/docs/python/api/): every module, class and function
- [Examples](engine/em_lab_py/examples/): complete scripts

## How it is checked

Results are compared with formulas, other solvers and measurements, as tests and on the Tests page of the app.
[Validation](https://williamyang98.github.io/emlab/docs/validation/) says how close they are, and what is still missing.

## Contributing

[CONTRIBUTING.md](CONTRIBUTING.md) has the build, the layout of the code and the checks. The
[architecture](https://williamyang98.github.io/emlab/docs/guide/architecture.html) says how it fits together.

## License

See [LICENSE.txt](LICENSE.txt).
