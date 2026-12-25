"""Makes the cases in this folder from Impedora's files. Run `python data/fetch.py impedora` first.

    python data/simulated/impedora_vias/convert.py

Impedora solved half of a via each time: from the end of a trace to a coaxial port in the hole of a ground plane. Our
solvers need a trace at both ends. So this script

1. takes the ports and traces out of each half, with Impedora's runs of the same traces without a via,
2. joins two halves with the same drill and holes where their coaxial ports are,
3. writes the S-parameters from the middle of the barrel on one layer to the middle of the barrel on the other.

The README says what this leaves uncertain. It is estimated here, and written to `cases.json`.
"""

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).parent
SOURCE = HERE.parents[1] / "raw" / "impedora"

# Each via as the ids of its two halves: from the top layer, and to the bottom or an inner layer
VIAS = {
    "ms1_ms1": "Through the board, 50 Ω microstrips at both ends",
    "ms1a_ms1a": "As ms1_ms1, with holes in the planes no larger than the pads",
    "ms1b_ms1b": "As ms1_ms1, with larger holes in the planes",
    "ms2_ms2": "Through a thinner board with a thinner drill",
    "ms2a_ms2a": "As ms2_ms2, with holes in the planes no larger than the pads",
    "ms2b_ms2b": "As ms2_ms2, with larger holes in the planes",
    "ms1_bl1": "Blind, from the top to a stripline",
    "ms2_bl2": "Blind, from the top to a stripline close below a plane",
    "ms2_bl5": "Blind, from the top to a stripline close above a plane",
    "ms1_th1": "To a stripline, and 0.8 mm further as a stub",
    "ms2_th2": "To a stripline, and 1.3 mm further as a stub",
    "md1_md1": "A pair through the board, microstrips at both ends",
}

# Impedora's runs are at 1 to 50 GHz. The ports can be taken out up to here.
FREQS_GHZ = np.arange(1, 31)
OMEGA = 2e9 * np.pi * FREQS_GHZ
LIGHT_M_S = 299_792_458.0
PORT_OHMS = 50.0
# The mesh with fine cells along the edges of traces, and the best one without
MESHES = ("edge", "fine")

Array = np.ndarray[Any, np.dtype[Any]]


def load(name: str, key: str) -> dict[str, dict[str, Any]]:
    entries = json.loads((SOURCE / "fullwave" / name).read_text(encoding="utf-8"))[key]
    return {entry["id"]: entry for entry in entries}


HALVES = load("cases.json", "cases")
RUNS = load("results.json", "results")


def s11_s21(name: str, mesh: str) -> tuple[Array, Array]:
    """Of a run whose first port is driven. Of a pair, for opposite voltages on its two conductors."""
    run = RUNS[name]["runs"][mesh]
    assert run["f"][: len(FREQS_GHZ)] == FREQS_GHZ.tolist()
    values = np.array(run["S"])[: len(FREQS_GHZ), :, 0]
    s = values[..., 0] + 1j * values[..., 1]
    if s.shape[1] == 4:
        return s[:, 0] - s[:, 1], s[:, 2] - s[:, 3]
    return s[:, 0], s[:, 1]


# The 2-ports below are ABCD matrices, one for each frequency


def abcd(a: Any, b: Any, c: Any, d: Any) -> Array:
    a, b, c, d = (np.broadcast_to(x, OMEGA.shape).astype(complex) for x in (a, b, c, d))
    return np.stack([np.stack([a, b], -1), np.stack([c, d], -1)], -2)


def turned(m: Array) -> Array:
    """The same 2-port from its other end."""
    return abcd(m[:, 1, 1], m[:, 0, 1], m[:, 1, 0], m[:, 0, 0])


def to_s(m: Array) -> tuple[Array, Array, Array]:
    """S11, S21 and S22. S12 is the same as S21."""
    a, b, c, d = m[:, 0, 0], m[:, 0, 1] / PORT_OHMS, m[:, 1, 0] * PORT_OHMS, m[:, 1, 1]
    total = a + b + c + d
    return (a + b - c - d) / total, 2 / total, (-a + b - c + d) / total


def from_s(s11: Array, s21: Array, s22: Array) -> Array:
    return abcd(
        ((1 + s11) * (1 - s22) + s21**2) / (2 * s21),
        ((1 + s11) * (1 + s22) - s21**2) / (2 * s21) * PORT_OHMS,
        ((1 - s11) * (1 - s22) - s21**2) / (2 * s21) / PORT_OHMS,
        ((1 - s11) * (1 + s22) + s21**2) / (2 * s21),
    )


@dataclass(frozen=True)
class Launch:
    """A port and the trace behind it, as they are in the 3D runs."""

    port: Array
    ohms: float
    gamma: Array
    # The largest difference in S from the runs that it was fitted to, up to each frequency
    residual: Array

    def line(self, length_m: float) -> Array:
        angle = self.gamma * length_m
        return abcd(np.cosh(angle), self.ohms * np.sinh(angle), np.sinh(angle) / self.ohms, np.cosh(angle))


@cache
def launch(name: str, mesh: str) -> Launch:
    """Fitted to the runs of the trace alone, at twice the length of the trace and at once its length."""
    half = HALVES[name]
    trace = half.get("launch") or half["exit"]
    er = half["cavities"][0]["er"]

    def of(p: Array) -> Launch:
        c1, l, c2, ohms, eps, eps_rise, loss = p
        shunt = [abcd(1, 0, 1j * OMEGA * c * 1e-14, 1) for c in (c1, c2)]
        port = shunt[0] @ abcd(1, 1j * OMEGA * l * 1e-11, 0, 1) @ shunt[1]
        ratio = FREQS_GHZ / 50
        gamma = 1j * OMEGA * np.sqrt(eps + eps_rise * ratio**2) / LIGHT_M_S + loss * ratio
        return Launch(port, 10 * ohms, gamma, np.empty(0))

    def difference(p: Array) -> Array:
        fit, parts = of(p), []
        for run, lengths in (("thru", 2), ("thru-half", 1)):
            whole = fit.port @ fit.line(lengths * trace["len"] * 1e-3) @ turned(fit.port)
            parts += [ours - theirs for ours, theirs in zip(to_s(whole), s11_s21(f"{name}-{run}", mesh))]
        return np.array(parts)

    def residuals(p: Array) -> Array:
        d = difference(p).ravel()
        return np.concatenate([d.real, d.imag])

    start = [0.1, 0.5, 0.1, 5.0, er if "exit" in half else 0.7 * er, 0.1, 0.1]
    p = least_squares(residuals, np.array(start))
    fit = of(p)
    return Launch(fit.port, fit.ohms, fit.gamma, np.maximum.accumulate(np.abs(difference(p)).max(0)))


def least_squares(residuals: Any, x: Array) -> Array:
    """Levenberg and Marquardt's."""
    damping, y = 1e-3, residuals(x)
    for _ in range(60):
        jacobian = np.stack([(residuals(x + step) - y) / 1e-5 for step in 1e-5 * np.eye(len(x))], 1)
        square = jacobian.T @ jacobian
        while damping < 1e9:
            moved = x - np.linalg.solve(square + damping * np.diag(np.diag(square) + 1e-9), jacobian.T @ y)
            if (new := residuals(moved)) @ new < y @ y:
                x, y, damping = moved, new, damping / 5
                break
            damping *= 4
        else:
            break
    return x


def without_trace(name: str, mesh: str, s22_off: complex = 0) -> Array:
    """A half of a via, from the middle of the barrel on the layer of the trace to the coaxial port.

    Impedora only has S11 and S21. S22 follows from them if nothing is lost. What is lost here is radiated, and
    `s22_off` times that is added to S22, to see how much it matters.
    """
    half = HALVES[name]
    s11, s21 = s11_s21(name, mesh)
    lost = 1 - np.abs(s11) ** 2 - np.abs(s21) ** 2
    m = from_s(s11, s21, -s21 / s21.conj() * s11.conj() + s22_off * lost)
    if "exit" in half:
        # The coaxial port is the first one
        m = turned(m)
    end = launch(half.get("thru", name), mesh)
    trace = half.get("launch") or half["exit"]
    return np.asarray(np.linalg.inv(end.port @ end.line(trace["len"] * 1e-3)) @ m)


def joined(name: str, mesh: str, s22_off: complex = 0) -> Array:
    top, bottom = name.split("_")
    return without_trace(top, mesh, s22_off) @ turned(without_trace(bottom, mesh, s22_off))


def uncertainty(name: str) -> Array:
    """How much S could be off, up to each frequency."""

    def off_by(m: Array) -> Array:
        return np.max([np.abs(a - b) for a, b in zip(to_s(m), to_s(joined(name, MESHES[0])))], 0)

    mesh = off_by(joined(name, MESHES[1]))
    s22 = np.max([off_by(joined(name, MESHES[0], way)) for way in (1, -1, 1j, -1j)], 0)
    ports = np.max([launch(HALVES[h].get("thru", h), MESHES[0]).residual for h in name.split("_")], 0)
    return np.asarray(np.maximum.accumulate(mesh + s22 + ports))


def layers(name: str) -> list[dict[str, Any]]:
    """From the top. The planes that the halves are joined at become one."""
    top, bottom = (HALVES[half] for half in name.split("_"))

    def plane(count: int = 1) -> dict[str, Any]:
        return {"kind": "plane", "thickness_mm": round(count * top["planeT"], 6)}

    def dielectric(h: float) -> dict[str, Any]:
        return {"kind": "dielectric", "thickness_mm": round(h, 6), "epsilon_r": top["cavities"][0]["er"]}

    signal = {"kind": "signal", "thickness_mm": 0.0}

    def cavities(half: dict[str, Any]) -> list[dict[str, Any]]:
        """All below the top plane, down to the bottom plane."""
        out = []
        trace_in = half["exit"].get("pair", len(half["cavities"]) - 1) if "exit" in half else None
        for i, cavity in enumerate(half["cavities"]):
            if i == trace_in:
                depth = half["exit"]["depth"]
                out += [dielectric(depth), signal, dielectric(cavity["h"] - depth), plane()]
            else:
                out += [dielectric(cavity["h"]), plane()]
        return out

    launch_above = [signal, dielectric(top["launch"]["h"]), plane()]
    if "launch" in bottom:
        below = [*cavities(bottom)[:-1], *reversed(launch_above)]
    else:
        below = cavities(bottom)
    return [*launch_above, *cavities(top)[:-1], plane(2), *below]


def return_vias(name: str) -> list[list[float]]:
    """Their centres from the middle of the via. The traces run along x, that of the top layer towards -x."""
    top, bottom = (HALVES[half] for half in name.split("_"))
    count, distance = top["ground"]["n"], top["ground"]["dist"]
    if "diff" in top:
        assert count == 2
        y = top["diff"]["pitch"] / 2 + distance
        return [[0.0, round(y, 4)], [0.0, round(-y, 4)]]
    # Impedora turns the ring where a trace is between the planes. Above them it makes no difference.
    turn = np.pi / count if "exit" in bottom else 0
    out = [[distance * f(turn + 2 * np.pi * i / count) for f in (np.cos, np.sin)] for i in range(count)]
    if "exit" in bottom:
        # Round the port at the end of the stripline
        x, y = bottom["exit"]["len"], bottom["exit"]["w"] / 2 + 0.25
        out += [[x, y], [x, -y], [x + y, 0.0]]
    return [[round(float(v), 4) + 0.0 for v in via] for via in out]


def case(name: str) -> dict[str, Any]:
    top, bottom = (HALVES[half] for half in name.split("_"))
    for key in ("drill", "antipad", "planeT", "tanD"):
        assert top[key] == bottom[key], (name, key)
    assert {k: top["ground"][k] for k in ("n", "dist")} == {k: bottom["ground"][k] for k in ("n", "dist")}
    assert top["tanD"] == 0
    ends = top["launch"], bottom.get("launch") or bottom["exit"]
    assert ends[0]["pad"] == ends[1]["pad"]
    is_through = "launch" in bottom or bottom["exit"].get("stub") is None
    off = uncertainty(name)
    return {
        "title": VIAS[name],
        "layers": layers(name),
        "is_through": is_through,
        "drill_mm": top["drill"],
        "pad_mm": ends[0]["pad"],
        "antipad_mm": top["antipad"],
        **({"pitch_mm": top["diff"]["pitch"]} if "diff" in top else {}),
        "return_vias_mm": return_vias(name),
        "trace_widths_mm": [end["w"] for end in ends],
        "trace_lengths_mm": [end["len"] for end in ends],
        "uncertainty": {f"{ghz} GHz": round(float(off[FREQS_GHZ == ghz][0]), 3) for ghz in (10, 20, 30)},
    }


def touchstone(name: str) -> str:
    is_pair = "diff" in HALVES[name.split("_")[0]]
    lines = [
        f"! {VIAS[name]}",
        "! From Impedora's 3D runs (Palace), Impedora validation data, impedora.com, CC BY 4.0.",
        f"! Changed by us: {' and '.join(name.split('_'))} joined, ports and traces taken out. See README.md.",
    ]
    if is_pair:
        lines.append("! For opposite voltages on the two vias of the pair (Sdd)")
    lines.append(f"# GHz S RI R {2 * PORT_OHMS if is_pair else PORT_OHMS:g}")
    s11, s21, s22 = to_s(joined(name, MESHES[0]))
    for row in zip(FREQS_GHZ, s11, s21, s21, s22):
        lines.append(" ".join([str(row[0]), *(f"{part:.6f}" for s in row[1:] for part in (s.real, s.imag))]))
    return "\n".join(lines) + "\n"


def main() -> None:
    cases = {name: case(name) for name in VIAS}
    text = json.dumps(cases, indent=2, ensure_ascii=False)
    (HERE / "cases.json").write_text(text + "\n", encoding="utf-8", newline="\n")
    for name in VIAS:
        (HERE / f"{name}.s2p").write_text(touchstone(name), encoding="utf-8", newline="\n")
        print(name, cases[name]["uncertainty"])


if __name__ == "__main__":
    main()
