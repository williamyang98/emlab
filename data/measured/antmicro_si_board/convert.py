"""Makes the cases in this folder from Antmicro's files. Run `python data/fetch.py gerber2ems` first.

    python data/measured/antmicro_si_board/convert.py

- The Gerber files are copied as they are.
- The drill file is moved: its zero is the lower left corner of the board, that of the Gerber files isn't.
- The stackup becomes a Gerber job file.
- The measurement becomes a Touchstone file, with the same digits.
- `case.json` is written from `CASES` below.
"""

import csv
import json
import re
import shutil
from pathlib import Path
from typing import Any

HERE = Path(__file__).parent
SOURCE = HERE.parents[1] / "raw" / "gerber2ems"
PREFIX = "si-simulation-test-board"
LAYERS = ("F_Cu", "In1_Cu", "In2_Cu", "B_Cu", "F_Mask", "B_Mask", "Edge_Cuts")
# The files of a case name only the layers that Antmicro simulated. This one names all four.
STACKUP = SOURCE / "examples" / "differential" / "fab" / "stackup.json"

# What a test needs to know that isn't in the board files. The ends are those of the trace.
CASES = {
    "stub_short": {"net": "Net-(J10-Pad1)", "layer": "F.Cu", "port_1_mm": [100.4, -96.0], "port_2_mm": [138.0, -96.0]},
}

# Antmicro doesn't say. The importer takes the same value where a KiCad board has none.
MASK_ER = 3.5


def corner_mm(edge_cuts: str) -> tuple[float, float]:
    """The lower left corner of the board outline."""
    assert "%FSLAX46Y46*%" in edge_cuts and "%MOMM*%" in edge_cuts
    points = re.findall(r"^X(-?\d+)Y(-?\d+)D0[12]\*$", edge_cuts, re.MULTILINE)
    return min(int(x) for x, _ in points) / 1e6, min(int(y) for _, y in points) / 1e6


def move_drills(drills: str, by_mm: tuple[float, float]) -> str:
    def moved(match: re.Match[str]) -> str:
        return f"X{float(match[1]) + by_mm[0]:.3f}Y{float(match[2]) + by_mm[1]:.3f}"

    assert "METRIC" in drills
    return re.sub(r"^X(-?[\d.]+)Y(-?[\d.]+)$", moved, drills, flags=re.MULTILINE)


def job_file(stackup: dict[str, Any]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    copper = [layer["name"] for layer in stackup["layers"] if layer["type"] == "copper"]
    for layer in stackup["layers"]:
        name, thickness = layer["name"], layer["thickness"]
        if thickness is None:
            continue
        if layer["type"] == "copper":
            rows.append({"Type": "Copper", "Thickness": thickness, "Name": name})
        elif name.endswith(".Mask"):
            row = {"Type": "SolderMask", "Thickness": thickness, "Material": "Soldermask"}
            rows.append({**row, "DielectricConstant": str(MASK_ER), "Name": name})
        else:
            above = sum(row["Type"] == "Copper" for row in rows)
            row = {"Type": "Dielectric", "Thickness": thickness, "Material": layer["material"]}
            row |= {"DielectricConstant": str(layer["epsilon"]), "LossTangent": str(layer["lossTangent"])}
            rows.append({**row, "Name": f"{copper[above - 1]}/{copper[above]}"})
    return {
        "Header": {"Comment": "Written by convert.py, not published by Antmicro: see README.md"},
        "GeneralSpecs": {
            "ProjectId": {"Name": PREFIX},
            "LayerNumber": len(copper),
            "BoardThickness": round(sum(row["Thickness"] for row in rows), 3),
        },
        "MaterialStackup": rows,
    }


def touchstone(vna: Path) -> str:
    """S11 of a `vna.csv`. Its impedance columns are left out, as they are the same thing in other units."""
    lines = ["! Measured by Antmicro: see README.md", "! From " + vna.relative_to(SOURCE).as_posix(), "# MHz S RI R 50"]
    with vna.open(newline="") as file:
        for row in csv.DictReader(file):
            s11 = complex(float(row["re(S11)"]), float(row["im(S11)"]))
            z = complex(float(row["re(Z)"]), float(row["im(Z)"]))
            # The columns are rounded
            assert abs((z - 50) / (z + 50) - s11) < 1e-3, row
            lines.append(f"{row['Freq (MHz)']} {row['re(S11)']} {row['im(S11)']}")
    return "\n".join(lines) + "\n"


def write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def convert(case: str) -> None:
    example, out = SOURCE / "examples" / case, HERE / case
    gerbers = out / "gerbers"
    gerbers.mkdir(parents=True, exist_ok=True)
    for layer in LAYERS:
        shutil.copyfile(example / "fab" / f"{PREFIX}-{layer}.gbr", gerbers / f"{PREFIX}-{layer}.gbr")
    corner = corner_mm((gerbers / f"{PREFIX}-Edge_Cuts.gbr").read_text())
    write(gerbers / f"{PREFIX}-PTH.drl", move_drills((example / "fab" / f"{PREFIX}-PTH.drl").read_text(), corner))
    write(gerbers / f"{PREFIX}.gbrjob", json.dumps(job_file(json.loads(STACKUP.read_text())), indent=2) + "\n")
    write(out / "measured.s1p", touchstone(example / "vna.csv"))
    write(out / "case.json", json.dumps(CASES[case], indent=2) + "\n")


def main() -> None:
    if not SOURCE.is_dir():
        raise SystemExit("There are no files to convert. Run `python data/fetch.py gerber2ems` first.")
    shutil.copyfile(SOURCE / "LICENSE", HERE / "LICENSE")
    for case in CASES:
        convert(case)


if __name__ == "__main__":
    main()
