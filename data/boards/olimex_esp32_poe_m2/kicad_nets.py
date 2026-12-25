"""Writes `kicad_nets.json`: what a KiCad board file says about each net, for the tests to compare with.

    python kicad_nets.py ESP32-PoE_Rev_M2.kicad_pcb
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def parse(text):
    stack = [[]]
    for token in re.findall(r'"(?:[^"\\]|\\.)*"|[()]|[^\s()]+', text):
        if token == "(":
            stack.append([])
        elif token == ")":
            done = stack.pop()
            stack[-1].append(done)
        elif token.startswith('"'):
            stack[-1].append(re.sub(r"\\(.)", r"\1", token[1:-1]))
        else:
            stack[-1].append(token)
    return stack[0][0]


def children(node, kind):
    return [child for child in node if isinstance(child, list) and child and child[0] == kind]


def child(node, kind):
    return children(node, kind)[0]


def main():
    board = parse(Path(sys.argv[1]).read_text(encoding="utf-8"))
    assert not children(board, "arc"), "curved traces aren't measured"
    names = {net[1]: net[2].replace("{slash}", "/") for net in children(board, "net")}
    nets = defaultdict(lambda: {"trace_mm": defaultdict(float), "vias": 0, "pins": set()})
    for segment in children(board, "segment"):
        (x0, y0), (x1, y1) = (map(float, child(segment, end)[1:3]) for end in ("start", "end"))
        net = nets[names[child(segment, "net")[1]]]
        net["trace_mm"][child(segment, "layer")[1]] += ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    for via in children(board, "via"):
        nets[names[child(via, "net")[1]]]["vias"] += 1
    for footprint in children(board, "footprint"):
        part = next(text[2] for text in children(footprint, "fp_text") if text[1] == "reference")
        for pad in children(footprint, "pad"):
            for net in children(pad, "net"):
                nets[names[net[1]]]["pins"].add(f"{part}.{pad[1]}")
    lines = []
    for name, net in sorted(nets.items()):
        trace_mm = {layer: round(length, 3) for layer, length in sorted(net["trace_mm"].items())}
        value = {"trace_mm": trace_mm, "vias": net["vias"], "pins": sorted(net["pins"])}
        lines.append(f"  {json.dumps(name)}: {json.dumps(value)}")
    text = "{\n" + ",\n".join(lines) + "\n}\n"
    Path(__file__).with_name("kicad_nets.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
