"""Lets a model that can only run commands use the assistant of an app without a window, with a pretend user.

    python assistant_trial.py <file> intro                What the model is told, and its tools
    python assistant_trial.py <file> <tool> '<json>'      Calls a tool
    python assistant_trial.py <file> tell '<text>'        Says something to the user
    python assistant_trial.py <file> user '<line>' ...    Does something as the user: `click Stop`, `set W on L1 = 0.3`

`<file>` is one of `ASSISTANT_FILES`, see "Testing the assistant" in web_app/docs/guide/testing.md. What was said and done
goes to `<file>.log`.

While a tool waits, the user does what its card says. They press Apply on a proposal, or what the next line of
`<file>.plan` says: `Dismiss`, `Apply and run 3D`, `tick, Apply` to let the model go on without asking, or `nothing`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
PROGRAM = ROOT / "target" / "release" / ("workbench_app.exe" if os.name == "nt" else "workbench_app")
WITHOUT_ASKING = "Apply the next changes on this tab without asking"
# How long the user takes to read a card
READS_S = 3.0


class Trial:
    def __init__(self, file: Path) -> None:
        self.file = file
        self.plan = file_named(file, ".plan")
        self.steps = file_named(file, ".steps")

    def note(self, text: str) -> None:
        with file_named(self.file, ".log").open("a", encoding="utf-8") as log:
            log.write(text + "\n")

    def ask(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Starts the MCP server for one request, as the AI program of a user does for many."""
        program = os.environ.get("WORKBENCH_APP", str(PROGRAM))
        request = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        run = subprocess.run(
            [program, "mcp"],
            input=json.dumps(request) + "\n",
            env={**os.environ, "IMPEDANCE_LAB_ASSISTANT": str(self.file)},
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=True,
        )
        result: dict[str, Any] = json.loads(run.stdout)["result"]
        return result

    def act(self, lines: list[str]) -> None:
        """What the user does. The app takes the file away once it is done."""
        new = file_named(self.file, ".user.new")
        new.write_text("\n".join(lines), encoding="utf-8")
        # At once, or the app could read half of it
        new.replace(file_named(self.file, ".user"))

    def intro(self) -> str:
        text = str(self.ask("initialize", {})["instructions"]) + "\n\nTools:"
        for tool in self.ask("tools/list", {})["tools"]:
            schema = tool["inputSchema"]
            text += f"\n- {tool['name']}: {tool['description']}"
            text += f"\n  inputs: {json.dumps(schema['properties'])} needed: {schema.get('required', [])}"
        return text

    def call(self, tool: str, args: dict[str, Any]) -> str:
        if tool == "guide":
            self.steps.write_text(json.dumps(args.get("steps", [])), encoding="utf-8")
        elif tool == "propose":
            self.steps.unlink(missing_ok=True)
        start, is_over = time.monotonic(), threading.Event()
        user = threading.Thread(target=self.follow_cards, args=(is_over,))
        user.start()
        try:
            result = self.ask("tools/call", {"name": tool, "arguments": args})
        finally:
            is_over.set()
            user.join()
        content = result["content"][0]
        text = str(content.get("text", "(a picture, which can't be shown here)"))
        if text.startswith(("The user applied", "The user pressed Apply", "The user dismissed")):
            self.plan.write_text("\n".join(self.decisions()[1:]), encoding="utf-8")
        error = " ERROR" if result.get("isError") else ""
        args_text = json.dumps(args, ensure_ascii=False)
        self.note(f"\nCALL {tool} {args_text} ({time.monotonic() - start:.1f} s){error}\n{text}")
        return text

    def decisions(self) -> list[str]:
        """What the user does with the next proposals."""
        text = self.plan.read_text(encoding="utf-8") if self.plan.exists() else ""
        return [line for line in text.splitlines() if line.strip()]

    def follow_cards(self, is_over: threading.Event) -> None:
        """Does what the card says that is there, until the tool has answered."""
        presses = (self.decisions() or ["Apply"])[0].split(",")
        clicks = [WITHOUT_ASKING if press.strip() == "tick" else press.strip() for press in presses]
        decide = ["at Suggested changes", *(f"click {click}" for click in clicks if click != "nothing")]
        steps = json.loads(self.steps.read_text(encoding="utf-8")) if self.steps.exists() else []
        guided: list[str] = []
        # The last one first, or a step that is done would bring the next one within the same look
        for number, step in reversed(list(enumerate(steps, 1))):
            guided += [f"at Step {number} of {len(steps)}", *do_step(step)]
        while not is_over.wait(READS_S):
            self.act([*decide, *guided])


def file_named(file: Path, end: str) -> Path:
    return file.with_name(file.name + end)


def do_step(step: dict[str, Any]) -> list[str]:
    """What the user does for a step of a guide."""
    quoted = re.search(r'"([^"]+)"', str(step["control"]))
    control = quoted.group(1) if quoted else str(step["control"]).strip()
    value = str(step.get("value") or "")
    if not value or value.lower() in ("on", "off", "true", "false"):
        return [f"click {control}"]
    if number := re.fullmatch(r"(-?[\d.]+)\s*\D{0,3}", value):
        return [f"set {control} = {number.group(1)}"]
    # A list, and what to pick from it
    return [f"click {control}", f"click {value}"]


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    # Otherwise Windows can't print "Ω"
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    trial, what, rest = Trial(Path(sys.argv[1]).resolve()), sys.argv[2], sys.argv[3:]
    if what == "intro":
        print(trial.intro())
    elif what == "tell":
        trial.note("\nTELL " + " ".join(rest))
        print("The user has read it.")
    elif what == "user":
        trial.note("USER " + "; ".join(rest))
        log = file_named(trial.file, ".log")
        before = log.stat().st_size
        trial.act(rest)
        time.sleep(1.0)
        # The app notes there what it can't find
        with log.open("rb") as new:
            new.seek(before)
            print(new.read().decode("utf-8").strip() or "Done")
    else:
        try:
            args = json.loads(rest[0]) if rest else {}
        except json.JSONDecodeError as e:
            sys.exit(f"The inputs aren't JSON: {e}")
        print(trial.call(what, args))


if __name__ == "__main__":
    main()
