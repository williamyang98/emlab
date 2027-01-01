"""Runs every Python snippet in the docs, and compares what it prints with what the docs say.

Snippets of one page run in order and share their names, as a reader would run them. A snippet shows
its output as comments, `# 50.9 ohm`; numbers may differ a little, as GPUs round differently. One
that should not run is fenced as ` ```python no-run `.
"""

from __future__ import annotations

import contextlib
import io
from pathlib import Path
import re

import pytest

from em_lab import _native

ROOT = Path(__file__).resolve().parents[3]
PAGES = [
    "README.md",
    "engine/em_lab_py/README.md",
    *sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "web_app/docs/python").glob("*.md")),
]
SNIPPET = re.compile(r"^```python(?P<flags>[^\n]*)\n(?P<code>.*?)^```$", re.MULTILINE | re.DOTALL)
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
RELATIVE_TOLERANCE = 0.03


def same_output(printed: str, shown: str) -> bool:
    """Whether two lines agree, up to a small difference in their numbers."""
    if NUMBER.sub("#", printed) != NUMBER.sub("#", shown):
        return False
    pairs = zip(NUMBER.findall(printed), NUMBER.findall(shown))
    # One unit in the last digit shown is always allowed
    digits = [10.0 ** -len(b.partition(".")[2]) for b in NUMBER.findall(shown)]
    return all(
        float(a) == pytest.approx(float(b), rel=RELATIVE_TOLERANCE, abs=1.01 * digit)
        for (a, b), digit in zip(pairs, digits)
    )


@pytest.mark.parametrize("page", PAGES)
def test_snippets_run_and_print_what_the_page_says(page: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)  # where the paths in the pages start
    text = (ROOT / page).read_text(encoding="utf-8")
    snippets = [m for m in SNIPPET.finditer(text) if "no-run" not in m["flags"]]
    assert snippets, "the page has no Python snippets: was the fence renamed?"
    names: dict[str, object] = {"__name__": "__main__"}
    for snippet in snippets:
        if not _native.HAS_UI and "import ui" in snippet["code"]:
            continue
        line = text.count("\n", 0, snippet.start("code"))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            # Blank lines first, so that tracebacks show the page's line numbers
            exec(compile("\n" * line + snippet["code"], page, "exec"), names)
        comments = re.findall(r"^# (.*)$", snippet["code"], re.MULTILINE)
        for printed in out.getvalue().splitlines():
            assert any(same_output(printed, shown) for shown in comments), (
                f"{page}:{line + 1} prints {printed!r}, which is not in the snippet's comments"
            )
