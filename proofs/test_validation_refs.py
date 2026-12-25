"""
Verify that `web_app/docs/validation/` covers what the physics is compared with:
every page is in its index, and every 3D scenario, test board, saved curve and
measured case is named on one of its pages.

That the paths on these pages exist is checked by `test_doc_paths.py`.
"""

from __future__ import annotations
from pathlib import Path
import re

INDEX_LINK_RE = re.compile(r"\]\(\./(\w+)\)")


def find_cases(repo_root: Path) -> list[str]:
    """Paths from the root of the repository, with `/`."""
    scenarios = (repo_root / "engine" / "ec_fdtd_scenarios" / "src" / "cases").glob("*.rs")
    data = repo_root / "data"
    paths = [
        *(path for path in scenarios if path.stem != "mod"),
        *(path for path in (data / "boards").glob("*") if path.is_dir()),
        *(data / "simulated").glob("*/*.json"),
        *(path.parent for path in (data / "measured").glob("*/*/case.json")),
    ]
    return sorted(path.relative_to(repo_root).as_posix() for path in paths)


def test() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    docs_dir = repo_root / "web_app" / "docs" / "validation"
    index_path = docs_dir / "index.md"
    if not index_path.is_file():
        print(f"[ERROR] Missing {index_path}")
        return 1

    texts = {path.stem: path.read_text(encoding="utf-8") for path in sorted(docs_dir.glob("*.md"))}
    errors = 0

    pages = set(texts) - {"index"}
    for page in sorted(pages - set(INDEX_LINK_RE.findall(texts["index"]))):
        print(f"[ERROR] {page}.md is not listed in web_app/docs/validation/index.md")
        errors += 1

    cases = find_cases(repo_root)
    if not cases:
        print("[ERROR] Found no scenarios or cases: have their folders moved?")
        errors += 1
    for case in cases:
        if not any(f"`{case}`" in text for text in texts.values()):
            print(f"[ERROR] No page in web_app/docs/validation/ names `{case}`: say what it is compared with")
            errors += 1

    print(f"Loaded {len(pages)} validation docs from web_app/docs/validation/")
    print(f"Checked that {len(cases)} scenarios and cases are listed ({errors} errors)")
    return errors


if __name__ == "__main__":
    raise SystemExit(0 if test() == 0 else 1)
