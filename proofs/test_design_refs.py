"""
Verify that all `@design(<page>)` annotations across the repository match a
corresponding `web_app/docs/design/<page>.md` document, and that every design
document is listed in `web_app/docs/design/index.md` and annotated in the code
it describes.
"""

from __future__ import annotations
from pathlib import Path
import re

from .test_pitfall_refs import iter_source_files

DESIGN_ANNOTATION_RE = re.compile(r"@design\((\w+)\)")
DESIGN_INDEX_LINK_RE = re.compile(r"\]\(\./(\w+)\)")


def check_index(design_dir: Path, pages: set[str]) -> int:
    index_path = design_dir / "index.md"
    if not index_path.is_file():
        print(f"[ERROR] Missing {index_path}")
        return 1

    indexed = set(DESIGN_INDEX_LINK_RE.findall(index_path.read_text(encoding="utf-8")))
    for missing in sorted(pages - indexed):
        print(f"[ERROR] {missing}.md is not listed in web_app/docs/design/index.md")
    for unknown in sorted(indexed - pages):
        print(f"[ERROR] web_app/docs/design/index.md references unknown {unknown}")
    return len(pages ^ indexed)


def check_annotations(repo_root: Path, pages: set[str]) -> tuple[int, int]:
    checked = 0
    errors = 0
    annotated: set[str] = set()

    for src_path in iter_source_files(repo_root):
        rel = src_path.relative_to(repo_root)
        lines = src_path.read_text(encoding="utf-8").splitlines()
        for line_no, line in enumerate(lines, start=1):
            for match in DESIGN_ANNOTATION_RE.finditer(line):
                page = match.group(1)
                checked += 1
                annotated.add(page)
                if page not in pages:
                    print(
                        f"[ERROR] {rel}:{line_no}: @design({page}) has no "
                        f"matching web_app/docs/design/{page}.md"
                    )
                    errors += 1

    for page in sorted(pages - annotated):
        print(f"[ERROR] No code carries @design({page}): annotate what web_app/docs/design/{page}.md describes")
        errors += 1

    return checked, errors


def test() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    design_dir = repo_root / "web_app" / "docs" / "design"

    if not design_dir.is_dir():
        print(f"[ERROR] Missing {design_dir}")
        return 1

    pages = {md_path.stem for md_path in design_dir.glob("*.md")} - {"index"}
    index_errors = check_index(design_dir, pages)
    checked, ref_errors = check_annotations(repo_root, pages)

    print(f"Loaded {len(pages)} design docs from web_app/docs/design/")
    print(f"Checked web_app/docs/design/index.md ({index_errors} errors)")
    print(f"Checked {checked} code @design(...) annotations ({ref_errors} errors)")
    return index_errors + ref_errors


if __name__ == "__main__":
    raise SystemExit(0 if test() == 0 else 1)
