"""
Verify that all `@design(<page>)` and `@design(<page>#<section>)` annotations
across the repository match a `web_app/docs/design/<page>.md` document and one
of its sections, and that every design document is listed in
`web_app/docs/design/index.md` and annotated in the code it describes.

A page in a folder has it in its name, such as `solver/via_25d`.
"""

from __future__ import annotations
from difflib import get_close_matches
from pathlib import Path
import re

from .doc_sections import missing_section
from .test_doc_paths import iter_doc_files
from .test_pitfall_refs import iter_source_files

# Anything in the brackets, so that a mistake is reported and not skipped
DESIGN_ANNOTATION_RE = re.compile(r"@design\(([^)]*)(\)?)")
DESIGN_REF_RE = re.compile(r"(\w+(?:/\w+)*)(?:#([^#\s]+))?")
DESIGN_INDEX_LINK_RE = re.compile(r"\]\(\./(\w+(?:/\w+)*)\)")


def load_pages(design_dir: Path) -> dict[str, Path]:
    """By the name that annotations have for them."""
    paths = {path.relative_to(design_dir).with_suffix("").as_posix(): path for path in sorted(design_dir.rglob("*.md"))}
    return {name: path for name, path in paths.items() if name != "index"}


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


def check_ref(content: str, is_closed: bool, pages: dict[str, Path]) -> tuple[str | None, str | None]:
    """The page that an annotation is for, and what is wrong with it."""
    ref = DESIGN_REF_RE.fullmatch(content) if is_closed else None
    if ref is None:
        return None, "can't be read: write @design(page) or @design(page#section), on one line"
    page, section = ref.group(1), ref.group(2)
    if page not in pages:
        name = page.rsplit("/", 1)[-1]
        close = [other for other in pages if other.rsplit("/", 1)[-1] == name] or get_close_matches(page, pages, n=1)
        hint = f", did you mean {close[0]}?" if close else ""
        return None, f"has no matching web_app/docs/design/{page}.md{hint}"
    problem = missing_section(pages[page], section) if section is not None else None
    return page, problem and f"points to a page with {problem}"


def check_annotations(repo_root: Path, pages: dict[str, Path]) -> tuple[int, int, int]:
    """How many annotations there are, how many of them have a section, and how many errors."""
    checked, with_section, errors = 0, 0, 0
    annotated: set[str] = set()
    sources = [path for path in iter_source_files(repo_root) if path != Path(__file__).resolve()]

    for path in [*sources, *iter_doc_files(repo_root)]:
        lines = path.read_text(encoding="utf-8").splitlines()
        for line_no, line in enumerate(lines, start=1):
            for content, closing in DESIGN_ANNOTATION_RE.findall(line):
                # Docs say how to write one
                is_code = path.suffix != ".md"
                if not is_code and "<" in content:
                    continue
                page, problem = check_ref(content, closing == ")", pages)
                if problem is not None:
                    print(f"[ERROR] {path.relative_to(repo_root).as_posix()}:{line_no}: @design({content}) {problem}")
                    errors += 1
                if is_code:
                    checked += 1
                    with_section += "#" in content
                    annotated.update([page] if page is not None else [])

    for page in sorted(set(pages) - annotated):
        print(f"[ERROR] No code carries @design({page}): annotate what web_app/docs/design/{page}.md describes")
        errors += 1

    return checked, with_section, errors


def test() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    design_dir = repo_root / "web_app" / "docs" / "design"

    if not design_dir.is_dir():
        print(f"[ERROR] Missing {design_dir}")
        return 1

    pages = load_pages(design_dir)
    index_errors = check_index(design_dir, set(pages))
    checked, with_section, ref_errors = check_annotations(repo_root, pages)

    print(f"Loaded {len(pages)} design docs from web_app/docs/design/")
    print(f"Checked web_app/docs/design/index.md ({index_errors} errors)")
    print(f"Checked {checked} code @design(...) annotations, {with_section} of them to a section ({ref_errors} errors)")
    return index_errors + ref_errors


if __name__ == "__main__":
    raise SystemExit(0 if test() == 0 else 1)
