"""
Verify that links to a section of a doc, such as `[..](./page#section)`, match a
heading of that page. VitePress only checks that the page exists.
"""

from __future__ import annotations
from pathlib import Path
import re

from .doc_sections import FENCE_RE, missing_section
from .test_doc_paths import iter_doc_files

SECTION_LINK_RE = re.compile(r"(?:\]\(|\bhref=\")([^)\s\"#]*)#([^)\s\"]+)[)\"]")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
ELSEWHERE_RE = re.compile(r"[a-z]+:")


def page_of(md_path: Path, link: str, docs_dir: Path) -> Path | None:
    """The page that a link of a page goes to. `None` if there is none."""
    if not link:
        return md_path
    target = docs_dir / link.lstrip("/") if link.startswith("/") else md_path.parent / link
    candidates = [target, target.with_name(f"{target.name}.md"), target / "index.md"]
    return next((path.resolve() for path in candidates if path.is_file() and path.suffix == ".md"), None)


def test() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    docs_dir = repo_root / "web_app" / "docs"
    checked, errors = 0, 0
    for md_path in iter_doc_files(repo_root):
        in_fence = False
        for line_no, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
            if FENCE_RE.match(line):
                in_fence = not in_fence
            if in_fence:
                continue
            for link, section in SECTION_LINK_RE.findall(INLINE_CODE_RE.sub("", line)):
                # The API pages are generated, so they may not be there
                if ELSEWHERE_RE.match(link) or "/api/" in link:
                    continue
                checked += 1
                page = page_of(md_path, link, docs_dir)
                problem = missing_section(page, section) if page is not None else "no such page"
                if problem is not None:
                    print(f"[ERROR] {md_path.relative_to(repo_root).as_posix()}:{line_no}: {link}#{section}: {problem}")
                    errors += 1
    print(f"Checked {checked} links to a section of a doc ({errors} errors)")
    return errors


if __name__ == "__main__":
    raise SystemExit(0 if test() == 0 else 1)
