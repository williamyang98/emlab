"""
Verify that backticked repository file/directory paths in Markdown docs
(e.g. `engine/...`, `web_app/...`, `proofs/...`, `.github/...`) exist on disk.
"""

from __future__ import annotations
from pathlib import Path
import re

INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
REPO_PREFIXES = ("data/", "engine/", "web_app/", "proofs/", ".github/", "pdfs/")
BUILD_ONLY_PREFIXES = (
    "web_app/dist",
    "web_app/public/app",
    "web_app/public/rustdocs",
    "web_app/docs/python/api",
)
PLACEHOLDER_TOKENS = ("<", ">", "*", "?", "{", "}", "…", "...", "NNN")
LINE_SUFFIX_RE = re.compile(r"(?::\d+(?:-\d+)?|#L\d+(?:-L?\d+)?)$")


def iter_doc_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    for name in ("README.md", "CONTRIBUTING.md"):
        p = repo_root / name
        if p.is_file():
            files.append(p)

    docs_dir = repo_root / "web_app" / "docs"
    generated_api = docs_dir / "python" / "api"
    if docs_dir.is_dir():
        for md_path in sorted(docs_dir.rglob("*.md")):
            if generated_api in md_path.parents:
                continue
            files.append(md_path)

    return files


def extract_candidate_path(span: str) -> str | None:
    text = span.strip()
    if not text.startswith(REPO_PREFIXES):
        return None
    if any(ch.isspace() for ch in text):
        return None
    if any(tok in text for tok in PLACEHOLDER_TOKENS):
        return None
    cleaned = LINE_SUFFIX_RE.sub("", text).rstrip("/")
    if any(cleaned == p or cleaned.startswith(p + "/") for p in BUILD_ONLY_PREFIXES):
        return None
    return cleaned


def check_docs(repo_root: Path) -> tuple[int, int, int]:
    files = iter_doc_files(repo_root)
    checked = 0
    errors = 0

    for md_path in files:
        rel = md_path.relative_to(repo_root)
        in_fence = False
        for line_no, line in enumerate(md_path.read_text(encoding="utf-8").splitlines(), start=1):
            stripped = line.lstrip()
            if stripped.startswith("```") or stripped.startswith("~~~"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for match in INLINE_CODE_RE.finditer(line):
                candidate = extract_candidate_path(match.group(1))
                if candidate is None:
                    continue
                checked += 1
                if not (repo_root / candidate).exists():
                    print(f"[ERROR] {rel}:{line_no}: path `{candidate}` does not exist")
                    errors += 1

    return len(files), checked, errors


def test() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    doc_count, checked, errors = check_docs(repo_root)
    print(f"Scanned {doc_count} markdown docs, checked {checked} repo path references ({errors} errors)")
    return errors


if __name__ == "__main__":
    raise SystemExit(0 if test() == 0 else 1)
