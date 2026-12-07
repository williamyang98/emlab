"""
Verify that all equation tags and references in `web_app/docs/` (`\\tag{X.Y.Z}`, `(X.Y.Z)`)
and `engine/` (`@equation(X.Y.Z)`) match generated equation numbers in `proofs/equations.tex`.
"""

from __future__ import annotations
from pathlib import Path
import re

EQUATION_DEF_RE = re.compile(r"\\begin\{dmath\}\[number=\{(\d+\.\d+\.\d+)\}\]")
DOC_TAG_RE = re.compile(r"\\tag\{(\d+\.\d+\.\d+)\}")
DOC_INLINE_REF_RE = re.compile(r"`\((\d+\.\d+\.\d+)\)`")
ENGINE_EQ_RE = re.compile(r"@equation\((\d+\.\d+\.\d+)\)")


def load_equation_numbers(tex_path: Path) -> tuple[set[str], int]:
    text = tex_path.read_text(encoding="utf-8")
    numbers: set[str] = set()
    errors = 0
    for match in EQUATION_DEF_RE.finditer(text):
        eq_id = match.group(1)
        if eq_id in numbers:
            print(f"[ERROR] Duplicate equation number in {tex_path}: {eq_id}")
            errors += 1
        numbers.add(eq_id)
    return numbers, errors


def check_docs(repo_root: Path, valid_ids: set[str]) -> tuple[int, int]:
    docs_dir = repo_root / "web_app" / "docs"
    if not docs_dir.is_dir():
        return 0, 0

    checked = 0
    errors = 0
    seen_tags: dict[str, Path] = {}

    for md_path in sorted(docs_dir.rglob("*.md")):
        rel = md_path.relative_to(repo_root)
        lines = md_path.read_text(encoding="utf-8").splitlines()
        for line_no, line in enumerate(lines, start=1):
            for match in DOC_TAG_RE.finditer(line):
                eq_id = match.group(1)
                checked += 1
                if eq_id not in valid_ids:
                    print(f"[ERROR] {rel}:{line_no}: \\tag{{{eq_id}}} not found in proofs/equations.tex")
                    errors += 1
                if eq_id in seen_tags:
                    prev = seen_tags[eq_id].relative_to(repo_root)
                    print(f"[ERROR] {rel}:{line_no}: duplicate \\tag{{{eq_id}}} (already defined in {prev})")
                    errors += 1
                else:
                    seen_tags[eq_id] = md_path

            for match in DOC_INLINE_REF_RE.finditer(line):
                eq_id = match.group(1)
                checked += 1
                if eq_id not in valid_ids:
                    print(f"[ERROR] {rel}:{line_no}: inline reference ({eq_id}) not found in proofs/equations.tex")
                    errors += 1

    return checked, errors


def check_engine(repo_root: Path, valid_ids: set[str]) -> tuple[int, int]:
    engine_dir = repo_root / "engine"
    if not engine_dir.is_dir():
        return 0, 0

    checked = 0
    errors = 0
    for ext in ("*.rs", "*.wgsl"):
        for src_path in sorted(engine_dir.rglob(ext)):
            rel = src_path.relative_to(repo_root)
            lines = src_path.read_text(encoding="utf-8").splitlines()
            for line_no, line in enumerate(lines, start=1):
                for match in ENGINE_EQ_RE.finditer(line):
                    eq_id = match.group(1)
                    checked += 1
                    if eq_id not in valid_ids:
                        print(f"[ERROR] {rel}:{line_no}: @equation({eq_id}) not found in proofs/equations.tex")
                        errors += 1

    return checked, errors


def test() -> int:
    proofs_dir = Path(__file__).resolve().parent
    repo_root = proofs_dir.parent
    tex_path = proofs_dir / "equations.tex"

    if not tex_path.is_file():
        print(f"[ERROR] Missing {tex_path}; run `python -m proofs.print_equations` first.")
        return 1

    valid_ids, errors = load_equation_numbers(tex_path)
    docs_checked, docs_errors = check_docs(repo_root, valid_ids)
    engine_checked, engine_errors = check_engine(repo_root, valid_ids)

    total_errors = errors + docs_errors + engine_errors
    print(f"Loaded {len(valid_ids)} equation numbers from proofs/equations.tex")
    print(f"Checked {docs_checked} doc equation tags/references ({docs_errors} errors)")
    print(f"Checked {engine_checked} engine @equation(...) annotations ({engine_errors} errors)")
    return total_errors


if __name__ == "__main__":
    raise SystemExit(0 if test() == 0 else 1)
