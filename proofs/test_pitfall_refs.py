"""
Verify that all `@pitfall(PIT-NNN)` annotations across the repository match a
corresponding `web_app/docs/pitfalls/PIT-NNN.md` document, and that every
pitfall document is listed in `web_app/docs/pitfalls/index.md`.
"""

from __future__ import annotations
from pathlib import Path
import re

PITFALL_FILE_RE = re.compile(r"^(PIT-\d{3})\.md$")
PITFALL_ANNOTATION_RE = re.compile(r"@pitfall\((PIT-\d{3})\)")
PITFALL_INDEX_LINK_RE = re.compile(r"\b(PIT-\d{3})\b")


def load_pitfall_ids(pitfalls_dir: Path) -> set[str]:
    ids: set[str] = set()
    for md_path in sorted(pitfalls_dir.glob("PIT-*.md")):
        match = PITFALL_FILE_RE.match(md_path.name)
        if match is not None:
            ids.add(match.group(1))
    return ids


def check_index(pitfalls_dir: Path, valid_ids: set[str]) -> int:
    index_path = pitfalls_dir / "index.md"
    if not index_path.is_file():
        print(f"[ERROR] Missing {index_path}")
        return 1

    text = index_path.read_text(encoding="utf-8")
    indexed_ids = set(PITFALL_INDEX_LINK_RE.findall(text))
    errors = 0

    for missing in sorted(valid_ids - indexed_ids):
        print(f"[ERROR] {missing}.md is not listed in web_app/docs/pitfalls/index.md")
        errors += 1

    for unknown in sorted(indexed_ids - valid_ids):
        print(f"[ERROR] web_app/docs/pitfalls/index.md references unknown {unknown}")
        errors += 1

    return errors


def iter_source_files(repo_root: Path) -> list[Path]:
    files: list[Path] = []
    root_cargo = repo_root / "Cargo.toml"
    if root_cargo.is_file():
        files.append(root_cargo)

    engine_dir = repo_root / "engine"
    if engine_dir.is_dir():
        for ext in ("*.rs", "*.wgsl", "*.py"):
            files.extend(sorted(engine_dir.rglob(ext)))

    proofs_dir = repo_root / "proofs"
    if proofs_dir.is_dir():
        files.extend(sorted(proofs_dir.rglob("*.py")))

    web_app_dir = repo_root / "web_app"
    if web_app_dir.is_dir():
        for top_ts in sorted(web_app_dir.glob("*.ts")):
            files.append(top_ts)
        src_dir = web_app_dir / "src"
        if src_dir.is_dir():
            for ext in ("*.ts", "*.vue"):
                files.extend(sorted(src_dir.rglob(ext)))

    return files


def check_annotations(repo_root: Path, valid_ids: set[str]) -> tuple[int, int]:
    checked = 0
    errors = 0

    for src_path in iter_source_files(repo_root):
        rel = src_path.relative_to(repo_root)
        lines = src_path.read_text(encoding="utf-8").splitlines()
        for line_no, line in enumerate(lines, start=1):
            for match in PITFALL_ANNOTATION_RE.finditer(line):
                pit_id = match.group(1)
                checked += 1
                if pit_id not in valid_ids:
                    print(
                        f"[ERROR] {rel}:{line_no}: @pitfall({pit_id}) has no "
                        f"matching web_app/docs/pitfalls/{pit_id}.md"
                    )
                    errors += 1

    return checked, errors


def test() -> int:
    proofs_dir = Path(__file__).resolve().parent
    repo_root = proofs_dir.parent
    pitfalls_dir = repo_root / "web_app" / "docs" / "pitfalls"

    if not pitfalls_dir.is_dir():
        print(f"[ERROR] Missing {pitfalls_dir}")
        return 1

    valid_ids = load_pitfall_ids(pitfalls_dir)
    index_errors = check_index(pitfalls_dir, valid_ids)
    checked, ref_errors = check_annotations(repo_root, valid_ids)

    total_errors = index_errors + ref_errors
    print(f"Loaded {len(valid_ids)} pitfall docs from web_app/docs/pitfalls/")
    print(f"Checked web_app/docs/pitfalls/index.md ({index_errors} errors)")
    print(f"Checked {checked} code @pitfall(...) annotations ({ref_errors} errors)")
    return total_errors


if __name__ == "__main__":
    raise SystemExit(0 if test() == 0 else 1)
