"""The sections of Markdown docs, by the `#name` that VitePress gives each heading in the URL."""

from __future__ import annotations
from difflib import get_close_matches
from functools import cache
from pathlib import Path
import re
import unicodedata

HEADING_RE = re.compile(r"#{1,6}\s+(.*?)\s*$")
FENCE_RE = re.compile(r"\s*(```|~~~)")
INCLUDE_RE = re.compile(r"<!--\s*@include:\s*(\S+?\.md)\s*-->")
OWN_NAME_RE = re.compile(r"\s*\{#([^}]+)\}$")
LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
# As `slugify` of `@mdit-vue/shared`, which VitePress uses
ACCENT_RE = re.compile(r"[\u0300-\u036f]")
CONTROL_RE = re.compile(r"[\u0000-\u001f]")
SPECIAL_RE = re.compile(r"[\s~`!@#$%^&*()\-_+=\[\]{}|\\;:\"'“”‘’<>,.?/]+")


def slugify(heading: str) -> str:
    """The name of a heading that has no `{#name}` of its own."""
    text = re.sub(r"[`*]", "", LINK_RE.sub(r"\1", heading))
    text = CONTROL_RE.sub("", ACCENT_RE.sub("", unicodedata.normalize("NFKD", text)))
    name = SPECIAL_RE.sub("-", text).strip("-")
    return re.sub(r"^(\d)", r"_\1", name).lower()


def lines_of(md_path: Path) -> list[str]:
    """Also those of the docs that it includes."""
    lines: list[str] = []
    for line in md_path.read_text(encoding="utf-8").splitlines():
        include = INCLUDE_RE.search(line)
        lines.extend(lines_of(md_path.parent / include.group(1)) if include is not None else [line])
    return lines


@cache
def sections(md_path: Path) -> tuple[str, ...]:
    """In the order of the page."""
    names: list[str] = []
    in_fence = False
    for line in lines_of(md_path):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        heading = None if in_fence else HEADING_RE.match(line)
        if heading is None:
            continue
        own_name = OWN_NAME_RE.search(heading.group(1))
        name = own_name.group(1) if own_name is not None else slugify(heading.group(1))
        # The second of the same name gets `-1`
        unique, count = name, 0
        while unique in names:
            count += 1
            unique = f"{name}-{count}"
        names.append(unique)
    return tuple(names)


def missing_section(md_path: Path, name: str) -> str | None:
    """What is wrong with `#name` on a page, and what may be meant. `None` if it is there."""
    names = sections(md_path)
    if name in names:
        return None
    close = get_close_matches(name, names, n=1)
    return f"no section #{name}" + (f", did you mean #{close[0]}?" if close else "")
