"""Downloads the original files of others, such as measured boards, to `data/raw/`, which git ignores.

    python data/fetch.py                 # all sources
    python data/fetch.py gerber2ems      # one of them

Only the `convert.py` scripts need them. The tests read the converted files, which are in this repository.

A source is always the same commit, and the hash of its files has to be the one below.
"""

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

RAW = Path(__file__).parent / "raw"


@dataclass(frozen=True)
class Source:
    repository: str
    commit: str
    licence: str
    # `files_hash` of what is in the archive
    sha256: str

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repository}/archive/{self.commit}.zip"


# Only what its licence lets us share again. Changing files to another format doesn't change their licence.
SOURCES = {
    "gerber2ems": Source(
        repository="antmicro/gerber2ems",
        commit="61136c9299acc6f844f48b40b02c4dbb6ff01b14",
        licence="Apache-2.0",
        sha256="55bd54f224b12eb13ad1dffd749eb5643bba1fe7624e625174f41741f4309064",
    ),
    "impedora": Source(
        repository="impedora/validation",
        commit="30e23c5e58441ec6ac533a0107921cb37255cf0c",
        licence="CC-BY-4.0",
        sha256="9472264e0f5f7ae70f7cef943cebfa4931d4907b670e851165ae4c5105621d57",
    ),
}


def files_hash(folder: Path) -> str:
    """The hash of all files with their names. That of the archive would change with the way it is compressed."""
    total = hashlib.sha256()
    files = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*") if path.is_file()}
    for name, path in sorted(files.items()):
        total.update(f"{name}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return total.hexdigest()


def fetch(name: str) -> Path:
    """The folder with the files of a source. Downloads them if they aren't there."""
    source = SOURCES[name]
    folder = RAW / name
    if folder.is_dir() and files_hash(folder) == source.sha256:
        print(f"{name}: already there")
        return folder

    print(f"{name}: {source.url}")
    RAW.mkdir(parents=True, exist_ok=True)
    archive, unpacked = RAW / f"{name}.zip", RAW / f"{name}.part"
    shutil.rmtree(unpacked, ignore_errors=True)
    with urllib.request.urlopen(source.url, timeout=60) as response, archive.open("wb") as out:
        shutil.copyfileobj(response, out)
    with zipfile.ZipFile(archive) as files:
        files.extractall(unpacked)
    archive.unlink()

    # GitHub puts everything in one folder
    [top] = unpacked.iterdir()
    found = files_hash(top)
    if found != source.sha256:
        raise SystemExit(f"{name}: the files in {unpacked} have the hash {found}, not {source.sha256}")
    shutil.rmtree(folder, ignore_errors=True)
    top.rename(folder)
    unpacked.rmdir()
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description="Downloads the original files of others.")
    parser.add_argument("sources", nargs="*", metavar="source", help=f"any of: {', '.join(SOURCES)}")
    names = parser.parse_args().sources or list(SOURCES)
    if unknown := set(names) - set(SOURCES):
        parser.error(f"unknown source: {', '.join(sorted(unknown))}")
    for name in names:
        fetch(name)


if __name__ == "__main__":
    main()
