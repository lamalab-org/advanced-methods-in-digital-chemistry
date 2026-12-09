# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Update this course folder to the latest course kit.

Run inside your digital-chemistry-course folder (where ls shows pyproject.toml):

    uv run update.py

Files you have not changed are replaced by their new version. A file you have
changed is kept, and the new version is saved beside it with "-new" in its name.
New notebooks and data are added. Nothing is deleted.
"""
import hashlib
import io
import json
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

KIT_URL = "https://lamalab-org.github.io/advanced-methods-in-digital-chemistry/downloads/course-kit.zip"
PREFIX = "digital-chemistry-course/"
MANIFEST = ".course-kit.json"
# Ours, never edited by students: always replace.
ALWAYS_REPLACE = {"update.py", MANIFEST, "START-HERE.txt", ".python-version"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=120) as response:
            return response.read()
    except Exception as error:  # e.g. missing certificates: fall back to curl
        try:
            return subprocess.run(["curl", "-fsSL", url], check=True, capture_output=True).stdout
        except Exception:
            sys.exit(f"Could not download the course kit ({error}). Check your internet connection.")


def copy_name(path: Path, content: bytes, old_versions: set) -> Path | None:
    """Where to save the new version beside a file the student changed.

    Returns None if an identical copy is already there. Never overwrites a copy the student has
    worked in: then it picks the next free name (-new2, -new3, ...).
    """
    for n in range(1, 100):
        copy = path.with_name(f"{path.stem}-new{'' if n == 1 else n}{path.suffix}")
        if not copy.exists():
            return copy
        current = sha256(copy.read_bytes())
        if current == sha256(content):
            return None
        if current in old_versions:  # an older -new copy nobody edited
            return copy
    sys.exit(f"Too many copies of {path}; tidy up the -new files and run again.")


def main() -> None:
    root = Path.cwd()
    pyproject = root / "pyproject.toml"
    if not pyproject.exists() or 'name = "digital-chemistry-course"' not in pyproject.read_text():
        sys.exit("Run this inside your digital-chemistry-course folder (where ls shows pyproject.toml).")

    source = sys.argv[1] if len(sys.argv) > 1 else KIT_URL  # a local zip path, for testing
    print("Downloading the latest course kit ...")
    data = Path(source).read_bytes() if Path(source).exists() else download(source)
    kit = zipfile.ZipFile(io.BytesIO(data))
    manifest = json.loads(kit.read(PREFIX + MANIFEST))
    # Every version of every file we have ever published: a file matching one is unchanged by you.
    published = {path: set(hashes) for path, hashes in manifest["published"].items()}

    added, updated, kept = [], [], []
    for path, new_hash in manifest["files"].items():
        target = root / path
        content = kit.read(PREFIX + path)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            added.append(path)
            continue
        current = sha256(target.read_bytes())
        if current == new_hash:
            continue
        if path in ALWAYS_REPLACE or current in published.get(path, ()):
            target.write_bytes(content)
            updated.append(path)
        else:
            copy = copy_name(target, content, published.get(path, set()))
            if copy is not None:
                copy.write_bytes(content)
                kept.append((path, copy.relative_to(root)))
    (root / MANIFEST).write_bytes(kit.read(PREFIX + MANIFEST))

    print(f"Course kit of {manifest['date']}.")
    for title, items in [("Added", added), ("Updated", updated)]:
        if items:
            print(f"{title}:")
            for path in items:
                print(f"  {path}")
    if kept:
        print("You changed these files, so they were kept. The new version is beside each one:")
        for path, copy in kept:
            print(f"  {path}  ->  new version: {copy}")
    if not (added or updated or kept):
        print("Everything is already up to date.")

    if {"pyproject.toml", "uv.lock"} & set(updated + added):
        print("Installing updated packages ...")
        subprocess.run(["uv", "sync", "--locked"], check=False)
    print("Done. Start marimo as usual: uv run marimo edit --headless")


if __name__ == "__main__":
    main()
