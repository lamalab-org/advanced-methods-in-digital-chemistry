"""Check the rendered student book before uploading it to GitHub Pages."""

from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import sys
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.links = []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.add(attributes["id"])
        for key in ("href", "src"):
            if key in attributes and attributes[key]:
                self.links.append(attributes[key])


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "course/_book").resolve()
    errors = []
    forbidden = {"instructor", "_instructor", ".working", ".venv", ".git", ".env", "__marimo__", "__pycache__"}
    required = (
        "index.html", "outline.html", "examples.html", "setup.html", "cli-assistant.html", "glossary.html", "reading.html", "search.json",
        "lectures/01-ai-and-science.html", "lectures/02-learning-from-data.html",
        "sessions/2026-11-11.html",
        "lectures/03-mof-uptake.html", "activities/calibration.html",
        "lectures/model-selection.html", "notebooks/model-selection.py",
        "sessions/2026-12-09.html", "notebooks/molsim-ml.py", "notebooks/kernel-extrapolation.py",
        "notebooks/previews/model-selection.html",
        "downloads/course-kit.zip",
        "notebooks/00-getting-started.py", "notebooks/02-calibration-lab.py",
        "notebooks/03-mof-uptake.py",
        "notebooks/previews/00-getting-started.html",
        "notebooks/previews/02-calibration-lab.html",
        "notebooks/previews/03-mof-uptake.html",
    )
    for name in required:
        if not (root / name).is_file():
            errors.append(f"Missing public resource: {name}")

    pages = {}
    private_roots = set()
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        for index, part in enumerate(relative.parts):
            if part in forbidden:
                private_roots.add(str(Path(*relative.parts[:index + 1])))
                break
        if path.is_symlink():
            errors.append(f"Symlink in Pages artifact: {relative}")
        if path.suffix == ".html" and path.is_file():
            page = Page()
            page.feed(path.read_text(encoding="utf-8"))
            pages[path] = page

    errors.extend(f"Private path in student output: {name}" for name in sorted(private_roots))
    links = 0
    for path, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            links += 1
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            if target.is_dir():
                target /= "index.html"
            if not target.is_relative_to(root):
                errors.append(f"Link leaves student output: {path.name}: {link}")
            elif not target.exists():
                errors.append(f"Missing local target: {path.name}: {link}")
            elif url.fragment and target in pages and unquote(url.fragment) not in pages[target].ids:
                errors.append(f"Missing section anchor: {path.name}: {link}")

    search_path = root / "search.json"
    if search_path.is_file():
        search = search_path.read_text(encoding="utf-8")
        json.loads(search)
        for marker in ("authorial-direction", "source-map.html", "board-and-demo-plan"):
            if marker in search:
                errors.append(f"Instructor material in public search: {marker}")

    for archive in (root / "downloads").glob("*.zip"):
        with ZipFile(archive) as bundle:
            names = bundle.namelist()
            expected = {
                "course-kit.zip": ("digital-chemistry-course", ("00-getting-started", "02-calibration-lab", "03-mof-uptake", "model-selection")),
            }.get(archive.name)
            if expected:
                prefix, stems = expected
                for stem in stems:
                    for relative in (f"notebooks/{stem}.py", f"notebooks/previews/{stem}.html"):
                        name = f"{prefix}/{relative}"
                        if name not in names:
                            errors.append(f"Missing notebook resource: {archive.name}: {name}")
                        elif bundle.read(name) != (root / relative).read_bytes():
                            errors.append(f"Stale notebook resource: {archive.name}: {name}")
                source = Path(__file__).resolve().parents[1]
                for relative in ("pyproject.toml", ".python-version", "uv.lock", "requirements.txt", "scripts/check_environment.py",
                                 "practicals/cli-assistant/README.md", "practicals/cli-assistant/score.py",
                                 "practicals/cli-assistant/check_score.py", "practicals/cli-assistant/digital-chemistry.config.toml"):
                    name = f"{prefix}/{relative}"
                    if name not in names:
                        errors.append(f"Missing kit resource: {archive.name}: {relative}")
                    elif bundle.read(name) != (source / relative).read_bytes():
                        errors.append(f"Stale kit resource: {archive.name}: {relative}")
                data_prefix = f"{prefix}/data/mof-uptake/"
                source_data = {
                    f"{data_prefix}{path.name}": path
                    for path in (source / "data/mof-uptake").iterdir() if path.is_file()
                }
                bundled_data = {name for name in names if name.startswith(data_prefix) and not name.endswith("/")}
                for name in sorted(source_data.keys() - bundled_data):
                    errors.append(f"Missing kit data: {archive.name}: {name}")
                for name in sorted(bundled_data - source_data.keys()):
                    errors.append(f"Unexpected kit data: {archive.name}: {name}")
                for name in sorted(source_data.keys() & bundled_data):
                    if bundle.read(name) != source_data[name].read_bytes():
                        errors.append(f"Stale kit data: {archive.name}: {name}")
            for member in names:
                path = PurePosixPath(member)
                if path.is_absolute() or ".." in path.parts or forbidden.intersection(path.parts):
                    errors.append(f"Unexpected download member: {archive.name}: {member}")

    if errors:
        message = "\n".join(errors[:25])
        if len(errors) > 25:
            message += f"\n... and {len(errors) - 25} further errors."
        raise SystemExit(message)
    print(f"Checked {len(pages)} HTML pages and {links} local links; student output is ready.")


if __name__ == "__main__":
    main()
