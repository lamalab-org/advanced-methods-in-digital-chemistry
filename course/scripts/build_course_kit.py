"""Build the shared student kit from an explicit list of public resources.

The kit carries update.py and a manifest (.course-kit.json) with the hash of every file and of
every version of it published before (read from the git history of downloads/course-kit.zip).
`uv run update.py` uses it to replace files a student has not changed and keep the ones they have.
"""
import datetime
import hashlib
import io
import json
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

root = Path(__file__).resolve().parents[1]
stems = ("00-getting-started", "02-calibration-lab", "03-mof-uptake", "model-selection",
         "kernel-extrapolation")
no_preview = ("molsim-ml",)  # unfinished exercises: a recorded preview would show only errors
files = ["pyproject.toml", ".python-version", "uv.lock", "requirements.txt",
         "scripts/check_environment.py"]
PREFIX = "digital-chemistry-course/"
for stem in stems:
    files += [f"notebooks/{stem}.py", f"notebooks/previews/{stem}.html"]
files += [f"notebooks/{stem}.py" for stem in no_preview]
for folder in ("data/mof-uptake", "data/mof-molsim", "notebooks/assets/molsim"):
    files += [str(p.relative_to(root)) for p in sorted((root / folder).iterdir()) if p.is_file()]
files += [f"practicals/cli-assistant/{name}" for name in
          ("README.md", "score.py", "check_score.py", "digital-chemistry.config.toml")]
readme = """Advanced Methods in Digital Chemistry: course kit

One folder and one Python environment for all course notebooks.
Setup guide: https://lamalab-org.github.io/advanced-methods-in-digital-chemistry/setup.html

Extract this complete folder. Keep data/ beside notebooks/.
On Windows, use Ubuntu in WSL 2 and keep this folder inside your Linux home
directory, following the setup guide. On macOS/Linux, use your terminal.
Install uv using https://docs.astral.sh/uv/getting-started/installation/
Then navigate to this extracted folder, where ls shows pyproject.toml:

    uv --version
    uv sync --locked
    uv run --locked python scripts/check_environment.py
    uv run --locked marimo edit --headless

To get new notebooks and data later, run this in the same folder (no download needed):

    uv run update.py

It replaces files you have not changed and adds new ones. A notebook you have
changed is kept; the new version is saved beside it with "-new" in its name.

Open the complete local URL printed by marimo, including its access token.
In the browser, choose a file in notebooks/:

    00-getting-started.py   basic Python and reactive notebooks
    02-calibration-lab.py   fitting a calibration curve
    03-mof-uptake.py        predicting simulated MOF gas uptake
    model-selection.py     bias, variance, regularisation, cross-validation
    kernel-extrapolation.py   kernels and predictions outside the data
    molsim-ml.py           practical: CO2 uptake in 17,379 MOFs (kernel ridge)

To open a particular notebook directly, for example:

    uv run --locked marimo edit notebooks/03-mof-uptake.py --headless

Use this same folder and these commands for later classes. uv installs all
course dependencies by default; uv run selects the environment automatically.
uv uses uv.lock by default. If dependency declarations change, normal uv run
can update the lockfile; --locked stops instead. Omitting --locked is valid
and behaves the same for this unchanged kit.
--headless stops marimo from automatically launching a browser; you still
use the notebook in a browser. In WSL, open the printed localhost URL in
your Windows browser while the server and Python run inside Ubuntu.
Keep the terminal open while working. Save edited notebooks under a new name.
Stop marimo with Ctrl+C in the terminal. Reopen with the same command.

The initial package installation needs internet access. Computation then
uses the supplied local data; no Kaggle account, GPU, or chatbot is required.
An assistant such as Jan with Blablador is optional; see the setup guide.
Do not share tokens or the token-bearing local marimo URL in chat messages.

notebooks/previews/ contains recorded results; its controls do not rerun
Python, and its display assets require internet access. The MOF preview
includes test results. In the live notebook, record your model choice before
checking the final-test box. Once seen, test results cannot be made unseen;
later model changes are exploratory.

The MOF targets are simulated CO2 uptakes, not experimental measurements.
Read data/mof-uptake/README.md and data/mof-molsim/README.md for units,
provenance, evaluation scope, and the retained source notice. The other notebooks use teaching/simulated data.

The optional terminal-assistant exercise is in practicals/cli-assistant/.
Open a terminal in that subfolder and follow its README. Two initial checks
are deliberately failing; finding and correcting the error is the exercise.
"""
target = root / "downloads/course-kit.zip"
target.parent.mkdir(exist_ok=True)
contents = {name: (root / name).read_bytes() for name in files}
contents["update.py"] = (root / "scripts/update.py").read_bytes()
contents["START-HERE.txt"] = readme.encode()
contents[".gitignore"] = b".venv/\n__marimo__/\n.env\n"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# Hashes of every version of every file in earlier published kits.
published = {}
repo = root.parent
log = subprocess.run(["git", "log", "--format=%H", "--", "course/downloads/course-kit.zip"],
                     cwd=repo, check=True, capture_output=True, text=True).stdout.split()
for commit in log:
    old = subprocess.run(["git", "show", f"{commit}:course/downloads/course-kit.zip"],
                         cwd=repo, check=True, capture_output=True).stdout
    with ZipFile(io.BytesIO(old)) as kit:
        for info in kit.infolist():
            if info.filename.startswith(PREFIX) and not info.is_dir():
                published.setdefault(info.filename[len(PREFIX):], set()).add(sha256(kit.read(info)))
for name, data in contents.items():
    published.setdefault(name, set()).add(sha256(data))
manifest = {"date": datetime.date.today().isoformat(),
            "files": {name: sha256(data) for name, data in sorted(contents.items())},
            "published": {name: sorted(hashes) for name, hashes in sorted(published.items())}}
contents[".course-kit.json"] = json.dumps(manifest, indent=1).encode()

with ZipFile(target, "w") as archive:
    for name, data in contents.items():
        info = ZipInfo(PREFIX + name, date_time=(2026, 11, 8, 0, 0, 0))
        info.compress_type = ZIP_DEFLATED
        info.external_attr = 0o644 << 16
        archive.writestr(info, data)
# Also published on its own, so a kit from before update.py existed can run it from the web.
(root / "downloads/update.py").write_bytes(contents["update.py"])
print(f"Built {target.name}: {len(contents)} files, {target.stat().st_size:,} bytes; "
      f"{len(log)} earlier kits in the manifest.")
