"""Set up HEDNet-nusc or VoxelNeXt with AL-OPF."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prepare(model, destination):
    manifest = json.loads((ROOT / "upstreams.json").read_text(encoding="utf-8"))
    spec = manifest[model]
    destination = Path(destination).expanduser().resolve()
    if destination.exists():
        raise SystemExit("Destination already exists. Specify a new directory.")
    destination.mkdir(parents=True)
    commands = [
        ["git", "init"],
        ["git", "remote", "add", "origin", spec["upstream"] + ".git"],
        ["git", "fetch", "--depth", "1", "origin", spec["commit"]],
        ["git", "checkout", "--detach", "FETCH_HEAD"],
    ]
    for command in commands:
        subprocess.run(command, cwd=destination, check=True)
    actual = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=destination, text=True
    ).strip()
    if actual != spec["commit"]:
        raise SystemExit("Upstream revision mismatch; overlay was not applied.")
    overlay = ROOT / model
    for dirname in ("pcdet", "mmdet3d", "configs", "tools"):
        source = overlay / dirname
        if source.is_dir():
            shutil.copytree(source, destination / dirname, dirs_exist_ok=True)
    module_dir = (destination / spec["backbone"]).parent
    shutil.copy2(ROOT / "alopf.py", module_dir / "alopf.py")
    patch = overlay / "evaluation.patch"
    subprocess.run(["git", "apply", str(patch)], cwd=destination, check=True)
    for filename in ("README.md", "requirements-extra.txt"):
        source = overlay / filename
        if source.is_file():
            shutil.copy2(
                source, destination / ("ALOPF_README.md" if filename == "README.md" else filename)
            )
    print("Prepared:", destination)
    print("Upstream:", actual)
    print("AL-OPF config:", spec["config"])
    print("Setup instructions: ALOPF_README.md")


if __name__ == "__main__":
    models = json.loads((ROOT / "upstreams.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(models))
    parser.add_argument(
        "destination", help="New directory for the complete upstream + AL-OPF project"
    )
    args = parser.parse_args()
    prepare(args.model, args.destination)
