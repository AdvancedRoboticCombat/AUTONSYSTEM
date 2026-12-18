import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from classes import NAMES, NON_NEMESIS

# `arc` wrote every robot it labelled as class 1, "non-nemesis". Here and in
# VISION/ that robot is class 0, so its labels are rewritten on the way out.
OLD_ID, OLD_NAME = "1", "non-nemesis"

BUNDLES = {
    "augment_run1": ["augment/out/run1/colour", "augment/out/run1/grey", "augment/out/run1/report",
                     "augment/out/run1/manifest_*.json"],
    "augment_combat1": ["augment/out/combat1/colour", "augment/out/combat1/grey", "augment/out/combat1/report",
                        "augment/out/combat1/sprites", "augment/out/combat1/manifest_*.json"],
    "augment_real": ["augment/data/real/fight*"],
    "augment_assets": ["augment/data/sprites", "augment/data/plates", "augment/data/meshes"],
    "splat_datasets": ["splatting/data/processed/interior400", "splatting/data/processed/interior_dense"],
    "splat_reports": ["splatting/out/report", "splatting/out/splatfacto/*/export/report",
                      "splatting/out/splatfacto/*/config.yml",
                      "splatting/out/splatfacto/*/dataparser_transforms.json"],
}


def files_of(src, pattern):
    matches = sorted(src.glob(pattern))
    if not matches:
        raise SystemExit(f"nothing matches {pattern} under {src}")
    for match in matches:
        for path in [match] if match.is_file() else sorted(match.rglob("*")):
            if path.is_file() and path.name != ".DS_Store" and "__pycache__" not in path.parts:
                yield path


def rewritten(path):
    """The new contents of a file that names arc's classes, or None to copy it as it is."""
    if path.suffix == ".txt" and path.parent.name in ("labels", "proposals"):
        rows = []
        for row in path.read_text().splitlines():
            cls, box = row.split(" ", 1)
            if cls != OLD_ID:
                raise SystemExit(f"{path}: class {cls}, expected only {OLD_ID}")
            rows.append(f"{NON_NEMESIS} {box}\n")
        return "".join(rows)
    if path.name == "data.yaml":
        head, old = path.read_text().split("names:")
        if OLD_NAME not in old:
            raise SystemExit(f"{path}: names are not arc's, was it already remapped?")
        return head + "names:\n" + "".join(f"  {i}: {name}\n" for i, name in NAMES.items())
    if path.match("manifest_*.json"):
        manifest = json.loads(path.read_text())
        manifest["classes"] = NAMES
        for item in manifest["items"]:
            for robot in item["robots"]:
                if robot["class"] != OLD_NAME:
                    raise SystemExit(f"{path}: class {robot['class']!r}, expected only {OLD_NAME!r}")
                robot["class"] = NAMES[NON_NEMESIS]
        return json.dumps(manifest)
    return None


def main():
    parser = argparse.ArgumentParser(description="Zip one bundle of arc's data for the team Drive folder.")
    parser.add_argument("bundle", choices=BUNDLES)
    parser.add_argument("--src", type=Path, required=True, help="the arc checkout")
    parser.add_argument("--out", type=Path, required=True, help="folder for the zip")
    args = parser.parse_args()
    src = args.src.expanduser().resolve()
    out = args.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / f"{args.bundle}.zip"
    if target.exists():
        raise SystemExit(f"{target} already exists")

    files = [path for pattern in BUNDLES[args.bundle] for path in files_of(src, pattern)]
    need = sum(path.stat().st_size for path in files)
    if need > shutil.disk_usage(out).free:
        raise SystemExit(f"{args.bundle} needs {need / 1e9:.1f} GB and {out} does not have it")

    part = target.with_name(target.name + ".part")
    remapped = 0
    try:
        with zipfile.ZipFile(part, "w") as z:
            for path in files:
                name = path.relative_to(src).as_posix()
                new = rewritten(path)
                if new is not None:
                    remapped += 1
                    z.writestr(name, new, compress_type=zipfile.ZIP_DEFLATED)
                else:
                    stored = path.suffix.lower() in (".jpg", ".png")
                    z.write(path, name, zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
            commit = subprocess.run(["git", "-C", str(src), "rev-parse", "--short", "HEAD"],
                                    capture_output=True, text=True, check=True).stdout.strip()
            info = {"bundle": args.bundle, "extract_into": "ARENA_SYNTH/", "sources": BUNDLES[args.bundle],
                    "arc_commit": commit, "files": len(files)}
            if remapped:
                info.update(files_remapped=remapped, class_names=NAMES, labels="YOLO boxes, not outlines",
                            remap=f"class {OLD_ID} ({OLD_NAME}) -> {NON_NEMESIS} ({NAMES[NON_NEMESIS]})")
            # Beside the data, so that extracting every bundle into one folder
            # overwrites nothing and git still ignores it
            top = "/".join(BUNDLES[args.bundle][0].split("/")[:2])
            z.writestr(f"{top}/BUNDLE_{args.bundle}.json", json.dumps(info, indent=2))
        part.rename(target)
    finally:
        part.unlink(missing_ok=True)
    print(f"{target}: {len(files)} files, {remapped} remapped, {target.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
