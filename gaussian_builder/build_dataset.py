"""Build 256-Gaussian objects from the packaged meshes in a separate directory."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from gaussian_builder.build_gaussians import TARGET_GS
from mango.geometry.gaussians import extract_saved_3dgs_ply
from mango.paths import ROOT


def meshes(data):
    for dataset in ("contactdb", "ycb"):
        for path in sorted((data / "data_urdf/object" / dataset).glob("*/*.stl")):
            if path.parent.name == path.stem:
                yield f"{dataset}+{path.stem}", path
    for path in sorted((data / "google_obj/google_obj").glob("google_scan+*.obj")):
        yield path.stem, path


def validate(path):
    geometry = extract_saved_3dgs_ply(path)
    if len(geometry["pos"]) != TARGET_GS:
        raise ValueError(f"Expected {TARGET_GS} Gaussians in {path}")


def build_object(key, mesh, output):
    target = output / f"{key}_{TARGET_GS}.ply"
    if key.startswith("google_scan+"):
        target = output / "google_scan" / target.name
    if target.exists():
        validate(target)
        print(f"Already built {target}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        run = Path(tmp) / "run"
        subprocess.run([
            sys.executable, str(Path(__file__).with_name("build_gaussians.py")),
            str(mesh), str(run),
        ], check=True)
        ply = run / "model" / f"gs_{TARGET_GS}" / "final" / "splat.ply"
        validate(ply)
        ply.rename(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Separate output directory, reused to resume")
    parser.add_argument("--object", action="append", help="Object ID such as contactdb+apple. Repeat to select several.")
    args = parser.parse_args(argv)
    data = (ROOT / "data").resolve()
    output = args.output.resolve()
    if output == data or data in output.parents:
        parser.error("Choose an output directory outside the packaged data tree.")
    objects = dict(meshes(data))
    if not objects:
        parser.error(f"No supported meshes found under {data}")
    selected = list(dict.fromkeys(args.object or objects))
    missing = set(selected) - objects.keys()
    if missing:
        parser.error(f"Missing meshes for {sorted(missing)}")
    for index, key in enumerate(selected, 1):
        print(f"[{index}/{len(selected)}] {key}", flush=True)
        build_object(key, objects[key], output)


if __name__ == "__main__":
    main()
