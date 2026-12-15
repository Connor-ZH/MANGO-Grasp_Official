"""Build release archives from explicit file lists."""
import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import torch

ROOT = Path(__file__).resolve().parents[1]


def export_weights(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    state = {k: v for k, v in payload.get("state_dict", payload).items()
             if k.rsplit(".", 1)[-1] != "num_batches_tracked"}
    if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError(f"Expected tensor weights in {path}")
    buf = io.BytesIO()
    torch.save({"state_dict": state}, buf)
    buf.seek(0)
    copy = torch.load(buf, weights_only=True)["state_dict"]
    if state.keys() != copy.keys() or any(not torch.equal(v, copy[k]) for k, v in state.items()):
        raise ValueError(f"Weight verification failed for {path}")
    print(path.name, len(state), "tensors verified")
    return buf.getvalue()


def export_cmap(path):
    dataset = torch.load(path, map_location="cpu", weights_only=True)
    for info in dataset["info"].values():
        if isinstance(info, dict):
            info.pop("source_labels_dir", None)
    buf = io.BytesIO()
    torch.save(dataset, buf)
    return buf.getvalue()


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    checksums = []
    seen = set()
    for group, prefix in (("ckpt", "checkpoints/"), ("data", "data/")):
        manifest = ROOT / "release" / f"{group}.txt"
        names = manifest.read_text().splitlines()
        archive = output / f"{group}.zip"
        with ZipFile(archive, "x", ZIP_DEFLATED, compresslevel=3) as z:
            for name in names:
                path = ROOT / name
                if (not name.startswith(prefix)
                        or not path.is_file() or path.resolve() != path or name in seen
                        or path.relative_to(ROOT).as_posix() != name):
                    raise ValueError(f"Missing, unsafe or duplicate path: {name}")
                seen.add(name)
                if group == "ckpt":
                    z.writestr(name, export_weights(path))
                elif name == "data/CMapDataset_filtered/cmap_dataset.pt":
                    z.writestr(name, export_cmap(path))
                else:
                    z.write(path, name)
        digest = hashlib.sha256()
        with archive.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        checksums.append(f"{digest.hexdigest()}  {archive.name}\n")
        print(archive, len(names), "files")
    (output / "SHA256SUMS").write_text("".join(checksums))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for both archives and SHA256SUMS")
    build(parser.parse_args().output)
