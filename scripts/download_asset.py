"""Install one MANGO-Grasp release asset from GitHub or a local directory."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
TAG = "v1.0"
FOLDERS = {"ckpt": "checkpoints", "data": "data"}


def release_url():
    override = os.getenv("MANGO_RELEASE_URL")
    if override:
        if not override.startswith("https://"):
            raise ValueError("MANGO_RELEASE_URL must use HTTPS")
        return override.rstrip("/")
    hint = "Set MANGO_RELEASE_URL to the HTTPS release directory or pass a local directory."
    if not (ROOT / ".git").exists() or not shutil.which("git"):
        raise ValueError(hint)
    remote = subprocess.run(
        ["git", "remote", "get-url", "origin"], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip().rstrip("/").removesuffix(".git")
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
                         r"([\w.-]+/[\w.-]+)", remote)
    if not match:
        raise ValueError(hint)
    return f"https://github.com/{match[1]}/releases/download/{TAG}"


def download(url, path):
    with urlopen(f"{url}/{path.name}", timeout=90) as response, path.open("xb") as out:
        shutil.copyfileobj(response, out)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def install(asset, local):
    folder = FOLDERS[asset]
    target = ROOT / folder
    names = (ROOT / "release" / f"{asset}.txt").read_text().splitlines()
    if not names or any(not n.startswith(folder + "/") or ".." in Path(n).parts
                        or Path(n).as_posix() != n for n in names):
        raise ValueError("Invalid release manifest")
    with tempfile.TemporaryDirectory(dir=ROOT, prefix=".mango-") as tmp:
        stage = Path(tmp)
        source = local if local is not None else stage
        archive = source / f"{asset}.zip"
        sums = source / "SHA256SUMS"
        if local is None:
            url = release_url()
            download(url, sums)
            download(url, archive)
        hashes = [line.split()[0] for line in sums.read_text().splitlines()
                  if line.split()[1:] == [archive.name]]
        if hashes != [digest(archive)]:
            raise ValueError(f"Missing or invalid checksum for {archive.name}")
        with ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(names) or len(set(names)) != len(names):
                raise ValueError(f"Unexpected contents in {archive.name}")
            for name in names:
                path = stage / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst)
        if target.is_symlink() or target.exists():
            if not target.is_symlink() and all(
                (ROOT / name).is_file() and digest(ROOT / name) == digest(stage / name)
                for name in names
            ):
                print(f"{folder}/ is already installed.")
                return
            raise FileExistsError(f"Refusing to overwrite {target}. Move it aside first.")
        (stage / folder).rename(target)
        print(f"Installed {len(names)} files in {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", choices=FOLDERS)
    parser.add_argument("directory", nargs="?", type=Path, help="Local release directory")
    args = parser.parse_args()
    try:
        install(args.asset, args.directory)
    except (OSError, ValueError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")
