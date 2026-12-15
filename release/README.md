# MANGO-Grasp v1.0

| File | Destination | Contents |
| --- | --- | --- |
| `ckpt.zip` | `checkpoints/` | Grasp model and hand encoder |
| `data.zip` | `data/` | Datasets, robot assets, object geometry, Gaussians, contact priors and notices |
| `SHA256SUMS` | Release directory | SHA-256 hashes for both archives |

## Installation

Run the [download scripts](../README.md#2-prepare-the-data-and-checkpoints) from the checkout. They use the GitHub repository configured as `origin`. For a fork or a source archive, set `MANGO_RELEASE_URL` to the HTTPS directory containing all three files.

For a local copy, put the files together and pass their directory to the scripts.

```bash
bash scripts/download_ckpt.sh dist/v1.0
bash scripts/download_data.sh dist/v1.0
```

Each script verifies the archive and its file list before installation. Existing files are left in place. If the installed files differ, move the destination directory aside before reinstalling.

## Packaging

From a complete checkout with the data and checkpoints installed, choose a new directory and run

```bash
python release/build_release.py dist/v1.0
(cd dist/v1.0 && sha256sum -c SHA256SUMS)
```

[ckpt.txt](ckpt.txt) and [data.txt](data.txt) list the two payloads. [source.txt](source.txt) lists the repository files. GitHub generates the source archives from the tagged commit. The packaging command writes local files only.
