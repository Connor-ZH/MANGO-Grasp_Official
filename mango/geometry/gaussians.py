"""Read MANGO object geometry in the coordinate frame of the input mesh."""
import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial.transform import Rotation


def extract_saved_3dgs_ply(ply_path):
    """Convert WXYZ quaternions to the first two rotation columns, retaining log scales."""
    vertices = PlyData.read(ply_path)["vertex"].data

    def columns(*names, dtype=np.float32):
        return np.stack([vertices[name] for name in names], axis=1).astype(dtype)

    pos = columns("x", "y", "z")
    scales = columns("scale_0", "scale_1", "scale_2")
    xyzw = columns("rot_1", "rot_2", "rot_3", "rot_0", dtype=np.float64)
    matrix = Rotation.from_quat(xyzw).as_matrix().astype(np.float32)
    rot = np.concatenate([matrix[:, :, 0], matrix[:, :, 1]], axis=1)
    normal = columns("nx", "ny", "nz")
    lengths = np.linalg.norm(normal, axis=1, keepdims=True)
    if not all(np.isfinite(x).all() for x in (pos, scales, rot, normal)) or (lengths < 1e-8).any():
        raise ValueError(f"Invalid Gaussian geometry in {ply_path}")
    normal /= lengths + 1e-8
    return dict(pos=torch.from_numpy(pos), scales=torch.from_numpy(scales),
                rot=torch.from_numpy(rot), normal=torch.from_numpy(normal))
