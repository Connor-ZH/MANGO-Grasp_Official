"""Check benchmark inputs and sample all three loaders without Isaac Gym."""
import json
import torch
from mango.datasets.CMapDataset import CMapDataset
from mango.datasets.GoogleCMapDataset import GoogleCMapDataset
from mango.datasets.PretrainDataset import PretrainDataset

from mango.paths import ROOT
DATA = ROOT / "data"


def main():
    split = json.loads((DATA / "CMapDataset_filtered/split_train_validate_objects.json").read_text())
    assert split == json.loads((ROOT / "splits/cmap.json").read_text()), "CMAP split mismatch"
    google = (ROOT / "splits/multigripper40.txt").read_text().splitlines()
    assert len(set(google)) == len(google) == 40
    assert len(set(split["train"])) == 48 and len(set(split["validate"])) == 10
    assert set(split["train"]).isdisjoint(split["validate"])
    for name in google:
        assert (DATA / "3dgs/google_scan" / f"{name}_256.ply").is_file(), name
        assert (DATA / "google_obj" / f"{name.split('+')[1]}.urdf").is_file(), name
        assert (DATA / "google_obj/google_obj" / f"{name}.obj").is_file(), name
    for name in split["train"] + split["validate"]:
        assert (DATA / "3dgs" / f"{name}_256.ply").is_file(), name
        folder = DATA / "data_urdf/object" / name.replace("+", "/")
        assert (folder / "coacd_decomposed_object_one_link.urdf").is_file(), name
        assert (folder / (name.split("+")[1]+".stl")).is_file(), name
    test = GoogleCMapDataset(1, robot_names=["sharpa"], debug_object_names=google, use_gaussian=True)
    assert test[0]["gaussian_center"].shape == (1, 256, 3)
    train = CMapDataset(2, robot_keypoint_num=256, gaussian_count=256, use_gaussian=True, clamp_scale=True)
    batch = train[0]
    assert torch.isfinite(batch["rho_gt"]).all()
    print("CMAP training grasps", len(train.metadata), "field", batch["rho_gt"].shape)
    pretrain = PretrainDataset(robot_keypoint_num=256, return_weights=True)
    assert pretrain[0]["robot_pc_1"].shape == (256, 3)
    print("Pretraining samples", len(pretrain))
    print("Passed CMAP, MultiGripperGrasp and pretraining data checks")


if __name__ == "__main__":
    main()
