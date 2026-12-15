# Third-party notices

The [MIT license](LICENSE) applies to the original MANGO-Grasp code. Third-party software, datasets, robot models and other assets retain their own terms. The code license does not grant rights to the data or trained weights.

## Software

| Project | Use in MANGO-Grasp | License and attribution |
| --- | --- | --- |
| [DRO-Grasp](https://github.com/zhenyuwei2003/DRO-Grasp) | Grasping utilities, simulation and the [evaluation viewer](visualization/vis_validation.py) | [MIT](licenses/DRO-Grasp.txt), Zhenyu Wei |
| [TAX-Pose](https://github.com/r-pad/taxpose) | Feature encoders, transformer, MLP and pretraining losses | [MIT](licenses/TAX-Pose.txt), Ben Eisner |
| [DCP](https://github.com/WangYueFt/dcp) | Transformer architecture via TAX-Pose | [Upstream MIT declaration](https://github.com/WangYueFt/dcp#license) |
| [DGCNN](https://github.com/WangYueFt/dgcnn) | Hand point cloud encoder | [MIT](licenses/DGCNN.txt), Massachusetts Institute of Technology and its affiliates |
| [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) | Modified for headless training, image caching, Gaussian fitting, surface refinement and checkpoint export | [Apache 2.0](third_party/nerfstudio/LICENSE), Regents of the University of California, Nerfstudio Team and contributors |

[NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym/download) is installed separately for grasp evaluation.

## Data and robot models

- [DRO-Grasp](https://github.com/zhenyuwei2003/DRO-Grasp/releases/tag/v1.0) provides filtered [GenDexGrasp](https://github.com/tengyu-liu/GenDexGrasp) data. The archive includes the CMapDataset and MultiDex documentation and citations.
- CMAP objects include [ContactDB](https://contactdb.cc.gatech.edu/) and [YCB](https://www.ycbbenchmarks.com/object-models/) meshes. ContactDB provides [model credits and licensing information](https://github.com/samarth-robo/contactdb_utils#readme) for the underlying geometry. The [CMAP split](splits/cmap.json) lists the objects.
- [Google Scanned Objects](https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/) by Google Research is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [MultiGripperGrasp evaluation subset](splits/multigripper40.txt) includes converted meshes, URDF descriptions, sampled point clouds and fitted Gaussian representations.
- Robot assets include Allegro Hand, BarrettHand, Shadow Hand and Sharpa Wave. See the [SimLab notice](licenses/SimLab.txt) for Allegro Hand. [Sharpa Group](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) publishes its robot models under [Apache 2.0](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/blob/main/LICENSE.txt). MANGO-Grasp uses extended robot descriptions and derived keypoints.

See `data/NOTICE.md` in the data archive for asset credits and modifications. Keep upstream notices with redistributed material.
