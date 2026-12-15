<a name="mango-grasp"></a>
<h1 align="center">MANGO-Grasp</h1>

<p align="center">
  <strong>Mahalanobis Fields over Geometry-Oriented 3D Gaussians<br>
  for Cross-Embodiment Dexterous Grasping</strong>
</p>

<p align="center">
  Accepted at <strong>IEEE Robotics and Automation Letters (RA-L)</strong>
</p>

<p align="center">
  <a href="https://scholar.google.com/citations?view_op=list_works&amp;hl=zh-CN&amp;user=nv05NS8AAAAJ">Heng Zhang</a><sup>1,2</sup>,
  <a href="https://kevinskwk.github.io/#skillset">Kevin Yuchen Ma</a><sup>1,3</sup>,
  <a href="https://sites.google.com/view/showlab">Mike Zheng Shou</a><sup>3</sup>,
  <a href="https://personal.ntu.edu.sg/wslin/">Weisi Lin</a><sup>2</sup>,
  <a href="https://yan-wu.com/">Yan Wu</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup> Robotics &amp; Autonomous Systems Division, Institute for Infocomm Research, Agency for Science, Technology and Research (A*STAR-I2R), Singapore<br>
  <sup>2</sup> College of Computing and Data Science, Nanyang Technological University, Singapore<br>
  <sup>3</sup> Show Lab, National University of Singapore, Singapore
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.02014"><img src="https://img.shields.io/badge/Paper-arXiv-red?style=plastic&amp;logo=arXiv&amp;logoColor=red" alt="Paper arXiv"></a>
  <a href="https://arxiv.org/pdf/2608.02014"><img src="https://img.shields.io/badge/Paper-PDF-FF9547?style=plastic&amp;logo=adobeacrobatreader&amp;logoColor=FF9547" alt="Paper PDF"></a>
  <a href="https://connor-zh.github.io/MANGO-Grasp/"><img src="https://img.shields.io/badge/Project-Page-66C0FF?style=plastic&amp;logo=Google%20chrome&amp;logoColor=66C0FF" alt="Project Page"></a>
</p>

<p align="center">
  <a href="#getting-started">Getting Started</a> ·
  <a href="#example">Example</a> ·
  <a href="#evaluation">Evaluation</a> ·
  <a href="#visualization">Visualization</a> ·
  <a href="#pretraining">Pretraining</a> ·
  <a href="#training">Training</a> ·
  <a href="#3dgs-pipeline">3DGS Pipeline</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2608.02014#page=3"><img src="assets/fig2.png" width="100%" alt="MANGO-Grasp method overview"></a>
</p>

## Getting Started

### 1. Set up the environment

Use Python 3.10 and a CUDA-capable GPU. Run these commands from the repository root to install MANGO-Grasp dependencies, including our [modified Nerfstudio](third_party/nerfstudio/) and the visualization tools.

```bash
conda create -n mango python=3.10
conda activate mango
python -m pip install -r requirements.txt
```

Keep `third_party/nerfstudio/` in the checkout. The installer uses this directory in editable mode.

### 2. Prepare the data and checkpoints

From a GitHub clone, run the following commands to download the [v1.0 assets](release/README.md).

```bash
bash scripts/download_ckpt.sh
bash scripts/download_data.sh
```

The scripts verify SHA-256 checksums before extraction.

| Directory | Contents |
| --- | --- |
| `data/` | Robot models, grasp datasets and precomputed object Gaussians |
| `checkpoints/` | Grasp model (`mango_grasp.ckpt`) and hand encoder (`robot_encoder.ckpt`) |

<details>
<summary>Offline installation</summary>

Pass the directory containing `ckpt.zip`, `data.zip` and `SHA256SUMS` to each download script.

</details>

### 3. Set up Isaac Gym for evaluation

The example and evaluation require [NVIDIA Isaac Gym](https://developer.nvidia.com/isaac-gym/download). You can skip this step for training or viewing saved results.

Install the Isaac Gym Preview 4 Python bindings in a separate Conda environment. Replace the example path with the extracted Isaac Gym directory.

```bash
conda create -n isaac python=3.8
conda activate isaac
python -m pip install -r requirements/isaac.txt
python -m pip install -e /path/to/isaacgym/python
conda activate mango
```

<details>
<summary>Custom environment name and GPU selection</summary>

- Set `MANGO_ISAAC_ENV` if your Isaac Gym environment has a name other than `isaac`.
- Set `CUDA_VISIBLE_DEVICES` before running the example to select a GPU for both the launcher and Isaac Gym.

</details>

## Example

Try the [Allegro Hand example](examples/evaluate_apple.sh) on the CMAP apple. It evaluates 100 grasps in Isaac Gym and opens the results in Viser.

```bash
bash examples/evaluate_apple.sh output/apple
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) in your browser. Use a new output directory for each run.

## Evaluation

Evaluate the pretrained model on [CMAP](splits/cmap.json) or [MultiGripperGrasp](splits/multigripper40.txt).

```bash
# CMAP
python evaluate.py +evaluation.dataset=cmap +evaluation.output_dir=output/cmap

# MultiGripperGrasp
python evaluate.py +evaluation.dataset=multigripper +evaluation.output_dir=output/multigripper
```

Each run saves metrics in `results.csv` and grasps in [`grasps.pt`](#saved-grasps) under the specified output directory.

To evaluate a **single hand**, append `'+evaluation.robot_names=[allegro]'` to either command. Supported hands are `allegro`, `barrett`, `shadowhand` and `sharpa`.

## Visualization

### Dataset and Gaussian explorer

The explorer uses the downloaded data and a CUDA GPU. Open [localhost on port 8081](http://127.0.0.1:8081) after starting either command.

```bash
# CMAP grasps, hand keypoints and contact priors
python -m visualization.vis_dataset

# Object meshes, Gaussian ellipsoids and normals for all 98 objects
python -m visualization.vis_dataset --objects
```

Select a hand, object and grasp. Enable **Hand keypoints** and **Contact prior** to color the keypoints by contact weight. Yellow marks higher weights. Toggle the object mesh and normals or adjust the Gaussian radius to inspect the geometry.

### Saved grasps

Pass an evaluation directory or a saved `.pt` file to the [viewer](visualization/vis_validation.py). For example, to reopen the apple results, run

```bash
python -m visualization.vis_validation output/apple
```

Select a hand and object, filter by success or failure, and use **Previous** and **Next** to browse grasps. Use `--port` to change the browser port.

## Pretraining

<p align="center">
  <a href="https://arxiv.org/pdf/2608.02014#page=4"><img src="assets/fig3.png" width="72%" alt="Hand encoder pretraining"></a>
</p>

Skip to [Training](#training) to use the provided hand encoder (`robot_encoder.ckpt`).

To pretrain your own hand encoder, edit [pretrain.yaml](configs/pretrain.yaml) and run

```bash
python -m pip install -r requirements/training.txt
python pretrain.py
```

Copy the checkpoint you want to use from `output/mango_grasp_pretrain/` to `checkpoints/`.

## Training

Install the training dependencies and train the grasp model with the provided hand encoder.

```bash
python -m pip install -r requirements/training.txt
python train.py
```

Set the GPU and number of epochs in [train.yaml](configs/train.yaml). Choose the hands and batch size in [cmap_dataset.yaml](configs/dataset/cmap_dataset.yaml). Training outputs are saved in `output/mango_grasp/`.

To use your own hand encoder, replace `my_encoder.ckpt` with its filename in `checkpoints/` and run

```bash
python train.py model.pretrain=my_encoder.ckpt
```

## 3DGS Pipeline

Our implementation of [Section III-C](https://arxiv.org/pdf/2608.02014#page=3) starts in [`gaussian_builder/build_gaussians.py`](gaussian_builder/build_gaussians.py#L888). The `generate_3dgs` function runs the full mesh-to-PLY pipeline. We use [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) for Splatfacto training and implement our surface refinement model in the [bundled fork](third_party/nerfstudio/nerfstudio/models/splatfacto_sugar.py).

| Stage | MANGO-Grasp implementation |
| --- | --- |
| [Geometry-driven densification](gaussian_builder/build_gaussians.py#L175) | Sample the mesh by curvature, render views with vertex normals encoded as colors, and [fit the initial Gaussians](gaussian_builder/build_gaussians.py#L279). |
| [Fixed-budget selection](gaussian_builder/build_gaussians.py#L565) | Rank primitives by opacity, projected area and local curvature. [Fill uncovered regions](gaussian_builder/build_gaussians.py#L437) when fewer than 256 remain. |
| [Surface alignment](gaussian_builder/build_gaussians.py#L732) | Refine the 256 primitives with [surface, normal and thickness losses](third_party/nerfstudio/nerfstudio/models/splatfacto_sugar.py#L709). |
| [Outward normal assignment](gaussian_builder/build_gaussians.py#L800) | Orient each Gaussian’s shortest axis using the nearest sampled mesh face and write the normal to the PLY. |

### Single mesh

Use the `mango` environment from [Getting Started](#getting-started) with a working OpenGL context. For a single mesh, choose a new output directory and run

```bash
python gaussian_builder/build_gaussians.py data/data_urdf/object/contactdb/apple/apple.stl output/new_apple
```

The resulting file, `output/new_apple/model/gs_256/final/splat.ply`, contains 256 Gaussians.

### Batch processing

To process all benchmark meshes, run the [batch builder](gaussian_builder/build_dataset.py).

```bash
python -m gaussian_builder.build_dataset output/gaussians
```

## Citation

```bibtex
@article{zhang2026mangograsp,
  title   = {{MANGO-Grasp}: Mahalanobis Fields over Geometry-Oriented 3D Gaussians for Cross-Embodiment Dexterous Grasping},
  author  = {Zhang, Heng and Ma, Kevin Yuchen and Shou, Mike Zheng and Lin, Weisi and Wu, Yan},
  journal = {arXiv preprint arXiv:2608.02014},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.02014}
}
```

## Acknowledgements

Our code repo is partially adapted from [DRO-Grasp](https://github.com/zhenyuwei2003/DRO-Grasp). We thank the [Nerfstudio](https://github.com/nerfstudio-project/nerfstudio) team for developing the framework that powers our 3DGS pipeline.

## License

The MANGO-Grasp code is available under the [MIT License](LICENSE). Third-party code and data retain their respective terms. See [Third-party notices](THIRD_PARTY_NOTICES.md).

---

<p align="center">
  <a href="docs/architecture.md">Architecture</a> ·
  <a href="release/README.md">Release files</a> ·
  <a href="#mango-grasp">Back to top</a>
</p>
