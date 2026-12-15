# MANGO-Grasp architecture

Start with [evaluation](../evaluate.py) or the [Allegro example](../examples/evaluate_apple.sh). Paths default to the source checkout. Set `MANGO_ROOT` to a complete checkout when using a separate package installation.

| Stage | Implementation | Input and output |
| --- | --- | --- |
| [3DGS pipeline](../README.md#3dgs-pipeline) | [Single mesh](../gaussian_builder/build_gaussians.py) · [Batch](../gaussian_builder/build_dataset.py) | Mesh to 256 oriented Gaussians |
| Contact priors | [Preprocessing](../scripts/preprocessing/) | Mesh distances to heatmaps and weighted robot keypoints |
| Training examples | [CMAP](../mango/datasets/CMapDataset.py) | Grasps and geometry to per-keypoint weights and target fields |
| Field prediction | [Network](../mango/models/network.py) | Robot and Gaussian encoders, bidirectional attention, CVAE and pairwise MLP |
| Training objective | [Lightning modules](../mango/models/module.py) | Contact-weighted reconstruction and KL loss |
| Hand kinematics | [Hand model](../mango/kinematics/hand_model.py) | Joint configuration to transformed keypoints |
| Grasp realization | [Optimization](../mango/optimization/grasp_optimization.py) | Predicted field and initial configuration to optimized joint values |
| Evaluation | [Evaluation script](../evaluate.py) and [Isaac Gym worker](../evaluation/isaac/) | Candidate grasps to simulation results |
| Dataset explorer | [CMAP and Gaussian viewer](../visualization/vis_dataset.py) | Ground-truth poses, hand keypoints and contact priors |
| Visualization | [Viser](../visualization/vis_validation.py) | Saved grasps and object meshes to an interactive scene |

The default field has shape `[batch, 256 hand keypoints, 256 object Gaussians]`. Contact weights have shape `[batch, 256]` and broadcast only over Gaussians. The default training hands are Allegro, Barrett and ShadowHand. Sharpa uses uniform weights.

## Field network

Build the network with `create_network(cfg, mode="train")` using the full Hydra configuration.
Call it with `network(robot_pc, gs_center, gs_rot, gs_scale, gs_normal, target_pc=target)`.

1. [DGCNN](../mango/models/encoder.py) encodes hand keypoints. The [FK head](../mango/models/robot_encoder.py) supervises pretraining. Field training keeps DGCNN weights fixed while updating BatchNorm statistics.
2. The [Gaussian encoder](../mango/models/point_transformer.py) combines centers, scales, 6D rotations and normals in four local blocks and one global block.
3. Two independent [Transformers](../mango/models/transformer.py) update hand and object tokens from the same input features in opposite directions.
4. Training and in-training validation sample the [CVAE posterior](../mango/models/latent_encoder.py) using target keypoints. Benchmark evaluation samples a standard normal prior.
5. The [pairwise MLP](../mango/models/mlp.py) scores hand and object features with a shared latent sample.

## Inference and evaluation

[Evaluation](../evaluate.py) uses the [field network](../mango/prediction.py) to predict distances, optimizes hand configurations and validates grasps in Isaac Gym. The [reporter](../evaluation/reporting.py) saves per-object metrics and grasp poses. See the [evaluation commands](../README.md#evaluation) and [viewer](../README.md#visualization).

The timing and batch size columns in the CSV depend on the benchmark.

| Dataset | Time recorded per split | Robot summary batch size |
| --- | --- | --- |
| CMAP | Inference wall time plus steady optimization time, divided by split size | Grasps per object |
| MultiGripper | Optimization wall time for the split | Total grasps for the hand |

## Data preparation

Use the object identifiers in the [CMAP split](../splits/cmap.json) and [MultiGripperGrasp list](../splits/multigripper40.txt). Gaussian centers and normals must share the mesh coordinate frame. The builder samples uncovered regions when fewer than 256 Gaussians remain.

The packaged keypoints include contact weights. To regenerate them for Allegro, Barrett or ShadowHand, compute a contact heatmap from CMAP training poses and map it to the hand keypoints. For example, run these commands from the repository root.

```bash
python -m scripts.preprocessing.robot_contact_map --robot_names allegro
python -m scripts.preprocessing.generate_robot_pc_with_contact_map --robot_name allegro --heatmap_dir output/contact_heatmaps_sdf
```

## Checks

Run these checks from the repository root.

| Environment and inputs | Command |
| --- | --- |
| Benchmark data | `python -m scripts.verify_data` |
| Training environment | `python train.py --cfg job` |
| Evaluation environment | `python evaluate.py +evaluation.dataset=cmap --cfg job` and `python evaluate.py +evaluation.dataset=multigripper --cfg job` |
