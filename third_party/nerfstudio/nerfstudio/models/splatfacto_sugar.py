# Modified by MANGO-Grasp contributors, 2026.
# Copyright 2022 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Literal, Optional, Tuple, Type, Union

import numpy as np
import torch
import torch.nn.functional as F
from pytorch_msssim import SSIM
from torch.nn import Parameter

from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy

from nerfstudio.cameras.camera_optimizers import CameraOptimizer, CameraOptimizerConfig
from nerfstudio.cameras.cameras import Cameras
from nerfstudio.data.scene_box import OrientedBox
from nerfstudio.engine.callbacks import (
    TrainingCallback,
    TrainingCallbackAttributes,
    TrainingCallbackLocation,
)
from nerfstudio.engine.optimizers import Optimizers
from nerfstudio.model_components.training_image_cache import TrainingImageCache
from nerfstudio.models.base_model import Model, ModelConfig
from nerfstudio.utils.colors import get_color
from nerfstudio.utils.math import k_nearest_sklearn, random_quat_tensor
from nerfstudio.utils.misc import torch_compile
from nerfstudio.utils.rich_utils import CONSOLE
from nerfstudio.utils.spherical_harmonics import RGB2SH, SH2RGB, num_sh_bases


def resize_image(image: torch.Tensor, d: int) -> torch.Tensor:
    if d <= 1:
        return image
    x = image.to(torch.float32).permute(2, 0, 1).unsqueeze(0)
    x = F.avg_pool2d(x, kernel_size=d, stride=d)
    return x.squeeze(0).permute(1, 2, 0)


@torch_compile()
def get_viewmat(optimized_camera_to_world: torch.Tensor) -> torch.Tensor:
    R = optimized_camera_to_world[:, :3, :3]
    T = optimized_camera_to_world[:, :3, 3:4]
    R = R * torch.tensor([[[1, -1, -1]]], device=R.device, dtype=R.dtype)
    R_inv = R.transpose(1, 2)
    T_inv = -torch.bmm(R_inv, T)
    viewmat = torch.zeros(R.shape[0], 4, 4, device=R.device, dtype=R.dtype)
    viewmat[:, 3, 3] = 1.0
    viewmat[:, :3, :3] = R_inv
    viewmat[:, :3, 3:4] = T_inv
    return viewmat


def get_rotation_matrix(quats: torch.Tensor) -> torch.Tensor:
    q = F.normalize(quats, p=2, dim=-1)
    r, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return torch.stack((
        1 - 2 * (y**2 + z**2),
        2 * (x * y - r * z),
        2 * (x * z + r * y),
        2 * (x * y + r * z),
        1 - 2 * (x**2 + z**2),
        2 * (y * z - r * x),
        2 * (x * z - r * y),
        2 * (y * z + r * x),
        1 - 2 * (x**2 + y**2),
    ), dim=1).reshape(q.shape[0], 3, 3)


@dataclass
class SplatfactoSugarModelConfig(ModelConfig):
    _target: Type = field(default_factory=lambda: SplatfactoSugarModel)

    warmup_length: int = 500
    refine_every: int = 100
    resolution_schedule: int = 3000
    background_color: Literal["random", "black", "white"] = "random"
    num_downscales: int = 2
    gt_image_cache_mb: int = 0
    """Memory budget for reusing prepared training images; 0 disables reuse."""

    cull_alpha_thresh: float = 0.1
    cull_scale_thresh: float = 0.5
    reset_alpha_every: int = 30
    densify_grad_thresh: float = 0.0008
    use_absgrad: bool = True
    densify_size_thresh: float = 0.01
    split_screen_size: float = 0.05
    cull_screen_size: float = 0.15
    stop_screen_size_at: int = 4000
    random_init: bool = False
    num_random: int = 50000
    random_scale: float = 10.0
    ssim_lambda: float = 0.2
    stop_split_at: int = 15000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    rasterize_mode: Literal["classic", "antialiased"] = "classic"

    camera_optimizer: CameraOptimizerConfig = field(
        default_factory=lambda: CameraOptimizerConfig(mode="off")
    )

    use_bilateral_grid: bool = False
    grid_shape: Tuple[int, int, int] = (16, 16, 8)
    color_corrected_metrics: bool = False

    use_sugar: bool = True
    mesh_path: str = ""
    sugar_start_step: int = 0
    sugar_every: int = 100
    sugar_surface_weight: float = 0.1
    sugar_normal_weight: float = 0.05
    sugar_thickness_weight: float = 0.3
    sugar_thickness: float = 0.002
    sugar_min_opacity: float = 0.02
    sugar_num_samples: int = 500_000
    sugar_pull_normal_only: bool = True

    plate_thin_low: float = 0.001
    plate_thin_high: float = 0.002
    plate_longest_floor: float = 0.015

    sugar_k_search: int = 16
    sugar_query_workers: int = -1
    sugar_confidence_min: float = 0.20

    disable_strategy: bool = True
    prune_to_k: int = 0
    prune_score: Literal["opacity", "opacity_size", "opacity_smax"] = "opacity_size"
    prune_state_dict: bool = True
    export_min_opacity: float = 0.02


class SplatfactoSugarModel(Model):
    config: SplatfactoSugarModelConfig

    def __init__(self, *args, seed_points=None, **kwargs):
        self.seed_points = seed_points
        self._optimizer_reset_needed = False
        self.optimizers = {}
        self.schedulers = {}
        super().__init__(*args, **kwargs)

    def populate_modules(self):
        if rasterization is None:
            raise ImportError("gsplat.rendering.rasterization is not available.")

        if self.seed_points is not None and not self.config.random_init:
            means = torch.nn.Parameter(self.seed_points[0])
        else:
            means = torch.nn.Parameter(
                (torch.rand((self.config.num_random, 3)) - 0.5) * self.config.random_scale
            )

        distances, _ = k_nearest_sklearn(means.data, 3)
        avg_dist = distances.mean(dim=-1, keepdim=True)
        scales = torch.nn.Parameter(torch.log(avg_dist.repeat(1, 3)))
        num_points = means.shape[0]
        quats = torch.nn.Parameter(random_quat_tensor(num_points))
        dim_sh = num_sh_bases(self.config.sh_degree)

        if (
            self.seed_points is not None
            and not self.config.random_init
            and self.seed_points[1] is not None
            and self.seed_points[1].shape[0] > 0
        ):
            seed_rgb = self.seed_points[1].to(torch.float32)
            shs = torch.zeros((seed_rgb.shape[0], dim_sh, 3), dtype=torch.float32, device=means.device)
            if self.config.sh_degree > 0:
                shs[:, 0, :] = RGB2SH(seed_rgb / 255.0)
            else:
                shs[:, 0, :] = torch.logit(seed_rgb / 255.0, eps=1e-10)
            features_dc = torch.nn.Parameter(shs[:, 0, :])
            features_rest = torch.nn.Parameter(shs[:, 1:, :])
        else:
            features_dc = torch.nn.Parameter(torch.rand(num_points, 3))
            features_rest = torch.nn.Parameter(torch.zeros((num_points, dim_sh - 1, 3)))

        opacities = torch.nn.Parameter(torch.logit(0.01 * torch.ones(num_points, 1)), requires_grad=False)

        self.gauss_params = torch.nn.ParameterDict(
            {
                "means": means,
                "scales": scales,
                "quats": quats,
                "features_dc": features_dc,
                "features_rest": features_rest,
                "opacities": opacities,
            }
        )

        self.camera_optimizer: CameraOptimizer = self.config.camera_optimizer.setup(
            num_cameras=self.num_train_data, device="cpu"
        )

        from torchmetrics.image import PeakSignalNoiseRatio

        self.psnr = PeakSignalNoiseRatio(data_range=1.0)
        self.ssim = SSIM(data_range=1.0, size_average=True, channel=3)

        self.step = 0
        self.crop_box: Optional[OrientedBox] = None
        self.background_color = (
            torch.tensor([0.1490, 0.1647, 0.2157])
            if self.config.background_color == "random"
            else get_color(self.config.background_color)
        )

        if self.config.disable_strategy:
            self.strategy = None
            self.strategy_state = None
        else:
            if DefaultStrategy is None:
                raise ImportError("gsplat.strategy.DefaultStrategy is not available.")
            self.strategy = DefaultStrategy(
                prune_opa=self.config.cull_alpha_thresh,
                grow_grad2d=self.config.densify_grad_thresh,
                grow_scale3d=self.config.densify_size_thresh,
                grow_scale2d=self.config.split_screen_size,
                prune_scale3d=self.config.cull_scale_thresh,
                prune_scale2d=self.config.cull_screen_size,
                refine_scale2d_stop_iter=self.config.stop_screen_size_at,
                refine_start_iter=self.config.warmup_length,
                refine_stop_iter=self.config.stop_split_at,
                reset_every=self.config.reset_alpha_every * self.config.refine_every,
                refine_every=self.config.refine_every,
                pause_refine_after_reset=self.num_train_data + self.config.refine_every,
                absgrad=self.config.use_absgrad,
                verbose=True,
            )
            self.strategy_state = self.strategy.initialize_state(scene_scale=1.0)

        self._sugar_enabled = bool(self.config.use_sugar)
        self._sugar_last_update = -1
        self._sugar_closest_pts = None
        self._sugar_closest_normals = None
        self._sugar_valid = None
        self._sugar_valid_ids = None
        self._sugar_confidence = None
        self._sugar_pts_cpu = None
        self._sugar_normals_cpu = None
        self.register_buffer("_sugar_pts", None, persistent=False)
        self.register_buffer("_sugar_normals", None, persistent=False)
        self._sugar_tree = None
        if self._sugar_enabled:
            if not self.config.mesh_path:
                raise ValueError("SuGaR requires the source mesh")
            import trimesh

            mesh = trimesh.load(self.config.mesh_path, force="mesh")
            mesh.remove_unreferenced_vertices()
            mesh.update_faces(mesh.unique_faces())
            mesh.update_faces(mesh.nondegenerate_faces())
            mesh.fix_normals()
            if hasattr(mesh, "is_watertight") and not mesh.is_watertight:
                CONSOLE.print(
                    "[yellow]SuGaR mesh:[/yellow] mesh is not watertight; signed-distance cleanup may be noisy."
                )

            points, face_indices = trimesh.sample.sample_surface(mesh, self.config.sugar_num_samples)
            normals = mesh.face_normals[face_indices]
            self._sugar_pts_cpu = np.asarray(points, dtype=np.float32)
            self._sugar_normals_cpu = np.asarray(normals, dtype=np.float32)
            self._sugar_pts = torch.from_numpy(self._sugar_pts_cpu)
            self._sugar_normals = torch.from_numpy(self._sugar_normals_cpu)

            from scipy.spatial import cKDTree
            self._sugar_tree = cKDTree(self._sugar_pts_cpu)

    @property
    def colors(self):
        return SH2RGB(self.features_dc) if self.config.sh_degree > 0 else torch.sigmoid(self.features_dc)

    @property
    def shs_0(self):
        return self.features_dc if self.config.sh_degree > 0 else RGB2SH(torch.sigmoid(self.features_dc))

    @property
    def shs_rest(self):
        return self.features_rest

    @property
    def num_points(self):
        return self.means.shape[0]

    @property
    def means(self):
        return self.gauss_params["means"]

    @property
    def scales(self):
        return self.gauss_params["scales"]

    @property
    def quats(self):
        return self.gauss_params["quats"]

    @property
    def features_dc(self):
        return self.gauss_params["features_dc"]

    @property
    def features_rest(self):
        return self.gauss_params["features_rest"]

    @property
    def opacities(self):
        return self.gauss_params["opacities"]

    @torch.no_grad()
    def _compute_keep_idx_deterministic(self, k: int) -> Optional[torch.Tensor]:
        N = self.num_points
        if k <= 0 or N <= k:
            return None
        op = torch.sigmoid(self.opacities).squeeze(-1)
        if self.config.prune_score == "opacity":
            score = op
        else:
            s = torch.exp(self.scales)
            size = s.max(dim=1).values if self.config.prune_score == "opacity_smax" else s.mean(dim=1)
            score = op * size
        score = torch.where(op > 1e-6, score, score.new_zeros(()))
        order = torch.argsort(torch.arange(N, device=self.device), stable=True)
        order = order[torch.argsort(score[order], descending=True, stable=True)]
        return torch.sort(order[:k]).values

    @torch.no_grad()
    def _clamp_opacity_logits_for_export(self, logits: torch.Tensor) -> torch.Tensor:
        min_op = float(getattr(self.config, "export_min_opacity", 0.0))
        if min_op <= 0.0:
            return logits
        min_logit = float(torch.logit(torch.tensor(max(min_op, 1e-6))).item())
        return torch.maximum(logits, logits.new_full((), min_logit))

    def load_state_dict(self, state_dict, **kwargs):
        self.step = 0
        target_key = "gauss_params.means" if "gauss_params.means" in state_dict else "means"

        if target_key in state_dict:
            loaded_num = state_dict[target_key].shape[0]
            current_num = self.means.shape[0]
            if loaded_num != current_num:
                CONSOLE.print(f"[Surgery] ✂️ Point mismatch detected: {current_num} -> {loaded_num}")
                new_params = torch.nn.ParameterDict()
                for name, param in self.gauss_params.items():
                    checkpoint_key = f"gauss_params.{name}" if f"gauss_params.{name}" in state_dict else name
                    if checkpoint_key in state_dict:
                        loaded = state_dict[checkpoint_key]
                        new_params[name] = torch.nn.Parameter(
                            torch.zeros_like(loaded, device=param.device, dtype=param.dtype),
                            requires_grad=param.requires_grad,
                        )
                self.gauss_params = new_params
                self._optimizer_reset_needed = True

        super().load_state_dict(state_dict, **kwargs)

        if getattr(self, "_sugar_enabled", False):
            self._sugar_closest_pts = None
            self._sugar_closest_normals = None
            self._sugar_valid = None
            self._sugar_valid_ids = None
            self._sugar_confidence = None
            self._sugar_last_update = -1

    def state_dict(self, *args, **kwargs):
        sd = super().state_dict(*args, **kwargs)
        if not getattr(self.config, "prune_state_dict", False):
            return sd

        if "gauss_params.opacities" in sd:
            sd["gauss_params.opacities"] = self._clamp_opacity_logits_for_export(sd["gauss_params.opacities"])

        k = int(getattr(self.config, "prune_to_k", 0))
        keep = self._compute_keep_idx_deterministic(k) if k > 0 else None
        if keep is None:
            return sd

        for p in ["means", "scales", "quats", "features_dc", "features_rest", "opacities"]:
            key = f"gauss_params.{p}"
            if key in sd and isinstance(sd[key], torch.Tensor):
                sd[key] = sd[key][keep].contiguous()
        return sd

    def set_crop(self, crop_box: Optional[OrientedBox]):
        self.crop_box = crop_box

    def set_background(self, background_color: torch.Tensor):
        self.background_color = background_color

    def _get_downscale_factor(self):
        return 2 ** max((self.config.num_downscales - self.step // self.config.resolution_schedule), 0) if self.training else 1

    def _downscale_if_required(self, image):
        d = self._get_downscale_factor()
        return resize_image(image, d) if d > 1 else image

    @staticmethod
    def get_empty_outputs(width, height, background):
        return {
            "rgb": background.repeat(height, width, 1),
            "depth": background.new_ones(height, width, 1) * 10,
            "accumulation": background.new_zeros(height, width, 1),
            "background": background,
        }

    def _get_background_color(self):
        if self.config.background_color == "random":
            return torch.rand(3, device=self.device) if self.training else self.background_color.to(self.device)
        if self.config.background_color == "white":
            return torch.ones(3, device=self.device)
        return torch.zeros(3, device=self.device)

    def get_gaussian_param_groups(self) -> Dict[str, List[Parameter]]:
        return {
            n: [self.gauss_params[n]]
            for n in ["means", "scales", "quats", "features_dc", "features_rest"]
        }

    def get_param_groups(self) -> Dict[str, List[Parameter]]:
        gps = self.get_gaussian_param_groups()
        self.camera_optimizer.get_param_groups(param_groups=gps)
        return gps

    def _weighted_mean(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return (x * w).sum() / w.sum().clamp(min=1e-6)

    def _get_sugar_loss_targets(self):
        """Cache surface targets until the source tensors or their versions change."""
        sources = (self._sugar_valid_ids, self._sugar_closest_pts,
                   self._sugar_closest_normals, self._sugar_confidence)
        cacheable = (not torch.is_inference_mode_enabled()
                     and not torch.is_autocast_enabled(self.device.type)
                     and all(not x.requires_grad and not torch.is_inference(x) for x in sources))
        entry = getattr(self, "_sugar_loss_target_cache", None) if cacheable else None
        if entry is not None:
            previous, versions, targets, target_versions = entry
            if (all(a is b and a._version == version
                    for a, b, version in zip(sources, previous, versions))
                    and all(x._version == version for x, version in zip(targets, target_versions))):
                return targets
        ids, points, normals, confidence = sources
        targets = (points[ids], F.normalize(normals[ids], dim=-1), 0.15 + 0.85 * confidence[ids])
        if cacheable:
            self._sugar_loss_target_cache = (
                sources, tuple(x._version for x in sources),
                targets, tuple(x._version for x in targets),
            )
        return targets

    @torch.no_grad()
    def _plate_probe_points(self, ids: torch.Tensor) -> torch.Tensor:
        scales = torch.exp(self.scales[ids])
        order = scales.argsort(dim=1)
        row = torch.arange(ids.numel(), device=self.device)
        R = get_rotation_matrix(self.quats[ids])

        n = R[row, :, order[:, 0]]
        t1 = R[row, :, order[:, 1]]
        t2 = R[row, :, order[:, 2]]

        s_sorted = torch.gather(scales, 1, order)
        sn = s_sorted[:, 0:1]
        st1 = s_sorted[:, 1:2]
        st2 = s_sorted[:, 2:3]

        m = self.means[ids]
        probes = torch.stack(
            [
                m,
                m + 0.90 * st1 * t1,
                m - 0.90 * st1 * t1,
                m + 0.90 * st2 * t2,
                m - 0.90 * st2 * t2,
                m + 0.50 * sn * n,
                m - 0.50 * sn * n,
            ],
            dim=1,
        )
        return probes

    @torch.no_grad()
    def _update_sugar_cache(self):
        N = self.num_points
        needs_resize = self._sugar_closest_pts is None or self._sugar_closest_pts.shape[0] != N

        if not needs_resize:
            if (
                not getattr(self, "_sugar_enabled", False)
                or self.step < self.config.sugar_start_step
                or (self.step - self._sugar_last_update) < self.config.sugar_every
            ):
                return

        if needs_resize:
            self._sugar_closest_pts = torch.zeros((N, 3), device=self.device, dtype=torch.float32)
            self._sugar_closest_normals = torch.zeros((N, 3), device=self.device, dtype=torch.float32)
            self._sugar_valid = torch.zeros((N,), device=self.device, dtype=torch.bool)
            self._sugar_confidence = torch.zeros((N,), device=self.device, dtype=torch.float32)

        ids = torch.arange(N, device=self.device)

        self._sugar_valid.fill_(False)
        self._sugar_valid_ids = ids[:0]
        self._sugar_confidence.zero_()

        if ids.numel() == 0:
            self._sugar_last_update = self.step
            return

        pts_cpu = self.means[ids].detach().cpu().numpy().astype(np.float32)

        K_SEARCH = max(2, int(self.config.sugar_k_search))
        _, nn_idx = self._sugar_tree.query(pts_cpu, k=K_SEARCH, workers=self.config.sugar_query_workers)

        nn_ids = torch.from_numpy(nn_idx).to(self.device)
        mesh_normals_all = self._sugar_normals[nn_ids]
        mesh_pts_all = self._sugar_pts[nn_ids]

        scales = torch.exp(self.scales[ids])
        min_scale_idx = scales.argmin(dim=-1)
        rot_mats = get_rotation_matrix(self.quats[ids])
        row = torch.arange(len(ids), device=self.device)
        gauss_normal = rot_mats[row, :, min_scale_idx]

        alignment_abs = (gauss_normal.unsqueeze(1) * mesh_normals_all).sum(dim=-1).abs()

        rel = self.means[ids].unsqueeze(1) - mesh_pts_all
        plane_signed = (rel * mesh_normals_all).sum(dim=-1, keepdim=True)
        plane_offset = plane_signed.abs().squeeze(-1)
        lateral = torch.norm(rel - plane_signed * mesh_normals_all, dim=-1)

        score = 1.00 * plane_offset + 0.50 * lateral + 0.20 * (1.0 - alignment_abs)

        valid_mask = alignment_abs > -1.0
        score_valid = torch.where(valid_mask, score, torch.full_like(score, float("inf")))

        best_idx = score_valid.argmin(dim=1)
        best_alignment = alignment_abs[row, best_idx]
        any_valid = valid_mask.any(dim=1)
        valid_count = valid_mask.sum(dim=1)

        valid_rows = torch.nonzero(any_valid, as_tuple=False).squeeze(-1)
        self._sugar_valid_ids = ids[valid_rows]
        if valid_rows.numel() > 0:
            vr = valid_rows
            self._sugar_closest_pts[ids[vr]] = mesh_pts_all[vr, best_idx[vr]]
            self._sugar_closest_normals[ids[vr]] = F.normalize(
                mesh_normals_all[vr, best_idx[vr]], dim=-1
            )
            self._sugar_valid[ids[vr]] = True

        # Confidence only uses the smallest two values, not the full ordering.
        sorted_valid_scores, _ = torch.topk(score_valid, k=2, dim=1, largest=False, sorted=True)
        best_score = sorted_valid_scores[:, 0]
        second_score = sorted_valid_scores[:, 1]
        gap = (second_score - best_score).clamp(min=0.0)
        denom = second_score.abs().clamp(min=1e-6)
        multi_conf = torch.clamp(gap / denom, 0.0, 1.0) * best_alignment
        single_conf = 0.25 * best_alignment
        conf = torch.where(
            valid_count >= 2,
            multi_conf,
            torch.where(valid_count == 1, single_conf, torch.zeros_like(best_score)),
        )
        conf = torch.where(any_valid, conf, torch.zeros_like(conf))
        self._sugar_confidence[ids] = conf

        self._sugar_last_update = self.step

    def step_cb(self, optimizers: Optimizers, step: int):
        self.step = step
        self.optimizers = optimizers.optimizers
        self.schedulers = optimizers.schedulers

        if getattr(self, "_optimizer_reset_needed", False):
            CONSOLE.print("[System] 🛠️ Performing optimizer surgery to relink resized parameters...")
            for param_name, new_param in self.gauss_params.items():
                if param_name in self.optimizers:
                    optimizer = self.optimizers[param_name]
                    for param_group in optimizer.param_groups:
                        param_group["params"] = [new_param]
                    optimizer.state = defaultdict(dict)
            self._optimizer_reset_needed = False
            CONSOLE.print("[System] Optimizer relinked.")

        if getattr(self, "_sugar_enabled", False):
            self._update_sugar_cache()

    def get_training_callbacks(
        self, training_callback_attributes: TrainingCallbackAttributes
    ) -> List[TrainingCallback]:
        return [
            TrainingCallback(
                [TrainingCallbackLocation.BEFORE_TRAIN_ITERATION],
                self.step_cb,
                args=[training_callback_attributes.optimizers],
            ),
        ]

    def get_outputs(self, camera: Cameras) -> Dict[str, Union[torch.Tensor, List]]:
        optimized_camera_to_world = (
            self.camera_optimizer.apply_to_camera(camera) if self.training else camera.camera_to_worlds
        ).to(self.device)

        colors_crop = torch.cat((self.features_dc[:, None, :], self.features_rest), dim=1)
        camera_scale_fac = self._get_downscale_factor()
        camera.rescale_output_resolution(1 / camera_scale_fac)
        viewmat = get_viewmat(optimized_camera_to_world)
        K = camera.get_intrinsics_matrices(device=self.device)
        W, H = int(camera.width.item()), int(camera.height.item())
        camera.rescale_output_resolution(camera_scale_fac)

        sh_degree_to_use = (
            min(self.step // self.config.sh_degree_interval, self.config.sh_degree)
            if self.config.sh_degree > 0
            else None
        )
        if sh_degree_to_use is None:
            colors_crop = torch.sigmoid(colors_crop).squeeze(1)

        absgrad = self.strategy.absgrad if self.strategy is not None else False
        render, alpha, self.info = rasterization(
            means=self.means,
            quats=self.quats,
            scales=torch.exp(self.scales),
            opacities=torch.sigmoid(self.opacities).squeeze(-1),
            colors=colors_crop,
            viewmats=viewmat,
            Ks=K,
            width=W,
            height=H,
            packed=False,
            near_plane=0.01,
            far_plane=1e10,
            render_mode="RGB+ED",
            sh_degree=sh_degree_to_use,
            sparse_grad=False,
            absgrad=absgrad,
            rasterize_mode=self.config.rasterize_mode,
        )
        if self.training and self.strategy is not None:
            self.strategy.step_pre_backward(
                self.gauss_params, self.optimizers, self.strategy_state, self.step, self.info
            )

        alpha = alpha[:, ...]
        background = self._get_background_color()
        rgb = torch.clamp(render[:, ..., :3] + (1 - alpha) * background, 0.0, 1.0)
        depth_im = torch.where(alpha > 0, render[:, ..., 3:4], torch.full_like(render[:, ..., 3:4], 10.0)).squeeze(0)
        if background.shape[0] == 3 and not self.training:
            background = background.expand(H, W, 3)
        return {
            "rgb": rgb.squeeze(0),
            "depth": depth_im,
            "accumulation": alpha.squeeze(0),
            "background": background,
            "viewmat": viewmat,
            "K": K,
        }

    def get_gt_img(self, image: torch.Tensor):
        if self.training and self.config.gt_image_cache_mb > 0:
            max_bytes = self.config.gt_image_cache_mb * 1024 * 1024
            cache = getattr(self, "_gt_image_cache", None)
            if cache is None or cache.max_bytes != max_bytes:
                cache = self._gt_image_cache = TrainingImageCache(max_bytes)
            return cache.get(image, self._get_downscale_factor(), self.device,
                             self.num_train_data, self._prepare_gt_img)
        return self._prepare_gt_img(image)

    def _prepare_gt_img(self, image: torch.Tensor):
        """Convert the target image to floating point and apply the training resolution."""
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        return self._downscale_if_required(image).to(self.device)

    def composite_with_background(self, image, background) -> torch.Tensor:
        if image.shape[2] == 4:
            alpha = image[..., -1].unsqueeze(-1).repeat((1, 1, 3))
            return alpha * image[..., :3] + (1 - alpha) * background
        return image

    def get_metrics_dict(self, outputs, batch) -> Dict[str, torch.Tensor]:
        gt_rgb = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        d = {"psnr": self.psnr(outputs["rgb"], gt_rgb), "gaussian_count": self.num_points}
        self.camera_optimizer.get_metrics_dict(d)
        return d

    def get_loss_dict(self, outputs, batch, metrics_dict=None) -> Dict[str, torch.Tensor]:
        complexity_weight = torch.ones_like(outputs["rgb"][..., 0])
        pred_img = outputs["rgb"]
        gt_rgba = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        gt_img = gt_rgba[..., :3] if gt_rgba.shape[-1] == 4 else gt_rgba
        if gt_img.dtype == torch.uint8:
            gt_img = gt_img.float() / 255.0
        if gt_img.shape[:2] != pred_img.shape[:2]:
            gt_img = F.interpolate(
                gt_img.permute(2, 0, 1).unsqueeze(0),
                size=pred_img.shape[:2],
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).permute(1, 2, 0)

        weighted_rgb_diff = torch.abs(gt_img - pred_img) * complexity_weight.unsqueeze(-1)
        loss_dict = {
            "main_loss": (1 - self.config.ssim_lambda) * weighted_rgb_diff.mean()
            + self.config.ssim_lambda
            * (1 - self.ssim(gt_img.permute(2, 0, 1)[None, ...], pred_img.permute(2, 0, 1)[None, ...]))
        }

        if getattr(self, "_sugar_enabled", False) and self.step >= self.config.sugar_start_step:
            scales3 = torch.exp(self.scales)
            _, min_indices = scales3.min(dim=1)
            # Validity only changes in _update_sugar_cache. Reuse its indices
            # instead of synchronizing GPU -> CPU twice on every loss call.
            if self._sugar_valid_ids is not None:
                ids = self._sugar_valid_ids
                if ids.numel() > 0:
                    surf_p, surf_n, w = self._get_sugar_loss_targets()

                    v = self.means[ids] - surf_p
                    d_plane = (v * surf_n).sum(dim=-1)

                    if self.config.sugar_pull_normal_only:
                        far_from_surface = d_plane.abs() > self.config.sugar_thickness
                        if far_from_surface.any():
                            loss_dict["sugar_surface"] = (
                                self._weighted_mean(d_plane[far_from_surface].pow(2), w[far_from_surface])
                                * self.config.sugar_surface_weight
                            )
                    else:
                        loss_dict["sugar_surface"] = (
                            self._weighted_mean(v.pow(2).sum(dim=-1), w)
                            * self.config.sugar_surface_weight
                        )

                    rot_matrices = get_rotation_matrix(self.quats[ids])
                    shortest_axis = rot_matrices[
                        torch.arange(rot_matrices.shape[0], device=self.device), :, min_indices[ids]
                    ]
                    normal_err = 1.0 - F.cosine_similarity(shortest_axis, surf_n, dim=-1).abs()
                    loss_dict["sugar_normal"] = (
                        self._weighted_mean(normal_err, w) * self.config.sugar_normal_weight
                    )

            all_ids = torch.arange(self.num_points, device=self.device)
            if all_ids.numel() > 0:

                s_sorted, _ = torch.sort(scales3[all_ids], dim=1)
                s0 = s_sorted[:, 0]
                s1 = s_sorted[:, 1]
                s2 = s_sorted[:, 2]

                thin_low_violation = torch.relu(self.config.plate_thin_low - s0)
                thin_high_violation = torch.relu(s0 - self.config.plate_thin_high)
                s1_floor_violation = torch.relu(self.config.plate_longest_floor - s1)
                s2_floor_violation = torch.relu(self.config.plate_longest_floor - s2)

                loss_dict["plate_like"] = (
                    (thin_high_violation.mean() * 50.0) +
                    (thin_low_violation.mean() * 10.0) +
                    (s1_floor_violation.mean() * 10.0) +
                    (s2_floor_violation.mean() * 10.0)
                ) * self.config.sugar_thickness_weight

        if self.training:
            self.camera_optimizer.get_loss_dict(loss_dict)
        return loss_dict

    @torch.no_grad()
    def get_outputs_for_camera(self, camera: Cameras, obb_box=None) -> Dict[str, torch.Tensor]:
        self.set_crop(obb_box)
        return self.get_outputs(camera.to(self.device))

    def get_image_metrics_and_images(self, outputs, batch):
        gt_rgb = self.composite_with_background(self.get_gt_img(batch["image"]), outputs["background"])
        return {"psnr": float(self.psnr(gt_rgb, outputs["rgb"]).item())}, {
            "img": torch.cat([gt_rgb, outputs["rgb"]], dim=1)
        }
