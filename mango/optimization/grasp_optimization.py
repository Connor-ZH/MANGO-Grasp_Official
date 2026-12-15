import warnings
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class GraspOptimizationOptions:
    hand_points_backend: str = "torch"
    enable_cuda_graph: bool = True
    cuda_graph_warmup_steps: int = 3
    enable_self_collision_loss: bool = True
    initial_lr: float = 0.01
    min_lr: float = 0.001
    wrist_decay_start: float = 0.3
    wrist_decay_floor: float = 0.3
    wrist_decay_trigger: float = 0.5
    finger_grad_scale: float = 3.0
    grad_clip_norm: float = 0.5
    target_weight: float = 50.0
    penetration_weight: float = 1200.0
    joint_weight: float = 100.0
    self_collision_weight: float = 200
    surface_margin: float = -0.001
    proximity_decay: float = 100.0
    collision_margin: float = 0.01
    topk: int = 20
    adjacent_link_gap: int = 1
    enable_contact_prior: bool = True

    def __post_init__(self):
        if self.hand_points_backend != "torch":
            raise ValueError("Only the 'torch' hand-points backend is supported.")


@dataclass
class GraspOptimizationResult:
    q: torch.Tensor
    graph_enabled: bool = False


def _zero_param_grads_in_place(params) -> None:
    for param in params:
        if param.grad is not None:
            param.grad.zero_()


def _get_hand_points_xyz(hand, q_batch: torch.Tensor, context: Dict[str, object]) -> torch.Tensor:
    return context["points_fn"](q_batch)


def _compute_target_loss_and_rho(
    pts_opt: torch.Tensor,
    weights: torch.Tensor,
    target_gt: torch.Tensor,
    gs_center: torch.Tensor,
    gs_scales_linear: torch.Tensor,
    gs_rotmats: torch.Tensor,
):
    if weights.dim() == 2:
        weights = weights.unsqueeze(-1)

    delta = pts_opt.unsqueeze(2) - gs_center.unsqueeze(1)
    local_delta = torch.einsum("bpgi,bgij->bpgj", delta, gs_rotmats)
    scaled = local_delta / (gs_scales_linear.unsqueeze(1) + 1e-8)
    rho2 = torch.sum(scaled ** 2, dim=-1)
    rho_opt = torch.sqrt(torch.clamp(rho2, min=1e-12))
    pred_eval = torch.log1p(rho_opt)
    unreduced_loss = torch.relu(pred_eval - target_gt)
    loss_target = (unreduced_loss * weights).mean(dim=(1, 2))
    return loss_target, rho_opt


def _compute_penetration_loss(
    pts_opt: torch.Tensor,
    rho_opt: torch.Tensor,
    gs_center: torch.Tensor,
    gs_norm_safe: torch.Tensor,
    options: GraspOptimizationOptions,
):
    point_count = pts_opt.shape[1]
    closest_idx = rho_opt.argmin(dim=-1)
    gather_idx_xyz = closest_idx.unsqueeze(-1).expand(-1, -1, 3)
    closest_gs_center = torch.gather(gs_center, 1, gather_idx_xyz)
    closest_normal = torch.gather(gs_norm_safe, 1, gather_idx_xyz)

    closest_vec = pts_opt - closest_gs_center
    signed_dist = (closest_vec * closest_normal).sum(dim=-1)

    penetration = torch.relu(options.surface_margin - signed_dist)
    euclidean_dist = torch.sqrt(torch.clamp(torch.sum(closest_vec ** 2, dim=-1), min=1e-12))
    proximity_weight = torch.exp(-euclidean_dist * options.proximity_decay)
    masked_penetration = penetration * proximity_weight

    k_val_pen = min(options.topk, point_count)
    return torch.topk(masked_penetration, k=k_val_pen, dim=1)[0].mean(dim=1)


def _compute_joint_limit_loss(
    q_opt: torch.Tensor,
    lower_joint_limits: torch.Tensor,
    upper_joint_limits: torch.Tensor,
):
    joints = q_opt[:, 6:]
    penalty_lower = torch.relu(lower_joint_limits - joints)
    penalty_upper = torch.relu(joints - upper_joint_limits)
    return (penalty_lower ** 2 + penalty_upper ** 2).mean(dim=1)


def _compute_self_collision_loss(
    pts_opt: torch.Tensor,
    diff_link_mask: torch.Tensor,
    options: GraspOptimizationOptions,
):
    point_count = pts_opt.shape[1]
    diffs = pts_opt.unsqueeze(2) - pts_opt.unsqueeze(1)
    dist_mat = torch.sqrt(torch.clamp(torch.sum(diffs ** 2, dim=-1), min=1e-12))

    self_penetration = torch.relu(options.collision_margin - dist_mat)
    masked_penetration_sc = self_penetration * diff_link_mask

    worst_per_point = masked_penetration_sc.max(dim=2)[0]
    k_val_sc = min(options.topk, point_count)
    return torch.topk(worst_per_point, k=k_val_sc, dim=1)[0].mean(dim=1)


def _get_grasp_loss_helpers(options):
    return {
        "target": _compute_target_loss_and_rho,
        "penetration": lambda pts_opt, rho_opt, gs_center, gs_norm_safe: _compute_penetration_loss(
            pts_opt, rho_opt, gs_center, gs_norm_safe, options
        ),
        "joint": _compute_joint_limit_loss,
        "self_collision": lambda pts_opt, diff_link_mask: _compute_self_collision_loss(
            pts_opt, diff_link_mask, options
        ),
    }


def _build_cuda_graph_state(
    q_opt: torch.Tensor,
    hand,
    loss_helpers,
    context: Dict[str, Optional[torch.Tensor]],
    device: torch.device,
    options: GraspOptimizationOptions,
):
    if not options.enable_cuda_graph:
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        return None

    graph = torch.cuda.CUDAGraph()
    warmup_stream = torch.cuda.Stream(device=device)
    q_static = q_opt.detach().clone()
    q_static.requires_grad_(True)
    grad_buffer = torch.zeros_like(q_opt)

    with warnings.catch_warnings(record=True) as graph_warnings:
        warnings.simplefilter("always")
        with torch.cuda.stream(warmup_stream):
            for _ in range(options.cuda_graph_warmup_steps):
                _zero_param_grads_in_place([q_static])
                pts_warm = _get_hand_points_xyz(hand, q_static, context)
                loss_target_warm, rho_opt_warm = loss_helpers["target"](
                    pts_warm,
                    context["weights_const"],
                    context["target_gt"],
                    context["gs_center"],
                    context["gs_scales_linear"],
                    context["gs_rotmats"],
                )
                loss_penetration_warm = loss_helpers["penetration"](
                    pts_warm,
                    rho_opt_warm,
                    context["gs_center"],
                    context["gs_norm_safe"],
                )
                loss_joint_warm = loss_helpers["joint"](
                    q_static,
                    context["lower_joint_limits"],
                    context["upper_joint_limits"],
                )
                warm_total = (
                    options.target_weight * loss_target_warm
                    + options.penetration_weight * loss_penetration_warm
                    + options.joint_weight * loss_joint_warm
                )
                if options.enable_self_collision_loss:
                    loss_self_collision_warm = loss_helpers["self_collision"](
                        pts_warm,
                        context["diff_link_mask"],
                    )
                    warm_total = warm_total + options.self_collision_weight * loss_self_collision_warm
                warm_total.sum().backward()

        torch.cuda.current_stream(device).wait_stream(warmup_stream)
        _zero_param_grads_in_place([q_static])

        graph_ctx = torch.cuda.graph(graph, capture_error_mode="relaxed")
        with graph_ctx:
            pts_graph = _get_hand_points_xyz(hand, q_static, context)
            loss_target_graph, rho_opt_graph = loss_helpers["target"](
                pts_graph,
                context["weights_const"],
                context["target_gt"],
                context["gs_center"],
                context["gs_scales_linear"],
                context["gs_rotmats"],
            )
            loss_penetration_graph = loss_helpers["penetration"](
                pts_graph,
                rho_opt_graph,
                context["gs_center"],
                context["gs_norm_safe"],
            )
            loss_joint_graph = loss_helpers["joint"](
                q_static,
                context["lower_joint_limits"],
                context["upper_joint_limits"],
            )
            total_loss_graph = (
                options.target_weight * loss_target_graph
                + options.penetration_weight * loss_penetration_graph
                + options.joint_weight * loss_joint_graph
            )
            if options.enable_self_collision_loss:
                loss_self_collision_graph = loss_helpers["self_collision"](
                    pts_graph,
                    context["diff_link_mask"],
                )
                total_loss_graph = total_loss_graph + options.self_collision_weight * loss_self_collision_graph
            total_loss_graph.sum().backward()

    for caught_warning in graph_warnings:
        if "CUDA Graph is empty" in str(caught_warning.message):
            raise RuntimeError("cuda_graph_validation_failed: empty graph capture")

    _zero_param_grads_in_place([q_static])
    graph.replay()
    torch.cuda.synchronize(device)
    if q_static.grad is None:
        raise RuntimeError("cuda_graph_validation_failed: replay produced no gradient")

    _zero_param_grads_in_place([q_static])
    return {
        "graph": graph,
        "q_static": q_static,
        "grad_buffer": grad_buffer,
    }


def build_grasp_optimization_context(
    pred_dist: torch.Tensor,
    gs_center: torch.Tensor,
    gs_scale: torch.Tensor,
    gs_rotmats: torch.Tensor,
    gs_normal: torch.Tensor,
    hand,
    device: torch.device,
    batch_size: int,
    dtype: torch.dtype,
    options: Optional[GraspOptimizationOptions] = None,
):
    options = options or GraspOptimizationOptions()

    if pred_dist.dim() == 2:
        target_gt = torch.log1p(pred_dist).unsqueeze(0).expand(batch_size, -1, -1)
    else:
        target_gt = torch.log1p(pred_dist)

    if gs_center.dim() == 2:
        gs_center_batched = gs_center.unsqueeze(0).expand(batch_size, -1, -1)
    else:
        gs_center_batched = gs_center

    if gs_scale.dim() == 2:
        gs_scales_linear = torch.clamp(torch.exp(gs_scale), min=1e-3).unsqueeze(0).expand(batch_size, -1, -1)
    else:
        gs_scales_linear = torch.clamp(torch.exp(gs_scale), min=1e-3)

    if gs_rotmats.dim() == 3:
        gs_rotmats_batched = gs_rotmats.unsqueeze(0).expand(batch_size, -1, -1, -1)
    else:
        gs_rotmats_batched = gs_rotmats

    gs_norm_safe_batched = torch.nn.functional.normalize(gs_normal, dim=-1)
    if gs_normal.dim() == 2:
        gs_norm_safe_batched = gs_norm_safe_batched.unsqueeze(0).expand(batch_size, -1, -1)

    if options.enable_contact_prior:
        weights_const = hand.get_links_pc_weights(device=device, dtype=dtype, batch_size=batch_size)
    else:
        num_hand_points = sum(len(points) for points in hand.links_pc.values())
        weights_const = torch.ones((batch_size, num_hand_points), device=device, dtype=dtype)

    diff_link_mask = None
    if options.enable_self_collision_loss:
        diff_link_mask = hand.get_links_pc_self_collision_mask(
            device=device,
            dtype=dtype,
            adjacent_link_gap=options.adjacent_link_gap,
        )

    lower_limits, upper_limits = hand.pk_chain.get_joint_limits()
    lower_joint_limits = torch.tensor(lower_limits[6:], dtype=dtype, device=device).view(1, -1)
    upper_joint_limits = torch.tensor(upper_limits[6:], dtype=dtype, device=device).view(1, -1)

    return {
        "target_gt": target_gt,
        "gs_center": gs_center_batched,
        "gs_scales_linear": gs_scales_linear,
        "gs_rotmats": gs_rotmats_batched,
        "gs_norm_safe": gs_norm_safe_batched,
        "weights_const": weights_const,
        "diff_link_mask": diff_link_mask,
        "lower_joint_limits": lower_joint_limits,
        "upper_joint_limits": upper_joint_limits,
        "points_fn": lambda q_batch: hand.get_batched_transformed_links_xyz(
            q_batch=q_batch,
            return_weights=False,
            backend=options.hand_points_backend,
        ),
    }


def run_grasp_optimization_loop(
    q_opt: torch.nn.Parameter,
    optimizer: torch.optim.Optimizer,
    hand,
    context: Dict[str, Optional[torch.Tensor]],
    device: torch.device,
    steps: int,
    options: Optional[GraspOptimizationOptions] = None,
):
    options = options or GraspOptimizationOptions()
    loss_helpers = _get_grasp_loss_helpers(options)
    cuda_graph_state = _build_cuda_graph_state(
        q_opt=q_opt,
        hand=hand,
        loss_helpers=loss_helpers,
        context=context,
        device=device,
        options=options,
    )
    graph_enabled = cuda_graph_state is not None

    for step_idx in range(steps):
        progress = step_idx / max(1, steps - 1)
        current_lr = options.min_lr + 0.5 * (options.initial_lr - options.min_lr) * (1 + np.cos(np.pi * progress))
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        wrist_scale = 1.0
        if progress > options.wrist_decay_start:
            decay_progress = (progress - options.wrist_decay_trigger) / max(1e-6, (1.0 - options.wrist_decay_trigger))
            wrist_scale = 1.0 - (1.0 - options.wrist_decay_floor) * decay_progress

        if graph_enabled:
            with torch.no_grad():
                cuda_graph_state["q_static"].copy_(q_opt)
            _zero_param_grads_in_place([cuda_graph_state["q_static"]])
            cuda_graph_state["graph"].replay()
            q_grad = cuda_graph_state["q_static"].grad
            cuda_graph_state["grad_buffer"].copy_(q_grad)
            q_opt.grad = cuda_graph_state["grad_buffer"]
        else:
            optimizer.zero_grad(set_to_none=True)

            pts_opt = _get_hand_points_xyz(hand, q_opt, context)

            loss_target, rho_opt = loss_helpers["target"](
                pts_opt,
                context["weights_const"],
                context["target_gt"],
                context["gs_center"],
                context["gs_scales_linear"],
                context["gs_rotmats"],
            )

            loss_penetration = loss_helpers["penetration"](
                pts_opt,
                rho_opt,
                context["gs_center"],
                context["gs_norm_safe"],
            )

            loss_joint = loss_helpers["joint"](
                q_opt,
                context["lower_joint_limits"],
                context["upper_joint_limits"],
            )

            if options.enable_self_collision_loss:
                loss_self_collision = loss_helpers["self_collision"](
                    pts_opt,
                    context["diff_link_mask"],
                )
            else:
                loss_self_collision = torch.zeros_like(loss_joint)

            w_target = options.target_weight * loss_target
            w_pen = options.penetration_weight * loss_penetration
            w_joint = options.joint_weight * loss_joint
            w_sc = options.self_collision_weight * loss_self_collision
            losses_tensor = w_target + w_pen + w_joint + w_sc

            losses_tensor.mean().backward()

        with torch.no_grad():
            if q_opt.grad is not None:
                q_opt.grad[:, :6] *= wrist_scale
                q_opt.grad[:, 6:] *= options.finger_grad_scale
                grad_norms = torch.norm(q_opt.grad, dim=1, keepdim=True)
                clip_coef = options.grad_clip_norm / (grad_norms + 1e-6)
                clip_coef = torch.clamp(clip_coef, max=1.0)
                q_opt.grad *= clip_coef

        optimizer.step()

    return GraspOptimizationResult(
        q=q_opt.detach(),
        graph_enabled=graph_enabled,
    )


def optimize_grasp_q(
    initial_q: torch.Tensor,
    pred_dist: torch.Tensor,
    gs_center: torch.Tensor,
    gs_scale: torch.Tensor,
    gs_rotmats: torch.Tensor,
    gs_normal: torch.Tensor,
    hand,
    cfg,
    device: torch.device,
    steps: int = 150,
    options: Optional[GraspOptimizationOptions] = None,
    return_result: bool = False,
):
    options = options or GraspOptimizationOptions()
    batch_size = initial_q.shape[0]
    context = build_grasp_optimization_context(
        pred_dist=pred_dist,
        gs_center=gs_center,
        gs_scale=gs_scale,
        gs_rotmats=gs_rotmats,
        gs_normal=gs_normal,
        hand=hand,
        device=device,
        batch_size=batch_size,
        dtype=initial_q.dtype,
        options=options,
    )
    q_opt = torch.nn.Parameter(initial_q.clone())
    optimizer = torch.optim.Adam([q_opt], lr=options.initial_lr)
    result = run_grasp_optimization_loop(
        q_opt=q_opt,
        optimizer=optimizer,
        hand=hand,
        context=context,
        device=device,
        steps=steps,
        options=options,
    )
    if return_result:
        return result
    return result.q
