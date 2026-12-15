"""Browse CMAP grasps, hand keypoints and object Gaussians."""
import argparse
from collections import defaultdict
from functools import lru_cache
from threading import RLock
import time

from matplotlib import colormaps
import numpy as np
import torch
import trimesh
import viser

from mango.datasets.fields import load_object
from mango.geometry.rotation import gaussian_rotation_matrix
from mango.kinematics.hand_model import create_hand_model
from mango.paths import ROOT
from visualization.vis_validation import hand_meshes, link_transforms, object_mesh


def dataset_groups():
    path = ROOT / "data/CMapDataset_filtered/cmap_dataset.pt"
    groups = defaultdict(lambda: defaultdict(list))
    for q, obj, robot in torch.load(path, map_location="cpu", weights_only=True)["metadata"]:
        if robot in ("allegro", "barrett", "shadowhand"):
            groups[robot][obj].append(q)
    return groups


@lru_cache(maxsize=4)
def geometry(key):
    folder = ROOT / "data/3dgs"
    if key.startswith("google_scan+"):
        folder /= "google_scan"
    return {k: v.cuda() for k, v in load_object(folder / f"{key}_256.ply", 256).items()}


def ellipsoids(gs, colors, sigma=1.0):
    """Build one oriented ellipsoid per Gaussian from log radii and rotation columns."""
    sphere = trimesh.creation.icosphere(subdivisions=1)
    unit = torch.as_tensor(np.array(sphere.vertices), device=gs["pos"].device, dtype=gs["pos"].dtype)
    local = unit * gs["scales"].exp()[:, None, :] * sigma
    vertices = local @ gaussian_rotation_matrix(gs["rot"]).mT + gs["pos"][:, None, :]
    offsets = np.arange(len(vertices))[:, None, None] * len(unit)
    faces = sphere.faces[None] + offsets
    return trimesh.Trimesh(vertices.reshape(-1, 3).cpu().numpy(), faces.reshape(-1, 3),
                           vertex_colors=np.repeat(colors, len(unit), axis=0), process=False)


def color_map(values):
    low, high = values.amin(), values.amax()
    fraction = (values - low) / (high - low).clamp_min(1e-8)
    return colormaps["plasma"](fraction.cpu().numpy(), bytes=True)[:, :3].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--objects", action="store_true", help="Browse all benchmark objects without a hand")
    parser.add_argument("--port", type=int, default=8081)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This viewer requires CUDA.")
    groups = {} if args.objects else dataset_groups()
    keys = (sorted(p.stem[:-4] for p in (ROOT / "data/3dgs").rglob("*_256.ply"))
            if args.objects else sorted(groups["allegro"]))
    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    gui = server.gui
    lock = RLock()

    @server.on_client_connect
    def camera(client):
        client.camera.position = (0.20, 0.16, 0.14) if groups else (0.13, 0.11, 0.10)
        client.camera.look_at = (0, 0, 0)

    @lru_cache(maxsize=3)
    def hand_model(name):
        hand = create_hand_model(name, torch.device("cuda:0"), num_points=256)
        return hand, hand_meshes(hand)

    if groups:
        robot = gui.add_dropdown("Hand", options=sorted(groups), initial_value="allegro")
    obj = gui.add_dropdown("Object", options=keys, initial_value="contactdb+apple")
    objects = gui.add_button_group("Object", ("Previous", "Next"))
    if groups:
        grasp = gui.add_dropdown("Grasp", options=["0"])
        grasps = gui.add_button_group("Grasp", ("Previous", "Next"))
        show_hand = gui.add_checkbox("Hand mesh", initial_value=True)
        points_visible = gui.add_checkbox("Hand keypoints", initial_value=True)
        prior = gui.add_checkbox("Contact prior", initial_value=True)
    show_mesh = gui.add_checkbox("Object mesh", initial_value=False)
    show_gs = gui.add_checkbox("Gaussians", initial_value=True)
    normals = gui.add_checkbox("Normals", initial_value=False)
    sigma = gui.add_slider("Radius (σ)", min=0.25, max=3.0, step=0.25, initial_value=1.0)
    status = gui.add_markdown("Loading…")
    nodes = []

    @torch.no_grad()
    def render(_=None):
        with lock:
            key = obj.value
            gs = geometry(key)
            colors = np.tile(np.uint8([32, 169, 161]), (len(gs["pos"]), 1))
            label = f"**{key}** · {len(colors)} Gaussians"
            if groups:
                poses = groups[robot.value].get(key)
                if not poses or int(grasp.value) >= len(poses):
                    return
                hand, meshes = hand_model(robot.value)
                q = poses[int(grasp.value)].cuda()
            for node in nodes:
                node.remove()
            nodes.clear()

            def mesh(name, geometry, color, opacity):
                nodes.append(server.scene.add_mesh_simple(
                    name, *geometry, color=color, opacity=opacity, side="double",
                ))

            def cloud(name, xyz, rgb, size):
                nodes.append(server.scene.add_point_cloud(name, xyz.cpu().numpy(), colors=rgb,
                                                           point_size=size, point_shape="circle"))

            if show_mesh.value:
                mesh("object", object_mesh(key), (220, 145, 101), 0.55)
            if groups:
                if show_hand.value:
                    transforms = link_transforms(hand, q, meshes)
                    for (name, (vertices, faces)), transform in zip(meshes.items(), transforms):
                        points = vertices @ transform[:3, :3].T + transform[:3, 3]
                        mesh(f"hand/{name}", (points, faces), (154, 187, 214), 0.65)
                if points_visible.value:
                    points, weights = hand.get_transformed_links_pc(q, return_weights=True)
                    rgb = color_map(weights.flatten()) if prior.value else (49, 85, 161)
                    cloud("hand_keypoints", points[:, :3], rgb, 0.004)
                    if prior.value:
                        label += "\n\nHand · yellow indicates higher contact weight."
            if show_gs.value:
                nodes.append(server.scene.add_mesh_trimesh("gaussians", ellipsoids(gs, colors, sigma.value)))
            if normals.value:
                t = torch.linspace(0, 0.012, 14, device=gs["pos"].device)
                lines = gs["pos"][:, None] + gs["normal"][:, None] * t[None, :, None]
                cloud("normals", lines.reshape(-1, 3), (245, 104, 46), 0.001)
            status.content = label

    def reset_grasps(_=None):
        with lock:
            obj.options = sorted(groups[robot.value])
            grasp.options = [str(i) for i in range(len(groups[robot.value][obj.value]))]
            if grasp.value != "0":
                grasp.value = "0"
            else:
                render()

    def step(control, direction):
        with lock:
            choices = control.options
            offset = 1 if direction == "Next" else -1
            control.value = choices[(choices.index(control.value) + offset) % len(choices)]

    for control in (show_mesh, show_gs, normals, sigma):
        control.on_update(render)
    objects.on_click(lambda event: step(obj, event.target.value))
    if groups:
        for control in (grasp, show_hand, points_visible, prior):
            control.on_update(render)
        grasps.on_click(lambda event: step(grasp, event.target.value))
        robot.on_update(reset_grasps)
        obj.on_update(reset_grasps)
        reset_grasps()
    else:
        obj.on_update(render)
        render()
    while True:
        time.sleep(1)


if __name__ == "__main__":
    main()
