"""Browse saved evaluation grasps with Viser.

This viewer is adapted from DRO-Grasp's visualization/vis_validation.py (MIT).
Copyright (c) 2024 Zhenyu Wei. See licenses/DRO-Grasp.txt.
https://github.com/zhenyuwei2003/DRO-Grasp/blob/251ab89e8b5a11e3f05c6eb1cc468c293d654570/visualization/vis_validation.py
MANGO-Grasp adaptations include result loading, asset paths and navigation.
"""
import argparse
import time
from functools import lru_cache
from pathlib import Path
from threading import RLock

import numpy as np
from scipy.spatial.transform import Rotation
import torch
import trimesh
import viser
from viser import _messages
from omegaconf import OmegaConf

from mango.kinematics.hand_model import create_hand_model
from mango.paths import ROOT


def get_valid_indices(info, filter_type):
    """Helper to get a list of indices that match the current filter."""
    success_vals = info['success']
    indices = []
    for i in range(len(success_vals)):
        val = success_vals[i]
        is_success = bool(val)

        if filter_type == "All":
            indices.append(i)
        elif filter_type == "Success Only" and is_success:
            indices.append(i)
        elif filter_type == "Failure Only" and not is_success:
            indices.append(i)
    return indices


def display_mesh(mesh):
    """Share coincident vertices at Viser's float32 precision without dropping faces."""
    vertices, index = np.unique(np.asarray(mesh.vertices, dtype=np.float32),
                                axis=0, return_inverse=True)
    return vertices, index.ravel()[mesh.faces].astype(np.uint32)


def hand_meshes(hand):
    """Display hand and wrist visuals independently of training keypoint selection."""
    return {
        name: display_mesh(mesh)
        for name, mesh in hand.meshes.items()
        if not (hand.robot_name == "shadowhand" and name == "forearm")
    }


def link_transforms(hand, q, meshes):
    hand.update_status(q)
    return torch.stack([
        hand.frame_status[name].get_matrix()[0] for name in meshes
    ]).cpu().numpy()


@lru_cache(maxsize=12)
def object_mesh(key):
    dataset, name = key.split("+", 1)
    if dataset == "google_scan":
        path = ROOT / "data/google_obj/google_obj" / f"{key}.obj"
    else:
        path = ROOT / "data/data_urdf/object" / dataset / name / f"{name}.stl"
    mesh = trimesh.load_mesh(str(path))
    return display_mesh(mesh)


def grasp_pose(info, index, mode):
    """Select a hand and its matching object pose."""
    if mode == "predict_q":
        q = info["predict_q"][index]
        position = (0., 0., 0.)
        wxyz = (1., 0., 0., 0.)
    elif mode == "isaac_q":
        q = info["isaac_q"][index]
        x, y, z, qx, qy, qz, qw = info["object_pose"][index].tolist()
        position = (x, y, z)
        wxyz = (qw, qx, qy, qz)
    else:
        raise ValueError("Expected pose to be predict_q or isaac_q")
    return q, position, wxyz


def grasp_center(vertices, position, wxyz, meshes, transforms):
    """Center the visible geometry in world coordinates before applying the group offset."""
    rotation = trimesh.transformations.quaternion_matrix(wxyz)[:3, :3]
    points = [vertices @ rotation.T + position]
    for (link_vertices, _), transform in zip(meshes, transforms):
        points.append(link_vertices @ transform[:3, :3].T + transform[:3, 3])
    points = np.concatenate(points)
    return (points.min(axis=0) + points.max(axis=0)) / 2


def load_results(path):
    if path.is_dir():
        path = path / "grasps.pt"
    raw_vis_info = torch.load(path, map_location="cpu", weights_only=True)
    if not raw_vis_info:
        raise ValueError(f"No grasps in {path}")
    data_dict = {}
    for info in raw_vis_info:
        r_name = info['robot_name']
        o_name = info['object_name']
        if r_name not in data_dict:
            data_dict[r_name] = {}
        if o_name in data_dict[r_name]:
            raise ValueError(f"Duplicate evaluation group for {r_name} / {o_name}")
        size = len(info["success"])
        if not size or any(len(info[k]) != size for k in ("isaac_q", "predict_q", "object_pc")):
            raise ValueError(f"Inconsistent evaluation group for {r_name} / {o_name}")
        if "object_pose" in info and info["object_pose"].shape != (size, 7):
            raise ValueError(f"Invalid object poses for {r_name} / {o_name}")
        data_dict[r_name][o_name] = info
    return data_dict


def center_camera(client):
    # Viser 1.0 exposes CameraControls in its client message handler.
    # Pan in the image plane while keeping the orbit pivot at the grasp center.
    client._websock_connection.queue_message(_messages.RunJavascriptMessage("""
        {
            const controls = viewerMutable.cameraControl;
            const actions = controls.constructor.ACTION;
            controls.mouseButtons.right = actions.OFFSET;
            controls.touches.two = actions.TOUCH_DOLLY_OFFSET;
            const eye = controls.getPosition().sub(controls.getTarget());
            controls.setFocalOffset(0, 0, 0, false);
            controls.setLookAt(eye.x, eye.y, eye.z, 0, 0, 0, false);
        }
    """))


def main():
    parser = argparse.ArgumentParser(description="Browse MANGO-Grasp evaluation results")
    parser.add_argument("results", type=Path, help="Evaluation directory or saved .pt file")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    mode = OmegaConf.load(ROOT / "configs/visualization.yaml").pose
    if mode not in ("predict_q", "isaac_q"):
        parser.error("Set pose to predict_q or isaac_q in configs/visualization.yaml")
    data_dict = load_results(args.results)
    has_poses = all("object_pose" in info for group in data_dict.values() for info in group.values())
    modes = ("predict_q", "isaac_q") if has_poses else ("predict_q",)
    if not has_poses:
        print("No saved object poses. Only predict_q is available.")
        mode = "predict_q"
    if not torch.cuda.is_available():
        parser.error("Hand kinematics requires CUDA.")
    device = torch.device("cuda:0")
    server = viser.ViserServer(host="127.0.0.1", port=args.port)
    server.scene.configure_environment_map(None)
    server.scene.configure_default_lights(cast_shadow=False)
    server.scene.add_light_ambient("/ambient", intensity=1.25)
    lock = RLock()

    @lru_cache(maxsize=4)
    def hand_model(robot):
        hand = create_hand_model(robot, device, load_keypoints=False)
        return hand, hand_meshes(hand)

    @server.on_client_connect
    def connect(client):
        with client.atomic():
            client.camera.position = (0.21, 0.18, 0.15)
            client.camera.look_at = (0.0, 0.0, 0.0)
        attach_viewer(client, data_dict, modes, mode, hand_model, device, lock)

    while True:
        time.sleep(1)


def attach_viewer(client, data_dict, modes, mode, hand_model, device, lock):
    """Keep controls and cached geometry local to each browser connection."""
    robot_choices = sorted(data_dict)
    initial_robot = robot_choices[0]

    object_choices = list(data_dict[initial_robot].keys())
    initial_object = object_choices[0]

    with client.gui.add_folder("Control Panel"):
        gui_robot = client.gui.add_dropdown("Robot", options=robot_choices, initial_value=initial_robot)
        gui_object = client.gui.add_dropdown("Object", options=object_choices, initial_value=initial_object)

        objects = client.gui.add_button_group("Object", ("Previous", "Next"))
        gui_filter = client.gui.add_dropdown(
            "Filter by",
            options=["All", "Success Only", "Failure Only"],
            initial_value="Success Only"
        )
        gui_grasp = client.gui.add_dropdown("Grasp ID", options=["0"])
        grasps = client.gui.add_button_group("Grasp", ("Previous", "Next"))
        gui_success = client.gui.add_markdown("")

    groups = {
        key: client.scene.add_frame(f"/{key}", show_axes=False, visible=(key == mode))
        for key in modes
    }
    hand_groups = {}
    links = {}
    objects_by_pose = {}
    clouds = {}
    current_robot = current_object = None

    @torch.no_grad()
    def update_scene(event=None):
        nonlocal current_robot, current_object
        if event is not None and event.client_id is None:
            return
        with lock, client.atomic():
            r, o = gui_robot.value, gui_object.value
            if o not in data_dict[r]:
                return
            info = data_dict[r][o]
            if gui_grasp.value == "None":
                for frame in hand_groups.values():
                    frame.visible = False
                for node in (*objects_by_pose.values(), *clouds.values()):
                    node.remove()
                objects_by_pose.clear()
                clouds.clear()
                current_robot = current_object = None
                gui_success.content = "No matching grasps"
                return
            index = int(gui_grasp.value)
            options = gui_grasp.options
            if index >= len(info["success"]) or str(index) not in options:
                return
            mesh = object_mesh(o)
            hand, meshes = hand_model(r)
            if current_object != o:
                for node in objects_by_pose.values():
                    node.remove()
            for key, group in groups.items():
                q, position, wxyz = grasp_pose(info, index, key)
                if current_robot != r:
                    if current_robot is not None:
                        hand_groups[key, current_robot].visible = False
                    if (key, r) not in hand_groups:
                        hand_groups[key, r] = client.scene.add_frame(
                            f"/{key}/hand/{r}", show_axes=False,
                        )
                    hand_groups[key, r].visible = True
                if current_object != o:
                    objects_by_pose[key] = client.scene.add_mesh_simple(
                        f"/{key}/object/{o}", *mesh, color=(239, 132, 167),
                    )
                objects_by_pose[key].position = position
                objects_by_pose[key].wxyz = wxyz
                if key not in clouds:
                    clouds[key] = client.scene.add_point_cloud(
                        f"/{key}/object_pc", info["object_pc"][index].numpy(),
                        point_size=0.0008, point_shape="circle", colors=(255, 0, 0), visible=False,
                    )
                else:
                    clouds[key].points = info["object_pc"][index].numpy()
                clouds[key].position = position
                clouds[key].wxyz = wxyz

                transforms = link_transforms(hand, q.to(device), meshes)
                group.position = -grasp_center(
                    mesh[0], position, wxyz, meshes.values(), transforms
                )
                rotations = Rotation.from_matrix(transforms[:, :3, :3]).as_quat()
                for name, transform, quat in zip(meshes, transforms, rotations):
                    if (key, r, name) not in links:
                        links[key, r, name] = client.scene.add_mesh_simple(
                            f"/{key}/hand/{r}/{name}", *meshes[name],
                            color=(102, 192, 255), side="double",
                        )
                    link = links[key, r, name]
                    link.position = transform[:3, 3]
                    link.wxyz = quat[[3, 0, 1, 2]]
            current_robot, current_object = r, o
            center_camera(client)
            status = "Success" if info["success"][index] else "Failure"
            number = options.index(str(index)) + 1
            gui_success.content = f"**{r}** · {status} · {number} / {len(options)}"

    def update_choices(event=None):
        if event is not None and event.client_id is None:
            return
        with lock:
            robot = gui_robot.value
            if robot != current_robot:
                gui_success.content = f"Loading **{robot}**…"
                client.flush()
            choices = tuple(data_dict[robot])
            if gui_object.options != choices:
                gui_object.options = choices
            info = data_dict[robot][gui_object.value]
            indices = get_valid_indices(info, gui_filter.value)
            gui_grasp.options = [str(i) for i in indices] or ["None"]
            gui_grasp.value = gui_grasp.options[0]
            update_scene()

    def step(control, direction):
        with lock:
            options = control.options
            index = options.index(control.value)
            delta = 1 if direction == "Next" else -1
            control.value = options[(index + delta) % len(options)]
            if control is gui_object:
                update_choices()
            else:
                update_scene()

    gui_robot.on_update(update_choices)
    gui_object.on_update(update_choices)
    gui_filter.on_update(update_choices)
    gui_grasp.on_update(update_scene)
    objects.on_click(lambda event: step(gui_object, event.target.value))
    grasps.on_click(lambda event: step(gui_grasp, event.target.value))
    update_choices()


if __name__ == "__main__":
    main()
