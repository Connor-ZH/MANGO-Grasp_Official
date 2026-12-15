import os
import argparse
import time
import viser
import torch
import trimesh
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import KDTree

from mango.paths import ROOT_DIR

from mango.kinematics.hand_model import create_hand_model

def get_red_color_map(values):
    """ 
    Maps scalar values to a Red-scale.
    Light/Pale Red = Low Weight
    Deep/Bright Red = High Weight
    """
    cmap = plt.get_cmap("Reds")
    
    norm_values = np.clip(values / 2.5, 0, 1) 
    
    rgba = cmap(norm_values)
    return (rgba[:, :3]).astype(np.float32)

def contact_weights(probabilities):
    """Normalize the contact prior over all keypoints of one hand (Eq. 13)."""
    shifted = {name: values + 0.1 for name, values in probabilities.items()}
    mean = torch.cat(list(shifted.values())).mean()
    return {name: values / mean for name, values in shifted.items()}


def generate_robot_pc(args):
    """Map mesh contact probabilities to local keypoints and normalize across the hand."""
    output_dir = str(os.path.join(ROOT_DIR, args.save_path, 'robot'))
    output_path = str(os.path.join(output_dir, f'{args.robot_name}_{args.num_points}.pt'))
    os.makedirs(output_dir, exist_ok=True)

    heatmap_path = f"{args.heatmap_dir}/{args.robot_name}_mesh_contact_heatmap_sdf.npz"
    
    if args.robot_name != "sharpa":
        with np.load(heatmap_path, allow_pickle=True) as heatmap:
            link_info = heatmap["link_info"].item()
            p_contact = heatmap["p_contact"]
    device = torch.device("cpu")
    hand = create_hand_model(args.robot_name, device, args.num_points, load_keypoints=False)
    
    canonical_q = hand.get_canonical_q()
    hand.update_status(canonical_q)
    print(f"Hand posed with canonical q shape: {canonical_q.shape}")

    _, sampled_pc_index = hand.get_sampled_pc(q=canonical_q, num_points=args.num_points)

    links_pc_dict = {}
    filtered_links_pc_dict = {}
    dense_prior = {}
    keypoint_prior = {}
    
    vis_links_pc_dict = {}

    heatmap_meshes = []

    print(f"\nProcessing Links for {args.robot_name}...")
    
    for link_index, (link_name, local_points) in enumerate(hand.vertices.items()):
        
        tf_mat = hand.frame_status[link_name].get_matrix()[0].cpu() 
        N_pts = local_points.shape[0]
        ones = np.ones((N_pts, 1), dtype=np.float32)
        pts_homo = np.hstack([local_points, ones]) 
        tf_numpy = tf_mat.numpy()
        
        transformed_points = (pts_homo @ tf_numpy.T)[:, :3]
        
        start_idx = link_index * args.num_points
        end_idx = (link_index + 1) * args.num_points
        
        mask_indices = []
        for i in sampled_pc_index:
            idx_val = int(i) 
            if start_idx <= idx_val < end_idx:
                mask_indices.append(idx_val % args.num_points)
        
        dense_tensor_local = torch.tensor(local_points, dtype=torch.float32)
        
        dense_tensor_world = torch.tensor(transformed_points, dtype=torch.float32)

        if len(mask_indices) > 0:
            idx_tensor = torch.tensor(mask_indices, dtype=torch.long)
            sparse_tensor_local = dense_tensor_local[idx_tensor]
            sparse_tensor_world = dense_tensor_world[idx_tensor]
        else:
            sparse_tensor_local = torch.empty(0, 3)
            sparse_tensor_world = torch.empty(0, 3)
        
        links_pc_dict[link_name] = dense_tensor_local
        filtered_links_pc_dict[link_name] = sparse_tensor_local
        
        vis_links_pc_dict[link_name] = sparse_tensor_world
        
        if args.robot_name == "sharpa":
            probabilities = torch.zeros(N_pts)
        else:
            start = link_info[link_name]["start"]
            count = link_info[link_name]["count"]
            if count != len(hand.meshes[link_name].vertices) or start < 0 or start + count > len(p_contact):
                raise ValueError(f"Heatmap and mesh disagree for {link_name}")
            link_probs_mesh = p_contact[start : start+count]

            mesh_verts_local = hand.meshes[link_name].vertices
            tree = KDTree(mesh_verts_local)

            _, idx_dense = tree.query(dense_tensor_local.numpy())
            probabilities = torch.as_tensor(link_probs_mesh[idx_dense], dtype=torch.float32)

            if args.visualize:
                raw_v = hand.meshes[link_name].vertices.copy()
                raw_f = hand.meshes[link_name].faces.copy()
                dbg_mesh = trimesh.Trimesh(vertices=raw_v, faces=raw_f)

                mesh_colors = get_red_color_map(link_probs_mesh * 2.5)
                c_uint8 = (mesh_colors * 255).astype(np.uint8)
                c_rgba = np.hstack([c_uint8, np.full((len(c_uint8), 1), 255, dtype=np.uint8)])

                dbg_mesh.visual.vertex_colors = c_rgba
                dbg_mesh.apply_transform(tf_numpy)
                heatmap_meshes.append((link_name, dbg_mesh))

        dense_prior[link_name] = probabilities
        keypoint_prior[link_name] = probabilities[mask_indices]

    filtered_weights = contact_weights(keypoint_prior)
    original_weights = contact_weights(dense_prior)
    data = {
        'original': links_pc_dict,
        'filtered': filtered_links_pc_dict,
        'weights': filtered_weights,
        'original_weights': original_weights
    }

    torch.save(data, output_path)
    print(f"\n[SUCCESS] Saved robot keypoints to: {output_path}")

    if not args.visualize:
        return
    print("Starting Viser for verification...")
    server = viser.ViserServer(host='127.0.0.1', port=8080)
    
    all_points = []
    all_weights = []
    
    for ln in vis_links_pc_dict:
        pts = vis_links_pc_dict[ln]
        if pts.shape[0] > 0:
            all_points.append(pts)
            all_weights.append(filtered_weights[ln])
        
    if not all_points:
        raise ValueError("No keypoints to visualize")
    flat_points = torch.cat(all_points, dim=0).numpy()
    flat_weights = torch.cat(all_weights, dim=0).numpy()

    colors = get_red_color_map(flat_weights)

    point_handle = server.scene.add_point_cloud(
        'weighted_pc',
        flat_points,
        point_size=0.006,
        point_shape="circle",
        colors=colors
    )

    with server.gui.add_folder("Visibility"):
        chk_mesh = server.gui.add_checkbox("Show Source Heatmap (Mesh)", initial_value=True)
        chk_pc = server.gui.add_checkbox("Show Weighted Points", initial_value=True)
        
    mesh_handles = []
    for name, mesh in heatmap_meshes:
        handle = server.scene.add_mesh_trimesh(
            f"heatmap_mesh/{name}",
            mesh,
        )
        mesh_handles.append(handle)

    @chk_mesh.on_update
    def _(_):
        for handle in mesh_handles:
            handle.visible = chk_mesh.value

    @chk_pc.on_update
    def _(_):
        point_handle.visible = chk_pc.value

    print("Visualization Ready at http://127.0.0.1:8080")
    
    while True:
        time.sleep(1)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--save_path', default="output/PointCloud/", type=str)

    parser.add_argument('--num_points', default=256, type=int)
    parser.add_argument('--robot_name', default='allegro', type=str)
    parser.add_argument('--heatmap_dir', default=os.path.join(ROOT_DIR, "data/contact_heatmaps_sdf"), type=str)
    
    parser.add_argument("--visualize", action="store_true")
    args = parser.parse_args()

    generate_robot_pc(args)
