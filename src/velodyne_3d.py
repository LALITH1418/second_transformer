import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

def load_kitti_bin(file_path):
    """Load KITTI .bin file"""
    points = np.fromfile(file_path, dtype=np.float32)
    points = points.reshape(-1, 4)  
    return points[:, :3]  

def visualize_point_cloud(points):
    """Visualize using Open3D"""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    z = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-8)
    colors = plt.get_cmap("jet")(z_norm)[:, :3]
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcd])

def visualize_all_velodyne(folder_path):
    files = sorted([f for f in os.listdir(folder_path) if f.endswith(".bin")])

    for file in files:
        file_path = os.path.join(folder_path, file)
        print(f"Visualizing: {file_path}")

        points = load_kitti_bin(file_path)
        visualize_point_cloud(points)

if __name__ == "__main__":
    velodyne_folder = "E:/second_transformer/data/kitti/training/velodyne"
    visualize_all_velodyne(velodyne_folder)