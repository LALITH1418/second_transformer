import numpy as np
import torch


class Voxelizer:
    def __init__(self, grid_shape=None):
        self.voxel_size        = np.array([0.05, 0.05, 0.1], dtype=np.float32)
        self.pc_range          = np.array([0, -40, -3, 80, 40, 1], dtype=np.float32)
        self.max_pts_per_voxel = 32
        self.max_voxels        = 10000

        if grid_shape is not None:
            self.grid_shape = grid_shape
        else:
            self.grid_shape = (
                int((self.pc_range[5] - self.pc_range[2]) / self.voxel_size[2]),
                int((self.pc_range[4] - self.pc_range[1]) / self.voxel_size[1]),
                int((self.pc_range[3] - self.pc_range[0]) / self.voxel_size[0]),
            )
        print(f"Grid shape (D, H, W): {self.grid_shape}")

    def voxelize(self, points):
        """
        Convert raw point cloud to voxels.
        Args:
            points: numpy array (N, 4) — x, y, z, intensity
        Returns:
            voxels     : torch tensor (V, max_pts, 4)
            vox_coords : torch tensor (V, 3) — z, y, x indices
            num_pts    : torch tensor (V,)
        """
        # Step 1: Filter points outside range
        mask = (
            (points[:, 0] >= self.pc_range[0]) & (points[:, 0] < self.pc_range[3]) &
            (points[:, 1] >= self.pc_range[1]) & (points[:, 1] < self.pc_range[4]) &
            (points[:, 2] >= self.pc_range[2]) & (points[:, 2] < self.pc_range[5])
        )
        points = points[mask]

        if len(points) == 0:
            return (
                torch.zeros((1, self.max_pts_per_voxel, 4), dtype=torch.float32),
                torch.zeros((1, 3), dtype=torch.int32),
                torch.ones((1,),  dtype=torch.int32)
            )

        # Step 2: Compute voxel index for each point
        coords = np.floor(
            (points[:, :3] - self.pc_range[:3]) / self.voxel_size
        ).astype(np.int32)

        # Step 3: Group points into voxels
        voxel_dict = {}
        for i in range(len(points)):
            c = (coords[i, 2], coords[i, 1], coords[i, 0])  # (z, y, x)
            if c not in voxel_dict:
                if len(voxel_dict) >= self.max_voxels:
                    continue
                voxel_dict[c] = []
            if len(voxel_dict[c]) < self.max_pts_per_voxel:
                voxel_dict[c].append(points[i])

        # Step 4: Pack into fixed-size arrays
        V          = len(voxel_dict)
        voxels     = np.zeros((V, self.max_pts_per_voxel, 4), dtype=np.float32)
        vox_coords = np.zeros((V, 3), dtype=np.int32)
        num_pts    = np.zeros(V, dtype=np.int32)

        for i, (coord, pts) in enumerate(voxel_dict.items()):
            n              = len(pts)
            voxels[i, :n]  = np.array(pts)
            vox_coords[i]  = coord
            num_pts[i]     = n

        return (
            torch.from_numpy(voxels),
            torch.from_numpy(vox_coords),
            torch.from_numpy(num_pts)
        )


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    voxelizer = Voxelizer(grid_shape=(20, 80, 80))

    np.random.seed(42)
    dummy_points = np.random.uniform(
        low =[0,  -40, -3, 0],
        high=[80,  40,  1, 1],
        size=(50000, 4)
    ).astype(np.float32)

    voxels, coords, num_pts = voxelizer.voxelize(dummy_points)

    print(f"Input points   : {dummy_points.shape}")
    print(f"Voxels shape   : {voxels.shape}")
    print(f"Coords shape   : {coords.shape}")
    print(f"Num pts shape  : {num_pts.shape}")
    print(f"Total voxels   : {len(voxels)}")
    print("voxelizer.py OK!")