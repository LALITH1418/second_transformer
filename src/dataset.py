import os
import gc
import numpy as np
import torch
from torch.utils.data import Dataset

CLASS_MAP = {'Car': 0, 'Pedestrian': 1, 'Cyclist': 2}

class KITTIDataset(Dataset):
    def __init__(self, root, split='train', max_points=50000):
        self.root       = root
        self.max_points = max_points
        self.samples    = self._load_split(split)
        print(f"Total {split} samples : {len(self.samples)}")

    def _load_split(self, split):
        all_ids = sorted([
            f.replace('.bin', '')
            for f in os.listdir(f"{self.root}/velodyne")
            if f.endswith('.bin')
        ])
        cut = int(len(all_ids) * 0.8)
        return all_ids[:cut] if split == 'train' else all_ids[cut:]

    def _load_points(self, idx):
        path = f"{self.root}/velodyne/{idx}.bin"

        # Check file size before loading to avoid huge allocations
        file_size  = os.path.getsize(path)
        num_points = file_size // (4 * 4)
        max_load   = min(num_points, self.max_points)

        pts = np.fromfile(path, dtype=np.float32, count=max_load * 4)
        pts = pts.reshape(-1, 4)

        # Range filter: keep points within 80m
        dist = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        pts  = pts[dist < 80.0]

        # Normalize coordinates to [0, 1]
        for i in range(3):
            min_val    = pts[:, i].min()
            max_val    = pts[:, i].max()
            pts[:, i]  = (pts[:, i] - min_val) / (max_val - min_val + 1e-6)

        return pts

    def _load_labels(self, idx):
        path = f"{self.root}/label_2/{idx}.txt"
        boxes, classes = [], []
        with open(path) as f:
            for line in f:
                parts = line.strip().split()
                cls   = parts[0]
                if cls not in CLASS_MAP:
                    continue
                h, w, l = float(parts[8]),  float(parts[9]),  float(parts[10])
                x, y, z = float(parts[11]), float(parts[12]), float(parts[13])
                yaw     = float(parts[14])
                boxes.append([x, y, z, w, h, l, yaw])
                classes.append(CLASS_MAP[cls])
        if not boxes:
            boxes   = [[0, 0, 0, 1, 1, 1, 0]]
            classes = [0]
        return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int64)

    def _load_calib(self, idx):
        path  = f"{self.root}/calib/{idx}.txt"
        calib = {}
        with open(path) as f:
            for line in f:
                if ':' not in line:
                    continue
                key, val = line.split(':', 1)
                calib[key.strip()] = np.array(
                    list(map(float, val.split())), dtype=np.float32
                )
        return calib

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        idx    = self.samples[i]
        points = self._load_points(idx)
        boxes, classes = self._load_labels(idx)
        calib  = self._load_calib(idx)

        result = {
            'points': torch.from_numpy(points.copy()),
            'boxes' : torch.from_numpy(boxes.copy()),
            'labels': torch.from_numpy(classes.copy()),
            'calib' : calib,
            'idx'   : idx
        }

        # Free memory explicitly
        del points, boxes, classes
        gc.collect()

        return result


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    dataset = KITTIDataset(
        root  = 'E:/second_transformer/data/kitti/training',
        split = 'train'
    )
    sample = dataset[0]
    print(f"Points shape  : {sample['points'].shape}")
    print(f"Boxes shape   : {sample['boxes'].shape}")
    print(f"Labels        : {sample['labels']}")
    print(f"Sample idx    : {sample['idx']}")
    print("dataset.py OK!")