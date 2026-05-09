import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import open3d as o3d
from tqdm import tqdm

from voxelizer import Voxelizer
from model     import SECONDTransformerDetector

# ── Config ───────────────────────────────────────────────────────────────────
CONFIG = {
    'test_dir'     : 'E:/second_transformer/data/kitti/testing/velodyne',
    'output_dir'   : 'E:/second_transformer/predictions',
    'checkpoint'   : 'E:/second_transformer/checkpoints/best_model.pth',
    'grid_shape'   : (20, 80, 80),
    'embed_dim'    : 64,
    'num_heads'    : 4,
    'num_blocks'   : 4,
    'num_classes'  : 3,
    'visualize'    : True,    # set False to skip 3D windows
    'save_txt'     : True,    # save predictions as .txt files
    'num_visualize': 5,       # how many scenes to show in 3D
}

CLASS_NAMES  = {0: 'Car', 1: 'Pedestrian', 2: 'Cyclist'}
CLASS_COLORS = {
    0: [1.0, 0.2, 0.2],   # Car        → Red
    1: [0.2, 1.0, 0.2],   # Pedestrian → Green
    2: [0.2, 0.2, 1.0],   # Cyclist    → Blue
}


# ── Dataset for testing folder (no labels) ────────────────────────────────────
class KITTITestDataset:
    def __init__(self, velodyne_dir, max_points=50000):
        self.velodyne_dir = velodyne_dir
        self.max_points   = max_points
        self.samples      = sorted([
            f.replace('.bin', '')
            for f in os.listdir(velodyne_dir)
            if f.endswith('.bin')
        ])
        print(f"Total test samples : {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        idx  = self.samples[i]
        path = f"{self.velodyne_dir}/{idx}.bin"

        file_size  = os.path.getsize(path)
        num_points = file_size // (4 * 4)
        max_load   = min(num_points, self.max_points)

        pts = np.fromfile(path, dtype=np.float32, count=max_load * 4)
        pts = pts.reshape(-1, 4)

        dist = np.sqrt(pts[:, 0] ** 2 + pts[:, 1] ** 2)
        pts  = pts[dist < 80.0]

        # Normalize
        for i in range(3):
            mn = pts[:, i].min()
            mx = pts[:, i].max()
            pts[:, i] = (pts[:, i] - mn) / (mx - mn + 1e-6)

        return idx, pts


def make_box(center, dims, color):
    cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
    w = max(abs(float(dims[0])), 0.1)
    h = max(abs(float(dims[1])), 0.1)
    d = max(abs(float(dims[2])), 0.1)
    box = o3d.geometry.AxisAlignedBoundingBox(
        min_bound=[cx - w/2, cy - h/2, cz - d/2],
        max_bound=[cx + w/2, cy + h/2, cz + d/2]
    )
    box.color = color
    return box


def make_point_cloud(points):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])
    z      = points[:, 2]
    z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
    colors = np.zeros((len(points), 3))
    colors[:, 0] = z_norm
    colors[:, 2] = 1 - z_norm
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def save_prediction_txt(output_dir, idx, pred_class, confidence, box_params):
    """
    Save prediction in KITTI label format:
    class  truncated  occluded  alpha  x1 y1 x2 y2  h w l  x y z  yaw
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{idx}.txt")

    x, y, z  = box_params[0], box_params[1], box_params[2]
    w, h, d  = box_params[3], box_params[4], box_params[5]
    yaw      = box_params[6] if len(box_params) > 6 else 0.0
    cls_name = CLASS_NAMES[pred_class]

    with open(path, 'w') as f:
        # KITTI format: class trunc occ alpha bbox(4) dims(3) loc(3) yaw score
        f.write(
            f"{cls_name} 0.00 0 0.00 "
            f"0.00 0.00 0.00 0.00 "
            f"{h:.2f} {w:.2f} {d:.2f} "
            f"{x:.2f} {y:.2f} {z:.2f} "
            f"{yaw:.2f} "
            f"{confidence:.4f}\n"
        )


def show_3d(idx, pts, pred_class, confidence, box_params, sample_num, total):
    """Open a 3D window showing the point cloud and predicted box."""
    geometries = []

    # Point cloud
    geometries.append(make_point_cloud(pts))

    # Predicted bounding box
    color = CLASS_COLORS[pred_class]
    geometries.append(make_box(
        center = box_params[:3],
        dims   = box_params[3:6],
        color  = color
    ))

    # Coordinate frame
    geometries.append(
        o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=2.0, origin=[0, 0, 0]
        )
    )

    title = (
        f"[{sample_num}/{total}] "
        f"idx:{idx} | "
        f"Pred:{CLASS_NAMES[pred_class]} | "
        f"Conf:{confidence:.1%} | "
        f"Press Q to continue"
    )

    o3d.visualization.draw_geometries(
        geometries,
        window_name=title,
        width=1280,
        height=720
    )


def print_summary(predictions):
    """Print prediction summary statistics."""
    total = len(predictions)
    class_counts = {0: 0, 1: 0, 2: 0}
    avg_conf     = {0: [], 1: [], 2: []}

    for p in predictions:
        c = p['pred_class']
        class_counts[c] += 1
        avg_conf[c].append(p['confidence'])

    print("\n" + "="*55)
    print("PREDICTION SUMMARY")
    print("="*55)
    print(f"Total scenes processed : {total}")
    print()
    for c, name in CLASS_NAMES.items():
        count = class_counts[c]
        pct   = count / total * 100 if total > 0 else 0
        conf  = np.mean(avg_conf[c]) if avg_conf[c] else 0
        print(f"  {name:<12} : {count:>4} scenes "
              f"({pct:5.1f}%) | avg confidence {conf:.1%}")
    print("="*55)

    sorted_preds = sorted(predictions,
                          key=lambda x: x['confidence'],
                          reverse=True)[:5]
    print("\nTop 5 highest confidence predictions:")
    print(f"{'idx':<10} {'Class':<14} {'Confidence'}")
    print("-"*35)
    for p in sorted_preds:
        print(f"{p['idx']:<10} "
              f"{CLASS_NAMES[p['pred_class']]:<14} "
              f"{p['confidence']:.1%}")
    print()


def run_testing():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device : {device}")
    print(f"GPU          : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

    # Load test dataset
    dataset   = KITTITestDataset(CONFIG['test_dir'])
    voxelizer = Voxelizer(grid_shape=CONFIG['grid_shape'])
    total     = len(dataset)

    # Load model
    print(f"\nLoading checkpoint : {CONFIG['checkpoint']}")
    model = SECONDTransformerDetector(
        grid_shape  = CONFIG['grid_shape'],
        embed_dim   = CONFIG['embed_dim'],
        num_heads   = CONFIG['num_heads'],
        num_blocks  = CONFIG['num_blocks'],
        num_classes = CONFIG['num_classes']
    ).to(device)

    checkpoint = torch.load(CONFIG['checkpoint'], map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    print(f"Loaded from epoch  : {checkpoint['epoch']}")
    print(f"Best val loss      : {checkpoint['val_loss']:.4f}")

    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    predictions  = []
    visualized   = 0

    print(f"\nRunning inference on {total} test scenes...\n")

    for i in tqdm(range(total), desc="Testing"):
        idx, pts = dataset[i]

        # ── Inference ─────────────────────────────────────────────
        with torch.no_grad():
            voxels, coords, num_pts = voxelizer.voxelize(pts)
            voxels  = voxels.to(device)
            coords  = coords.to(device)
            num_pts = num_pts.to(device)

            cls_pred, reg_pred = model(voxels, coords, num_pts)

        probs       = torch.softmax(cls_pred, dim=1)[0]
        pred_class  = probs.argmax().item()
        confidence  = probs.max().item()
        box_params  = reg_pred[0].cpu().numpy()

        predictions.append({
            'idx'       : idx,
            'pred_class': pred_class,
            'confidence': confidence,
            'box_params': box_params
        })

        # ── Save prediction txt ────────────────────────────────────
        if CONFIG['save_txt']:
            save_prediction_txt(
                CONFIG['output_dir'],
                idx, pred_class,
                confidence, box_params
            )

        # ── Visualize first N samples ──────────────────────────────
        if CONFIG['visualize'] and visualized < CONFIG['num_visualize']:
            print(f"\n  idx:{idx} → "
                  f"{CLASS_NAMES[pred_class]} "
                  f"({confidence:.1%} confidence)")
            show_3d(idx, pts, pred_class, confidence,
                    box_params, visualized + 1,
                    CONFIG['num_visualize'])
            visualized += 1

        del voxels, coords, num_pts, cls_pred, reg_pred
        torch.cuda.empty_cache()

    print_summary(predictions)

    if CONFIG['save_txt']:
        print(f"Predictions saved to : {CONFIG['output_dir']}")
        print(f"Total .txt files     : {len(os.listdir(CONFIG['output_dir']))}")


if __name__ == '__main__':
    run_testing()