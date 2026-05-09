import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import open3d as o3d

from dataset   import KITTIDataset
from voxelizer import Voxelizer
from model     import SECONDTransformerDetector

# ── Config ───────────────────────────────────────────────────────────────────
CONFIG = {
    'data_root'    : 'E:/second_transformer/data/kitti/training',
    'checkpoint'   : 'E:/second_transformer/checkpoints/best_model.pth',
    'grid_shape'   : (20, 80, 80),
    'embed_dim'    : 64,
    'num_heads'    : 4,
    'num_blocks'   : 4,
    'num_classes'  : 3,
    'num_samples'  : 5,
}

CLASS_NAMES   = {0: 'Car', 1: 'Pedestrian', 2: 'Cyclist'}
CLASS_COLORS  = {
    0: [1.0, 0.0, 0.0],   # Car        → Red
    1: [0.0, 1.0, 0.0],   # Pedestrian → Green
    2: [0.0, 0.0, 1.0],   # Cyclist    → Blue
}
GT_COLOR      = [1.0, 1.0, 0.0]   # Ground truth → Yellow
PRED_COLOR_OK = [0.0, 1.0, 0.0]   # Correct pred → Green
PRED_COLOR_NG = [1.0, 0.0, 0.0]   # Wrong pred   → Red


# ── Helpers ───────────────────────────────────────────────────────────────────
def make_box(center, dims, color):
    """
    Create an Open3D axis-aligned bounding box.
    center : [x, y, z]
    dims   : [w, h, d]
    color  : [r, g, b]
    """
    cx, cy, cz = center
    w, h, d    = abs(dims[0]), abs(dims[1]), abs(dims[2])
    w, h, d    = max(w, 0.1), max(h, 0.1), max(d, 0.1)

    box = o3d.geometry.AxisAlignedBoundingBox(
        min_bound=[cx - w/2, cy - h/2, cz - d/2],
        max_bound=[cx + w/2, cy + h/2, cz + d/2]
    )
    box.color = color
    return box


def make_point_cloud(points, color=None):
    """
    Create an Open3D point cloud from numpy array.
    points: (N, 3) or (N, 4)
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points[:, :3])

    if color is not None:
        # Single color for all points
        colors = np.tile(color, (len(points), 1))
        pcd.colors = o3d.utility.Vector3dVector(colors)
    else:
        # Color by height (z value) for nicer visualization
        z     = points[:, 2]
        z_norm= (z - z.min()) / (z.max() - z.min() + 1e-6)
        colors= np.zeros((len(points), 3))
        colors[:, 0] = z_norm          # R increases with height
        colors[:, 2] = 1 - z_norm      # B decreases with height
        pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def print_results_table(results):
    """Print a summary table of all predictions."""
    print("\n" + "="*65)
    print(f"{'Sample':<10} {'GT Class':<14} {'Pred Class':<14} {'Confidence':<12} {'Correct'}")
    print("="*65)
    for r in results:
        tick = "✓" if r['correct'] else "✗"
        print(
            f"{r['idx']:<10} "
            f"{r['gt_class']:<14} "
            f"{r['pred_class']:<14} "
            f"{r['confidence']:<12.1%} "
            f"{tick}"
        )
    correct = sum(r['correct'] for r in results)
    print("="*65)
    print(f"Accuracy: {correct}/{len(results)} = {correct/len(results):.1%}\n")


def visualize():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device : {device}")

    # Load dataset
    dataset   = KITTIDataset(CONFIG['data_root'], split='val')
    voxelizer = Voxelizer(grid_shape=CONFIG['grid_shape'])

    # Load model
    print(f"\nLoading checkpoint: {CONFIG['checkpoint']}")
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
    print(f"Loaded from epoch {checkpoint['epoch']} "
          f"(val loss: {checkpoint['val_loss']:.4f})")

    results = []

    print(f"\nVisualizing {CONFIG['num_samples']} samples...")
    print("Controls: Q or Escape = close window, N = next sample\n")

    for i in range(CONFIG['num_samples']):
        sample = dataset[i]

        pts    = sample['points'].numpy()     # (N, 4)
        boxes  = sample['boxes']              # (num_obj, 7)
        labels = sample['labels']             # (num_obj,)
        idx    = sample['idx']

        # ── Run inference ─────────────────────────────────────────
        with torch.no_grad():
            voxels, coords, num_pts = voxelizer.voxelize(pts)
            voxels  = voxels.to(device)
            coords  = coords.to(device)
            num_pts = num_pts.to(device)

            cls_pred, reg_pred = model(voxels, coords, num_pts)

        # Parse predictions
        probs      = torch.softmax(cls_pred, dim=1)[0]
        pred_class = probs.argmax().item()
        confidence = probs.max().item()
        gt_class   = labels[0].item()
        correct    = (pred_class == gt_class)

        results.append({
            'idx'       : idx,
            'gt_class'  : CLASS_NAMES[gt_class],
            'pred_class': CLASS_NAMES[pred_class],
            'confidence': confidence,
            'correct'   : correct
        })

        geometries = []

        pcd = make_point_cloud(pts)
        geometries.append(pcd)

        for b in range(len(boxes)):
            gt_box = make_box(
                center = boxes[b, :3].numpy(),
                dims   = boxes[b, 3:6].numpy(),
                color  = GT_COLOR
            )
            geometries.append(gt_box)

        pred_box_params = reg_pred[0].cpu().numpy()
        pred_color      = PRED_COLOR_OK if correct else PRED_COLOR_NG
        pred_box = make_box(
            center = pred_box_params[:3],
            dims   = pred_box_params[3:6],
            color  = pred_color
        )
        geometries.append(pred_box)

        coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(
            size=2.0, origin=[0, 0, 0]
        )
        geometries.append(coord_frame)

        tick = "✓ CORRECT" if correct else "✗ WRONG"
        print(f"Sample {i+1}/{CONFIG['num_samples']} | idx: {idx}")
        print(f"  GT class   : {CLASS_NAMES[gt_class]}")
        print(f"  Prediction : {CLASS_NAMES[pred_class]} "
              f"({confidence:.1%} confidence) {tick}")
        print(f"  Points     : {len(pts):,}")
        print(f"  GT boxes   : {len(boxes)}")
        print(f"  Pred box   : x={pred_box_params[0]:.2f} "
              f"y={pred_box_params[1]:.2f} "
              f"z={pred_box_params[2]:.2f}")
        print()

        title = (f"[{i+1}/{CONFIG['num_samples']}] "
                 f"idx:{idx} | "
                 f"GT:{CLASS_NAMES[gt_class]} | "
                 f"Pred:{CLASS_NAMES[pred_class]} ({confidence:.0%}) | "
                 f"{'CORRECT' if correct else 'WRONG'}")

        o3d.visualization.draw_geometries(
            geometries,
            window_name   = title,
            width         = 1280,
            height        = 720,
            point_show_normal = False
        )

        del voxels, coords, num_pts, cls_pred, reg_pred
        torch.cuda.empty_cache()

    print_results_table(results)


if __name__ == '__main__':
    visualize()