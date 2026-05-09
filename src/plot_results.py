import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')   
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from tqdm import tqdm

from dataset   import KITTIDataset
from voxelizer import Voxelizer
from model     import SECONDTransformerDetector
from loss      import CombinedLoss

# ── Config ────────────────────────────────────────────────────────────────────
CONFIG = {
    'data_root'    : 'E:/second_transformer/data/kitti/training',
    'checkpoint_dir': 'E:/second_transformer/checkpoints',
    'output_dir'   : 'E:/second_transformer/plots',
    'grid_shape'   : (20, 80, 80),   
    'embed_dim'    : 64,
    'num_heads'    : 4,
    'num_blocks'   : 4,
    'num_classes'  : 3,
    'num_samples'  : 200,            
}

CLASS_NAMES = ['Car', 'Pedestrian', 'Cyclist']


try:
    import matplotlib
except ImportError:
    os.system('pip install matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt


# ── 1. Load all checkpoints and extract metrics ───────────────────────────────
def load_checkpoint_metrics(checkpoint_dir):
    """
    Reads all epoch_XX.pth files and extracts
    val_loss per epoch to reconstruct training curves.
    Also reads best_model.pth for reference.
    """
    metrics = {
        'epochs'    : [],
        'val_loss'  : [],
        'checkpoint': []
    }

    files = sorted([
        f for f in os.listdir(checkpoint_dir)
        if f.startswith('epoch_') and f.endswith('.pth')
    ])

    for fname in files:
        path = os.path.join(checkpoint_dir, fname)
        ck   = torch.load(path, map_location='cpu')
        metrics['epochs'].append(ck['epoch'])
        metrics['val_loss'].append(ck['val_loss'])
        metrics['checkpoint'].append(fname)
        print(f"  Loaded {fname} → epoch {ck['epoch']} "
              f"val_loss {ck['val_loss']:.4f}")

    return metrics


# ── 2. Run inference on val set to collect per-sample metrics ─────────────────
def collect_inference_metrics(model, dataset, voxelizer,
                               criterion, device, num_samples):
    """
    Runs the best model on num_samples validation scenes.
    Returns per-sample losses, IoU, accuracy, abs errors.
    """
    model.eval()

    results = {
        'sample_ids'   : [],
        'gt_classes'   : [],
        'pred_classes' : [],
        'confidences'  : [],
        'cls_loss'     : [],
        'reg_loss'     : [],
        'iou_score'    : [],
        'abs_error_x'  : [],
        'abs_error_y'  : [],
        'abs_error_z'  : [],
        'abs_error_w'  : [],
        'abs_error_h'  : [],
        'abs_error_d'  : [],
        'abs_error_yaw': [],
        'total_loss'   : [],
    }

    n = min(num_samples, len(dataset))
    print(f"\nRunning inference on {n} validation samples...")

    for i in tqdm(range(n)):
        sample = dataset[i]
        pts    = sample['points'].numpy()
        labels = sample['labels'].to(device)
        boxes  = sample['boxes'].to(device)

        with torch.no_grad():
            voxels, coords, num_pts = voxelizer.voxelize(pts)
            voxels  = voxels.to(device)
            coords  = coords.to(device)
            num_pts = num_pts.to(device)

            cls_pred, reg_pred = model(voxels, coords, num_pts)

        # Loss
        loss, loss_dict = criterion(
            cls_pred, reg_pred, labels[:1], boxes[:1]
        )

        # Classification
        probs      = torch.softmax(cls_pred[0:1], dim=1)[0]
        pred_class = probs.argmax().item()
        confidence = probs.max().item()
        gt_class   = labels[0].item()

        # Absolute errors per box dimension
        pred_box = reg_pred[0].cpu().numpy()
        gt_box   = boxes[0].cpu().numpy()
        abs_err  = np.abs(pred_box - gt_box)

        results['sample_ids'].append(sample['idx'])
        results['gt_classes'].append(gt_class)
        results['pred_classes'].append(pred_class)
        results['confidences'].append(confidence)
        results['cls_loss'].append(loss_dict['cls'])
        results['reg_loss'].append(loss_dict['reg'])
        results['iou_score'].append(loss_dict['iou'])
        results['total_loss'].append(loss_dict['total'])
        results['abs_error_x'].append(abs_err[0])
        results['abs_error_y'].append(abs_err[1])
        results['abs_error_z'].append(abs_err[2])
        results['abs_error_w'].append(abs_err[3])
        results['abs_error_h'].append(abs_err[4])
        results['abs_error_d'].append(abs_err[5])
        results['abs_error_yaw'].append(abs_err[6])

        del voxels, coords, num_pts
        torch.cuda.empty_cache()

    # Convert to numpy
    for k, v in results.items():
        if k != 'sample_ids':
            results[k] = np.array(v)

    return results


# ── 3. Plot: Loss vs Epoch ────────────────────────────────────────────────────
def plot_loss_vs_epoch(ck_metrics, results, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Loss Analysis', fontsize=14, fontweight='bold')

    # Left: val loss from checkpoints
    ax = axes[0]
    ax.plot(ck_metrics['epochs'], ck_metrics['val_loss'],
            'o-', color='#E8593C', linewidth=2,
            markersize=6, label='Val loss (checkpoints)')
    ax.axhline(min(ck_metrics['val_loss']), color='gray',
               linestyle='--', alpha=0.5,
               label=f"Best: {min(ck_metrics['val_loss']):.4f}")
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Validation loss per checkpoint')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: per-sample total loss distribution on val set
    ax = axes[1]
    ax.hist(results['total_loss'], bins=30,
            color='#3B8BD4', edgecolor='white', alpha=0.8)
    ax.axvline(results['total_loss'].mean(), color='#E8593C',
               linestyle='--', linewidth=2,
               label=f"Mean: {results['total_loss'].mean():.3f}")
    ax.set_xlabel('Total loss')
    ax.set_ylabel('Number of samples')
    ax.set_title('Loss distribution (val set)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, '1_loss_vs_epoch.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 4. Plot: IoU vs Epoch ─────────────────────────────────────────────────────
def plot_iou(results, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('IoU Analysis', fontsize=14, fontweight='bold')

    # Left: IoU score distribution
    ax = axes[0]
    iou_scores = 1 - results['iou_score']   # convert from iou_loss to iou_score
    ax.hist(iou_scores, bins=30,
            color='#1D9E75', edgecolor='white', alpha=0.8)
    ax.axvline(iou_scores.mean(), color='#E8593C',
               linestyle='--', linewidth=2,
               label=f"Mean IoU: {iou_scores.mean():.3f}")
    ax.set_xlabel('IoU score')
    ax.set_ylabel('Number of samples')
    ax.set_title('IoU score distribution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: IoU per class
    ax = axes[1]
    class_iou = []
    class_labels = []
    for c in range(3):
        mask = results['gt_classes'] == c
        if mask.sum() > 0:
            class_iou.append((1 - results['iou_score'][mask]).mean())
            class_labels.append(CLASS_NAMES[c])

    colors = ['#3B8BD4', '#1D9E75', '#E8593C']
    bars   = ax.bar(class_labels, class_iou,
                    color=colors[:len(class_labels)],
                    edgecolor='white', alpha=0.85)

    # Add value labels on bars
    for bar, val in zip(bars, class_iou):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.3f}", ha='center', va='bottom',
                fontsize=11, fontweight='bold')

    ax.set_ylabel('Mean IoU')
    ax.set_title('Mean IoU per class')
    ax.set_ylim(0, 1.0)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(output_dir, '2_iou_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 5. Plot: Accuracy Analysis ────────────────────────────────────────────────
def plot_accuracy(results, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Classification Accuracy', fontsize=14, fontweight='bold')

    correct = results['gt_classes'] == results['pred_classes']
    overall = correct.mean() * 100

    # Left: overall accuracy bar
    ax = axes[0]
    ax.bar(['Accuracy'], [overall],
           color='#1D9E75', edgecolor='white', alpha=0.85, width=0.4)
    ax.bar(['Accuracy'], [100 - overall],
           bottom=[overall],
           color='#E8593C', edgecolor='white', alpha=0.5, width=0.4,
           label='Error')
    ax.text(0, overall / 2, f"{overall:.1f}%",
            ha='center', va='center',
            fontsize=16, fontweight='bold', color='white')
    ax.set_ylim(0, 100)
    ax.set_ylabel('Percentage (%)')
    ax.set_title(f"Overall accuracy: {overall:.1f}%")
    ax.grid(True, alpha=0.3, axis='y')

    # Middle: per-class accuracy
    ax = axes[1]
    class_acc = []
    class_names_present = []
    for c in range(3):
        mask = results['gt_classes'] == c
        if mask.sum() > 0:
            acc = (results['pred_classes'][mask] == c).mean() * 100
            class_acc.append(acc)
            class_names_present.append(
                f"{CLASS_NAMES[c]}\n(n={mask.sum()})"
            )

    colors = ['#3B8BD4', '#1D9E75', '#E8593C']
    bars   = ax.bar(class_names_present, class_acc,
                    color=colors[:len(class_acc)],
                    edgecolor='white', alpha=0.85)
    for bar, val in zip(bars, class_acc):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val:.1f}%", ha='center', va='bottom',
                fontsize=11, fontweight='bold')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title('Per-class accuracy')
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3, axis='y')

    # Right: confusion matrix
    ax = axes[2]
    n_cls    = 3
    conf_mat = np.zeros((n_cls, n_cls), dtype=int)
    for gt, pred in zip(results['gt_classes'], results['pred_classes']):
        if gt < n_cls and pred < n_cls:
            conf_mat[gt, pred] += 1

    im = ax.imshow(conf_mat, cmap='Blues', aspect='auto')
    ax.set_xticks(range(n_cls))
    ax.set_yticks(range(n_cls))
    ax.set_xticklabels(CLASS_NAMES, rotation=45)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Ground truth')
    ax.set_title('Confusion matrix')

    for i in range(n_cls):
        for j in range(n_cls):
            val = conf_mat[i, j]
            color = 'white' if val > conf_mat.max() * 0.5 else 'black'
            ax.text(j, i, str(val),
                    ha='center', va='center',
                    fontsize=12, fontweight='bold', color=color)

    plt.colorbar(im, ax=ax)
    plt.tight_layout()
    path = os.path.join(output_dir, '3_accuracy_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 6. Plot: Absolute Error per Dimension ─────────────────────────────────────
def plot_abs_error(results, output_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Absolute Error Analysis (Bounding Box Regression)',
                 fontsize=14, fontweight='bold')

    dims = ['x', 'y', 'z', 'w', 'h', 'd', 'yaw']
    keys = ['abs_error_x', 'abs_error_y', 'abs_error_z',
            'abs_error_w', 'abs_error_h', 'abs_error_d',
            'abs_error_yaw']
    colors = ['#3B8BD4', '#1D9E75', '#E8593C',
              '#EF9F27', '#9B59B6', '#1ABC9C', '#E74C3C']

    # Top left: mean abs error per dimension (bar chart)
    ax = axes[0, 0]
    means = [results[k].mean() for k in keys]
    bars  = ax.bar(dims, means, color=colors, edgecolor='white', alpha=0.85)
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.001,
                f"{val:.3f}", ha='center', va='bottom', fontsize=9)
    ax.set_xlabel('Box dimension')
    ax.set_ylabel('Mean absolute error')
    ax.set_title('Mean absolute error per dimension')
    ax.grid(True, alpha=0.3, axis='y')

    # Top right: box plot of errors
    ax = axes[0, 1]
    data = [results[k] for k in keys]
    bp   = ax.boxplot(data, labels=dims, patch_artist=True,
                      showfliers=False)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xlabel('Box dimension')
    ax.set_ylabel('Absolute error')
    ax.set_title('Error distribution per dimension')
    ax.grid(True, alpha=0.3, axis='y')

    # Bottom left: error distribution for x, y, z (position)
    ax = axes[1, 0]
    for k, dim, col in zip(keys[:3], dims[:3], colors[:3]):
        ax.hist(results[k], bins=30, alpha=0.6,
                label=f"{dim} (mean={results[k].mean():.3f})",
                color=col, edgecolor='white')
    ax.set_xlabel('Absolute error')
    ax.set_ylabel('Count')
    ax.set_title('Position error (x, y, z)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Bottom right: error distribution for w, h, d, yaw (dimensions)
    ax = axes[1, 1]
    for k, dim, col in zip(keys[3:], dims[3:], colors[3:]):
        ax.hist(results[k], bins=30, alpha=0.6,
                label=f"{dim} (mean={results[k].mean():.3f})",
                color=col, edgecolor='white')
    ax.set_xlabel('Absolute error')
    ax.set_ylabel('Count')
    ax.set_title('Size + yaw error (w, h, d, yaw)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, '4_abs_error_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 7. Plot: Confidence Analysis ──────────────────────────────────────────────
def plot_confidence(results, output_dir):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Confidence Analysis', fontsize=14, fontweight='bold')

    correct = results['gt_classes'] == results['pred_classes']

    # Left: confidence distribution correct vs wrong
    ax = axes[0]
    ax.hist(results['confidences'][correct], bins=25,
            alpha=0.7, color='#1D9E75',
            label=f"Correct (n={correct.sum()})",
            edgecolor='white')
    ax.hist(results['confidences'][~correct], bins=25,
            alpha=0.7, color='#E8593C',
            label=f"Wrong (n={(~correct).sum()})",
            edgecolor='white')
    ax.set_xlabel('Confidence')
    ax.set_ylabel('Count')
    ax.set_title('Confidence: correct vs wrong predictions')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Right: per-class confidence
    ax = axes[1]
    class_conf = []
    class_labels = []
    for c in range(3):
        mask = results['gt_classes'] == c
        if mask.sum() > 0:
            class_conf.append(results['confidences'][mask].mean())
            class_labels.append(CLASS_NAMES[c])

    colors = ['#3B8BD4', '#1D9E75', '#E8593C']
    bars   = ax.bar(class_labels, class_conf,
                    color=colors[:len(class_conf)],
                    edgecolor='white', alpha=0.85)
    for bar, val in zip(bars, class_conf):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{val:.1%}", ha='center', va='bottom',
                fontsize=11, fontweight='bold')

    ax.set_ylabel('Mean confidence')
    ax.set_title('Mean confidence per class')
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    path = os.path.join(output_dir, '5_confidence_analysis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


# ── 8. Summary stats printout ─────────────────────────────────────────────────
def print_summary(ck_metrics, results):
    correct   = results['gt_classes'] == results['pred_classes']
    iou_scores= 1 - results['iou_score']

    print("\n" + "="*55)
    print("MODEL PERFORMANCE SUMMARY")
    print("="*55)
    print(f"Samples evaluated    : {len(results['gt_classes'])}")
    print(f"Overall accuracy     : {correct.mean()*100:.1f}%")
    print(f"Mean IoU             : {iou_scores.mean():.3f}")
    print(f"Mean confidence      : {results['confidences'].mean():.1%}")
    print(f"Best val loss        : {min(ck_metrics['val_loss']):.4f}"
          f" (epoch {ck_metrics['epochs'][np.argmin(ck_metrics['val_loss'])]})")
    print()
    print("Per-class accuracy:")
    for c in range(3):
        mask = results['gt_classes'] == c
        if mask.sum() > 0:
            acc = (results['pred_classes'][mask] == c).mean() * 100
            iou = (1 - results['iou_score'][mask]).mean()
            print(f"  {CLASS_NAMES[c]:<12} acc={acc:.1f}%  "
                  f"IoU={iou:.3f}  n={mask.sum()}")
    print()
    print("Mean absolute errors:")
    dims = ['x', 'y', 'z', 'w', 'h', 'd', 'yaw']
    keys = ['abs_error_x', 'abs_error_y', 'abs_error_z',
            'abs_error_w', 'abs_error_h', 'abs_error_d',
            'abs_error_yaw']
    for dim, key in zip(dims, keys):
        print(f"  {dim}   : {results[key].mean():.4f}")
    print("="*55)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device : {device}")

    os.makedirs(CONFIG['output_dir'], exist_ok=True)

    # Load checkpoint metrics
    print("\nLoading checkpoint metrics...")
    ck_metrics = load_checkpoint_metrics(CONFIG['checkpoint_dir'])

    if not ck_metrics['epochs']:
        print("No epoch checkpoints found. "
              "Only best_model.pth available.")
        ck_metrics = {'epochs': [0], 'val_loss': [3.36], 'checkpoint': []}

    # Load best model
    best_path = os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth')
    print(f"\nLoading best model: {best_path}")

    model = SECONDTransformerDetector(
        grid_shape  = CONFIG['grid_shape'],
        embed_dim   = CONFIG['embed_dim'],
        num_heads   = CONFIG['num_heads'],
        num_blocks  = CONFIG['num_blocks'],
        num_classes = CONFIG['num_classes']
    ).to(device)

    ck = torch.load(best_path, map_location=device)
    model.load_state_dict(ck['model'])
    model.eval()
    print(f"Loaded from epoch {ck['epoch']} "
          f"(val loss: {ck['val_loss']:.4f})")

    # Dataset + voxelizer
    val_set   = KITTIDataset(CONFIG['data_root'], split='val')
    voxelizer = Voxelizer(grid_shape=CONFIG['grid_shape'])
    criterion = CombinedLoss()

    # Collect inference metrics
    results = collect_inference_metrics(
        model, val_set, voxelizer, criterion,
        device, CONFIG['num_samples']
    )

    # Generate all plots
    print("\nGenerating plots...")
    plot_loss_vs_epoch(ck_metrics, results, CONFIG['output_dir'])
    plot_iou(results,        CONFIG['output_dir'])
    plot_accuracy(results,   CONFIG['output_dir'])
    plot_abs_error(results,  CONFIG['output_dir'])
    plot_confidence(results, CONFIG['output_dir'])

    print_summary(ck_metrics, results)

    print(f"\nAll plots saved to: {CONFIG['output_dir']}")
    print("Files:")
    for f in sorted(os.listdir(CONFIG['output_dir'])):
        if f.endswith('.png'):
            print(f"  {f}")


if __name__ == '__main__':
    main()