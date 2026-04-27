import sys
import os
import gc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset   import KITTIDataset
from voxelizer import Voxelizer
from model     import SECONDTransformerDetector
from loss      import CombinedLoss

# Limit CPU thread usage to reduce RAM overhead
os.environ['OMP_NUM_THREADS'] = '2'
os.environ['MKL_NUM_THREADS'] = '2'

# ── Config ───────────────────────────────────────────────────────────────────
CONFIG = {
    'data_root'     : 'E:/second_transformer/data/kitti/training',
    'checkpoint_dir': 'E:/second_transformer/checkpoints',
    'log_dir'       : 'E:/second_transformer/logs',
    'epochs'        : 50,
    'lr'            : 1e-4,
    'grid_shape'    : (20, 80, 80),
    'embed_dim'     : 64,
    'num_heads'     : 4,
    'num_blocks'    : 4,
    'num_classes'   : 3,
    'alpha'         : 1.0,
    'beta'          : 1.0,
    'save_every'    : 5,
}


# ── Collate ───────────────────────────────────────────────────────────────────
def collate_fn(batch):
    return batch[0]


# ── Validation ────────────────────────────────────────────────────────────────
def validate(model, val_loader, voxelizer, criterion, device):
    model.eval()
    total_loss = 0.0
    total_iou  = 0.0
    correct    = 0
    count      = 0

    with torch.no_grad():
        for batch in val_loader:
            pts    = batch['points'].numpy()
            labels = batch['labels'].to(device)
            boxes  = batch['boxes'].to(device)

            voxels, coords, num_pts = voxelizer.voxelize(pts)
            voxels  = voxels.to(device)
            coords  = coords.to(device)
            num_pts = num_pts.to(device)

            cls_pred, reg_pred = model(voxels, coords, num_pts)

            loss, loss_dict = criterion(cls_pred, reg_pred,
                                        labels[:1], boxes[:1])
            total_loss += loss.item()
            total_iou  += (1 - loss_dict['iou'])

            pred_class = cls_pred.argmax(dim=1)
            correct   += (pred_class == labels[:1]).sum().item()
            count     += 1

            # Free memory each iteration
            del voxels, coords, num_pts, cls_pred, reg_pred
            torch.cuda.empty_cache()
            gc.collect()

    avg_loss = total_loss / max(count, 1)
    avg_iou  = total_iou  / max(count, 1)
    accuracy = correct    / max(count, 1) * 100
    return avg_loss, avg_iou, accuracy


# ── Training loop ─────────────────────────────────────────────────────────────
def train():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device : {device}")
    print(f"GPU          : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")

    # Free memory before starting
    gc.collect()
    torch.cuda.empty_cache()

    os.makedirs(CONFIG['checkpoint_dir'], exist_ok=True)
    os.makedirs(CONFIG['log_dir'],        exist_ok=True)

    print("\nLoading datasets...")
    train_set = KITTIDataset(CONFIG['data_root'], split='train')
    val_set   = KITTIDataset(CONFIG['data_root'], split='val')

    train_loader = DataLoader(train_set, batch_size=1,
                              shuffle=True,  collate_fn=collate_fn,
                              num_workers=0)
    val_loader   = DataLoader(val_set,   batch_size=1,
                              shuffle=False, collate_fn=collate_fn,
                              num_workers=0)

    print(f"Train samples : {len(train_set)}")
    print(f"Val samples   : {len(val_set)}")

    print("\nBuilding model...")
    model = SECONDTransformerDetector(
        grid_shape  = CONFIG['grid_shape'],
        embed_dim   = CONFIG['embed_dim'],
        num_heads   = CONFIG['num_heads'],
        num_blocks  = CONFIG['num_blocks'],
        num_classes = CONFIG['num_classes']
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters : {total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG['epochs']
    )
    criterion = CombinedLoss(alpha=CONFIG['alpha'], beta=CONFIG['beta'])
    writer    = SummaryWriter(log_dir=CONFIG['log_dir'])

    best_val_loss = float('inf')
    print("\nStarting training...\n")

    for epoch in range(1, CONFIG['epochs'] + 1):

        # ── Train ─────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        train_reg  = 0.0
        train_iou  = 0.0
        train_cls  = 0.0

        pbar = tqdm(train_loader,
                    desc=f"Epoch {epoch:02d}/{CONFIG['epochs']} [Train]",
                    leave=False)

        for batch in pbar:
            pts    = batch['points'].numpy()
            labels = batch['labels'].to(device)
            boxes  = batch['boxes'].to(device)

            voxels, coords, num_pts = voxelizer.voxelize(pts)
            voxels  = voxels.to(device)
            coords  = coords.to(device)
            num_pts = num_pts.to(device)

            optimizer.zero_grad()
            cls_pred, reg_pred = model(voxels, coords, num_pts)

            loss, loss_dict = criterion(
                cls_pred, reg_pred,
                labels[:1], boxes[:1]
            )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            train_loss += loss_dict['total']
            train_reg  += loss_dict['reg']
            train_iou  += loss_dict['iou']
            train_cls  += loss_dict['cls']

            pbar.set_postfix({
                'loss': f"{loss_dict['total']:.3f}",
                'cls' : f"{loss_dict['cls']:.3f}",
                'iou' : f"{loss_dict['iou']:.3f}"
            })

            # Free memory each iteration
            del voxels, coords, num_pts, cls_pred, reg_pred
            torch.cuda.empty_cache()
            gc.collect()

        scheduler.step()
        n         = len(train_loader)
        avg_train = train_loss / n

        # ── Validate ──────────────────────────────────────────────
        avg_val, avg_iou, accuracy = validate(
            model, val_loader, voxelizer, criterion, device
        )

        # ── Logging ───────────────────────────────────────────────
        writer.add_scalars('Loss', {'train': avg_train, 'val': avg_val}, epoch)
        writer.add_scalar('Loss/reg',         train_reg / n, epoch)
        writer.add_scalar('Loss/iou',         train_iou / n, epoch)
        writer.add_scalar('Loss/cls',         train_cls / n, epoch)
        writer.add_scalar('Metrics/IoU',      avg_iou,       epoch)
        writer.add_scalar('Metrics/Accuracy', accuracy,      epoch)
        writer.add_scalar('LR', scheduler.get_last_lr()[0],  epoch)

        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"Train: {avg_train:.4f} | "
            f"Val: {avg_val:.4f} | "
            f"IoU: {avg_iou:.3f} | "
            f"Acc: {accuracy:.1f}%"
        )

        # ── Save every N epochs ───────────────────────────────────
        if epoch % CONFIG['save_every'] == 0:
            path = os.path.join(
                CONFIG['checkpoint_dir'], f"epoch_{epoch:02d}.pth"
            )
            torch.save({
                'epoch'    : epoch,
                'model'    : model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'val_loss' : avg_val,
            }, path)
            print(f"  Checkpoint saved → {path}")

        # ── Save best model ───────────────────────────────────────
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_path = os.path.join(CONFIG['checkpoint_dir'], 'best_model.pth')
            torch.save({
                'epoch'    : epoch,
                'model'    : model.state_dict(),
                'val_loss' : avg_val,
            }, best_path)
            print(f"  Best model saved → {best_path} (val: {avg_val:.4f})")

    writer.close()
    print(f"\nTraining complete! Best val loss: {best_val_loss:.4f}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    voxelizer = Voxelizer(grid_shape=CONFIG['grid_shape'])
    train()