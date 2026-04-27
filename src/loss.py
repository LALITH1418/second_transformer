import torch
import torch.nn as nn


class CombinedLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0):
        super().__init__()
        self.alpha     = alpha
        self.beta      = beta
        self.smooth_l1 = nn.SmoothL1Loss()
        self.ce_loss   = nn.CrossEntropyLoss()

    def iou_loss(self, pred, target):
        pred_dims   = pred[:, 3:6].clamp(min=1e-6)
        target_dims = target[:, 3:6].clamp(min=1e-6)
        inter_dims  = torch.min(pred_dims, target_dims)
        intersection= inter_dims[:, 0] * inter_dims[:, 1] * inter_dims[:, 2]
        vol_pred    = pred_dims[:, 0]   * pred_dims[:, 1]   * pred_dims[:, 2]
        vol_target  = target_dims[:, 0] * target_dims[:, 1] * target_dims[:, 2]
        iou         = intersection / (vol_pred + vol_target - intersection + 1e-6)
        return (1 - iou).mean()

    def forward(self, cls_pred, reg_pred, cls_target, reg_target):
        l_reg  = self.smooth_l1(reg_pred, reg_target)
        l_iou  = self.iou_loss(reg_pred, reg_target)
        l_cls  = self.ce_loss(cls_pred, cls_target)
        total  = self.alpha * l_reg + self.beta * l_iou + l_cls
        return total, {
            'total': total.item(),
            'reg'  : l_reg.item(),
            'iou'  : l_iou.item(),
            'cls'  : l_cls.item()
        }


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = CombinedLoss()
    cls_pred   = torch.randn(1, 3).to(device)
    reg_pred   = torch.randn(1, 7).to(device)
    cls_target = torch.tensor([0]).to(device)
    reg_target = torch.randn(1, 7).to(device)
    total, losses = criterion(cls_pred, reg_pred, cls_target, reg_target)
    print(f"Total loss : {losses['total']:.4f}")
    print(f"  Reg loss : {losses['reg']:.4f}")
    print(f"  IoU loss : {losses['iou']:.4f}")
    print(f"  Cls loss : {losses['cls']:.4f}")
    print("loss.py OK!")