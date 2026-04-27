import torch
import torch.nn as nn
import math


# ── 1. Voxel Feature Extractor ───────────────────────────────────────────────
class VoxelFeatureExtractor(nn.Module):
    def __init__(self, in_channels=4, out_channels=64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_channels, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, out_channels),
            nn.BatchNorm1d(out_channels),
            nn.ReLU()
        )

    def forward(self, voxels, num_points):
        # voxels: (V, max_pts, 4), num_points: (V,)
        V, P, C = voxels.shape
        mask       = torch.arange(P, device=voxels.device).unsqueeze(0) \
                     < num_points.unsqueeze(1)
        voxels     = voxels * mask.unsqueeze(-1).float()
        voxel_mean = voxels.sum(1) / \
                     num_points.unsqueeze(1).clamp(min=1).float()
        return self.mlp(voxel_mean)                        # (V, 64)


# ── 2. SECOND Backbone (Pure PyTorch) ────────────────────────────────────────
class SECONDBackbone(nn.Module):
    def __init__(self, grid_shape=(20, 80, 80), output_dim=64):
        super().__init__()
        self.grid_shape = grid_shape

        self.vfe = VoxelFeatureExtractor(in_channels=4, out_channels=64)

        self.encoder = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.Conv3d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(),
        )

        collapsed_channels = 64 * (grid_shape[0] // 2)

        self.bev_proj = nn.Sequential(
            nn.Linear(collapsed_channels, 128),
            nn.ReLU(),
            nn.Linear(128, output_dim)
        )

    def forward(self, voxels, voxel_coords, num_points):
        D, H, W = self.grid_shape

        # VFE → (V, 64)
        voxel_feats = self.vfe(voxels, num_points)

        # Scatter into dense 3D grid
        grid = torch.zeros(1, 64, D, H, W,
                           device=voxels.device, dtype=torch.float32)
        zz = voxel_coords[:, 0].long().clamp(0, D - 1)
        yy = voxel_coords[:, 1].long().clamp(0, H - 1)
        xx = voxel_coords[:, 2].long().clamp(0, W - 1)
        grid[0, :, zz, yy, xx] = voxel_feats.T

        # 3D conv encoder
        encoded = self.encoder(grid)                       # (1, 64, D//2, H', W')

        # Collapse depth → BEV
        B, C, D2, H2, W2 = encoded.shape
        bev  = encoded.permute(0, 2, 1, 3, 4)
        bev  = bev.reshape(1, D2 * C, H2, W2)

        # Flatten → (N, 64)
        N    = H2 * W2
        flat = bev.squeeze(0).permute(1, 2, 0).reshape(N, -1)
        return self.bev_proj(flat)                         # (N, 64)


# ── 3. Positional Encoding ───────────────────────────────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model=64, max_len=50000):
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0)]


# ── 4. Full Model ─────────────────────────────────────────────────────────────
class SECONDTransformerDetector(nn.Module):
    def __init__(self,
                 grid_shape=(20, 80, 80),
                 embed_dim=64,
                 num_heads=4,
                 num_blocks=4,
                 num_classes=3):
        super().__init__()

        self.backbone = SECONDBackbone(
            grid_shape=grid_shape,
            output_dim=embed_dim
        )

        self.pos_enc = PositionalEncoding(d_model=embed_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_blocks
        )

        self.cls_head = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_classes)
        )

        self.reg_head = nn.Sequential(
            nn.Linear(embed_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 7)
        )

    def forward(self, voxels, voxel_coords, num_points):
        embeddings = self.backbone(voxels, voxel_coords, num_points)
        embeddings = self.pos_enc(embeddings)
        embeddings = embeddings.unsqueeze(0)
        features   = self.transformer(embeddings)
        features   = features.squeeze(0)
        pooled     = features.mean(dim=0, keepdim=True)
        return self.cls_head(pooled), self.reg_head(pooled)


# ── Quick test ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = SECONDTransformerDetector(
        grid_shape  = (20, 80, 80),
        embed_dim   = 64,
        num_heads   = 4,
        num_blocks  = 4,
        num_classes = 3
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    V           = 5000
    voxels      = torch.randn(V, 32, 4).to(device)
    vox_coords  = torch.zeros(V, 3, dtype=torch.int32).to(device)
    vox_coords[:, 0] = torch.randint(0, 20, (V,))
    vox_coords[:, 1] = torch.randint(0, 80, (V,))
    vox_coords[:, 2] = torch.randint(0, 80, (V,))
    num_pts     = torch.randint(1, 32, (V,)).to(device)

    cls_out, reg_out = model(voxels, vox_coords, num_pts)
    print(f"Classification output : {cls_out.shape}")
    print(f"Regression output     : {reg_out.shape}")
    print("model.py OK!")