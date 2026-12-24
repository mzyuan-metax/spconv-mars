"""SECOND-style sparse 3D detection backbone demo (spconv-mars).

Pipeline (mirrors the SECOND/VoxelNet feature-extraction stage):

    synthetic LiDAR-like points
      -> voxelization (per-voxel sum, standard semantics)
      -> ResSubM submanifold conv block (3x3x3, BN+ReLU)
      -> downsample blocks x3 (SparseConv3d k2s2 + ResSubM refine)
      -> SparseMaxPool3d BEV compression
      -> detection head: 1x1x1 convs -> BEV heatmap (sigmoid)

Outputs:
    result.npz   — BEV heatmap + coords + summary stats (real run output)
    stdout      — per-stage shapes and the peak BEV value

Run:
    CUDA_VISIBLE_DEVICES=1 python second_bev_demo.py
"""
import os

import numpy as np
import torch
import torch.nn as nn

import spconv
import spconv.pytorch as sp
from spconv.pytorch import SparseConvTensor

torch.manual_seed(2024)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------- synthetic LiDAR-like point cloud ----------------
N_POINTS = 60000
VOXEL = 0.1                       # meters
GRID = 512                        # 512^3 bins (z range flattened below)
pts = torch.rand(N_POINTS, 3, device=dev) * (GRID * VOXEL)
pts[:, 2] *= 0.3                  # flatten z a bit (ground-plane-ish)

# ---------------- voxelization (standard per-voxel sum semantics) --------
feats_in = torch.randn(N_POINTS, 8, device=dev)
vcoords = (pts / VOXEL).long().clamp(max=GRID - 1)
uniq, inv = torch.unique(vcoords, dim=0, return_inverse=True)
counts = torch.bincount(inv, minlength=uniq.shape[0]).int()
vox_feats = spconv.backend.voxelize_forward_cuda(feats_in, vcoords.int(),
                                                 counts)
n_vox = vox_feats.shape[0]
spatial = (GRID, GRID, GRID)
print(f"[stage] voxelization: {N_POINTS} points -> {n_vox} voxels "
      f"(grid {GRID}^3)")

# ---------------- backbone: subm block + 3x downsample ----------------
class ResSubM(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = sp.SubMConv3d(cin, cout, 3, bias=False).to(dev)
        self.c2 = sp.SubMConv3d(cout, cout, 3, bias=False).to(dev)
        self.bn1 = nn.BatchNorm1d(cout)
        self.bn2 = nn.BatchNorm1d(cout)

    def forward(self, x):
        # BatchNorm acts on the feature tensor; conv layers consume/emit
        # SparseConvTensor
        y = self.bn1(self.c1(x).features)
        y = torch.relu(y)
        y2 = self.bn2(self.c2(SparseConvTensor(
            y, x.indices, x.spatial_shape, x.batch_size)).features)
        return SparseConvTensor(y2, x.indices, x.spatial_shape,
                                x.batch_size)


class DownBlock(nn.Module):
    def __init__(self, cin, cout, key):
        super().__init__()
        self.ds = sp.SparseConv3d(cin, cout, 2, stride=2, indice_key=key,
                                  bias=False).to(dev)
        self.refine = ResSubM(cout, cout).to(dev)

    def forward(self, x):
        d = self.ds(x)
        y = torch.relu(d.features)
        return self.refine(SparseConvTensor(y, d.indices, d.spatial_shape,
                                            d.batch_size))


# SparseConvTensor coords carry the batch column: [N, ndim+1]
batch_col = torch.zeros(uniq.shape[0], 1, dtype=torch.int32, device=dev)
coords4 = torch.cat([batch_col, uniq.int()], dim=1)
x = SparseConvTensor(vox_feats, coords4, spatial, batch_size=1)
x = ResSubM(8, 16).to(dev)(x)
print(f"[stage] subm backbone: {x.features.shape[0]} voxels x16")

x = DownBlock(16, 32, "d1").to(dev)(x)
print(f"[stage] down1: {x.features.shape[0]} voxels x32")
x = DownBlock(32, 64, "d2").to(dev)(x)
print(f"[stage] down2: {x.features.shape[0]} voxels x64")
x = DownBlock(64, 64, "d3").to(dev)(x)
print(f"[stage] down3: {x.features.shape[0]} voxels x64")

# ---------------- BEV compression + detection head ----------------
x = sp.SparseMaxPool3d(2, stride=2, indice_key="bev").to(dev)(x)
print(f"[stage] maxpool BEV: {x.features.shape[0]} voxels x64")

head1 = sp.SubMConv3d(64, 32, 1, indice_key="head1", bias=False).to(dev)
head2 = sp.SubMConv3d(32, 1, 1, indice_key="head2", bias=True).to(dev)
h1 = head1(x)
x = torch.relu(h1.features)
h2 = head2(SparseConvTensor(x, h1.indices, h1.spatial_shape,
                            h1.batch_size))
heatmap = torch.sigmoid(h2.features).squeeze(-1)

# ---------------- summary + artifacts ----------------
out_dir = os.path.dirname(os.path.abspath(__file__))
peak_idx = int(heatmap.argmax())
peak_val = float(heatmap[peak_idx])
mean_val = float(heatmap.mean())
bev_coords = h2.indices.cpu().numpy()
print(f"[result] BEV heatmap: {heatmap.shape[0]} cells, "
      f"peak={peak_val:.4f} at coord {bev_coords[peak_idx].tolist()}, "
      f"mean={mean_val:.6f}")

np.savez(os.path.join(out_dir, "result.npz"),
         heatmap=heatmap.detach().cpu().numpy(),
         coords=bev_coords,
         peak_value=np.float32(peak_val),
         mean_value=np.float32(mean_val),
         n_points=np.int32(N_POINTS),
         n_voxels=np.int32(n_vox))
print("[result] saved result.npz (heatmap + coords + summary)")