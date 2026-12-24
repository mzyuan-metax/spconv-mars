# second_bev_demo — SECOND 风格稀疏 3D 检测 backbone demo

合成点云上的 SECOND/VoxelNet 特征提取管线 demo（无需外部数据与预训练权重）：

```
合成 LiDAR 风格点云 (60k 点)
  → 体素化 (spvoxelize 语义, per-voxel sum)
  → ResSubM 子流形卷积块 (3x3x3, BN+ReLU)
  → 降采样块 x3 (SparseConv3d k2s2 + ResSubM refine)
  → SparseMaxPool3d BEV 压缩
  → 1x1x1 卷积检测头 → sigmoid BEV 热力图
```

## 运行

```bash
cd mars/samples/second_bev_demo
CUDA_VISIBLE_DEVICES=1 python second_bev_demo.py
```

依赖：Mars 栈 torch + 本仓 spconv（已安装）。

## 输出（2026-12-25 真机实测）

```
[stage] voxelization: 60000 points -> 59949 voxels (grid 512^3)
[stage] subm backbone: 59949 voxels x16
[stage] down1: 59627 voxels x32
[stage] down2: 57229 voxels x64
[stage] down3: 42176 voxels x64
[stage] maxpool BEV: 10196 voxels x64
[result] BEV heatmap: 10196 cells, peak=0.9448 at coord [0, 4, 19, 5], mean=0.555793
[result] saved result.npz (heatmap + coords + summary)
```

`result.npz` 内容：`heatmap`（BEV 检测头热力图）、`coords`（体素坐标）、
`peak_value` / `mean_value`（摘要统计）、`n_points` / `n_voxels`。

## 说明

- 本 demo 验证**检测管线的算子链路**在 Mars GPU 上可跑通（体素化 → 子流形/
  降采样/池化/1x1 卷积栈），不追求检测精度（无训练、合成数据）。
- 体素化使用标准语义（per-voxel sum，见 `docs/KNOWN-ISSUES.md` KI-1）。
- 真实检测管线（CenterPoint 检测头 + NMS）需 mmdet3d 等外部依赖，超出本仓
  范围；本 demo 覆盖到 BEV 热力图输出为止。