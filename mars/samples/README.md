# samples/ — Demo 案例总述

一案例一文件夹：可运行入口 + 输入数据 + 运行结果 + 案例 README。

| 案例 | 说明 | 运行方式 |
|---|---|---|
| `second_bev_demo/` | SECOND 风格稀疏 3D 检测 backbone：体素化 → 子流形卷积栈 → 降采样 ×3 → BEV 池化 → 检测头热力图（合成点云，无需外部数据/权重） | `cd second_bev_demo && CUDA_VISIBLE_DEVICES=1 python second_bev_demo.py` |

所有案例在 Mars GPU 真机运行（`CUDA_VISIBLE_DEVICES=1`）；结果文件
（`result.npz`）记录一次真机运行的真实输出。