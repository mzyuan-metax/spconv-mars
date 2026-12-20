# spconv-mars

## 概述

[SpConv](https://github.com/traveller59/spconv) 是一个空间稀疏卷积（spatial sparse
convolution）库，面向点云/体素 3D 检测场景（SECOND、VoxelNet、CenterPoint 等模型族），
提供子流形卷积（SubM）、降采样/转置/逆卷积、稀疏最大池化、体素化等算子，支持
fp32/fp16 训练与推理。上游采用 Apache 2.0 许可。

本仓库是 SpConv 2.1.0 在 **Mars HTHPCC** 栈上的源码移植版本，版本线标识：
**spconv2.1.0-hpcc3.10.2.6**。

移植形态说明：本版本以**纯 PyTorch 原语后端**（`spconv/backend.py`）实现全部算子语义
（implicit-GEMM 稀疏卷积 = gather + matmul + 按输出聚合；dgrad/wgrad 复用同一映射），
Python API 层与目标行为契约逐文件对齐，**无需任何编译扩展**，在 Mars GPU 上直接以
Python wheel 形式安装运行。稀疏卷积的 gather/scatter 语义完全建立在 Mars GPU 支持的
索引/排序/矩阵乘原语之上，无架构相关内核依赖。

## 特性

支持项（Mars GPU，真卡验证）：

- `SubMConv3d` / `SubMConv2d` 子流形卷积（前向 + 反向 dgrad/wgrad）
- `SparseConv3d` / `SparseConv2d` 降采样稀疏卷积（stride>1，hashmap kernel map）
- `SparseConvTranspose3d` / `SparseInverseConv3d` 转置/逆卷积（经 kernel map 转置复用）
- `SparseMaxPool3d` 稀疏最大池化（前向 + 反向）
- 1x1x1 卷积（matmul 快路径）、`to_dense` 稠密化（前向 + 反向）
- 空间哈希工具面：`sphash` / `sphashquery` / `spcount` / kernel hash
- 体素化 `spvoxelize` / 反体素化 `spdevoxelize`（标准求和/角点加权语义，见已知限制）
- `spconv.spconvcpu` CPU 参考路径（indice pairs CSR 卷积/池化）
- dtype：fp32、fp16 验证通过；其余 dtype 按 matmul 后端能力尽力支持
- kernel map 模式：`hashmap_on_the_fly`（默认，完整支持）；`hashmap` 模式尽力支持

不支持项（如实说明）：

- INT8/FP8/FP4 数值量化卷积内核——上游 2.1.0 版本线本身不含数值量化内核
  （`utils/quantize.py` 仅为坐标体素量化的纯 numpy 工具，非数值量化）
- tensor core 加速路径——本移植为纯 PyTorch 原语实现，性能低于厂商原生 kernel
  实现（功能等价，性能非等价）
- NVRTC 运行时 JIT 内核编译（上游 2.2+ 特性，不在 2.1.0 版本线）

## 编译

纯 Python wheel，无编译步骤：

```bash
pip install ./dist/spconv-2.1.0+spconv2.1.0.hpcc3.10.2.6-py3-none-any.whl
# 或源码安装
pip install .
```

前置条件：Python >= 3.8；PyTorch（Mars HTHPCC 栈版本）；numpy、tqdm、rootpath、
backports.cached-property、typing-extensions。完整环境口径见 AGENTS.md §4。

## 验证

双轨验证（真卡，Mars GPU）：

```bash
# 轨道 1：vs 独立稠密卷积参考（torch conv3d 语义）
# 轨道 2：vs 行为契约参考实现同输入对拍
python test/dual_track_test.py     # OUT_TAG/OUT_DIR 环境变量控制输出
python test/compare_runs.py <ref.npz> <port.npz>
```

测试条件：Mars GPU 单卡；fp32 严格路径（关闭 TF32）与 fp16 路径分别对拍；
逐项结果数据见 AGENTS.md §6。

## 运行

```python
import torch
import spconv.pytorch as spconv

# 构造稀疏体素输入
coords = torch.tensor([[0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=torch.int32)
feats = torch.randn(3, 16)
inp = spconv.SparseConvTensor(feats, coords, (4, 4, 4), batch_size=1).cuda()

conv = spconv.SubMConv3d(16, 32, kernel_size=3, indice_key="subm").cuda()
out = conv(inp)          # 前向
loss = out.features.sum(); loss.backward()   # 反向（dgrad + wgrad）
```

更多算子（降采样卷积、转置卷积、最大池化、体素化）用例见 `test/` 目录脚本。

## Release 情况

- tag：`v2.1.0`（与上游同名），孤儿单提交。
- Release 附件：预编译 wheel `spconv-2.1.0+spconv2.1.0.hpcc3.10.2.6-py3-none-any.whl`
  （本地版本段 = mars 版本标识）。
- 许可：Apache License 2.0（见 LICENSE）；上游引用格式见上游仓库 README。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.