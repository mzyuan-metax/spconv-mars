# spconv-mars

[English](README.md)

## 1. 概述

1. **SpConv 是什么**：空间稀疏卷积（spatial sparse convolution）库，面向
   点云/体素 3D 检测场景（SECOND、VoxelNet、CenterPoint 等模型族的稀疏
   算子面）——子流形卷积、降采样/转置/逆卷积、稀疏最大池化、体素化等
   算子及配套张量/kernel map 工具，支持 fp32/fp16 训练与推理。上游采用
   Apache 2.0 许可。
2. **本仓库是什么**：SpConv 2.1.0 在 **Mars HTHPCC** 栈上的移植——上游
   pccm/cumm 代码生成架构与目标工具链不兼容（直接构建路线已否决），移植
   形态为**纯 PyTorch 原语后端**（`spconv/backend.py` 替换编译扩展）。
3. **移植形态**：全部算子以 torch 原语实现
   （index_add_/searchsorted/argsort/matmul/einsum）；Python API 层零改动
   （与行为契约逐字节一致）；无需任何编译扩展、JIT 或架构相关内核。

> 上游源：[traveller59/spconv](https://github.com/traveller59/spconv)
> （Apache 2.0）。

### 版本

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 2.1.0 | 基线 + Mars 平台适配；功能测试闭环（`mars/tests/run_all.sh`） |
| `2.1.0` | 2.1.0 | 上游 2.1.0 tag 的版本分支 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 tags；本节
> 只记上游版本，README 全文不出现 SDK 版本号。

## 2. 特性

**支持**（Mars GPU 真卡验证）：

- `SubMConv3d` / `SubMConv2d` 子流形卷积（前向 + dgrad/wgrad）
- `SparseConv3d` / `SparseConv2d` 降采样稀疏卷积（stride>1，hashmap
  kernel map）
- `SparseConvTranspose3d` / `SparseConvTranspose2d` 转置卷积（kernel map
  转置复用）
- `SparseInverseConv3d` / `SparseInverseConv2d` 逆卷积（共享转置
  kernel-map 路径）
- `SparseMaxPool3d` 稀疏最大池化（前向 + 反向）
- 1x1x1 卷积（matmul 快路径）、`to_dense` 稠密化（前向）
- 空间哈希工具面：`sphash` / `sphashquery` / `spcount` / kernel hash
- 体素化 `spvoxelize` / 反体素化 `spdevoxelize`（标准 per-voxel 求和 /
  角点加权语义）
- `spconv.spconvcpu` CPU 参考路径（indice pairs CSR 卷积/池化）
- BEV 辅助模块：`ToBEVHeightCompression` / `ToDenseBEVConvolution`
  （运行验证；输入契约按检测管线口径）

**不支持 / 已知限制**：

- 模块级 CPU 转置卷积（`spconvcpu`）：厂商 Python 层缺陷（缓存 pairs
  指向原始 fine 行）；转置语义已在 backend 原语层验证
- `voxelize` / `devoxelize` 与参照实现的逐位契约未完全判定；标准语义
  已实现并验证自洽
- `points_to_voxel_*` 工具族：参考 numpy 形态；厂商 native 为另一种
  （缓冲区式 in-place）签名；wheel 内无内部调用方
- `ToBEVConvolution.forward`：厂商 Python 层缺陷（浮点索引）；模块
  实例化正常
- 性能非等价：纯 PyTorch 原语后端无 tensor core 定制 kernel 优化
  （功能/精度等价；吞吐低于原生实现——见 `mars/PERF.md`）
- generative 卷积路径、非 on-the-fly hashmap 模式、非默认数据流
  （ifsort/GatherScatter/FetchOnDemand）为自洽尽力实现（默认
  ImplicitGEMM 数据流完整支持）

## 3. 功能

核心功能/使用场景：

- 稀疏 3D 检测特征提取（SECOND/VoxelNet backbone）：体素化 → 子流形
  卷积栈 → 降采样 → BEV 池化
- 点云稀疏张量操作：`SparseConvTensor` / `SparseTensor`、kernel map
  构建（subm/降采样/上采样，3D 与 2D）、implicit-GEMM 卷积与自动
  dgrad/wgrad
- 稀疏最大池化与稠密化（`to_dense`）用于 BEV 检测头
- 空间哈希工具（kernel map 构建与查询）
- CPU 参考路径（CSR indice pairs）用于调试/语义对拍

**测试覆盖**（真卡，`mars/tests/run_all.sh` 可复现）：

| 覆盖类别 | 覆盖率 | 清单 |
|---|---|---|
| 算子 | 16/17（94.1%） | [ops-coverage.md](mars/reports/ops-coverage.md) |
| 函数 API | 103/104（99.0%） | [api-coverage.md](mars/reports/api-coverage.md) |

> 算子轨道：厂商 oracle 双 venv 对拍（容差 2e-2，覆盖厂商 TF32 舍入）+
> 独立稠密 torch 参考（严格 fp32，容差 1e-4~1e-5）+ CPU 参考路径 vs
> 稠密 fp64 参考与厂商 oracle。唯一不支持项与待深挖项（四态 ⏳，不计入
> 分母）在清单文件中逐条给出具体原因。

## 4. 提示词

复制以下提示词给 AI agent（完整版与约束见
[mars/PROMPT.md](mars/PROMPT.md)）：

```text
在 Mars HTHPCC 真机环境安装并验证 spconv，按序执行、每步报告结果、
失败即止：
1. 检测运行环境：GPU 驱动 / SDK 在位检查；
2. 获取源码：git clone
   https://github.com/mzyuan-metax/spconv-mars.git；
3. 编译：python setup.py bdist_wheel（纯 Python wheel，无编译扩展）；
4. 安装：pip install --no-deps --no-build-isolation
   --force-reinstall dist/spconv-*.whl；
5. 运行 Demo 并验证：bash mars/tests/run_all.sh，然后
   CUDA_VISIBLE_DEVICES=1 python
   mars/samples/second_bev_demo/second_bev_demo.py。
```

## 5. 编译

```bash
git clone https://github.com/mzyuan-metax/spconv-mars.git
cd spconv-mars
python setup.py bdist_wheel
pip install --no-deps --no-build-isolation --force-reinstall dist/spconv-*.whl
```

详细步骤：[mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
cd mars/tests
bash run_all.sh
```

各轨道细节与判读：[mars/QUICK_START.md](mars/QUICK_START.md) 与
[AGENTS.md](AGENTS.md) §6。

## 7. 运行（Demo）

```bash
cd mars/samples/second_bev_demo
CUDA_VISIBLE_DEVICES=1 python second_bev_demo.py
```

SECOND 风格稀疏 3D 检测 backbone demo（体素化 → 子流形卷积栈 → 3 级
降采样 → BEV 池化 → 检测头热力图），合成点云、无需外部数据；真机运行
输出记录于 `result.npz`。案例清单：
[mars/samples/README.md](mars/samples/README.md)。

## 8. Requirements

- **硬件**：Mars GPU（单卡测试；共享机 GPU 锁纪律适用）
- **软件门槛**：HTHPCC SDK ≥ 3.10.2；Mars 栈 torch（平台环境提供）
- **关键依赖**（精确版本见
  [mars/requirements.txt](mars/requirements.txt)；安装脚本
  [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)，离线感知）：

| 依赖 | 版本 |
|---|---|
| numpy | 2.5.5 |
| tqdm | 4.70.2 |
| rootpath | 0.1.1 |
| backports.cached-property | 1.0.2 |
| typing-extensions | 4.16.0 |

## 9. Release 情况

- Tag `v2.1.0` + 预编译 wheel 附件（[Releases 页](https://github.com/mzyuan-metax/spconv-mars/releases)：
  `spconv-2.1.0+spconv2.1.0-hpcc3.10.2.6-py3-none-any.whl`）。
- 许可：Apache 2.0（上游）；上游引用信息保留于上游 README 备份
  [mars/README.orig.md](mars/README.orig.md)。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.