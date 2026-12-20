# AGENTS.md — spconv-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、移植概要，以及实机关键坑。

## 1. 仓库概述

- **项目**：[SpConv](https://github.com/traveller59/spconv) 空间稀疏卷积库（3D 检测域：
  SECOND/VoxelNet/CenterPoint 模型族的稀疏算子面），上游 Apache 2.0。
- **内部版本线**：上游 2.1.0；目标栈 Mars HTHPCC（htcore 架构，Mars GPU）。
- **mars 版本标识**：`spconv2.1.0-hpcc3.10.2.6`（README 版本线 / wheel 本地版本段 /
  本条目三处一致）。
- **移植形态**：纯 PyTorch 原语后端（`spconv/backend.py` 替换编译扩展），Python API 层
  与行为契约逐文件对齐；无编译扩展、无 JIT、无架构相关内核。
- **分支布局**：`main`（基线）+ `2.1.0`（版本分支）；孤儿单提交。

## 2. 移植规则与工具

本包不是符号盲替换型迁移（上游 2.1.0 的 pccm/cumm 代码生成架构与目标栈编译链
不兼容，直接构建路线已否决——见 §5 与交付报告）。实际方法：

1. **行为契约取证**：对目标 wheel 解包，勘察模块清单、native 扩展符号面、
   Python API 面、kernel map 数据结构（out_in_map 形状/方向/填充约定），
   以同输入 oracle 对拍确定语义（gather-GEMM 配对、权重展开序、转置映射）。
2. **纯 PyTorch 后端重写**：按契约实现 `spconv/backend.py` 全部函数签名
   （kmap 构建 / implicit-GEMM 前向与反向 / 池化 / 体素化 / 稠密化 / 哈希工具 /
   CPU 参考路径），保持调用方（Python API 层）零改动。
3. **双轨验证**：vs 独立稠密卷积参考 + vs 行为契约参考实现，fp32 严格路径与
   fp16 路径分别对拍（数据见 §6）。

工具链：本地 skill `mars-hpcc-offline-build`（离线真机构建/验证方法论）、
`mars-hpcc-github`（发布规范）。本包无 cu-bridge/htcc 编译环节。

## 3. 目录结构

```
spconv/                     # Python API 层（与行为契约逐文件对齐）
  backend.py                # ★ 纯 PyTorch 后端（本移植的核心实现）
  backends.py               # 运行时开关（allow_tf32/allow_fp16/hash_rsv_ratio）
  operators.py tensor.py    # SparseTensor 与算子工具
  pytorch/                  # SparseConvTensor、modules（SubMConv3d 等）、functional
    functional/conv/        #   hpccconv 族 + kmap 构建（hashmap_on_the_fly 默认）
  spconvcpu/                # CPU 参考路径（indice pairs CSR）
  utils/                    # to_dense/quantize(坐标量化)/tune/tensor_cache 等
test/                       # 双轨验证脚本（dual_track_test.py / compare_runs.py）
setup.py                    # 纯 Python wheel 打包（本地版本段 = mars 标识）
LICENSE                     # Apache 2.0（上游）
```

## 4. 构建指南

无编译步骤（纯 Python wheel）。构建与安装：

```bash
python setup.py bdist_wheel        # 产物 dist/spconv-2.1.0+spconv2.1.0.hpcc3.10.2.6-py3-none-any.whl
pip install --no-deps dist/spconv-*.whl
```

环境要求（真卡验证口径）：

- Python 3.12 venv（基座为 Mars 栈 torch 所在环境，`--system-site-packages` 隔离 venv 模式）
- torch（Mars HTHPCC 栈版本）、numpy、tqdm、rootpath、backports.cached-property、
  typing-extensions
- 运行依赖 Mars GPU 与栈内 torch.cuda 映射（index_add_/searchsorted/argsort/matmul/
  einsum 原语均真卡验证通过）
- 资源提示：kmap 构建与 GEMM 为显存主要开销（[N_out, K, C_in] gather 张量），
  大场景（>1e5 点）注意显存峰值；无 CPU 内存特殊要求

## 5. 已知问题与规避

实机踩坑（现象 → 规避/结论）：

1. **权重展开序是奇偶分支的**：模块层对奇数 kernel volume 用
   `permute(3,2,1,4,0)+reshape`（C-order 展开后实为 **kd 最快**），偶数用
   `permute(1,2,3,4,0)+reshape`（**kw 最快**）。kernel map 列序必须与之一一配对
   （奇数 → kd 最快列序；偶数 → kw 最快列序），否则前向/反向全错。
   取证方法：rel-offset 表 + 与稠密卷积参考对拍（配对正确时误差 ~1e-16）。
2. **`convert_transposed_out_in_map` 是 in-place 契约**：上层 wrapper 预分配
   `[num_rows, K]` 全 -1 张量后传入后端填充；不是返回新张量的签名。
3. **`GPUHashTable` 双构造模式**：`(keys, vals)` 双参（kmap 构建 scratch）与
   `(capacity:int)` 单参（sphashquery 自管理）两种调用都存在，后端需同时支持。
   本实现为排序+searchsorted 后端，insert 即全量重建，确定性且与缓存复用模式兼容。
4. **`to_dense` 的 spatial_range 维度约定**：4 列 coords（batch,x,y,z）必须配 4 维
   spatial_range（含 batch 维）；3 维 spatial_range 会令原生 kernel 越界 trap
   （ATU address translation error）。本移植按 4 维约定实现并验证。
5. **stage1/stage2 kernel map 拆分的参数缺口**：stage2 调用签名不含 stride/padding，
   后端以 stage1 第二返回值携带 `[stride, padding]` 小张量传递（调用方不透明处理）。
6. **64-bit 空间哈希**：FNV-1a 风格混列哈希，纯值函数（含固定偏置，负坐标安全）；
   N²/2^64 量级碰撞概率，工程可忽略；如需绝对严格可在 lookup 后加坐标等值校验
   （当前未加，与哈希型实现惯例一致）。
7. **TF32 对拍口径**：行为契约参考实现在 capability>=800 时默认走 TF32 kernel
   （fp32 输入误差 ~5e-4 量级）；严格对拍需关闭 TF32（`spconv.backends.allow_tf32=False`
   或 NO_TF32 环境变量），关闭后与纯 fp32 参考误差降至 1e-7~1e-5。

## 6. 验证状态

真卡实测（Mars GPU 单卡，torch Mars 栈版本；数据文件 dual_*.npz + compare_runs.py）：

**严格 fp32 对拍（关闭 TF32）——13/14 通过**：

| 用例 | 内容 | max_abs | 结论 |
|---|---|---|---|
| subm_fp32 | SubMConv3d k3 前向 | 1.8e-07 | ✅ |
| subm_fp32.gfeat | dgrad | 2.1e-07 | ✅ |
| subm_fp32.gweight | wgrad | 7.6e-06 | ✅ |
| subm_fp16 | SubMConv3d k3 fp16 前向 | 3.8e-06 | ✅ |
| subm_1x1 | 1x1x1 matmul 路径 | 0 | ✅ |
| ds_k2s2 | SparseConv3d k2s2 前向 | 1.5e-07 | ✅ |
| ds_k2s2.gfeat / .gweight | 降采样 dgrad / wgrad | 1.8e-07 / 1.9e-06 | ✅ |
| ds_k3s2 | SparseConv3d k3s2p1 前向（通用降采样路径） | 1.2e-07 | ✅ |
| maxpool / maxpool.gfeat | SparseMaxPool3d 前向/反向 | 0 | ✅ |
| transposed | SparseConvTranspose3d（kernel map 转置复用） | 6.0e-08 | ✅ |
| to_dense | 稠密化前向 | 0 | ✅ |
| voxelize | 体素化 | — | ❌ 语义缺口（§7） |

**独立参考验证**：原生 implicit-GEMM 语义与稠密 conv3d 参考对拍（配对正确性
1.1e-16）；行为契约参考实现自身与稠密参考一致（TF32 开启时 5.7e-4）。

**TF32 开启对拍**：前向/反向全部通过（误差 ~1e-3 量级 = TF32 舍入）。

## 7. 已知限制/边界

- **voxelize/devoxelize 语义缺口**：`spvoxelize`/`spdevoxelize` 为公共 API 工具
  （wheel 内无内部调用方），其行为契约参考实现的精确语义（counts 参数解释、
  输出行序）经探针实验不可完全判定；本移植实现标准语义（按体素求和 / 角点加权
  散射，unique 坐标字典序行序），独立可用但与参考实现不逐位一致。诚实缺口。
- **无数值量化内核**：上游 2.1.0 版本线不含 INT8/FP8 卷积内核；`utils/quantize.py`
  为坐标体素量化（纯 numpy，可移植）。量化门控不适用。
- **性能非等价**：纯 PyTorch 原语实现无 tensor core 定制 kernel 优化，吞吐低于
  原生实现；功能/精度等价（fp32 严格路径 1e-7~1e-5）。
- **hashmap（非 on-the-fly）模式**：默认配置走 `hashmap_on_the_fly`（完整支持）；
  `hashmap` 模式的 `GPUHashTable.lookup_coords` 为尽力实现（无 padding 项约定）。
- **spconvcpu CPU 参考路径**：CSR indice pairs 语义按文档化约定实现（组内按 kernel
  槽位对齐、跳洞），未与参考实现逐位对拍（调试用途路径）。
- **2D 路径**（SubMConv2d/SparseConv2d）：与 3D 共享代码路径（ndim 参数化），
  未单独真卡对拍。
- **generative（生成式）卷积路径**：upsample stage1/stage2 尽力实现，未对拍。
- **ifsort/GatherScatter/FetchOnDemand 数据流**：默认 ImplicitGEMM 数据流完整支持；
  其余数据流的 mask/scan 工具函数为自洽尽力实现（默认配置不触发）。

## 8. 相关技能

- `mars-hpcc-offline-build` —— 离线真机构建/验证方法论（§7.2 取证四件套）
- `mars-hpcc-github` —— 仓库命名/README/AGENTS/发布规范
- `mars-hpcc-dev-frameworks` —— hcPyTorch torch.cuda 映射与兼容边界背景