# KNOWN-ISSUES — 已知问题与规避

集中记录「现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态」。
与"不支持项"（能力缺口，见 `mars/reports/`）分开记录。

## KI-1 voxelize/devoxelize 语义契约缺口（初判不支持 ⏳ 待深挖）

- **现象**：`spvoxelize`/`spdevoxelize` 的参照实现精确语义（counts 参数
  解释、输出行序约定）经探针实验不可完全判定；本移植实现标准语义
  （按体素求和 / 角点加权散射，unique 坐标字典序行序）。
- **根因**：参照 wheel 的 native 实现未开源，行为契约探针无法完全判定
  边界约定。
- **规避**：标准语义独立可用（`mars/tests/test_dense_ref.py` 的
  voxelize/devoxelize 用例验证自洽性）；与参照实现不逐位一致。
- **影响版本**：2.1.0 线全部。
- **是否上游缺陷**：否（上游语义即如此，契约判定问题）。
- **状态**：待深挖（登记于 `mars/reports/ops-coverage.md` 初判不支持节）。

## KI-2 模块级 CPU 转置卷积路径缺陷（厂商 Python 层，不支持 ❌）

- **现象**：`spconv.spconvcpu` 模块级 `SparseConvTranspose3d`（transposed
  路径）报 `IndexError: index N is out of bounds`；厂商参照后端的同路径
  亦崩溃（native segfault/异常）。
- **根因**：厂商 Python 层（与上游逐文件一致）的 transposed 路径复用
  降采样缓存的 indice_pairs——该 pairs 指向**原始 fine 行**，而模块传入
  的 features 是 **mid（coarse）行**，行索引越界。属 Python 层设计缺陷，
  后端无法在不改动 Python 层的前提下修复（零改动契约）。
- **规避**：转置语义在 backend 原语层验证与使用：
  `getIndicePairs(transpose=1)` + `indiceConv`（dense conv_transpose3d
  参考对拍通过，见 `mars/tests/cpu_verify.py` verify_transposed）。
  GPU 路径的转置卷积（`SparseConvTranspose3d` pytorch 模块）不受影响
  （oracle 对拍通过）。
- **影响版本**：2.1.0 线全部（CPU 参考路径）。
- **是否上游缺陷**：是（厂商 Python 层缺陷；上游/厂商同码）。
- **状态**：已定界（后端原语层可用；模块层如实复现缺陷行为）。

## KI-3 fapply 系模块（激活/norm/crop）消费 SparseTensor，非 SparseConvTensor

- **现象**：`ReLU/SiLU/LeakyReLU/BatchNorm/GroupNorm/InstanceNorm/
  SparseCrop/sparse_collate` 作用于 `SparseConvTensor` 报
  `AttributeError: 'SparseConvTensor' object has no attribute 'stride'`。
- **根因**：厂商 Python 层这些模块经 `fapply` 读取 `input.stride` /
  `input.spatial_range`，其契约输入是 `spconv.tensor.SparseTensor`；而
  `SparseConvTensor.__init__` 中 `self.stride = ...` 被注释掉
  （`# self.stride = make_ntuple(...)`），两类型不互通。
- **规避**：使用契约输入类型 `SparseTensor(features=..., indices=...,
  stride=..., spatial_range=...)`（检测管线中由 BEV/voxel map 构造）。
  纯特征变换可直接用 torch 原生激活函数作用于 `.features`。
- **影响版本**：2.1.0 线全部。
- **是否上游缺陷**：是（厂商层类型契约；零改动契约下不修）。
- **状态**：已规避（测试按契约类型调用；文档化）。

## KI-4 逆卷积模块断言要求 coarse 行数 == kernel volume

- **现象**：`spconv.spconvcpu` 模块级 `SparseInverseConv3d` 断言
  `indice_pair_num.shape[0] == prod(kernel_size)`，多 batch 或粗体素数
  不等于 kernel volume 时触发。
- **根因**：厂商 Python 层断言（与上游一致），契约上逆卷积仅支持
  coarse 行数恰为 k^d 的场景。
- **规避**：测试用例按契约设计（单 batch、粗体素填满）；GPU 路径逆卷积
  不受此断言约束。
- **影响版本**：2.1.0 线全部（CPU 参考路径）。
- **是否上游缺陷**：是（厂商层断言；零改动契约下不修）。
- **状态**：已规避。

## KI-5 hashmap（非 on-the-fly）模式 lookup 为尽力实现

- **现象**：默认配置走 `hashmap_on_the_fly`（完整支持）；显式 `hashmap`
  模式的 `GPUHashTable.lookup_coords` 为自洽实现（无 padding 项约定）。
- **根因**：参照实现的 padding 项约定未完全取证；默认路径不触发。
- **规避**：使用默认 `hashmap_on_the_fly` 配置。
- **影响版本**：2.1.0 线全部。
- **是否上游缺陷**：否（实现深度差异）。
- **状态**：待深挖（默认配置不受影响）。

## KI-6 ifsort/GatherScatter/FetchOnDemand 数据流为自洽尽力实现

- **现象**：默认 ImplicitGEMM 数据流完整支持；其余数据流的 mask/scan
  工具函数（`derive_bitmask_from_out_in_map`/`build_mask_from_kmap`/
  `exclusive_scan_quantified_wrapper`）为自洽实现，未与参照逐位对拍。
- **根因**：默认配置不触发其余数据流；参照实现行为未取证。
- **规避**：使用默认 ImplicitGEMM 数据流。
- **影响版本**：2.1.0 线全部。
- **是否上游缺陷**：否。
- **状态**：待深挖（默认配置不受影响）。

## KI-7 BEV 模块前向路径厂商层缺陷/契约未完全判定（初判不支持 ⏳）

- **现象**：`ToBEVConvolution.forward` 报
  `RuntimeError: gather(): Expected dtype int32/int64 for index`——
  **厂商参照 venv 同样报错**（实证一致）。`ToBEVHeightCompression` /
  `ToDenseBEVConvolution` 在探针输入下亦报错（设备/索引契约）。
- **根因**：`ToBEVConvolution.forward` 中 `torch.tensor(stride).to(feats)`
  将 stride 转为浮点，`torch.div(coords.long(), float_stride)` 产生浮点
  索引传入 `index_select` —— 厂商 Python 层固有缺陷（任何输入都触发）。
  其余 BEV 模块的精确输入契约（KITTI 坐标维序、voxel map 构造）需
  mmdet3d 检测管线上下文才能完全判定。
- **规避**：检测管线的 BEV 压缩用 `SparseMaxPool3d`（已验证）或
  `ToBEVHeightCompression`（按 mmdet3d 契约构造输入后复验）。
- **影响版本**：2.1.0 线全部。
- **是否上游缺陷**：是（厂商 Python 层；零改动契约下不修）。
- **状态**：初判不支持（待深挖：需检测管线上下文判定其余模块契约）。
  登记于 `mars/reports/api-coverage.md`。

## KI-8 generative（生成式）卷积路径未对拍

- **现象**：upsample stage1/stage2 的 generative 路径为尽力实现，未对拍。
- **根因**：检测管线默认不使用 generative 模式。
- **规避**：不使用 generative 模式（检测管线用标准转置/逆卷积）。
- **影响版本**：2.1.0 线全部。
- **是否上游缺陷**：否。
- **状态**：待深挖。

## KI-9 厂商 CPU 参考路径 k3s2p1 行序与移植不同（已定界，非缺口）

- **现象**：CPU 参考路径 `SparseConv3d k3s2p1`（降采样）用例中，移植与
  厂商参照的 outids **坐标集合完全一致但行序不同**（移植为字典序，厂商
  为其内部序）；逐元素比较会误报，坐标 join 后数值一致（~1e-7）。
- **根因**：厂商 native CPU 路径的输出行序约定与移植实现不同；两者语义
  等价（移植另与稠密 fp64 参考对拍通过，GPU 路径与厂商 oracle 对拍通过）。
- **规避**：测试以坐标 join / 集合比较对拍（`mars/tests/cpu_verify.py`
  ds3 分支）；消费方不应依赖 CPU 参考路径的行序。
- **影响版本**：2.1.0 线全部（仅 CPU 参考路径）。
- **是否上游缺陷**：否（行序约定差异，语义等价）。
- **状态**：已定界（测试按序无关比较；不门禁行序）。

## KI-10 points_to_voxel 工具族签名契约与厂商 native 不一致（初判不支持 ⏳）

- **现象**：厂商参照 native `points_to_voxel_3d_gpu` 的签名为缓冲区式
  in-place 内核 `(points, voxels, voxel_point_mask, coors,
  num_points_per_voxel, coor_to_voxelidx, voxel_size, ...)`（numpy/torch
  自然形状均拒收，TypeError 实证）；本移植实现为 numpy 参考形态
  `(points, voxel_size, coors_range, max_points, max_voxels,
  return_indices)`（points 列数 = 3*ndim，coors_range = 6*ndim 项）。
- **根因**：签名契约分叉未对齐；该工具族在 wheel 内**无内部调用方**
  （检测管线的点→体素路径经 `spvoxelize`/backend voxelize 原语），
  属公共 API 面的边缘工具。
- **规避**：点→体素使用 `spvoxelize`（per-voxel sum）/ backend
  `voxelize_forward_cuda`；points_to_voxel 族作为独立 numpy 参考工具
  使用（本移植契约，自洽可调用，API 面测试覆盖）。
- **影响版本**：2.1.0 线全部。
- **是否上游缺陷**：否（契约分叉；对齐需按厂商缓冲区签名重写，收益低）。
- **状态**：初判不支持（待深挖；登记于 `mars/reports/api-coverage.md`）。

## 反哺去向（§0.10 追溯）

| 经验 | 类别 | 目标技能 | 日期 |
|---|---|---|---|
| pccm/cumm 代码生成与目标栈不兼容 → 纯 PyTorch 原语后端路线 | ① 项目技能 | `mars-hpcc-spconv` | 2026-12-25 |
| 厂商 Python 层 transposed CPU 路径缺陷定界法（pairs 指向源行 vs features 为 mid 行） | ① 项目技能 | `mars-hpcc-spconv` | 2026-12-25 |
| 双权重布局陷阱（GPU 模块 [Co,K..,Ci] vs CPU 参考 [K..,Ci,Co]）——契约取证需分路径 | ② 平台技能候选（跨项目：凡 native→纯 PyTorch 后端移植均适用） | `mars-hpcc-offline-build` 待验证节 | 2026-12-25 |
| runner 相对路径自检门禁（`$HERE/../..` 层级教训） | ③ 总规范建议（已在 `mars-hpcc-github` §5A 固化） | `mars-hpcc-github` | 2026-12-24 |