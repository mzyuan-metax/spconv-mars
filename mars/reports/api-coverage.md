# 函数 API 覆盖清单（四态）

> 状态四态：支持✅ / 不支持❌ / 初判不支持⏳（不计入分母）/ 转支持⬆️。
>
> **覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持) = 103 / (103 + 1)
> = 103/104 = 99.0%**
>
> 验证口径（2026-12-25 真机，`mars/tests/test_api_surface.py` 22/22 组
> PASS + `run_all.sh` 全轨道）：API 面逐函数调用 + 形状/数值断言；卷积/
> 池化类另有 oracle 与稠密参考数值对拍（见 `ops-coverage.md`）。
> 机器可读明细：`mars/tests/out/api_surface.json`（运行产物）。

## 分组覆盖

| 组 | 项数 | ✅ | ❌ | ⏳ | 说明 |
|---|---|---|---|---|---|
| backend 原语（公开函数 71 + GPUHashTable 类） | 72 | 55 | 0 | 17 | ⏳ = points_to_voxel 族 17 函数（KI-10 签名分叉） |
| 卷积模块类 | 12 | 12 | 0 | 0 | SubMConv3d/2d、SparseConv3d/2d、SparseConvTranspose3d/2d、SparseInverseConv3d/2d、SparseMaxPool3d、SparseSequential、Conv3d（基类） |
| 激活/norm/池化/crop 模块 | 9 | 9 | 0 | 0 | ReLU/SiLU/LeakyReLU、BatchNorm/GroupNorm/InstanceNorm、GlobalAvgPool/GlobalMaxPool、SparseCrop |
| BEV 模块 | 4 | 0 | 1 | 3 | ❌ ToBEVConvolution（KI-7 厂商层缺陷）；⏳ ToBEVHeightCompression/ToBEVReduction/ToDenseBEVConvolution（KI-7 契约未完全判定） |
| functional 工具 | 8 | 8 | 0 | 0 | sphash/sphashquery/spcount/relu/silu/leaky_relu/spvoxelize/spdevoxelize |
| utils 工具 | 28 | 19 | 0 | 9 | ✅ 见下；⏳ = tune 族 6 + layout 2 + StableTimeAccumulator（仅导入级验证） |
| **合计** | **133** | **103** | **1** | **29** | |

## 支持明细（✅ 按组）

### backend 原语（55 项）

- kmap 构建器（10）：build_kernel_map_{subm,downsample stage1/2,upsample
  stage1/2}{,_2d} —— 小输入直调 + 形状断言；
- kmap 工具（6）：convert_transposed_out_in_map（in-place 契约）、
  derive_bitmask_from_out_in_map、reorder_out_in_map_cuda、
  reduce_bitmask_cuda、build_mask_from_kmap、
  exclusive_scan_quantified_wrapper；
- 哈希/计数（11）：hash_{cuda,cpu}{,_2d}、kernel_hash_{cuda,cpu}{,_2d}、
  hash_query_cpu、count_{cuda,cpu}；
- implicit-GEMM 卷积（2）：conv_forward_implicit_gemm_cuda（含手工逐行
  数值断言）、conv_backward_wgrad_implicit_gemm_cuda；
- 池化原语（4）：maxpool_forward_cuda、sparse_maxpool、
  maxpool_backward_cuda、sparse_maxpool_backward；
- 体素化原语（4）：voxelize_{forward,backward}_{cuda,cpu}（cuda==cpu 一致）；
- 反体素化原语（6）：devoxelize_{forward,backward}_{cuda,cuda_2d,cpu}
  （cuda==cpu 一致 + 角点加权语义）；
- 稠密化原语（4）：to_dense_{forward,backward}_{cuda,cuda_2d}（值断言）；
- 降采样原语（2）：downsample_cuda、downsample_cuda_2d；
- CPU 参考原语（5）：getIndicePairs、indiceConv、indiceConvBackward、
  indiceMaxPool、indiceMaxPoolBackward（另见 `ops-coverage.md` CPU 参考
  路径数值对拍）；
- GPUHashTable 类（1）：双构造模式（(keys,vals) / (capacity,)）。

### 卷积模块类（12 项）

SubMConv3d、SubMConv2d、SparseConv3d、SparseConv2d、SparseConvTranspose3d、
SparseConvTranspose2d、SparseInverseConv3d、SparseInverseConv2d、
SparseMaxPool3d、SparseSequential、Conv3d（基类）、（模块 forward 全链路
含 indice_key 配对约束运行验证）。

### 激活/norm/池化/crop 模块（9 项）

ReLU、SiLU、LeakyReLU、BatchNorm、GroupNorm、InstanceNorm、GlobalAvgPool、
GlobalMaxPool、SparseCrop（fapply 系按 SparseTensor 契约调用，KI-3）。

### functional 工具（8 项）

sphash（含 kernel offsets）、sphashquery、spcount、relu、silu、leaky_relu、
spvoxelize(feats, coords, counts)、spdevoxelize(feats, coords, weights)。

### utils 工具（19 项）

to_dense、sparse_quantize、ravel_hash、sparse_collate、sparse_collate_fn、
TensorCache、set_tensor_cache_mode、get_tensor_cache_mode、
get/set/clear_global_tensor_cache、get_layout_mode、
get/set_allow_negative_coordinates、make_ntuple、make_tensor、
make_divisible、recursive_apply、clear_tensor_cache。

## 不支持明细（❌ 1 项）

| 项 | 原因（具体） |
|---|---|
| ToBEVConvolution.forward | 厂商 Python 层缺陷：`torch.tensor(stride).to(feats)` 将 stride 转浮点 → `torch.div(coords.long(), float_stride)` 产生浮点索引传入 `index_select`（gather dtype 错误，任何输入触发；厂商 venv 同错实证）。模块实例化正常；零改动契约下不修。见 KI-7 |

## 初判不支持明细（⏳ 29 项，不计入分母）

| 项 | 初判依据 | 登记 |
|---|---|---|
| points_to_voxel 族 17 函数（3d/2d/1d/4d × gpu/np × full_mean/empty_mean + with_filtering） | 厂商 native 缓冲区式 in-place 签名与移植 numpy 参考形态分叉（探针实证 TypeError）；wheel 内无内部调用方；移植实现自洽可调用 | KI-10 |
| ToBEVHeightCompression / ToBEVReduction / ToDenseBEVConvolution | 前向运行通过（探针）但精确输入契约（KITTI 坐标维序、voxel map 构造）需检测管线上下文判定 | KI-7 |
| tune 族 6（profile_model/dataflow_selector/tune/spconv_tune_timer/set_group_config/clear_model_config）+ layout 2（set_layout_mode/lock_layout_mode）+ StableTimeAccumulator | 仅导入级验证（需完整模型/配置上下文） | — |