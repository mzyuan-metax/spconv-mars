# PORT-DIFF — 相对上游的差异清单

人可读的移植差异清单（便于复盘与向上游回馈）。上游基线：traveller59/spconv
2.1.0（Apache 2.0）。

## 0. 路线结论：pccm/cumm 直接构建否决（重要）

上游 2.1.0 的 GPU 内核由 **pccm（Python C++ Meta-programming）代码生成 +
cumm 通用 matmul 模板** 在编译期生成 CUDA 内核（`setup.py` 触发 pccm 生成
`.cu` → nvcc 编译 native 扩展）。在 Mars HTHPCC 目标栈上该路线**不可行**：

- pccm 生成的内核模板依赖 NVIDIA 专有构造（warp 级 PTX inline asm、
  `__shfl_sync` 32-lane 语义、CUTLASS 风格 MMA 原语、cuBLAS/cuDNN 调用面）；
- 目标栈工具链（htcc/cu-bridge）仅做 flag 级翻译，无 PTX 指令级翻译，
  32-lane warp 语义与 64-lane 硬件模型不匹配；
- 生成链依赖在线 PyPI 依赖与 nvcc 工具面，air-gapped 环境不可得。

**结论：直接构建路线否决。** 替代形态 = **纯 PyTorch 原语后端**：
`spconv/backend.py` 以 torch 原语（index_add_/searchsorted/argsort/matmul/
einsum/unique）实现全部算子语义，Python API 层零改动。行为契约通过
厂商参照 wheel 取证 + oracle 对拍确定（见 `mars-hpcc-spconv` 技能与
`AGENTS.md` §2）。

## 1. 文件级差异

| 文件 | 差异 | 说明 |
|---|---|---|
| `spconv/backend.py` | **全新实现**（上游为 pccm 生成的 native 扩展绑定层） | 纯 PyTorch 原语后端：kmap 构建（subm/downsample/upsample hashmap + on-the-fly）、implicit-GEMM 前向/反向、maxpool、体素化/反体素化、稠密化、哈希工具、CPU 参考路径（CSR indice pairs）。唯一被替换的文件 |
| `spconv/pytorch/**` | 无差异 | Python API 层与行为契约逐文件对齐（与厂商参照 wheel 逐文件 diff 验证，仅 backend 不同） |
| `spconv/spconvcpu/**` | 无差异 | CPU 参考路径 Python 层原样（含厂商层的 transposed 缺陷，见 KNOWN-ISSUES） |
| `spconv/utils/**` | 无差异 | 工具层原样 |
| `setup.py` | 版本段适配 | wheel 本地版本段 = mars 版本标识（`spconv2.1.0-hpcc3.10.2.6`，PEP 440 local segment）；移除 pccm/CUDA 构建参数（无编译扩展）；install_requires 保留上游清单 |
| `README.md` | 移植说明重写 | 上游 README 备份于 `mars/README.orig.md` |
| `AGENTS.md` | 新增 | 工作区规范要求的 agent 文档 |
| `mars/**` | 新增 | 测试/基准/文档/脚本（见 `mars/README.md`） |
| `test/`（上游测试） | 未纳入 | 上游测试依赖 native 构建产物；功能验证改以 `mars/tests/` 双轨对拍承载 |

## 2. backend.py 内部要点（取证确定的行为契约）

1. **权重展开序奇偶分支**：模块层对奇数 kernel volume 用 kd 最快列序、
   偶数用 kw 最快列序（`permute+reshape` 决定）；kmap 列序与之配对
   （配对正确时与稠密参考误差 ~1e-16）。
2. **`convert_transposed_out_in_map` 是 in-place 契约**：上层预分配
   `[num_rows, K]` 全 -1 张量传入填充。
3. **`GPUHashTable` 双构造模式**：`(keys, vals)` 与 `(capacity:int)` 两种
   调用并存；本实现为排序+searchsorted 后端（insert 即全量重建，确定性）。
4. **`to_dense` spatial_range 维度约定**：4 列 coords 配 4 维 spatial_range
   （含 batch 维）。
5. **stage1/stage2 kmap 参数缺口**：stage2 签名不含 stride/padding，以
   stage1 第二返回值 `[stride, padding]` 小张量传递。
6. **64-bit 空间哈希**：FNV-1a 风格混列哈希（纯值函数，负坐标安全）；
   哈希值为自有实现，不与参照后端逐位一致（契约是行为一致，非哈希位一致）。
   `kernel_hash` 契约：spatial offsets 窄于 coords 时保留 batch 列、
   空间偏移相加（oracle 探针验证；零偏移下 kernel_hash == 基础 hash）。
7. **GPU 模块权重布局 `[Co, Kd, Kh, Kw, Ci]`（LEGACY_V1 layout mode）**，
   CPU 参考路径权重布局 `[Kd, Kh, Kw, Ci, Co]`——两套布局不可混用。
8. **CPU 参考路径（spconvcpu）CSR 编码**：`getIndicePairs` 返回
   `(row << 20) | kernel_slot` 编码条目（组内按 slot 排序），
   `indiceConv/indiceConvBackward/indiceMaxPool*` 对称解码；
   `indiceConvBackward` 返回的权重梯度 reshape 回调用方布局（autograd 契约）。

## 3. 未纳入/裁剪项

- pccm/cumm 代码生成链（`csrc/`、pccm 依赖）：整体不纳入。
- 上游 CI/治理文件：按发布规范移除。
- INT8/FP8 量化内核：上游 2.1.0 版本线本就不含；`utils/quantize.py`
  为坐标体素量化（纯 numpy，原样保留）。