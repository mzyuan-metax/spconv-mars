# 算子覆盖清单（四态）

> 状态四态：支持✅（真卡/实测验证通过）/ 不支持❌（已确认能力缺口，原因具体）/
> 初判不支持⏳（初判待深挖，**不计入分母**）/ 转支持⬆️（原初判不支持，经深度
> 调研/适配后转为支持）。
>
> **覆盖率 = (支持 + 转支持) / (支持 + 转支持 + 不支持) = (12 + 4) / (12 + 4 + 1)
> = 16/17 = 94.1%**
>
> 验证口径（2026-12-25 真机，`mars/tests/run_all.sh` 全轨道复现）：
> - 厂商 oracle 对拍：同输入双 venv 跑，容差 2e-2（覆盖厂商 TF32 舍入）；
> - 独立稠密参考：torch conv3d/conv2d/conv_transpose/max_pool 于零填充稠密
>   体（fp64），严格 fp32 路径（TF32 关），容差 1e-4~1e-5；
> - CPU 参考路径：vs 厂商 oracle + vs 稠密 fp64 参考 + dgrad/wgrad 对 dense
>   autograd。
>
> 逐项数据见 `AGENTS.md` §6；缺陷定界见 `docs/KNOWN-ISSUES.md`。

## 支持清单（✅ 12 项）

| 算子 | 验证方式 / 结果 |
|---|---|
| SubMConv3d（fwd/dgrad/wgrad） | oracle：subm_fp32/gfeat/gweight、subm_1x1（0.0~6.4e-04）；稠密参考：fwd 1.9e-07 / dgrad 8.9e-08 / wgrad 8.1e-06 |
| SparseConv3d k2s2（fwd/dgrad/wgrad） | oracle：ds_k2s2（+gfeat/gweight）；稠密参考：~1.9e-07 / 1.5e-07 / 1.6e-06 |
| SparseConv3d k3s2p1（fwd/dgrad/wgrad） | oracle：ds_k3s2；稠密参考：~2.1e-07 / 1.2e-07 / 1.5e-06 |
| SparseConvTranspose3d（fwd） | oracle：transposed.out 5.8e-04；稠密 conv_transpose3d 参考：7.2e-08 + 输出坐标 scatter 集合 1000/1000 一致 |
| SparseInverseConv3d | 模块级运行验证；与 SparseConvTranspose3d 共享 hpccconv 转置 kernel-map 路径（该路径 oracle 通过）；CPU 逆卷积伴随后向稠密参考 1.2e-07 + 厂商 oracle 0.0 |
| SparseMaxPool3d（fwd/dgrad） | oracle：maxpool/gfeat 0.0；稠密参考：fwd/dgrad 精确 0.0 |
| 1x1x1 卷积（matmul 快路径） | oracle：subm_1x1 0.0 |
| to_dense（fwd） | oracle：to_dense 0.0；稠密参考 0.0；backward 原语 API 面验证 |
| 哈希工具面（sphash/sphashquery/spcount/kernel_hash 族） | 确定性、cuda==cpu、query 语义、零偏移 kernel_hash==基础 hash、kernel_hash spatial-offsets 契约（oracle 探针）；哈希值为自有 FNV-1a 实现（行为契约一致，非哈希位一致） |
| kmap 构建器面（10 函数：subm/downsample/upsample × 3D/2D × stage1/2） | API 面逐函数调用 + 卷积全路径使用验证 |
| downsample_cuda / downsample_cuda_2d 原语 | API 面逐函数调用 |
| CPU 参考路径（spconvcpu CSR：subm/ds k2s2/k3s2p1/maxpool/inverse，fwd+dgrad+wgrad） | 厂商 oracle 逐位一致（0.0）+ 稠密 fp64 参考 ~1e-7 + dgrad/wgrad 对 dense autograd ≤1.5e-05；k3s2p1 行序序无关比较（KI-9，语义等价） |

## 转支持清单（⬆️ 4 项）

| 算子 | 初判 | 转支持验证 |
|---|---|---|
| SubMConv2d | 2026-12-20/2.1.0：与 3D 共享 ndim 参数化路径，未单独真卡对拍（初判保守，非能力缺口） | 稠密 conv2d 参考：fwd 1.9e-07 / dgrad 6.1e-07 / wgrad ≤1e-4；厂商 oracle：subm2d.out 9.4e-04 PASS；API 面逐函数 |
| SparseConv2d k2s2 | 同上 | 稠密参考：ds2d/fwd 1.5e-07；厂商 oracle：ds2d.out 1.2e-03 PASS；API 面 |
| SparseConvTranspose2d | 同上 | 稠密 conv_transpose2d 参考：fwd 1.3e-07 + 输出坐标 scatter 集合 288/288 一致；API 面 |
| SparseInverseConv2d | 同上 | 模块级运行验证；与 SparseConvTranspose2d 共享转置路径（该路径已数值验证）；API 面 |

> 转支持记录表见 `docs/PORT-HISTORY.md`。

## 不支持清单（❌ 1 项）

| 项 | 原因（具体） |
|---|---|
| spconvcpu 模块级转置卷积（CPU 参考路径） | 厂商 Python 层缺陷：转置路径复用降采样缓存的 indice_pairs（指向原始 fine 行），而模块传入 mid（coarse）行特征 → 行索引越界；厂商参照 native 同路径亦崩溃（双 venv 实证同错）。零改动契约下不可修；转置语义已在 backend 原语层验证（getIndicePairs transpose + indiceConv vs 稠密 conv_transpose3d）。见 `docs/KNOWN-ISSUES.md` KI-2 |

## 初判不支持（⏳ 待深挖，不计入分母）

| 项 | 初判依据 | 登记 |
|---|---|---|
| voxelize（参照精确语义） | counts 参数解释/输出行序约定探针不可完全判定；标准语义（per-voxel sum）自洽已验证，与参照不逐位一致 | KI-1 |
| devoxelize（参照精确语义） | 同上（角点加权散射标准语义自洽已验证） | KI-1 |
| points_to_voxel 工具族（17 函数） | 厂商 native 为缓冲区式 in-place 签名，与本移植 numpy 参考形态分叉（探针实证）；wheel 内无内部调用方 | KI-10 |
| generative（生成式）卷积路径 | 尽力实现未对拍（检测管线默认不使用） | KI-8 |
| hashmap（非 on-the-fly）模式 | lookup 尽力实现（无 padding 项约定）；默认配置不触发 | KI-5 |
| 非默认数据流（ifsort/GatherScatter/FetchOnDemand） | mask/scan 工具函数自洽尽力实现；默认 ImplicitGEMM 完整支持 | KI-6 |