# PORT-HISTORY — 版本移植记录

表格化逐版本记录。转支持记录见文末（§5A 机制）。

## 移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-20 | traveller59/spconv 2.1.0 | 3.10.2.6 | 纯 PyTorch 原语后端重写 `spconv/backend.py`（pccm/cumm 直接构建否决）；Python API 层零改动；setup.py 版本段适配 | —（功能等价优先，性能非等价如实记录） | 严格 fp32 双轨对拍 13/14（voxelize 语义缺口）；TF32 开启对拍全过 | main + 2.1.0（孤儿单提交 2fd8892，tag v2.1.0） |
| 2026-12-25 | 同上 | 3.10.2.6 | CPU 参考路径（spconvcpu）CSR 编码修复：`getIndicePairs` 条目编码 `(row<<20)\|kernel_slot`（修复 kernel slot 对齐 + submanifold 分支 + batch 列 + 转置映射）；`indiceConvBackward` 权重梯度 reshape 回调用方布局；`kernel_hash` spatial-offsets 契约（batch 列保留） | — | 功能测试闭环：`mars/tests/run_all.sh` 全轨道（CPU 参考 vs 稠密 fp64 + 厂商 oracle；GPU oracle 对拍；GPU 稠密参考；API 面 22 组）；分支等价证据见 AGENTS.md | main + 2.1.0（增量提交） |

## 转支持记录（§5A）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| 2D 路径（SubMConv2d/SparseConv2d/SparseInverseConv2d/SparseConvTranspose2d） | 2026-12-20/2.1.0（初判：与 3D 共享代码路径，未单独真卡对拍） | 2026-12-25/2.1.0 | 初判保守（ndim 参数化共享路径，缺独立对拍）；非能力缺口 | `mars/tests/test_dense_ref.py` 增 subm2d/ds2d 稠密 conv2d 参考对拍；`gpu_cases.py` 增 2D oracle 用例（厂商对拍）；API 面 2D 模块逐函数验证 | 真卡对拍通过（见 AGENTS.md §6 与 `mars/reports/ops-coverage.md` 转支持节） | 本次增量提交 |

## 反哺去向（技能沉淀追溯）

| 日期 | 类别 | 目标 | 内容摘要 |
|---|---|---|---|
| 2026-12-25 | ① 项目技能 | `mars-hpcc-spconv` | 功能测试闭环口径（run_all.sh 五轨道）、CPU 参考路径 CSR 编码契约、双权重布局陷阱、厂商 Python 层 transposed 缺陷定界、2D 路径转支持 |
| 2026-12-25 | ② 平台技能候选 | `mars-hpcc-offline-build` 待验证节 | native→纯 PyTorch 后端移植的契约取证方法（oracle 对拍 + 权重布局分路径核实）——跨项目复现计数 +1 |
| 2026-12-24 | ③ 总规范建议 | `mars-hpcc-github` | runner 相对路径自检门禁（`$HERE/..` 层级教训）——已在 §5A 固化，此处仅记录建议来源 |

技能稿：`/home/yuanmingzhuo/dsh-space/spconv-mars-work/skill-update-SKILL.md`
（双写由 lead 执行）。