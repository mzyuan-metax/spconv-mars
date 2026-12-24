# PERF — 性能基准与优化台账

> 基线口径（§6A.15）：第一参照 = Mars SDK 自带算子库在同等 shape/dtype/精度/
> 卡数下的实测。稀疏卷积在 SDK 算子库中**无直接同口径对照项**（SDK 提供稠密
> conv，不提供 sparse conv）——以**同栈稠密卷积路径**（torch conv3d →
> hcDNN 后端）在等价稠密 shape 上的实测作为参照点，同时记录移植实现的绝对值
> 与测试条件。基线不是上限：优化空间评估见下文。

## 测试条件

| 项 | 值 |
|---|---|
| 日期 | 2026-12-25 |
| 硬件 | Mars GPU 单卡（CUDA_VISIBLE_DEVICES=1） |
| 软件 | Mars 栈 torch（严格 fp32，TF32 关） |
| 脚本 | `mars/benchmarks/bench_conv.py`（50 次迭代取均值，warmup 后计时） |
| 原始数据 | `mars/benchmarks/bench_results.json` |

## 实测结果（2026-12-25）

输入规模：60000 体素（grid 64³，batch 2），C_in=32 → C_out=64。

| 用例 | 延迟 | 吞吐 | 说明 |
|---|---|---|---|
| SubMConv3d k3 前向（60000 体素） | 5.235 ms | 1267.51 GFLOP/s | 移植实现（implicit-GEMM gather + matmul） |
| SparseConv3d k2s2 前向（28522 输出体素） | 0.813 ms | 1149.67 GFLOP/s | 降采样路径 |
| SparseMaxPool3d k2s2 前向 | 1.007 ms | — | 池化路径 |
| **稠密 conv3d k3 参照**（全 64³ 网格 × batch 2 = 524288 体素） | 1.280 ms | **45281.10 GFLOP/s** | **SDK 稠密卷积路径（hcDNN 后端）同栈参照** |

## 分析与优化空间评估

1. **量级对比**：SDK 稠密路径 ~45 TFLOP/s（tensor core 级）；移植稀疏路径
   ~1.2 TFLOP/s。单视素成本差 ~35×（稠密 1.28ms/524288 视素 vs 稀疏
   5.2ms/60000 视素）。差距来源：
   - implicit-GEMM 的 `[N_out, K, C_in]` gather 物化（访存放大 K 倍）；
   - 纯 torch 原语 host dispatch（无 kernel 融合）；
   - 无 tensor core 定制 kernel（pccm/cumm 原生路线已否决——见
     `docs/PORT-DIFF.md` §0）。
2. **基线不是上限——可优化空间**（纯 PyTorch 约束内）：
   - 分块 gather-GEMM（chunk 化降低峰值显存与 cache 压力）；
   - fp16 路径（`allow_fp16`）在检测推理场景的吞吐收益（精度契约允许时）；
   - kmap 构建缓存复用（`indice_key` 配对路径已支持；推理重复前向可受益）；
   - 超出纯 PyTorch 约束的空间（htcore MMA 定制 kernel、warp64 归约）需要
     原生内核路线——当前形态下不可达，如实记录为形态限制。
3. **结论**：功能/精度等价优先（fp32 严格路径 1e-7~1e-5）；当前吞吐为
   纯原语形态的合理绝对值。后续若引入原生 kernel 路线（需重新评估与目标
   栈编译链的兼容性），按 §6A.15 重测并登记本台账。

## 平台特性性能优化台账

| 优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应技能/提交 |
|---|---|---|---|---|---|---|
| （本轮无——功能等价优先；候选项见上节） | — | — | — | — | — | — |

## Demo 管线运行参考

`mars/samples/second_bev_demo/`（60k 合成点云，512³ 体素化 → 子流形卷积栈
→ 3 级降采样 → BEV 池化 → 检测头）在 Mars GPU 单卡端到端跑通（真机运行
输出见案例 `result.npz`）。该 demo 验证算子链路可用性，非性能基准。