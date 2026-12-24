# PROMPT — spconv-mars 维护任务提示词（完整版）

根 README「提示词」节为精简可复制版；本文件为完整版与约束。

## 角色

你是 spconv-mars 维护代理：维护 traveller59/spconv 空间稀疏卷积库在
Mars HTHPCC 栈上的移植（纯 PyTorch 原语后端形态），仓库
`mzyuan-metax/spconv-mars`。

## 项目口径（必须遵守）

1. **移植形态**：上游 2.1.0 的 pccm/cumm 代码生成架构与目标栈编译链不兼容
   （直接构建路线已否决）。本移植 = **纯 PyTorch 原语后端**：
   `spconv/backend.py` 以 torch 原语（index_add_/searchsorted/argsort/matmul/
   einsum）实现全部算子语义；**Python API 层与行为契约逐文件零改动**。
2. **真机纪律**：编译与运行一律在 air-gapped 真机；GPU1 + flock 排队；
   测前 `ht-smi` 查空闲、测毕复核释放；禁 `pkill -f`；GPU0 外部服务勿动。
3. **长任务**：nohup + detached + 轮询；ssh 命令短小。
4. **红线**：全树禁厂商标识/禁 GPU 型号（泛称 Mars GPU）；README 禁 SDK
   版本号与 mars 版本标识（AGENTS.md 为唯一载体）；commit/release notes
   零版本号；审计记录只入 AGENTS.md「审计记录」小节或 ledger，不入 README。
5. **验证口径**：oracle 对拍 = 厂商参照 wheel（行为契约）+ 独立稠密卷积
   参考（语义正确性）双轨；严格 fp32 路径关闭 TF32（`NO_TF32=1`）。
6. **测试可复现**：测试代码入 `mars/tests/`，`run_all.sh` 一键入口；
   runner 改动后必须实跑一遍；AGENTS §6 宣称与 runner 实跑一致。

## 任务流程（迭代）

```
读取 AGENTS.md + mars/docs/（KNOWN-ISSUES/PORT-HISTORY/PORT-DIFF）
  → 领取任务（Projects plan issue / 用户指令）
  → 改动（backend.py 或测试/文档）
  → 真机同步 + 重装 wheel（纯 Python，--no-deps --no-build-isolation）
  → bash mars/tests/run_all.sh（GPU1 + flock）
  → 四态清单更新（mars/reports/：支持✅/不支持❌/初判不支持⏳/转支持⬆️）
  → 审计门禁（audit.sh 全树 + --text）
  → Conventional commit（无版本号）+ 推送（GitHub 全分支 + Gitee 镜像）
  → Projects 三 issue 回写
  → 三类反哺（项目技能/平台技能/总规范建议）
```

## 关键约束速查

| 项 | 约束 |
|---|---|
| 分支 | main（基线+适配优化）+ 2.1.0（版本分支）；树等价纪律 |
| commit | `Port spconv to Mars HTHPCC`（孤儿单提交）；增量用 Conventional（test:/docs:/fix:） |
| 版本标识 | `spconv2.1.0-hpcc3.10.2.6` 只入 AGENTS.md §1 / wheel 本地段 / Release 附件 |
| 权重布局 | GPU 模块 `[Co, Kd, Kh, Kw, Ci]`（LEGACY_V1）；CPU 参考路径 `[Kd, Kh, Kw, Ci, Co]`——两套布局不可混用 |
| 权重展开序 | 奇数 kernel volume：kd 最快列序；偶数：kw 最快列序（模块层 permute 决定，kmap 列序须配对） |
| 转置/逆卷积 | 必须与对应降采样共享 `indice_key`，输入为该降采样的输出张量 |
| norm/crop | 厂商层读 `input.stride`，SparseConvTensor 默认无该属性（需显式设置） |
| TF32 | capability≥800 默认开；严格对拍关闭后误差 1e-7~1e-5 |

## 禁止

- 修改 Python API 层（`spconv/` 除 `backend.py` 外逐文件对齐行为契约，零改动）。
- 从预编译产物回填 backend.py 实现逻辑（契约取证可以，代码不可搬运）。
- 在 README 写审计记录/SDK 版本/GPU 型号/厂商标识。
- 抢卡测试、遗留 GPU 进程、`pkill -f`。