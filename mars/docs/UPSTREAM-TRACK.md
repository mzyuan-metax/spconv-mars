# UPSTREAM-TRACK — 上游同步追踪

记录官方上游 main / tag 的新版本追踪（§6A.17）。

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-20 | traveller59/spconv 2.1.0（基线导入） | 初始移植基线；pccm/cumm 构建否决 → 纯 PyTorch 原语后端 | 双轨对拍建立（稠密参考 + 厂商 oracle） | main + 2.1.0 |
| 2026-12-25 | 无新版本同步 | 功能测试闭环迭代（backend.py CPU 参考路径修复 + mars/tests/） | run_all.sh 全轨道复现 | main + 2.1.0 |

## 追踪口径

- 上游仓库：https://github.com/traveller59/spconv （Apache 2.0）
- 当前基线：2.1.0（上游最新 release 线）；main 分支与 2.1.0 版本分支树等价
  （证据见 AGENTS.md「分支等价证据」）。
- 上游 main 若有新提交：按 §1A 同步到 main 基线（孤儿单提交重导入），
  优化提交重放；版本分支不自动移植（需用户指定目标 tag）。
- 同步时必查：Python API 层是否变化（行为契约漂移）→ 变化则重新取证
  oracle 对拍；backend.py 契约面（权重展开序/kmap 约定）是否受影响。