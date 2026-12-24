# mars/ 目录说明

本目录集中存放 spconv-mars 移植项目的全部新增文件（上游源码树保持原始结构，
移植新增内容一律入此目录）。

## 子目录与文件职责

| 路径 | 职责 |
|---|---|
| `README.md` | 本文件：目录总说明 |
| `QUICK_START.md` | 详细编译/验证/运行步骤（根 README 只留可复制代码块） |
| `ENV.md` | 离线真机环境快照（SDK/驱动/工具链/venv/依赖来源；无内网信息） |
| `PERF.md` | 性能基准与优化台账（对照口径、实测绝对值、优化空间评估） |
| `benchmarks/` | 性能基准脚本与原始结果数据 |
| `PROMPT.md` | 完整提示词（README「提示词」节的完整版与约束） |
| `docs/` | 项目文档：逐项清单、PORT-HISTORY、KNOWN-ISSUES、PORT-DIFF、UPSTREAM-TRACK |
| `reports/` | 五类覆盖率总结清单（ops/api 四态清单） |
| `samples/` | Demo 案例（一案例一文件夹：入口 + 数据 + 结果 + 案例 README） |
| `tests/` | 功能测试代码（可复现；`run_all.sh` 一键入口） |
| `scripts/` | 依赖安装等脚本（离线感知） |
| `requirements.txt` | Python 依赖精确版本（单一事实源） |
| `README.orig.md` | 上游 README 备份 |

## 与根目录 README / AGENTS.md 的分工

- **根 `README.md` / `README_CN.md`**：仓库门面——能力、入口命令、覆盖率结论；
- **`AGENTS.md`**：约束、条件、过程描述、实机踩坑、验证数据、审计记录；
- **本目录**：可复现的测试/基准/文档/脚本实体。

## 维护技能

本目录的维护遵循工作区技能（技能不随仓推送）：

- `mars-hpcc-github` —— 目录结构/README/AGENTS/发布规范总纲
- `mars-hpcc-offline-build` —— 离线真机编译与验证方法论
- `mars-hpcc-spconv` —— 本项目专属约定（移植形态、契约取证、双轨验证）
- `mars-hpcc-audit` —— 推送前红线审计门禁