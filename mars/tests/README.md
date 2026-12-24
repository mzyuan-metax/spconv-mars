# mars/tests/ — 功能测试套件

一键入口：`bash run_all.sh`（详细见 `mars/QUICK_START.md` §2）。

## 轨道与脚本

| 脚本 | 轨道 | 说明 |
|---|---|---|
| `run_all.sh` | 全部 | 一键入口；GPU 锁 + `CUDA_VISIBLE_DEVICES=1`；退出码 0=全过 / 4=结构自检失败 / 1=测试失败 |
| `cpu_cases.py` | CPU | CSR 参考路径用例运行器（双 venv 通用；`OUT_TAG` 区分；`SKIP_CASES` 隔离用例） |
| `cpu_verify.py` | CPU | CPU 参考路径验证：vs 稠密 fp64 参考（恒跑）+ vs 厂商 oracle npz（`--vendor`）；含 dgrad/wgrad 对 dense autograd |
| `gpu_cases.py` | GPU | GPU 用例运行器（双 venv 通用；`OUT_TAG`/`NO_TF32`） |
| `compare_runs.py` | GPU | 厂商 oracle npz vs 移植 npz 对拍（voxelize 为已文档化语义缺口，报告不门禁） |
| `test_dense_ref.py` | GPU | GPU 用例 vs 独立稠密 torch 参考（严格 fp32；含 2D 路径与体素化语义） |
| `test_api_surface.py` | GPU | API 面逐函数验证（backend 原语 + Python 模块 + functional + utils + 张量 API） |
| `common.py` | — | 共享工具（确定性坐标生成、稠密参考、权重布局转换、对拍比较器） |

## 产物

`out/` 目录：`cpu_{port,vendor}.npz`、`gpu_{port,vendor}.npz`、
`api_surface.json`、各轨道日志。

## 判读

- 每轨道打印逐项 `[OK]/[FAIL]` 与 SUMMARY；`run_all.sh` 汇总
  `RUN_ALL SUMMARY: PASS/FAIL`。
- 容差口径：稠密 fp64 参考 1e-4（fp32 累加差）；厂商 oracle 2e-2
  （厂商侧 TF32 kernel 舍入）；maxpool/to_dense 精确 0。
- 严格 fp32 口径：`NO_TF32=1`（测试脚本内部亦设
  `spconv.backends.allow_tf32=False`）。

## 已知不门禁项（如实报告）

- `voxelize.out` 厂商对拍：语义契约缺口（`docs/KNOWN-ISSUES.md` KI-1），
  报告但不门禁；标准语义自洽性由 `test_dense_ref.py` 验证。
- BEV 模块前向探针：厂商层缺陷/契约未判定（KI-7），实例化门禁 +
  前向仅报告。