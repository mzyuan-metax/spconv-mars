# QUICK_START — spconv-mars

根目录 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；本文件给出完整
步骤、环境参数与排错。

## 0. 环境前提

- Mars HTHPCC 真机（air-gapped），Mars GPU 一张（测试用 GPU1，`CUDA_VISIBLE_DEVICES=1`）。
- Python 3.12 venv，基座为 Mars 栈 torch（`torch` 版本见 `ENV.md`）。
- 依赖安装：`mars/scripts/install_deps.sh`（离线感知；wheelhouse 本地安装）。

本项目**无编译扩展**（纯 PyTorch 原语后端），不需要 cu-bridge/htcc 工具链参与
运行；构建环节仅为纯 Python wheel 打包。

## 1. 编译（纯 Python wheel）

```bash
cd spconv-mars
python setup.py bdist_wheel
# 产物: dist/spconv-<upstream>+spconv<upstream>-hpcc<SDK>-py3-none-any.whl
pip install --no-deps --no-build-isolation --force-reinstall dist/spconv-*.whl
```

说明：

- wheel 本地版本段（PEP 440 local segment）= mars 版本标识
  `spconv2.1.0-hpcc3.10.2.6`（见 `AGENTS.md` §1）；
- `--no-deps`：运行依赖由 `mars/requirements.txt` 单独管理；
- `--no-build-isolation`：离线机无 PyPI，构建依赖（setuptools/wheel）需在 venv 内。

## 2. 验证（功能测试一键入口）

```bash
cd mars/tests
bash run_all.sh
```

- 自动持有 GPU 锁（`flock -w 7200 /home/test/.gpu-test.lock`）并固定
  `CUDA_VISIBLE_DEVICES=1`；
- 五个轨道：CPU 参考路径（vs 稠密 fp64 参考 + vs 厂商 oracle）、
  GPU oracle 对拍（厂商 venv vs 本移植 venv）、GPU 稠密参考对拍、
  API 面逐函数验证；
- 产物落 `mars/tests/out/`（npz + 日志 + api_surface.json）；
- 无厂商 venv 时 oracle 轨道自动跳过（稠密参考轨道仍全量执行）；
- 测试本仓源码树（`PYTHONPATH=<repo>`）；如需验证已安装 wheel：
  `USE_INSTALLED=1 bash run_all.sh`；
- 退出码：0 = 全部硬门禁通过；4 = 仓库结构自检失败（runner 位置不对）。

各测试脚本可单独运行（用法见 `mars/tests/README.md` 与脚本 docstring）。

## 3. 运行（Demo）

SECOND 风格稀疏 3D 检测 backbone demo（体素化 → 子流形卷积栈 → 降采样 →
BEV 池化 → 检测头热力图）：

```bash
cd mars/samples/second_bev_demo
CUDA_VISIBLE_DEVICES=1 python second_bev_demo.py
# 输出: result.npz（BEV 热力图 + 坐标 + 摘要统计）
```

## 4. 排错

| 现象 | 处置 |
|---|---|
| `htkwCreateQueueBlock ioctl ... timeout` | GPU 卡被外部负载占用；`ht-smi` 查看 Process 段，等卡空闲再跑（runner 的 flock 已排队） |
| `import spconv` 即报 CUDA 错误 | spconv 导入时初始化 CUDA（`backends.init()`）；确认 `CUDA_VISIBLE_DEVICES` 指向空闲卡 |
| 测试报 `invalid indice_key` | 转置/逆卷积必须与对应降采样卷积共享 `indice_key`，且输入为该降采样的输出张量 |
| norm/crop 模块报 `no attribute 'stride'` | 厂商 Python 层约定：需先设置张量 `.stride`（见 `docs/KNOWN-ISSUES.md`） |
| 严格 fp32 对拍误差偏大 | 确认 `spconv.backends.allow_tf32 = False`（或 `NO_TF32=1`）；TF32 开启时误差 ~1e-3 属正常舍入 |