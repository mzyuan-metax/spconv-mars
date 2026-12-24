# ENV — 离线真机环境快照

spconv-mars 功能验证所用的 air-gapped 真机环境口径。本文件只记环境事实；
约束与踩坑见 `AGENTS.md`。**不含内网 IP / 凭据 / SSH 信息。**

## 硬件与驱动

| 项 | 值 |
|---|---|
| GPU | Mars GPU（单卡测试；`CUDA_VISIBLE_DEVICES=1`） |
| 显存 | 64 GB HBM2e 级 |
| 主机 | 128 核 / 2 TB 内存 |
| GPU 锁 | `flock -w 7200 /home/test/.gpu-test.lock`（共享机排队纪律） |

## 软件栈

| 项 | 版本 |
|---|---|
| HTHPCC SDK | 3.10.2.6（`/opt/hpcc`） |
| torch（Mars 栈） | 2.13.1+torch2.13.1-hpcc3.10.2.6 |
| Python | 3.12.11（venv） |
| numpy | 2.5.5 |
| tqdm | 4.70.2 |
| rootpath | 0.1.1 |
| backports.cached-property | 1.0.2 |
| typing-extensions | 4.16.0 |
| setuptools / wheel（构建） | 84.2.1 / 0.48.0 |

## venv 口径

| venv | 用途 |
|---|---|
| `/home/test/venv-spconv` | 本移植（纯 PyTorch 后端）；`--system-site-packages` 隔离模式，基座为 Mars 栈 torch |
| `/home/test/venv-spconv-vendor` | 厂商参照 wheel（native backend oracle，仅对拍用） |

依赖安装来源：`/home/test/spconv-deps`（本地 wheelhouse，离线
`pip install --no-index --find-links`）；安装脚本 `mars/scripts/install_deps.sh`。

## 运行环境变量

| 变量 | 口径 |
|---|---|
| `CUDA_VISIBLE_DEVICES` | 测试固定 `1`（GPU0 为外部服务，勿动） |
| `NO_TF32=1` | 严格 fp32 对拍口径（测试脚本内部亦设 `spconv.backends.allow_tf32=False`） |
| `OUT_TAG` / `OUT_DIR` | 测试 npz 标签与输出目录 |
| `PYTHONPATH=<repo>` | runner 默认测仓内源码树；`USE_INSTALLED=1` 改测已安装 wheel |

本项目无编译扩展：不需要 cu-bridge / htcc / HPCC_PATH 参与运行；
spconv 导入时经 `backends.init()` 初始化 CUDA（读取设备 capability）。

## 资源提示

- kmap 构建与 implicit-GEMM 为显存主要开销（`[N_out, K, C_in]` gather 张量）；
  >1e5 体素场景注意峰值显存。
- CPU 密集操作（如 numpy 参考路径）建议 `taskset -c 0-7 nice -n 10` 限核。