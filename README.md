# spconv-mars

[中文版](README_CN.md)

## 1. Overview

1. **What SpConv is**: a spatial sparse convolution library for 3D
   point-cloud / voxel perception (the sparse-operator surface of the
   SECOND / VoxelNet / CenterPoint detection model families) — submanifold
   convolution, downsampling / transposed / inverse convolution, sparse max
   pooling, voxelization, and the surrounding tensor / kernel-map tooling,
   with fp32/fp16 training and inference support. Upstream is Apache 2.0
   licensed.
2. **What this repo is**: a port of SpConv 2.1.0 to the **Mars HTHPCC**
   stack. The upstream pccm/cumm code-generation architecture is incompatible
   with the target toolchain (the direct-build route was rejected), so the
   port is delivered as a **pure PyTorch-primitive backend**
   (`spconv/backend.py` replaces the compiled extension).
3. **Port form**: every operator runs on torch primitives
   (index_add_/searchsorted/argsort/matmul/einsum); the Python API layer is
   unchanged (byte-identical to the behavioral contract); no compilation
   extension, JIT, or architecture-specific kernel is required.

> Upstream source: [traveller59/spconv](https://github.com/traveller59/spconv)
> (Apache 2.0).

### Versions

| Branch | Version | Highlights |
|---|---|---|
| `main` | 2.1.0 | Baseline + Mars platform adaptation; functional-test closed loop (`mars/tests/run_all.sh`) |
| `2.1.0` | 2.1.0 | Version branch for the upstream 2.1.0 tag |

> The version line and release identifier (including the SDK version) live in
> [AGENTS.md](AGENTS.md) and the tags; this section records upstream versions
> only.

## 2. Features

**Supported** (verified on real Mars GPU hardware):

- `SubMConv3d` / `SubMConv2d` submanifold convolution (forward + dgrad/wgrad)
- `SparseConv3d` / `SparseConv2d` downsampling sparse convolution
  (stride>1, hashmap kernel map)
- `SparseConvTranspose3d` / `SparseConvTranspose2d` transposed convolution
  (kernel-map transpose reuse)
- `SparseInverseConv3d` / `SparseInverseConv2d` inverse convolution
  (shares the transposed kernel-map path)
- `SparseMaxPool3d` sparse max pooling (forward + backward)
- 1x1x1 convolution (matmul fast path), `to_dense` densification (forward)
- Spatial-hash tooling: `sphash` / `sphashquery` / `spcount` / kernel hash
- Voxelization `spvoxelize` / devoxelize `spdevoxelize` (standard
  per-voxel-sum / corner-weighted semantics)
- `spconv.spconvcpu` CPU reference path (CSR indice-pairs convolution /
  pooling)
- BEV helper modules: `ToBEVHeightCompression` / `ToDenseBEVConvolution`
  (execution verified; input contract per detection-pipeline context)

**Not supported / known limitations**:

- Module-level CPU transposed convolution (`spconvcpu`): vendor Python-layer
  defect (cached pair indices reference the original fine rows); the
  transposed semantics are verified at the backend-primitive level
- `voxelize` / `devoxelize` bit-exact contract with the reference
  implementation undetermined; standard semantics are implemented and
  self-consistency verified
- `points_to_voxel_*` utility family: reference-numpy form; the vendor
  native uses a different (buffer-style in-place) signature; no internal
  callers in the wheel
- `ToBEVConvolution.forward`: vendor Python-layer defect (float index);
  instantiation works
- Performance is not equivalent: the pure PyTorch-primitive backend has no
  tensor-core-specific kernel optimization (functional/precision equivalence
  holds; throughput is lower than native — see `mars/PERF.md`)
- Generative convolution path, non-on-the-fly hashmap mode, and non-default
  dataflows (ifsort/GatherScatter/FetchOnDemand) are best-effort
  self-consistent implementations (default ImplicitGEMM dataflow is fully
  supported)

## 3. Functionality

Core capabilities / use cases:

- Sparse 3D detection feature extraction (SECOND/VoxelNet backbones):
  voxelization → submanifold conv stack → downsampling → BEV pooling
- Point-cloud sparse tensor operations: `SparseConvTensor` / `SparseTensor`,
  kernel-map building (subm / downsample / upsample, 3D & 2D), implicit-GEMM
  convolution with automatic dgrad/wgrad
- Sparse max pooling and densification (`to_dense`) for BEV heads
- Spatial hashing utilities for kernel-map construction and queries
- CPU reference path (CSR indice pairs) for debugging / semantic checks

**Test coverage** (real-card, reproducible via `mars/tests/run_all.sh`):

| Coverage category | Coverage | List |
|---|---|---|
| Operators | 16/17 (94.1%) | [ops-coverage.md](mars/reports/ops-coverage.md) |
| Function API | 103/104 (99.0%) | [api-coverage.md](mars/reports/api-coverage.md) |

> Operator track: vendor-oracle dual-venv comparison (tolerance 2e-2, covers
> vendor TF32 rounding) + independent dense torch references (strict fp32,
> tolerance 1e-4~1e-5) + CPU reference path vs dense fp64 references and
> vendor oracle. The single unsupported item and the pending-deep-dive items
> (four-state ⏳, excluded from the denominator) are listed with concrete
> reasons in the list files.

## 4. Prompt

Copy the following prompt to an AI agent (full version and constraints in
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Install and verify spconv on a Mars HTHPCC real-machine environment,
executing in order and reporting each step; stop on failure:
1. Detect the runtime environment: check GPU driver / SDK presence;
2. Obtain the source: git clone https://github.com/mzyuan-metax/spconv-mars.git;
3. Build: python setup.py bdist_wheel (pure Python wheel, no compilation
   extension);
4. Install: pip install --no-deps --no-build-isolation --force-reinstall
   dist/spconv-*.whl;
5. Run the demo and verify: bash mars/tests/run_all.sh, then
   CUDA_VISIBLE_DEVICES=1 python mars/samples/second_bev_demo/second_bev_demo.py.
```

## 5. Build

```bash
git clone https://github.com/mzyuan-metax/spconv-mars.git
cd spconv-mars
python setup.py bdist_wheel
pip install --no-deps --no-build-isolation --force-reinstall dist/spconv-*.whl
```

Details: [mars/QUICK_START.md](mars/QUICK_START.md).

## 6. Verification

```bash
cd mars/tests
bash run_all.sh
```

Details and per-track interpretation: [mars/QUICK_START.md](mars/QUICK_START.md)
and [AGENTS.md](AGENTS.md) §6.

## 7. Run (Demo)

```bash
cd mars/samples/second_bev_demo
CUDA_VISIBLE_DEVICES=1 python second_bev_demo.py
```

A SECOND-style sparse 3D detection backbone demo (voxelization → submanifold
conv stack → 3x downsampling → BEV pooling → detection-head heatmap) on a
synthetic point cloud; the real-run output is recorded in `result.npz`.
Case list: [mars/samples/README.md](mars/samples/README.md).

## 8. Requirements

- **Hardware**: Mars GPU (one card for testing; shared-machine GPU lock
  discipline applies)
- **Software baseline**: HTHPCC SDK ≥ 3.10.2; Mars-stack torch (provided by
  the platform environment)
- **Key dependencies** (exact versions in
  [mars/requirements.txt](mars/requirements.txt); installer
  [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh),
  offline-aware):

| Dependency | Version |
|---|---|
| numpy | 2.5.5 |
| tqdm | 4.70.2 |
| rootpath | 0.1.1 |
| backports.cached-property | 1.0.2 |
| typing-extensions | 4.16.0 |

## 9. Release status

- Tag `v2.1.0` + prebuilt wheel attachment on the
  [Releases page](https://github.com/mzyuan-metax/spconv-mars/releases)
  (`spconv-2.1.0+spconv2.1.0-hpcc3.10.2.6-py3-none-any.whl`).
- License: Apache 2.0 (upstream); upstream citation information is kept in
  the upstream README backup
  [mars/README.orig.md](mars/README.orig.md).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.