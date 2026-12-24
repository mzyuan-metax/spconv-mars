"""GPU case runner — runs under BOTH the port venv and the vendor oracle venv.

Runs the same deterministic sparse-conv cases on the active ``spconv``
installation and saves every output/grident to one npz keyed by ``OUT_TAG``
so the two runs can be compared offline with ``compare_runs.py``.

Usage:
    OUT_TAG=port NO_TF32=1 python gpu_cases.py     # port venv
    OUT_TAG=vendor python gpu_cases.py             # vendor oracle venv

Env:
    OUT_TAG   npz tag (default "run")
    OUT_DIR   npz directory (default "gpu_out")
    NO_TF32   "1" -> spconv.backends.allow_tf32 = False (strict fp32 path)
"""
import os
import sys
import traceback

import numpy as np
import torch

import spconv
import spconv.pytorch as sp
from spconv.pytorch import SparseConvTensor

OUT_TAG = os.environ.get("OUT_TAG", "run")
OUT_DIR = os.environ.get("OUT_DIR", "gpu_out")
torch.manual_seed(1234)
dev = "cuda"
if os.environ.get("NO_TF32") == "1":
    spconv.backends.allow_tf32 = False
store = {}


def make_coords(n_pts, grid, batches=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    pts = torch.randint(0, grid, (n_pts * 3, 3), dtype=torch.int32,
                        generator=g)
    pts = torch.unique(pts, dim=0)[:n_pts]
    n = pts.shape[0]
    b = torch.arange(n, dtype=torch.int32) % batches
    coords = torch.cat([b[:, None], pts], dim=1)
    return coords.to(dev), (grid,) * 3


def run_case(name, fn):
    try:
        fn()
        print(f"[OK] {name}")
    except Exception as e:  # noqa: BLE001
        store[name + "__error"] = f"{type(e).__name__}: {e}"
        print(f"[ERR] {name}: {type(e).__name__}: {e}")
        traceback.print_exc()


def save(name, **tensors):
    for k, v in tensors.items():
        if isinstance(v, torch.Tensor):
            store[f"{name}__{k}"] = v.detach().cpu().numpy()
        else:
            store[f"{name}__{k}"] = np.asarray(v)


# ---------------------------------------------------------------- cases
def case_subm_fp32():
    coords, spatial = make_coords(120, 12, batches=2, seed=1)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev)
    torch.manual_seed(7)
    conv = sp.SubMConv3d(16, 32, kernel_size=3, indice_key="subm",
                         bias=False).to(dev)
    W = conv.weight.detach().clone()
    feats_req = feats.clone().requires_grad_(True)
    inp = SparseConvTensor(feats_req, coords, spatial, batch_size=2)
    out = conv(inp)
    out.features.square().sum().backward()
    save("subm_fp32", coords=coords, feats=feats, weight=W,
         out=out.features, gfeat=feats_req.grad, gweight=conv.weight.grad,
         out_indices=out.indices)


def case_subm_fp16():
    coords, spatial = make_coords(120, 12, batches=2, seed=2)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev, dtype=torch.float16)
    inp = SparseConvTensor(feats, coords, spatial, batch_size=2)
    torch.manual_seed(8)
    conv = sp.SubMConv3d(16, 32, kernel_size=3, indice_key="subm",
                         bias=False).to(dev).half()
    W = conv.weight.detach().clone()
    out = conv(inp)
    save("subm_fp16", coords=coords, feats=feats, weight=W,
         out=out.features, out_indices=out.indices)


def case_subm_1x1():
    coords, spatial = make_coords(80, 10, batches=1, seed=3)
    n = coords.shape[0]
    feats = torch.randn(n, 8, device=dev)
    inp = SparseConvTensor(feats, coords, spatial, batch_size=1)
    torch.manual_seed(9)
    conv = sp.SubMConv3d(8, 16, kernel_size=1, indice_key="subm",
                         bias=True).to(dev)
    W = conv.weight.detach().clone()
    out = conv(inp)
    save("subm_1x1", coords=coords, feats=feats, weight=W,
         out=out.features, out_indices=out.indices)


def case_downsample_k2s2():
    coords, spatial = make_coords(150, 14, batches=2, seed=4)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev)
    torch.manual_seed(10)
    conv = sp.SparseConv3d(16, 32, kernel_size=2, stride=2, padding=0,
                           indice_key="ds", bias=False).to(dev)
    W = conv.weight.detach().clone()
    feats_req = feats.clone().requires_grad_(True)
    inp = SparseConvTensor(feats_req, coords, spatial, batch_size=2)
    out = conv(inp)
    out.features.square().sum().backward()
    save("ds_k2s2", coords=coords, feats=feats, weight=W, out=out.features,
         gfeat=feats_req.grad, gweight=conv.weight.grad,
         out_indices=out.indices)


def case_downsample_k3s2():
    coords, spatial = make_coords(150, 14, batches=2, seed=5)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev)
    torch.manual_seed(11)
    conv = sp.SparseConv3d(16, 32, kernel_size=3, stride=2, padding=1,
                           indice_key="ds3", bias=False).to(dev)
    W = conv.weight.detach().clone()
    inp = SparseConvTensor(feats, coords, spatial, batch_size=2)
    out = conv(inp)
    save("ds_k3s2", coords=coords, feats=feats, weight=W, out=out.features,
         out_indices=out.indices)


def case_maxpool():
    coords, spatial = make_coords(120, 12, batches=2, seed=6)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev)
    inp = SparseConvTensor(feats, coords, spatial, batch_size=2)
    conv = sp.SparseMaxPool3d(kernel_size=2, stride=2,
                              indice_key="mp").to(dev)
    feats_req = feats.clone().requires_grad_(True)
    inp2 = SparseConvTensor(feats_req, coords, spatial, batch_size=2)
    out = conv(inp2)
    out.features.square().sum().backward()
    save("maxpool", coords=coords, feats=feats, out=out.features,
         gfeat=feats_req.grad, out_indices=out.indices)


def case_transposed():
    coords, spatial = make_coords(150, 14, batches=2, seed=7)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev)
    inp = SparseConvTensor(feats, coords, spatial, batch_size=2)
    torch.manual_seed(12)
    ds = sp.SparseConv3d(16, 32, kernel_size=2, stride=2, padding=0,
                         indice_key="twin", bias=False).to(dev)
    mid = ds(inp)
    torch.manual_seed(13)
    up = sp.SparseConvTranspose3d(32, 16, kernel_size=2, stride=2,
                                  padding=0, indice_key="twin",
                                  bias=False).to(dev)
    W = up.weight.detach().clone()
    out = up(mid)
    save("transposed", mid_feats=mid.features, weight=W, out=out.features,
         out_indices=out.indices)


def case_to_dense():
    coords, spatial = make_coords(60, 8, batches=1, seed=8)
    n = coords.shape[0]
    feats = torch.randn(n, 4, device=dev)
    from spconv.utils import to_dense
    # 4-column coords (batch, x, y, z) -> spatial_range includes batch dim
    dense = to_dense(feats, coords, (1, 8, 8, 8))
    save("to_dense", coords=coords, feats=feats, dense=dense)


def case_voxelize():
    torch.manual_seed(14)
    pts = torch.rand(2000, 3, device=dev) * 10
    voxel_size = torch.tensor([0.5, 0.5, 0.5], device=dev)
    coords = (pts / voxel_size).long().clamp(max=19)
    uniq, inv = torch.unique(coords, dim=0, return_inverse=True)
    counts = torch.bincount(inv, minlength=uniq.shape[0]).int()
    feats = torch.randn(2000, 8, device=dev)
    out = spconv.backend.voxelize_forward_cuda(feats, coords.int(), counts)
    save("voxelize", coords=coords, feats=feats, counts=counts, out=out,
         uniq=uniq)


def case_subm2d():
    """2D submanifold path (ndim-parameterized shared code)."""
    g = torch.Generator().manual_seed(21)
    pts = torch.randint(0, 12, (300, 2), dtype=torch.int32, generator=g)
    pts = torch.unique(pts, dim=0)[:100]
    b = torch.arange(pts.shape[0], dtype=torch.int32) % 2
    coords = torch.cat([b[:, None], pts], dim=1).to(dev)
    n = coords.shape[0]
    feats = torch.randn(n, 8, device=dev)
    torch.manual_seed(22)
    conv = sp.SubMConv2d(8, 16, kernel_size=3, indice_key="subm2d",
                         bias=False).to(dev)
    W = conv.weight.detach().clone()
    inp = SparseConvTensor(feats, coords, (12, 12), batch_size=2)
    out = conv(inp)
    save("subm2d", coords=coords, feats=feats, weight=W, out=out.features,
         out_indices=out.indices)


def case_ds2d():
    """2D downsample path."""
    g = torch.Generator().manual_seed(23)
    pts = torch.randint(0, 14, (400, 2), dtype=torch.int32, generator=g)
    pts = torch.unique(pts, dim=0)[:150]
    b = torch.arange(pts.shape[0], dtype=torch.int32) % 2
    coords = torch.cat([b[:, None], pts], dim=1).to(dev)
    n = coords.shape[0]
    feats = torch.randn(n, 8, device=dev)
    torch.manual_seed(24)
    conv = sp.SparseConv2d(8, 16, kernel_size=2, stride=2, indice_key="ds2d",
                           bias=False).to(dev)
    W = conv.weight.detach().clone()
    inp = SparseConvTensor(feats, coords, (14, 14), batch_size=2)
    out = conv(inp)
    save("ds2d", coords=coords, feats=feats, weight=W, out=out.features,
         out_indices=out.indices)


run_case("subm_fp32", case_subm_fp32)
run_case("subm_fp16", case_subm_fp16)
run_case("subm_1x1", case_subm_1x1)
run_case("ds_k2s2", case_downsample_k2s2)
run_case("ds_k3s2", case_downsample_k3s2)
run_case("maxpool", case_maxpool)
run_case("transposed", case_transposed)
run_case("to_dense", case_to_dense)
run_case("voxelize", case_voxelize)
run_case("subm2d", case_subm2d)
run_case("ds2d", case_ds2d)

os.makedirs(OUT_DIR, exist_ok=True)
out_path = os.path.join(OUT_DIR, f"gpu_{OUT_TAG}.npz")
np.savez(out_path, **store)
print("SAVED", out_path)
errs = {k: v for k, v in store.items() if k.endswith("__error")}
if errs:
    print("ERRORS:", errs)
sys.exit(0)