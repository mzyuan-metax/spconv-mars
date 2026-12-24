"""CPU reference path case runner — runs under BOTH venvs.

Exercises the spconvcpu (CSR indice-pairs) reference path end-to-end with
deterministic inputs and bias-free modules, saving inputs + outputs to one
npz so the port run and the vendor oracle run can be compared.

Usage:
    OUT_TAG=port OUT_DIR=cpu_out python cpu_cases.py
    OUT_TAG=vendor OUT_DIR=cpu_out python cpu_cases.py
"""
import os
import sys

import numpy as np
import torch

import spconv.spconvcpu as scpu
from spconv.spconvcpu.sparse_tensor import SparseConvTensor as CSCT

OUT_TAG = os.environ.get("OUT_TAG", "run")
OUT_DIR = os.environ.get("OUT_DIR", "cpu_out")
# Comma-separated case names to skip (e.g. "tw" when the vendor native CPU
# path is known to crash on a case); skipped cases are not recorded.
SKIP_CASES = {s for s in os.environ.get("SKIP_CASES", "").split(",") if s}
store = {}


def rs(seed):
    return np.random.RandomState(seed)


GRID5 = (5, 5, 5)
GRID6 = (6, 6, 6)
GRID4 = (4, 4, 4)
B = 2


def grid_coords(grid, holes, batches=B, seed=0):
    """Deterministic coords over a full grid minus `holes`."""
    cs = []
    for b in range(batches):
        for x in range(grid):
            for y in range(grid):
                for z in range(grid):
                    if (x, y, z) in holes:
                        continue
                    cs.append([b, x, y, z])
    return np.array(cs, dtype=np.int64)


def case_subm():
    coords = grid_coords(5, {(1, 1, 1), (2, 2, 2), (0, 4, 4)})
    n = coords.shape[0]
    feats = rs(101).randn(n, 6).astype(np.float32)
    W = (rs(102).randn(3, 3, 3, 6, 10) * 0.2).astype(np.float32)
    conv = scpu.SubMConv3d(6, 10, 3, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.as_tensor(W))
    with torch.no_grad():
        o = conv(CSCT(torch.as_tensor(feats),
                      torch.as_tensor(coords, dtype=torch.int32),
                      GRID5, batch_size=B))
    store["subm__coords"] = coords
    store["subm__feats"] = feats
    store["subm__W"] = W
    store["subm__outids"] = o.indices.numpy()
    store["subm__out"] = o.features.numpy()


def case_ds():
    coords = grid_coords(6, {(0, 0, 0), (3, 3, 3), (5, 5, 5), (1, 4, 2)})
    n = coords.shape[0]
    feats = rs(111).randn(n, 6).astype(np.float32)
    W = (rs(112).randn(2, 2, 2, 6, 10) * 0.2).astype(np.float32)
    conv = scpu.SparseConv3d(6, 10, 2, stride=2, indice_key="cds",
                             bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.as_tensor(W))
    with torch.no_grad():
        o = conv(CSCT(torch.as_tensor(feats),
                      torch.as_tensor(coords, dtype=torch.int32),
                      GRID6, batch_size=B))
    store["ds__coords"] = coords
    store["ds__feats"] = feats
    store["ds__W"] = W
    store["ds__outids"] = o.indices.numpy()
    store["ds__out"] = o.features.numpy()


def case_ds_k3s2p1():
    coords = grid_coords(6, {(0, 0, 0), (5, 5, 5)})
    n = coords.shape[0]
    feats = rs(121).randn(n, 6).astype(np.float32)
    W = (rs(122).randn(3, 3, 3, 6, 10) * 0.2).astype(np.float32)
    conv = scpu.SparseConv3d(6, 10, 3, stride=2, padding=1,
                             indice_key="cds3", bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.as_tensor(W))
    with torch.no_grad():
        o = conv(CSCT(torch.as_tensor(feats),
                      torch.as_tensor(coords, dtype=torch.int32),
                      GRID6, batch_size=B))
    store["ds3__coords"] = coords
    store["ds3__feats"] = feats
    store["ds3__W"] = W
    store["ds3__outids"] = o.indices.numpy()
    store["ds3__out"] = o.features.numpy()


def case_maxpool():
    coords = grid_coords(6, {(2, 2, 2)})
    n = coords.shape[0]
    feats = rs(131).randn(n, 6).astype(np.float32)
    mp = scpu.SparseMaxPool3d(2, stride=2, indice_key="cmp")
    with torch.no_grad():
        o = mp(CSCT(torch.as_tensor(feats),
                    torch.as_tensor(coords, dtype=torch.int32),
                    GRID6, batch_size=B))
    store["mp__coords"] = coords
    store["mp__feats"] = feats
    store["mp__outids"] = o.indices.numpy()
    store["mp__out"] = o.features.numpy()


def case_inverse():
    """ds -> inverse pair sharing indice_key.

    Note: the (vendor-identical) Python layer asserts
    ``indice_pair_num.shape[0] == prod(kernel_size)`` for inverse conv, so
    the case is built so the coarse output has exactly k^2*... = 8 rows
    (full 2x2x2 coarse cells on a 4x4x4 fine grid).
    """
    # batch_size=1: the vendor-identical Python layer asserts
    # ``indice_pair_num.shape[0] == prod(kernel_size)`` for inverse conv,
    # i.e. the coarse output must have exactly k^d rows (full 2x2x2 cells
    # on a 4x4x4 fine grid, single batch).
    coords = grid_coords(4, set(), batches=1)  # 64 rows -> 8 coarse cells
    n = coords.shape[0]
    feats = rs(141).randn(n, 6).astype(np.float32)
    Wds = (rs(142).randn(2, 2, 2, 6, 10) * 0.2).astype(np.float32)
    Winv = (rs(143).randn(2, 2, 2, 10, 6) * 0.2).astype(np.float32)
    ds = scpu.SparseConv3d(6, 10, 2, stride=2, indice_key="cinv", bias=False)
    inv = scpu.SparseInverseConv3d(10, 6, 2, indice_key="cinv", bias=False)
    with torch.no_grad():
        ds.weight.copy_(torch.as_tensor(Wds))
        inv.weight.copy_(torch.as_tensor(Winv))
    inp = CSCT(torch.as_tensor(feats),
               torch.as_tensor(coords, dtype=torch.int32),
               GRID4, batch_size=1)
    with torch.no_grad():
        mid = ds(inp)
        out = inv(mid)
    store["inv__coords"] = coords
    store["inv__feats"] = feats
    store["inv__Wds"] = Wds
    store["inv__Winv"] = Winv
    store["inv__mid_ids"] = mid.indices.numpy()
    store["inv__mid_feats"] = mid.features.numpy()
    store["inv__outids"] = out.indices.numpy()
    store["inv__out"] = out.features.numpy()


CASES = [("subm", case_subm), ("ds", case_ds),
         ("ds3", case_ds_k3s2p1), ("maxpool", case_maxpool),
         ("inverse", case_inverse)]
for name, fn in CASES:
    if name in SKIP_CASES:
        print(f"[SKIP] {name}")
        continue
    try:
        fn()
        print(f"[OK] {name}", flush=True)
    except Exception as e:  # noqa: BLE001
        store[f"{name}__error"] = f"{type(e).__name__}: {e}"
        print(f"[ERR] {name}: {type(e).__name__}: {e}", flush=True)

os.makedirs(OUT_DIR, exist_ok=True)
out_path = os.path.join(OUT_DIR, f"cpu_{OUT_TAG}.npz")
np.savez(out_path, **store)
print("SAVED", out_path)