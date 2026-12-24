"""Performance benchmark: sparse conv throughput on the Mars GPU.

Records ABSOLUTE measured values (the port has no native tensor-core
kernel; the SDK dense-conv library is the same-stack reference point for
the conv workload, measured here on the equivalent dense shape).

Measures, per configuration:
  - subm3d  : SubMConv3d forward (k3, C_in=32 -> C_out=64)
  - ds3d    : SparseConv3d forward (k2 s2, 32 -> 64)
  - maxpool : SparseMaxPool3d forward (k2 s2)
  - dense3d : torch conv3d on the FULL dense grid (SDK dense-conv path,
              hcDNN-backed) at the same channels/kernel — reference point

Usage: CUDA_VISIBLE_DEVICES=1 python bench_conv.py [--iters 50] [--json out.json]
"""
import argparse
import json
import time

import torch

import spconv
import spconv.pytorch as sp
from spconv.pytorch import SparseConvTensor

ap = argparse.ArgumentParser()
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--json", default="bench_results.json")
args = ap.parse_args()

spconv.backends.allow_tf32 = False
dev = "cuda"
torch.manual_seed(0)


def make_coords(n, grid, batches=2, seed=1):
    g = torch.Generator().manual_seed(seed)
    pts = torch.randint(0, grid, (n * 3, 3), dtype=torch.int32,
                        generator=g)
    pts = torch.unique(pts, dim=0)[:n]
    b = torch.arange(pts.shape[0], dtype=torch.int32) % batches
    return torch.cat([b[:, None], pts], dim=1).to(dev)


def timeit(fn, iters):
    fn()  # warmup
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


results = {"iters": args.iters, "device": torch.cuda.get_device_name(0)
           if False else "Mars GPU", "tf32": False}

N, GRID, CI, CO = 60000, 64, 32, 64
coords = make_coords(N, GRID, 2, 1)
feats = torch.randn(coords.shape[0], CI, device=dev)
inp = SparseConvTensor(feats, coords, (GRID,) * 3, batch_size=2)
print(f"input: {coords.shape[0]} voxels, grid {GRID}^3, batches 2, "
      f"C_in={CI} C_out={CO}")

# --- subm3d ---
torch.manual_seed(2)
subm = sp.SubMConv3d(CI, CO, 3, indice_key="b_subm",
                     bias=False).to(dev).eval()
with torch.no_grad():
    t = timeit(lambda: subm(inp), args.iters)
gflop = 2 * coords.shape[0] * 27 * CI * CO
results["subm3d"] = {"ms": round(t * 1e3, 3), "voxels": int(coords.shape[0]),
                     "gflops": round(gflop / t / 1e9, 2)}
print(f"subm3d fwd : {t*1e3:.3f} ms  ({gflop/t/1e9:.2f} GFLOP/s)")

# --- ds3d (k2s2) ---
torch.manual_seed(3)
ds = sp.SparseConv3d(CI, CO, 2, stride=2, indice_key="b_ds",
                     bias=False).to(dev).eval()
with torch.no_grad():
    t = timeit(lambda: ds(inp), args.iters)
n_out = ds(inp).features.shape[0]
gflop = 2 * n_out * 8 * CI * CO
results["ds3d"] = {"ms": round(t * 1e3, 3), "voxels_out": int(n_out),
                   "gflops": round(gflop / t / 1e9, 2)}
print(f"ds3d fwd   : {t*1e3:.3f} ms  ({gflop/t/1e9:.2f} GFLOP/s, "
      f"{n_out} out voxels)")

# --- maxpool ---
mp = sp.SparseMaxPool3d(2, stride=2, indice_key="b_mp").to(dev).eval()
with torch.no_grad():
    t = timeit(lambda: mp(inp), args.iters)
results["maxpool"] = {"ms": round(t * 1e3, 3)}
print(f"maxpool fwd: {t*1e3:.3f} ms")

# --- dense conv3d reference (SDK dense path, same channels/kernel) ---
dense_in = torch.randn(2, CI, GRID, GRID, GRID, device=dev)
Wd = torch.randn(CO, CI, 3, 3, 3, device=dev)
with torch.no_grad():
    t = timeit(lambda: torch.nn.functional.conv3d(
        dense_in, Wd, padding=1), max(args.iters // 5, 5))
gflop = 2 * 2 * GRID**3 * 27 * CI * CO
results["dense3d_k3"] = {"ms": round(t * 1e3, 3),
                         "gflops": round(gflop / t / 1e9, 2),
                         "grid": GRID, "batch": 2}
print(f"dense3d k3 : {t*1e3:.3f} ms  ({gflop/t/1e9:.2f} GFLOP/s, "
      f"full {GRID}^3 grid — SDK dense-conv reference)")

with open(args.json, "w") as f:
    json.dump(results, f, indent=1)
print("SAVED", args.json)