"""Compare vendor oracle run vs port run npz files."""
import sys

import numpy as np

V = np.load(sys.argv[1])
P = np.load(sys.argv[2])

def _err_report(a, b):
    ae = np.abs(a - b)
    denom = np.abs(b) + 1e-8
    re_ = ae / denom
    return ae, re_

def _allclose_frac(a, b, atol, rtol):
    return float((np.abs(a - b) <= atol + rtol * np.abs(b)).mean())

def join_compare(name, v_coords, v_out, p_coords, p_out, tol_atol, tol_rtol):
    """Row-order-insensitive comparison by coords join."""
    def key(c):
        c = c.astype(np.int64)
        k = c[:, 0]
        for d in range(1, c.shape[1]):
            k = k * 1000003 + c[:, d]
        return k
    vk, pk = key(v_coords), key(p_coords)
    vmap = {k: i for i, k in enumerate(vk)}
    common, p_idx, v_idx = [], [], []
    for i, k in enumerate(pk):
        if k in vmap:
            common.append(i)
            p_idx.append(i)
            v_idx.append(vmap[k])
    p_idx, v_idx = np.array(p_idx), np.array(v_idx)
    if len(common) == 0:
        print(f"[{name}] NO COMMON COORDS (vendor rows={v_coords.shape[0]}, port rows={p_coords.shape[0]})")
        return False
    a = v_out[v_idx].astype(np.float64)
    b = p_out[p_idx].astype(np.float64)
    ae, re_ = _err_report(a, b)
    frac = _allclose_frac(a, b, tol_atol, tol_rtol)
    ok = frac >= 0.999
    p999 = np.percentile(re_, 99.9)
    print(f"[{name}] common={len(common)}/{v_coords.shape[0]}(v)/{p_coords.shape[0]}(p) "
          f"max_abs={ae.max():.3e} p99.9_rel={p999:.3e} allclose_frac={frac:.5f} -> {'PASS' if ok else 'FAIL'}")
    return ok

def direct_compare(name, v, p, tol_atol, tol_rtol):
    a, b = v.astype(np.float64), p.astype(np.float64)
    if a.shape != b.shape:
        print(f"[{name}] SHAPE MISMATCH {a.shape} vs {b.shape} -> FAIL")
        return False
    ae, re_ = _err_report(a, b)
    frac = _allclose_frac(a, b, tol_atol, tol_rtol)
    ok = frac >= 0.999
    p999 = np.percentile(re_, 99.9)
    print(f"[{name}] shape={a.shape} max_abs={ae.max():.3e} p99.9_rel={p999:.3e} "
          f"allclose_frac={frac:.5f} -> {'PASS' if ok else 'FAIL'}")
    return ok

results = {}

# subm cases: coords identical (input order) -> direct
for case in ["subm_fp32", "subm_fp16", "subm_1x1"]:
    results[case + ".out"] = direct_compare(case + ".out", V[f"{case}__out"], P[f"{case}__out"], 2e-2, 2e-2)
for case in ["subm_fp32"]:
    results[case + ".gfeat"] = direct_compare(case + ".gfeat", V[f"{case}__gfeat"], P[f"{case}__gfeat"], 2e-2, 2e-2)
    results[case + ".gweight"] = direct_compare(case + ".gweight", V[f"{case}__gweight"], P[f"{case}__gweight"], 2e-2, 2e-2)

# downsample/maxpool/transposed: join on out coords
for case in ["ds_k2s2", "ds_k3s2", "maxpool", "transposed"]:
    results[case + ".out"] = join_compare(
        case + ".out", V[f"{case}__out_indices"], V[f"{case}__out"],
        P[f"{case}__out_indices"], P[f"{case}__out"], 2e-2, 2e-2)
results["ds_k2s2.gfeat"] = join_compare(
    "ds_k2s2.gfeat", V["ds_k2s2__coords"], V["ds_k2s2__gfeat"],
    P["ds_k2s2__coords"], P["ds_k2s2__gfeat"], 2e-2, 2e-2)
results["ds_k2s2.gweight"] = direct_compare(
    "ds_k2s2.gweight", V["ds_k2s2__gweight"], P["ds_k2s2__gweight"], 2e-2, 2e-2)
results["maxpool.gfeat"] = join_compare(
    "maxpool.gfeat", V["maxpool__coords"], V["maxpool__gfeat"],
    P["maxpool__coords"], P["maxpool__gfeat"], 2e-2, 2e-2)

# to_dense: dense grid direct
results["to_dense"] = direct_compare("to_dense", V["to_dense__dense"], P["to_dense__dense"], 1e-5, 1e-5)

# voxelize: join on unique voxel coords
results["voxelize.out"] = join_compare(
    "voxelize.out", V["voxelize__uniq"], V["voxelize__out"],
    P["voxelize__uniq"], P["voxelize__out"], 1e-4, 1e-4)

n_pass = sum(results.values())
print(f"\nTOTAL: {n_pass}/{len(results)} PASS")
sys.exit(0 if n_pass == len(results) else 1)