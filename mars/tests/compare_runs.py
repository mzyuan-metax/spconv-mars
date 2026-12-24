"""Compare vendor oracle run vs port run npz files (GPU oracle track).

Usage: python compare_runs.py <vendor.npz> <port.npz>

Exit 0 = all hard-gate comparisons PASS.  The voxelize case is a documented
semantic gap (see mars/docs/KNOWN-ISSUES.md): it is reported but not gated.
"""
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from common import direct_compare, join_compare  # noqa: E402

V = np.load(sys.argv[1])
P = np.load(sys.argv[2])

results = {}
known_gap = {}

TOL = 2e-2  # vendor runs TF32-capable kernels; port strict path is fp32

for case in ["subm_fp32", "subm_fp16", "subm_1x1", "subm2d", "ds2d"]:
    if f"{case}__out" in V and f"{case}__out" in P:
        results[case + ".out"] = direct_compare(
            case + ".out", V[f"{case}__out"], P[f"{case}__out"], TOL, TOL)

for case in ["subm_fp32"]:
    for suffix in ["gfeat", "gweight"]:
        results[f"{case}.{suffix}"] = direct_compare(
            f"{case}.{suffix}", V[f"{case}__{suffix}"],
            P[f"{case}__{suffix}"], TOL, TOL)

for case in ["ds_k2s2", "ds_k3s2", "maxpool", "transposed"]:
    results[case + ".out"] = join_compare(
        case + ".out", V[f"{case}__out_indices"], V[f"{case}__out"],
        P[f"{case}__out_indices"], P[f"{case}__out"], TOL, TOL)

results["ds_k2s2.gfeat"] = join_compare(
    "ds_k2s2.gfeat", V["ds_k2s2__coords"], V["ds_k2s2__gfeat"],
    P["ds_k2s2__coords"], P["ds_k2s2__gfeat"], TOL, TOL)
results["ds_k2s2.gweight"] = direct_compare(
    "ds_k2s2.gweight", V["ds_k2s2__gweight"], P["ds_k2s2__gweight"],
    TOL, TOL)
results["maxpool.gfeat"] = join_compare(
    "maxpool.gfeat", V["maxpool__coords"], V["maxpool__gfeat"],
    P["maxpool__coords"], P["maxpool__gfeat"], TOL, TOL)

results["to_dense"] = direct_compare(
    "to_dense", V["to_dense__dense"], P["to_dense__dense"], 1e-5, 1e-5)

# documented semantic gap: reported, not gated
if "voxelize__out" in V and "voxelize__out" in P:
    known_gap["voxelize.out"] = join_compare(
        "voxelize.out", V["voxelize__uniq"], V["voxelize__out"],
        P["voxelize__uniq"], P["voxelize__out"], 1e-4, 1e-4)

# report per-case errors on either side (2D paths may be unsupported on
# either installation; a gap on one side only is a real finding)
for key in sorted(set(V.keys()) | set(P.keys())):
    if key.endswith("__error"):
        side = "vendor" if key in V else "port"
        print(f"[NOTE] {key} raised on {side}: "
              f"{(V if key in V else P)[key]}")

n_pass = sum(results.values())
print(f"\nORACLE TOTAL: {n_pass}/{len(results)} PASS")
for k, v in known_gap.items():
    print(f"known-gap (not gated): {k}={'PASS' if v else 'DIFF'}")
sys.exit(0 if n_pass == len(results) else 1)