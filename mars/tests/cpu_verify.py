"""CPU reference path verification.

Reads the deterministic case inputs produced by ``cpu_cases.py`` (port
run) and re-runs the CSR (spconvcpu) path, checking against TWO oracles:

1. independent dense fp64 references (torch conv3d / max_pool3d /
   conv_transpose3d on zero-padded dense volumes) — always;
2. the vendor oracle npz (``cpu_cases.py`` run under the vendor venv) —
   when ``--vendor <npz>`` is given.

Also verifies backward (dgrad/wgrad) against dense fp64 autograd for the
subm and downsample paths.

Transposed conv: the module-level CPU transposed path is a vendor
Python-layer defect (see mars/docs/KNOWN-ISSUES.md), so the transposed
semantics are verified at backend-primitive level against the dense
conv_transpose3d reference.

Usage:
    python cpu_verify.py --inputs cpu_out/cpu_port.npz \
        [--vendor cpu_out/cpu_vendor.npz]
Exit 0 = all checks PASS.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (check, coord_set_compare, dense_vol, gather_rows,
                    join_compare, w_to_conv3d, w_to_convT3d)

import spconv.spconvcpu as scpu
import spconv.backend as B
from spconv.spconvcpu.sparse_tensor import SparseConvTensor as CSCT

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True, help="port-run npz with inputs")
ap.add_argument("--vendor", default=None, help="vendor oracle npz")
args = ap.parse_args()
P = np.load(args.inputs)
V = np.load(args.vendor) if args.vendor else None
fails = []

GRID5, GRID6, GRID4 = (5, 5, 5), (6, 6, 6), (4, 4, 4)
BS = 2  # batch size (B = spconv.backend)


def dense_ref_conv(coords, feats, W, spatial, outids, stride=1, padding=0):
    v = dense_vol(feats, coords, spatial, BS).permute(0, 4, 1, 2, 3)
    y = Fn.conv3d(v, w_to_conv3d(W), stride=stride, padding=padding)
    return gather_rows(y, outids).numpy()


# ---------------- subm ----------------
def verify_subm():
    coords, feats, W = P["subm__coords"], P["subm__feats"], P["subm__W"]
    conv = scpu.SubMConv3d(6, 10, 3, bias=False)
    with torch.no_grad():
        conv.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
    o = conv(CSCT(torch.as_tensor(feats, dtype=torch.float32),
                  torch.as_tensor(coords, dtype=torch.int32),
                  GRID5, batch_size=BS))
    check("subm/outids==coords", o.indices.numpy(),
          np.array(sorted(map(tuple, coords.tolist()))), 0, fails)
    if V is not None:
        check("subm/outids-vendor", o.indices.numpy(), V["subm__outids"], 0,
              fails)
    ref = dense_ref_conv(coords, feats, W, GRID5, o.indices, padding=1)
    check("subm/dense", o.features.detach().numpy(), ref, 1e-4, fails)
    if V is not None:
        check("subm/vendor", o.features.detach().numpy(), V["subm__out"],
              1e-4, fails)
    # backward vs dense fp64 autograd
    f_req = torch.as_tensor(feats, dtype=torch.float32).requires_grad_(True)
    conv2 = scpu.SubMConv3d(6, 10, 3, bias=False)
    with torch.no_grad():
        conv2.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
    conv2.weight.requires_grad_(True)
    out = conv2(CSCT(f_req, torch.as_tensor(coords, dtype=torch.int32),
                     GRID5, batch_size=BS))
    out.features.square().sum().backward()
    W64 = torch.as_tensor(W, dtype=torch.float64).requires_grad_(True)
    f64 = torch.as_tensor(feats, dtype=torch.float64).requires_grad_(True)
    v = dense_vol(f64, coords, GRID5, BS).permute(0, 4, 1, 2, 3)
    y = Fn.conv3d(v, w_to_conv3d(W64), padding=1)
    c = torch.as_tensor(coords)
    y_chlast = y.permute(0, 2, 3, 4, 1)  # [B, D, H, W, C]
    y_chlast[c[:, 0], c[:, 1], c[:, 2], c[:, 3]].square().sum().backward()
    check("subm/dgrad", f_req.grad.numpy(), f64.grad.numpy(), 1e-4, fails)
    # W64 is already in the CPU module layout [Kd, Kh, Kw, Ci, Co]
    check("subm/wgrad", conv2.weight.grad.numpy(), W64.grad.numpy(), 1e-4,
          fails)


# ---------------- downsample ----------------
def verify_ds():
    for tag, grid, ks, st, pd in [("ds", GRID6, 2, 2, 0),
                                  ("ds3", GRID6, 3, 2, 1)]:
        coords, feats, W = P[f"{tag}__coords"], P[f"{tag}__feats"], \
            P[f"{tag}__W"]
        ds = scpu.SparseConv3d(6, 10, ks, stride=st, padding=pd,
                               indice_key=f"v{tag}", bias=False)
        with torch.no_grad():
            ds.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
        o = ds(CSCT(torch.as_tensor(feats, dtype=torch.float32),
                    torch.as_tensor(coords, dtype=torch.int32),
                    grid, batch_size=BS))
        if V is not None:
            if tag == "ds3":
                # vendor CPU k3s2p1 emits a different row ORDER (same coord
                # set); compare order-insensitively (docs/KNOWN-ISSUES.md)
                if not coord_set_compare(f"{tag}/outids-vendor",
                                         o.indices.numpy(),
                                         V[f"{tag}__outids"]):
                    fails.append(f"{tag}/outids-vendor")
            else:
                check(f"{tag}/outids-vendor", o.indices.numpy(),
                      V[f"{tag}__outids"], 0, fails)
        ref = dense_ref_conv(coords, feats, W, grid, o.indices, stride=st,
                             padding=pd)
        check(f"{tag}/dense", o.features.detach().numpy(), ref, 1e-4, fails)
        if V is not None:
            if tag == "ds3":
                if not join_compare(f"{tag}/vendor", V[f"{tag}__outids"],
                                    V[f"{tag}__out"],
                                    o.indices.cpu().numpy(),
                                    o.features.detach().numpy(),
                                    1e-4, 1e-4):
                    fails.append(f"{tag}/vendor")
            else:
                check(f"{tag}/vendor", o.features.detach().numpy(),
                      V[f"{tag}__out"], 1e-4, fails)
        # backward (ds only; ds3 shares the path)
        if tag != "ds":
            continue
        f_req = torch.as_tensor(feats,
                                dtype=torch.float32).requires_grad_(True)
        ds2 = scpu.SparseConv3d(6, 10, ks, stride=st, padding=pd,
                                indice_key=f"v{tag}b", bias=False)
        with torch.no_grad():
            ds2.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
        ds2.weight.requires_grad_(True)
        out = ds2(CSCT(f_req, torch.as_tensor(coords, dtype=torch.int32),
                       grid, batch_size=BS))
        out.features.square().sum().backward()
        W64 = torch.as_tensor(W, dtype=torch.float64).requires_grad_(True)
        f64 = torch.as_tensor(feats, dtype=torch.float64).requires_grad_(True)
        v = dense_vol(f64, coords, grid, BS).permute(0, 4, 1, 2, 3)
        y = Fn.conv3d(v, w_to_conv3d(W64), stride=st, padding=pd)
        oi = out.indices
        y_chlast = y.permute(0, 2, 3, 4, 1)  # [B, D, H, W, C]
        y_chlast[oi[:, 0], oi[:, 1], oi[:, 2], oi[:, 3]].square().sum().backward()
        check("ds/dgrad", f_req.grad.numpy(), f64.grad.numpy(), 1e-4, fails)
        check("ds/wgrad", ds2.weight.grad.numpy(), W64.grad.numpy(), 1e-4,
              fails)


# ---------------- maxpool ----------------
def verify_maxpool():
    coords, feats = P["mp__coords"], P["mp__feats"]
    mp = scpu.SparseMaxPool3d(2, stride=2, indice_key="vmp")
    o = mp(CSCT(torch.as_tensor(feats, dtype=torch.float32),
                torch.as_tensor(coords, dtype=torch.int32),
                GRID6, batch_size=BS))
    v = dense_vol(feats, coords, GRID6, BS).permute(0, 4, 1, 2, 3)
    y = Fn.max_pool3d(v, kernel_size=2, stride=2).clamp(min=0)
    ref = gather_rows(y, o.indices).numpy()
    check("maxpool/dense", o.features.detach().numpy(), ref, 1e-6, fails)
    if V is not None:
        check("maxpool/outids-vendor", o.indices.numpy(), V["mp__outids"],
              0, fails)
        check("maxpool/vendor", o.features.detach().numpy(), V["mp__out"],
              1e-6, fails)


# ---------------- inverse ----------------
def verify_inverse():
    coords, feats = P["inv__coords"], P["inv__feats"]
    Wds, Winv = P["inv__Wds"], P["inv__Winv"]
    ds = scpu.SparseConv3d(6, 10, 2, stride=2, indice_key="vinv", bias=False)
    inv = scpu.SparseInverseConv3d(10, 6, 2, indice_key="vinv", bias=False)
    with torch.no_grad():
        ds.weight.copy_(torch.as_tensor(Wds, dtype=torch.float32))
        inv.weight.copy_(torch.as_tensor(Winv, dtype=torch.float32))
    inp = CSCT(torch.as_tensor(feats, dtype=torch.float32),
               torch.as_tensor(coords, dtype=torch.int32),
               GRID4, batch_size=1)
    with torch.no_grad():
        mid = ds(inp)
        out = inv(mid)
    # dense adjoint reference: mid onto coarse dense volume -> convT -> gather
    vol = torch.zeros((1, 2, 2, 2, 10), dtype=torch.float64)
    mc = mid.indices.numpy()
    vol[mc[:, 0], mc[:, 1], mc[:, 2], mc[:, 3]] = torch.as_tensor(
        mid.features.detach().numpy(), dtype=torch.float64)
    y = Fn.conv_transpose3d(vol.permute(0, 4, 1, 2, 3),
                            w_to_convT3d(Winv), stride=2, padding=0)
    oi = out.indices.numpy()
    ref = y.permute(0, 2, 3, 4, 1)[oi[:, 0], oi[:, 1], oi[:, 2], oi[:, 3]]
    check("inverse/outids==fine", oi,
          np.array(sorted(map(tuple, coords.tolist()))), 0, fails)
    check("inverse/dense-adjoint", out.features.detach().numpy(),
          ref.numpy(), 1e-4, fails)
    if V is not None and "inv__out" in V:
        check("inverse/vendor", out.features.detach().numpy(), V["inv__out"],
              1e-4, fails)


# ---------------- transposed (backend primitive level) ----------------
def verify_transposed():
    """Module-level CPU transposed is a vendor Python-layer defect (see
    mars/docs/KNOWN-ISSUES.md); verify the backend primitives
    (getIndicePairs transpose + indiceConv scatter-gather) against the
    dense conv_transpose3d reference.  Inputs are generated here
    (deterministic) so the check is self-contained."""
    cs = [[b, x, y, z] for b in range(BS) for x in range(4) for y in range(4)
          for z in range(4) if (x, y, z) != (3, 3, 3)]
    coords = np.array(cs, dtype=np.int64)
    feats = np.random.RandomState(151).randn(
        coords.shape[0], 6).astype(np.float32)
    Wds = (np.random.RandomState(152).randn(2, 2, 2, 6, 10)
           * 0.2).astype(np.float32)
    Wup = (np.random.RandomState(153).randn(2, 2, 2, 10, 6)
           * 0.2).astype(np.float32)
    # downsample pass (forward CSR): fine -> coarse
    outids_c, pairs_c, num_c = B.getIndicePairs(
        coords, BS, (2, 2, 2), GRID4, [2, 2, 2], [2, 2, 2],
        [0, 0, 0], [1, 1, 1], [0, 0, 0], 0, 0, 0)
    mid = B.indiceConv(feats, Wds, pairs_c, num_c, outids_c.shape[0], 0, 0)
    # transposed mapping: fine outputs gather MID (coarse) rows — the
    # transposed input is the coarse feature map, so the pair generation
    # runs on the coarse (mid) coords
    outids_f, pairs_f, num_f = B.getIndicePairs(
        outids_c, BS, GRID4, (2, 2, 2), [2, 2, 2], [2, 2, 2],
        [0, 0, 0], [1, 1, 1], [0, 0, 0], 0, 1, 0)
    out = B.indiceConv(mid, Wup, pairs_f, num_f, outids_f.shape[0], 0, 0)
    # dense reference: coarse volume -> conv_transpose3d -> gather fine
    vol = torch.zeros((BS, 2, 2, 2, 10), dtype=torch.float64)
    vol[outids_c[:, 0], outids_c[:, 1], outids_c[:, 2],
        outids_c[:, 3]] = torch.as_tensor(mid, dtype=torch.float64)
    y = Fn.conv_transpose3d(vol.permute(0, 4, 1, 2, 3),
                            w_to_convT3d(Wup), stride=2, padding=0)
    ref = y.permute(0, 2, 3, 4, 1)[outids_f[:, 0], outids_f[:, 1],
                                  outids_f[:, 2], outids_f[:, 3]]
    # independent oracle: scatter set of the coarse coords onto the fine
    # grid (q = coarse*stride + off, padding=0, clipped)
    import itertools as _it
    expected = set()
    for off in _it.product([0, 1], repeat=3):
        q = outids_c[:, 1:] * 2 + np.array(off)
        ok = ((q >= 0) & (q < 4)).all(axis=1)
        for r, qq in zip(outids_c[ok], q[ok]):
            expected.add((int(r[0]), int(qq[0]), int(qq[1]), int(qq[2])))
    got = set(map(tuple, outids_f.tolist()))
    _ok = got == expected
    print(f"[{'OK' if _ok else 'FAIL'}] tw/outids: scatter-set "
          f"match={_ok} ({len(got)}/{len(expected)} rows)")
    if not _ok:
        fails.append("tw/outids")
    check("tw/dense", out, ref.numpy(), 1e-4, fails)


verify_subm()
verify_ds()
verify_maxpool()
verify_inverse()
verify_transposed()

print()
print("CPU-VERIFY SUMMARY:",
      "PASS" if not fails else f"FAIL {len(fails)}: {fails}")
sys.exit(1 if fails else 0)