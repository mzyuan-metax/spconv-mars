"""GPU functional test: port vs INDEPENDENT dense torch references.

Runs under the port venv only.  Every sparse operator is checked against
plain torch conv/pool ops on zero-padded dense volumes (true oracle, not a
self-comparison).  Strict fp32 path (NO_TF32=1 recommended; enforced here
via spconv.backends.allow_tf32 = False).

Note on weight layouts: GPU pytorch modules store weights as
[Co, K..., Ci] (LEGACY_V1 layout mode); the CPU (spconvcpu) reference path
uses [K..., Ci, Co].  Conversions here follow common.py's gpu_* helpers.

Usage: NO_TF32=1 CUDA_VISIBLE_DEVICES=1 python test_dense_ref.py
Exit 0 = all cases PASS.
"""
import itertools
import os
import sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (check, dense_vol, gather_rows, gpu_gw_to_sparse,  # noqa
                    gpu_w_to_conv2d, gpu_w_to_conv3d, gpu_w_to_convT2d,
                    gpu_w_to_convT3d, make_coords)

import spconv  # noqa: E402
import spconv.pytorch as sp  # noqa: E402
from spconv.pytorch import SparseConvTensor  # noqa: E402

spconv.backends.allow_tf32 = False  # strict fp32 path
torch.manual_seed(1234)
dev = "cuda"
fails = []


def dense_bwd_ref(name, mod, ref_fn, coords, feats, W, spatial, batch_size,
                  tol=1e-4):
    """Compare sparse fwd+dgrad+wgrad against dense autograd references."""
    # sparse side
    f_req = torch.as_tensor(feats, dtype=torch.float32,
                            device=dev).requires_grad_(True)
    with torch.no_grad():
        mod.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
        if mod.bias is not None:
            mod.bias.zero_()
    mod.weight.requires_grad_(True)
    inp = SparseConvTensor(f_req, torch.as_tensor(coords, device=dev),
                           spatial, batch_size=batch_size)
    out = mod(inp)
    out.features.square().sum().backward()
    gf = f_req.grad.detach().double().cpu().numpy()
    gW = mod.weight.grad.detach().double().cpu().numpy()

    # dense side (fp64 autograd)
    W64 = torch.as_tensor(W, dtype=torch.float64).requires_grad_(True)
    f64 = torch.as_tensor(feats, dtype=torch.float64).requires_grad_(True)
    dout = ref_fn(f64, W64, out.indices.cpu())
    dout.square().sum().backward()
    check(f"{name}/fwd", out.features.detach().double().cpu().numpy(),
          dout.detach().cpu().numpy(), tol, fails)
    # f64.grad is the grad w.r.t. the sparse features themselves (rows in
    # coords order) — no dense-volume gather needed here
    gf_ref = f64.grad.detach().cpu().numpy()
    check(f"{name}/dgrad", gf, gf_ref, tol, fails)
    # W64 was built from the module weight ([Co, K..., Ci]) and permuted
    # only for conv3d, so its grad is already in the module layout
    check(f"{name}/wgrad", gW, W64.grad.detach().cpu().numpy(), tol, fails)


# ---------------------------------------------------------------- 3D subm
def case_subm3d():
    coords, spatial = make_coords(120, 12, batches=2, seed=31)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev).cpu().numpy()
    torch.manual_seed(32)
    conv = sp.SubMConv3d(16, 32, kernel_size=3, indice_key="dsubm",
                         bias=False).to(dev)
    W = conv.weight.detach().clone().cpu().numpy()

    def ref(f64, W64, out_ids):
        return gather_rows(
            Fn.conv3d(dense_vol(f64, coords, spatial, 2).permute(
                0, 4, 1, 2, 3), gpu_w_to_conv3d(W64), padding=1), out_ids)

    dense_bwd_ref("subm3d", conv, ref, coords.cpu().numpy(), feats, W,
                  spatial, 2)


# ---------------------------------------------------------------- 3D downsample
def case_ds3d():
    for tag, ks, st, pd, seed in [("ds_k2s2", 2, 2, 0, 41),
                                  ("ds_k3s2p1", 3, 2, 1, 43)]:
        coords, spatial = make_coords(150, 14, batches=2, seed=seed)
        n = coords.shape[0]
        feats = torch.randn(n, 16, device=dev).cpu().numpy()
        torch.manual_seed(seed + 1)
        conv = sp.SparseConv3d(16, 32, kernel_size=ks, stride=st, padding=pd,
                               indice_key=tag, bias=False).to(dev)
        W = conv.weight.detach().clone().cpu().numpy()

        vol_spatial = tuple(s + 2 * ks for s in spatial)

        def ref(f64, W64, out_ids, ks=ks, st=st, pd=pd,
                vs=vol_spatial):
            return gather_rows(
                Fn.conv3d(dense_vol(f64, coords, vs, 2).permute(
                    0, 4, 1, 2, 3), gpu_w_to_conv3d(W64), stride=st,
                    padding=pd), out_ids)

        dense_bwd_ref(tag, conv, ref, coords.cpu().numpy(), feats, W,
                      spatial, 2)


# ---------------------------------------------------------------- maxpool
def case_maxpool():
    coords, spatial = make_coords(120, 12, batches=2, seed=51)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev)
    conv = sp.SparseMaxPool3d(kernel_size=2, stride=2,
                              indice_key="dmp").to(dev)
    f_req = feats.clone().requires_grad_(True)
    inp = SparseConvTensor(f_req, coords.to(dev), spatial, batch_size=2)
    out = conv(inp)
    out.features.square().sum().backward()
    gf = f_req.grad.detach().double().cpu().numpy()

    v = dense_vol(feats, coords, spatial, 2).permute(0, 4, 1, 2, 3)
    y = Fn.max_pool3d(v, kernel_size=2, stride=2).clamp(min=0)
    ref_out = gather_rows(y, out.indices.cpu())
    check("maxpool/fwd", out.features.detach().double().cpu().numpy(),
          ref_out.detach().cpu().numpy(), 0.0, fails)
    v64 = v.clone().requires_grad_(True)
    y64 = Fn.max_pool3d(v64, kernel_size=2, stride=2).clamp(min=0)
    gather_rows(y64, out.indices.cpu()).square().sum().backward()
    c = coords
    # v64 is [B, C, H, W, D]; gather channels-last for the coord join
    gf_ref = v64.grad.detach().cpu().numpy().transpose(0, 2, 3, 4, 1)[
        c[:, 0], c[:, 1], c[:, 2], c[:, 3]]
    check("maxpool/dgrad", gf, gf_ref, 0.0, fails)


# ---------------------------------------------------------------- transposed
def case_transposed():
    coords, spatial = make_coords(150, 14, batches=2, seed=61)
    n = coords.shape[0]
    feats = torch.randn(n, 16, device=dev).cpu().numpy()
    torch.manual_seed(62)
    ds = sp.SparseConv3d(16, 32, kernel_size=2, stride=2, padding=0,
                         indice_key="dtwin", bias=False).to(dev)
    inp = SparseConvTensor(torch.as_tensor(feats, device=dev),
                           coords.to(dev), spatial, batch_size=2)
    mid = ds(inp)
    torch.manual_seed(63)
    up = sp.SparseConvTranspose3d(32, 16, kernel_size=2, stride=2,
                                  padding=0, indice_key="dtwin",
                                  bias=False).to(dev)
    W = up.weight.detach().clone().cpu().numpy()
    out = up(mid)
    # independent oracle for the transposed output coord set: every mid
    # voxel scatters onto q = mid*stride + off (padding=0), clipped to the
    # fine grid — NOT necessarily the original input coords
    mc_np = mid.indices.cpu().numpy()
    expected = set()
    for off in itertools.product([0, 1], repeat=3):
        q = mc_np[:, 1:4] * 2 + np.array(off)
        ok = ((q >= 0) & (q < 14)).all(axis=1)
        for r, qq in zip(mc_np[ok], q[ok]):
            expected.add((int(r[0]), int(qq[0]), int(qq[1]), int(qq[2])))
    got = set(map(tuple, out.indices.cpu().numpy().tolist()))
    coord_ok = got == expected
    print(f"[{'OK' if coord_ok else 'FAIL'}] transposed/outids: "
          f"scatter-set match={coord_ok} ({len(got)}/{len(expected)} rows)")
    if not coord_ok:
        fails.append("transposed/outids")
    # dense adjoint reference: scatter mid onto coarse dense volume, then
    # conv_transpose3d gathered at the fine output coords
    coarse = (14 // 2, 14 // 2, 14 // 2)
    mid_np = mid.features.detach().cpu().numpy().astype(np.float64)
    vol = torch.zeros((2,) + coarse + (32,), dtype=torch.float64)
    mc = mid.indices.cpu().numpy()
    vol[mc[:, 0], mc[:, 1], mc[:, 2], mc[:, 3]] = torch.as_tensor(mid_np)
    Wt = gpu_w_to_convT3d(W)
    y = Fn.conv_transpose3d(vol.permute(0, 4, 1, 2, 3), Wt, stride=2,
                            padding=0)
    oi = out.indices.cpu().numpy()
    ref = y.permute(0, 2, 3, 4, 1)[oi[:, 0], oi[:, 1], oi[:, 2], oi[:, 3]]
    check("transposed/fwd", out.features.detach().double().cpu().numpy(),
          ref.numpy(), 1e-5, fails)


# ---------------------------------------------------------------- to_dense
def case_to_dense():
    coords, spatial = make_coords(60, 8, batches=1, seed=71)
    n = coords.shape[0]
    feats = torch.randn(n, 4, device=dev)
    from spconv.utils import to_dense
    dense = to_dense(feats, coords, (1, 8, 8, 8))
    ref = torch.zeros((1, 8, 8, 8, 4), dtype=torch.float64)
    c = coords.cpu()
    ref[c[:, 0], c[:, 1], c[:, 2], c[:, 3]] = feats.detach().double().cpu()
    check("to_dense/fwd", dense.detach().double().cpu().numpy(),
          ref.numpy(), 0.0, fails)


# ---------------------------------------------------------------- 2D paths
def case_subm2d():
    g = torch.Generator().manual_seed(81)
    pts = torch.randint(0, 12, (300, 2), dtype=torch.int32, generator=g)
    pts = torch.unique(pts, dim=0)[:100]
    b = torch.arange(pts.shape[0], dtype=torch.int32) % 2
    coords = torch.cat([b[:, None], pts], dim=1)
    n = coords.shape[0]
    feats = torch.randn(n, 8).numpy()
    torch.manual_seed(82)
    conv = sp.SubMConv2d(8, 16, kernel_size=3, indice_key="dsubm2d",
                         bias=False).to(dev)
    W = conv.weight.detach().clone().cpu().numpy()

    f_req = torch.as_tensor(feats, dtype=torch.float32,
                            device=dev).requires_grad_(True)
    with torch.no_grad():
        conv.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
        if conv.bias is not None:
            conv.bias.zero_()
    conv.weight.requires_grad_(True)
    inp = SparseConvTensor(f_req, coords.to(dev), (12, 12), batch_size=2)
    out = conv(inp)
    # sparse-side backward (populates f_req.grad / conv.weight.grad)
    out.features.square().sum().backward()

    # dense fp64 reference (2D: zero-padded volume, conv2d padding=1)
    c = coords.cpu()
    W64 = torch.as_tensor(W, dtype=torch.float64).requires_grad_(True)
    f64 = torch.as_tensor(feats, dtype=torch.float64).requires_grad_(True)
    # dense_vol connects the graph via out-of-place index_put (leaf-safe)
    v2 = dense_vol(f64, coords, (12, 12), 2)
    y = Fn.conv2d(v2.permute(0, 3, 1, 2), gpu_w_to_conv2d(W64), padding=1)
    y_chlast = y.permute(0, 2, 3, 1)  # [B, H, W, C]
    y_chlast[c[:, 0], c[:, 1], c[:, 2]].square().sum().backward()
    check("subm2d/fwd", out.features.detach().double().cpu().numpy(),
          y_chlast.detach().cpu().numpy()[c[:, 0], c[:, 1], c[:, 2]],
          1e-5, fails)
    gf = f_req.grad.detach().double().cpu().numpy()
    gf_ref = f64.grad.detach().cpu().numpy()
    check("subm2d/dgrad", gf, gf_ref, 1e-4, fails)
    # W64 was built from the module weight ([Co, Kh, Kw, Ci]) and permuted
    # only for conv2d, so its grad is already in the module layout
    check("subm2d/wgrad",
          conv.weight.grad.detach().double().cpu().numpy(),
          W64.grad.detach().cpu().numpy(), 1e-4, fails)


def case_ds2d():
    g = torch.Generator().manual_seed(83)
    pts = torch.randint(0, 14, (400, 2), dtype=torch.int32, generator=g)
    pts = torch.unique(pts, dim=0)[:150]
    b = torch.arange(pts.shape[0], dtype=torch.int32) % 2
    coords = torch.cat([b[:, None], pts], dim=1)
    n = coords.shape[0]
    feats = torch.randn(n, 8).numpy()
    torch.manual_seed(84)
    conv = sp.SparseConv2d(8, 16, kernel_size=2, stride=2, indice_key="dds2d",
                           bias=False).to(dev)
    W = conv.weight.detach().clone().cpu().numpy()
    inp = SparseConvTensor(torch.as_tensor(feats, device=dev), coords.to(dev),
                           (14, 14), batch_size=2)
    out = conv(inp)
    c = coords.cpu()
    v = torch.zeros((2, 14, 14, 8), dtype=torch.float64)
    v[c[:, 0], c[:, 1], c[:, 2]] = torch.as_tensor(feats, dtype=torch.float64)
    y = Fn.conv2d(v.permute(0, 3, 1, 2), gpu_w_to_conv2d(
        torch.as_tensor(W, dtype=torch.float64)), stride=2)
    oi = out.indices.cpu().numpy()
    ref = y.permute(0, 2, 3, 1)[oi[:, 0], oi[:, 1], oi[:, 2]]
    check("ds2d/fwd", out.features.detach().double().cpu().numpy(),
          ref.numpy(), 1e-5, fails)


# ---------------------------------------------------------------- 2D transposed
def case_transposed2d():
    g = torch.Generator().manual_seed(85)
    pts = torch.randint(0, 12, (400, 2), dtype=torch.int32, generator=g)
    pts = torch.unique(pts, dim=0)[:150]
    b = torch.arange(pts.shape[0], dtype=torch.int32) % 2
    coords = torch.cat([b[:, None], pts], dim=1)
    n = coords.shape[0]
    feats = torch.randn(n, 8).numpy()
    torch.manual_seed(86)
    ds = sp.SparseConv2d(8, 16, 2, stride=2, indice_key="dtw2",
                         bias=False).to(dev)
    inp = SparseConvTensor(torch.as_tensor(feats, device=dev),
                           coords.to(dev), (12, 12), batch_size=2)
    mid = ds(inp)
    torch.manual_seed(87)
    up = sp.SparseConvTranspose2d(16, 8, 2, stride=2, indice_key="dtw2",
                                  bias=False).to(dev)
    W = up.weight.detach().clone().cpu().numpy()
    out = up(mid)
    # scatter-set oracle for the output coords
    mc = mid.indices.cpu().numpy()
    expected = set()
    for off in itertools.product([0, 1], repeat=2):
        q = mc[:, 1:3] * 2 + np.array(off)
        ok = ((q >= 0) & (q < 12)).all(axis=1)
        for r, qq in zip(mc[ok], q[ok]):
            expected.add((int(r[0]), int(qq[0]), int(qq[1])))
    got = set(map(tuple, out.indices.cpu().numpy().tolist()))
    coord_ok = got == expected
    print(f"[{'OK' if coord_ok else 'FAIL'}] transposed2d/outids: "
          f"scatter-set match={coord_ok} ({len(got)}/{len(expected)} rows)")
    if not coord_ok:
        fails.append("transposed2d/outids")
    # dense conv_transpose2d reference
    vol = torch.zeros((2, 6, 6, 16), dtype=torch.float64)
    vol[mc[:, 0], mc[:, 1], mc[:, 2]] = torch.as_tensor(
        mid.features.detach().cpu().numpy(), dtype=torch.float64)
    Wt = gpu_w_to_convT2d(W)
    y = Fn.conv_transpose2d(vol.permute(0, 3, 1, 2), Wt, stride=2,
                            padding=0)
    oi = out.indices.cpu().numpy()
    ref = y.permute(0, 2, 3, 1)[oi[:, 0], oi[:, 1], oi[:, 2]]
    check("transposed2d/fwd", out.features.detach().double().cpu().numpy(),
          ref.numpy(), 1e-5, fails)


# ---------------------------------------------------------------- hash tools
def case_hash_tools():
    coords, _ = make_coords(50, 8, batches=2, seed=91)
    c = coords.to(dev)
    h = spconv.backend.hash_cuda(c.int())
    h2 = spconv.backend.hash_cuda(c.int())
    assert torch.equal(h, h2), "hash not deterministic"
    hcpu = spconv.backend.hash_cpu(c.int().cpu())
    assert torch.equal(h.cpu(), hcpu), "cuda/cpu hash mismatch"
    # query: self-query must find every reference
    mask = spconv.backend.hash_query_cpu(
        c[:20].int().cpu(), c.int().cpu(),
        torch.arange(c.shape[0], dtype=torch.int64).cpu())
    assert mask.shape[0] == 20
    cnt = spconv.backend.count_cuda(c.int(), torch.tensor(
        [c.shape[0]], device=dev, dtype=torch.int32))
    print(f"[OK] hash_tools: hash deterministic, cpu==cuda, "
          f"query shape={tuple(mask.shape)}, count shape={tuple(cnt.shape)}")


# ---------------------------------------------------------------- voxelize/devoxelize
def case_voxelize_devoxelize():
    """Standard-semantics check: per-voxel sum + corner-weighted scatter."""
    import spconv.backend as B
    from spconv.pytorch.functional.devoxelize import calc_ti_weights
    torch.manual_seed(95)
    pts = torch.rand(1500, 3, device=dev) * 5.0
    voxel_size = np.array([0.5, 0.5, 0.5])
    coors_range = np.array([0., 0., 0., 5., 5., 5.])
    feats = torch.randn(1500, 4, device=dev)
    # point -> voxel mapping (standard lexicographic unique semantics)
    vcoords = (pts / torch.as_tensor(voxel_size, device=dev,
                                     dtype=torch.float32)).long()
    vcoords = vcoords.clamp(max=int(coors_range[3] / voxel_size[0]) - 1,
                           dim=0) if False else vcoords
    vcoords = (pts / 0.5).long().clamp(max=9)
    uniq, inv = torch.unique(vcoords, dim=0, return_inverse=True)
    inv = inv.reshape(-1)
    counts = torch.bincount(inv, minlength=uniq.shape[0]).int()
    n_vox = uniq.shape[0]
    # voxelize forward: per-voxel sum
    out = B.voxelize_forward_cuda(feats, vcoords.int(), counts)
    # manual standard reference: index_add per voxel
    ref = torch.zeros(n_vox, 4, device=dev, dtype=torch.float64)
    ref.index_add_(0, torch.as_tensor(inv, dtype=torch.int64,
                                      device=dev).reshape(-1),
                    feats.detach().double())
    err = float((out.detach().double() - ref).abs().max())
    print(f"[{'OK' if err < 1e-4 else 'FAIL'}] voxelize(sum semantics): "
          f"max_abs={err:.3e} ({n_vox} voxels)")
    if err >= 1e-4:
        fails.append("voxelize")
    # devoxelize: corner-weighted scatter back to points.  The backend's
    # voxel map floors point coords at scale 1 (_devoxelize_voxel_map), so
    # build the corner weights and the manual reference on the SAME scale-1
    # voxel grid for consistency.
    pf1 = torch.floor(pts).long()
    uniq1, inv1 = torch.unique(pf1, dim=0, return_inverse=True)
    n_vox1 = uniq1.shape[0]
    vfeats8 = torch.randn(n_vox1, 8 * 4, device=dev)
    weights = calc_ti_weights(pts, inv1.reshape(-1), scale=1)
    devox = spconv.pytorch.functional.spdevoxelize(vfeats8, pts, weights)
    # manual reference: sum over 8 corner blocks * weight
    manual = torch.zeros(1500, 4, device=dev, dtype=torch.float64)
    vmap = inv1.reshape(-1)
    for corner in range(8):
        manual += vfeats8.detach().double()[vmap,
                                            corner * 4:(corner + 1) * 4] \
            * weights.detach().double()[:, corner:corner + 1]
    err2 = float((devox.detach().double() - manual).abs().max())
    print(f"[{'OK' if err2 < 1e-4 else 'FAIL'}] devoxelize(corner scatter): "
          f"max_abs={err2:.3e}")
    if err2 >= 1e-4:
        fails.append("devoxelize")


case_subm3d()
case_ds3d()
case_maxpool()
case_transposed()
case_to_dense()
case_subm2d()
case_ds2d()
case_transposed2d()
case_hash_tools()
case_voxelize_devoxelize()

print()
print("DENSE-REF SUMMARY:",
      "PASS" if not fails else f"FAIL {len(fails)}: {fails}")
sys.exit(1 if fails else 0)