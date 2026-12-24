"""Shared helpers for the spconv-mars functional test suite.

All tests are deterministic (fixed seeds).  The dense references are
independent of the spconv implementation: they use plain torch conv/pool
ops on zero-padded dense volumes, so agreement is a true oracle check.
"""
import numpy as np
import torch


def make_coords(n_pts, grid, batches=2, seed=0, device="cpu"):
    """Deterministic unique random voxel coords [N, ndim+1] (batch, x, y, ...)."""
    g = torch.Generator().manual_seed(seed)
    pts = torch.randint(0, grid, (n_pts * 3, 3), dtype=torch.int32,
                        generator=g)
    pts = torch.unique(pts, dim=0)[:n_pts]
    n = pts.shape[0]
    b = torch.arange(n, dtype=torch.int32) % batches
    coords = torch.cat([b[:, None], pts], dim=1)
    if device == "cuda":
        coords = coords.to(device)
    return coords, (grid,) * 3


def dense_vol(feats, coords, spatial_shape, batch_size, dtype=torch.float64):
    """Scatter sparse rows onto a zero-padded dense volume [B, *spatial, C].
    The volume is created on the feats device (CPU or CUDA)."""
    feats = torch.as_tensor(feats)
    v = torch.zeros((batch_size,) + tuple(int(s) for s in spatial_shape)
                    + (feats.shape[1],), dtype=dtype, device=feats.device)
    c = torch.as_tensor(coords)
    idx = tuple(c[:, i] for i in range(c.shape[1]))
    v[idx] = torch.as_tensor(feats, dtype=dtype)
    return v


def gather_rows(y, coords):
    """Gather dense volume rows [B, *spatial, C] at sparse coords."""
    c = torch.as_tensor(coords)
    idx = tuple(c[:, i].to(y.device) for i in range(c.shape[1]))
    return y.permute(0, *range(2, y.dim()), 1)[idx]


def w_to_conv3d(W):
    """[Kd, Kh, Kw, Ci, Co] -> torch conv3d weight [Co, Ci, Kd, Kh, Kw]."""
    return torch.as_tensor(W, dtype=torch.float64).permute(4, 3, 0, 1, 2)


def w_to_conv2d(W):
    """[Kh, Kw, Ci, Co] -> torch conv2d weight [Co, Ci, Kh, Kw]."""
    return torch.as_tensor(W, dtype=torch.float64).permute(3, 2, 0, 1)


def w_to_convT3d(W):
    """[Kd, Kh, Kw, Ci, Co] -> conv_transpose3d weight [Ci, Co, Kd, Kh, Kw]."""
    return torch.as_tensor(W, dtype=torch.float64).permute(3, 4, 0, 1, 2)


# --- GPU pytorch-module weight layout: [Co, K..., Ci] (NOT [K..., Ci, Co]) --
# spconv.pytorch modules store weights as [Co, Kd, Kh, Kw, Ci] (3D) /
# [Co, Kh, Kw, Ci] (2D); the CPU (spconvcpu) path uses [K..., Ci, Co].

def gpu_w_to_conv3d(W):
    """[Co, Kd, Kh, Kw, Ci] -> torch conv3d weight [Co, Ci, Kd, Kh, Kw]."""
    return torch.as_tensor(W, dtype=torch.float64).permute(0, 4, 1, 2, 3)


def gpu_w_to_conv2d(W):
    """[Co, Kh, Kw, Ci] -> torch conv2d weight [Co, Ci, Kh, Kw]."""
    return torch.as_tensor(W, dtype=torch.float64).permute(0, 3, 1, 2)


def gpu_w_to_convT3d(W):
    """[Co, Kd, Kh, Kw, Ci] -> conv_transpose3d [Ci, Co, Kd, Kh, Kw]."""
    return torch.as_tensor(W, dtype=torch.float64).permute(4, 0, 1, 2, 3)


def gpu_w_to_convT2d(W):
    """[Co, Kh, Kw, Ci] -> conv_transpose2d [Ci, Co, Kh, Kw]."""
    return torch.as_tensor(W, dtype=torch.float64).permute(3, 0, 1, 2)


def gpu_gw_to_sparse(gW_dense):
    """Dense conv3d wgrad [Co, Ci, Kd, Kh, Kw] -> GPU module layout
    [Co, Kd, Kh, Kw, Ci]."""
    return np.asarray(gW_dense).transpose(0, 2, 3, 4, 1)


def check(name, got, ref, tol, fails=None):
    """Compare two arrays; print result; track failures."""
    got = np.asarray(got, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if got.shape != ref.shape:
        print(f"[FAIL] {name}: shape {got.shape} vs {ref.shape}")
        if fails is not None:
            fails.append(name)
        return False
    m = float(np.abs(got - ref).max()) if got.size else 0.0
    ok = m <= tol
    print(f"[{'OK' if ok else 'FAIL'}] {name}: max_abs={m:.3e} tol={tol:.0e}")
    if not ok and fails is not None:
        fails.append(name)
    return ok


def coord_key(c):
    """Hashable per-row key for coord-join comparisons."""
    c = np.asarray(c).astype(np.int64)
    k = c[:, 0].copy()
    for d in range(1, c.shape[1]):
        k = k * 1000003 + c[:, d]
    return k


def coord_set_compare(name, a_coords, b_coords):
    """Order-insensitive coord-set equality. Returns PASS/FAIL."""
    sa = set(map(tuple, np.asarray(a_coords).tolist()))
    sb = set(map(tuple, np.asarray(b_coords).tolist()))
    ok = sa == sb
    print(f"[{name}] coord-set {'equal' if ok else 'DIFFERENT'} "
          f"({len(sa)}/{len(sb)} rows) -> {'PASS' if ok else 'FAIL'}")
    return ok


def join_compare(name, v_coords, v_out, p_coords, p_out, atol, rtol):
    """Row-order-insensitive comparison by coords join. Returns PASS/FAIL."""
    vk, pk = coord_key(v_coords), coord_key(p_coords)
    vmap = {k: i for i, k in enumerate(vk)}
    p_idx, v_idx = [], []
    for i, k in enumerate(pk):
        if k in vmap:
            p_idx.append(i)
            v_idx.append(vmap[k])
    p_idx, v_idx = np.array(p_idx), np.array(v_idx)
    if len(p_idx) == 0:
        print(f"[{name}] NO COMMON COORDS "
              f"(rows={np.asarray(v_coords).shape[0]}/"
              f"{np.asarray(p_coords).shape[0]}) -> FAIL")
        return False
    a = np.asarray(v_out)[v_idx].astype(np.float64)
    b = np.asarray(p_out)[p_idx].astype(np.float64)
    ae = np.abs(a - b)
    frac = float((ae <= atol + rtol * np.abs(a)).mean())
    ok = frac >= 0.999
    print(f"[{name}] common={len(p_idx)} max_abs={ae.max():.3e} "
          f"allclose_frac={frac:.5f} -> {'PASS' if ok else 'FAIL'}")
    return ok


def direct_compare(name, v, p, atol, rtol):
    """Shape-must-match comparison. Returns PASS/FAIL."""
    a = np.asarray(v).astype(np.float64)
    b = np.asarray(p).astype(np.float64)
    if a.shape != b.shape:
        print(f"[{name}] SHAPE MISMATCH {a.shape} vs {b.shape} -> FAIL")
        return False
    ae = np.abs(a - b)
    frac = float((ae <= atol + rtol * np.abs(a)).mean())
    ok = frac >= 0.999
    print(f"[{name}] shape={a.shape} max_abs={ae.max():.3e} "
          f"allclose_frac={frac:.5f} -> {'PASS' if ok else 'FAIL'}")
    return ok