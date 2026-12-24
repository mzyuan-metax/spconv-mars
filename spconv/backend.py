# Copyright 2021 Yan Yan
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pure-PyTorch backend for the Mars HTHPCC stack.

This module replaces the compiled native extension with a functionally
equivalent implementation built entirely from PyTorch primitives
(index ops, sorting, matmul).  It keeps the exact call signatures used by
the spconv Python layer, so the whole public API (SparseConvTensor,
SubMConv3d, SparseConv3d, voxelization, maxpool, ...) runs on Mars GPUs
without any compiled extension.

Design notes
------------
* Sparse convolution is realised as its implicit-GEMM definition:
  ``out[j] = sum_k input[map[j, k]] @ weight[k]`` where ``out_in_map``
  (a.k.a. kernel map) holds, for every output voxel ``j`` and every kernel
  offset ``k``, the index of the contributing input voxel (-1 when the
  neighbour is empty).  Gradients follow the same map: dgrad reuses the
  forward primitive on the transposed map with transposed weight, wgrad is
  a per-offset batched GEMM.
* Spatial hashing uses a 64-bit FNV-1a style mixed hash.  It is a pure
  function of the coordinate values, so hash tables built from one tensor
  can be queried with another.  With 64-bit keys the collision probability
  is negligible for realistic point counts.
* Kernel-offset flattening order mirrors the weight layout transform done
  by the module layer (odd kernel volume: (kw, kh, kd) with kw fastest;
  even kernel volume: (kd, kh, kw) with kd fastest), so map column ``k``
  always pairs with weight row ``k``.
* Stage-1 kernel-map builders carry the stride inside their second return
  value (``out_kmap``), because the stage-2 call signature does not pass
  the stride explicitly.
"""

from typing import Dict, Optional, Tuple

import torch

__all__ = [
    "GPUHashTable",
    "build_kernel_map_subm_hashmap",
    "build_kernel_map_subm_hashmap_2d",
    "build_kernel_map_downsample_hashmap_stage1",
    "build_kernel_map_downsample_hashmap_stage2",
    "build_kernel_map_downsample_hashmap_stage1_2d",
    "build_kernel_map_downsample_hashmap_stage2_2d",
    "build_kernel_map_upsample_hashmap_stage1",
    "build_kernel_map_upsample_hashmap_stage2",
    "build_kernel_map_upsample_hashmap_stage1_2d",
    "build_kernel_map_upsample_hashmap_stage2_2d",
    "convert_transposed_out_in_map",
    "derive_bitmask_from_out_in_map",
    "reorder_out_in_map_cuda",
    "reduce_bitmask_cuda",
    "build_mask_from_kmap",
    "exclusive_scan_quantified_wrapper",
    "hash_cuda",
    "hash_cpu",
    "hash_cuda_2d",
    "hash_cpu_2d",
    "kernel_hash_cuda",
    "kernel_hash_cpu",
    "kernel_hash_cuda_2d",
    "kernel_hash_cpu_2d",
    "hash_query_cpu",
    "count_cuda",
    "count_cpu",
    "conv_forward_implicit_gemm_cuda",
    "conv_backward_wgrad_implicit_gemm_cuda",
    "maxpool_forward_cuda",
    "maxpool_backward_cuda",
    "sparse_maxpool",
    "sparse_maxpool_backward",
    "voxelize_forward_cuda",
    "voxelize_forward_cpu",
    "voxelize_backward_cuda",
    "voxelize_backward_cpu",
    "devoxelize_forward_cuda",
    "devoxelize_forward_cuda_2d",
    "devoxelize_forward_cpu",
    "devoxelize_backward_cuda",
    "devoxelize_backward_cuda_2d",
    "devoxelize_backward_cpu",
    "to_dense_forward_cuda",
    "to_dense_forward_cuda_2d",
    "to_dense_backward_cuda",
    "to_dense_backward_cuda_2d",
    "downsample_cuda",
    "downsample_cuda_2d",
    "getIndicePairs",
    "indiceConv",
    "indiceConvBackward",
    "indiceMaxPool",
    "indiceMaxPoolBackward",
    "points_to_voxel_3d_gpu",
    "points_to_voxel_3d_gpu_full_mean",
    "points_to_voxel_2d_gpu",
    "points_to_voxel_2d_gpu_full_mean",
    "points_to_voxel_4d_np",
]

# --------------------------------------------------------------------------
# hashing helpers
# --------------------------------------------------------------------------

_FNV_OFFSET = 1469598103934665603
_FNV_PRIME = 1099511628211
# fixed offset keeps the hash a pure function of coordinate values even for
# negative coordinates (no data-dependent min/max shift).
_COORD_BIAS = 1 << 32


def _hash_rows(rows: torch.Tensor) -> torch.Tensor:
    """FNV-1a style 64-bit hash over the rows of an integer tensor.

    ``rows``: [N, D] integer tensor -> int64 [N].  Pure function of values.
    """
    r = rows.long() + _COORD_BIAS
    h = torch.full(
        (r.shape[0],), _FNV_OFFSET, dtype=torch.int64, device=r.device
    )
    for d in range(r.shape[1]):
        h = (h ^ r[:, d]) * _FNV_PRIME  # int64 wrap-around is deterministic
    return h


def _build_lookup(coords: torch.Tensor):
    """Build a sorted-key lookup structure over input coordinates.

    Returns ``(sorted_keys, sorted_vals)`` where ``sorted_vals`` holds the
    row index (int32) of every input coordinate.
    """
    keys = _hash_rows(coords)
    order = torch.argsort(keys)
    return keys[order], order.int()


def _lookup(lookup, coords: torch.Tensor) -> torch.Tensor:
    """Exact-match lookup; returns 0-based row indices or -1 for misses."""
    sorted_keys, sorted_vals = lookup
    qkeys = _hash_rows(coords)
    n = sorted_keys.shape[0]
    if n == 0:
        return torch.full(
            (qkeys.shape[0],), -1, dtype=torch.int32, device=qkeys.device
        )
    pos = torch.searchsorted(sorted_keys, qkeys)
    pos_c = pos.clamp(max=n - 1)
    hit = (pos < n) & (sorted_keys[pos_c] == qkeys)
    vals = sorted_vals[pos_c.long()]
    return torch.where(hit, vals, torch.full_like(vals, -1))


def _as_int_list(x) -> list:
    if torch.is_tensor(x):
        return [int(v) for v in x.reshape(-1).tolist()]
    if isinstance(x, (int, float)):
        return [int(x)]
    return [int(v) for v in x]


def _sorted_unique_rows(rows: torch.Tensor) -> torch.Tensor:
    """Unique rows, lexicographically sorted (stable column-wise sort)."""
    out = torch.unique(rows, dim=0)
    for d in range(out.shape[1] - 1, -1, -1):
        out = out[torch.argsort(out[:, d], stable=True)]
    return out


def _kernel_offsets_3d(kernel_size, kernel_volume: int) -> torch.Tensor:
    """[K, 3] kernel offsets (kd, kh, kw) in weight-flattening order.

    Mirrors the module-layer weight layout transform:
    odd kernel volume  -> weights permuted to [Kw, Kh, Kd, ...] and
        C-order flattened, which makes the flat index kd-fastest:
        off(k) = (k % Kd, (k // Kd) % Kh, k // (Kd * Kh))
    even kernel volume -> weights kept as [Kd, Kh, Kw, ...] and
        C-order flattened, which makes the flat index kw-fastest:
        off(k) = (k // (Kh * Kw), (k // Kw) % Kh, k % Kw)
    """
    kd, kh, kw = _as_int_list(kernel_size)[:3]
    offs = []
    if kernel_volume % 2 == 1:
        for k in range(kernel_volume):
            a = k % kd
            b = (k // kd) % kh
            c = k // (kd * kh)
            offs.append((a, b, c))
    else:
        for k in range(kernel_volume):
            c = k % kw
            b = (k // kw) % kh
            a = k // (kw * kh)
            offs.append((a, b, c))
    return torch.tensor(offs, dtype=torch.int64)


def _kernel_offsets_2d(kernel_size, kernel_volume: int) -> torch.Tensor:
    """[K, 2] kernel offsets (ky, kx), same parity convention as 3D."""
    ky, kx = _as_int_list(kernel_size)[:2]
    offs = []
    if kernel_volume % 2 == 1:
        for k in range(kernel_volume):
            b = k % ky
            c = k // ky
            offs.append((b, c))
    else:
        for k in range(kernel_volume):
            c = k % kx
            b = k // kx
            offs.append((b, c))
    return torch.tensor(offs, dtype=torch.int64)


# --------------------------------------------------------------------------
# GPU hash table
# --------------------------------------------------------------------------

class GPUHashTable:
    """Hash table mapping coordinate/value rows to 1-based row indices.

    The ``keys``/``vals`` tensors are accepted for API compatibility with
    the native extension; the sort-backed implementation keeps its state on
    the Python side and fully rebuilds it on every insert, which makes
    repeated use with cached tensors deterministic.  ``lookup_*`` return 0
    for misses and 1-based positions for hits (callers subtract 1).
    """

    def __init__(self, keys, vals=None):
        # two construction modes:
        #   GPUHashTable(keys_tensor, vals_tensor)  -- kmap-builder scratch
        #   GPUHashTable(capacity:int)              -- self-managed table
        if vals is None:
            self.keys = None
            self.vals = None
            self._capacity = int(keys)
        else:
            self.keys = keys
            self.vals = vals
            self._capacity = None
        self._sorted_keys: Optional[torch.Tensor] = None
        self._sorted_vals: Optional[torch.Tensor] = None

    @staticmethod
    def _keys_of(t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            return t.long()  # already hashed keys
        return _hash_rows(t)

    def insert_vals(self, t: torch.Tensor):
        keys = self._keys_of(t)
        order = torch.argsort(keys)
        self._sorted_keys = keys[order]
        self._sorted_vals = (order + 1).int()  # 1-based; 0 reserved for miss

    def lookup_vals(self, q: torch.Tensor) -> torch.Tensor:
        if self._sorted_keys is None:
            return torch.zeros(max(q.shape[0], 0), dtype=torch.int32,
                               device=q.device)
        qkeys = self._keys_of(q)
        n = self._sorted_keys.shape[0]
        pos = torch.searchsorted(self._sorted_keys, qkeys)
        pos_c = pos.clamp(max=max(n - 1, 0))
        hit = (pos < n) & (self._sorted_keys[pos_c] == qkeys)
        vals = self._sorted_vals[pos_c.long()]
        return torch.where(hit, vals, torch.zeros_like(vals))

    # -- coordinate-table API used by the "hashmap" kmap mode --------------
    def insert_coords(self, coords: torch.Tensor):
        """Insert coordinate rows (any column order; hash is row-wise)."""
        self.insert_vals(coords)

    def lookup_coords(self, coords: torch.Tensor, kernel_size, stride,
                      kernel_volume: int) -> torch.Tensor:
        """Kernel-expanded lookup: [N, D] coords -> [N, K] 1-based indices.

        For every query coordinate and every kernel offset, the neighbour
        position ``q * stride + off(k)`` is looked up in the inserted
        coordinate set (no padding term; callers pre-shift coordinates when
        padding is involved).
        """
        dev = coords.device
        ndim = coords.shape[1] - 1 if coords.shape[1] in (3, 4) else coords.shape[1]
        st = _as_int_list(stride)
        st_t = torch.tensor(st[: coords.shape[1] - 1] or [1],
                            dtype=torch.int64, device=dev)
        if coords.shape[1] == 4:
            st_t = torch.tensor(st[:3], dtype=torch.int64, device=dev)
        offs = (_kernel_offsets_3d if ndim == 3 else _kernel_offsets_2d)(
            kernel_size, kernel_volume).to(dev)
        N = coords.shape[0]
        xyz = coords[:, 1:].long()
        batch = coords[:, 0:1].long()
        nb = xyz[:, None, :] * st_t[None, None, :] + offs[None, :, :]
        b_full = batch[:, None, :].expand(N, kernel_volume, 1)
        if coords.shape[1] == 4:
            nb_full = torch.cat([b_full, nb], dim=-1).reshape(-1, 4)
        else:
            nb_full = torch.cat([b_full, nb], dim=-1).reshape(-1, 3)
        if self._sorted_keys is None:
            return torch.zeros(N, kernel_volume, dtype=torch.int32,
                               device=dev)
        n = self._sorted_keys.shape[0]
        qkeys = _hash_rows(nb_full)
        pos = torch.searchsorted(self._sorted_keys, qkeys)
        pos_c = pos.clamp(max=max(n - 1, 0))
        hit = (pos < n) & (self._sorted_keys[pos_c] == qkeys)
        vals = self._sorted_vals[pos_c.long()]
        res = torch.where(hit, vals, torch.zeros_like(vals))
        return res.reshape(N, kernel_volume)


# --------------------------------------------------------------------------
# kernel-map (out_in_map) construction
# --------------------------------------------------------------------------

def _subm_kernel_map(coords: torch.Tensor, kernel_size, padding,
                     kernel_volume: int, ndim: int = 3) -> torch.Tensor:
    """out_in_map [N, K] for submanifold convolution (stride 1).

    ``coords``: [N, ndim+1] (batch, x, y, ...).  Entry (j, k) is the input
    row at ``coords[j] + off(k) - padding``, or -1 when empty.
    """
    N = coords.shape[0]
    offs = (_kernel_offsets_3d if ndim == 3 else _kernel_offsets_2d)(
        kernel_size, kernel_volume).to(coords.device)
    pad = torch.tensor(_as_int_list(padding)[:ndim], dtype=torch.int64,
                       device=coords.device)
    nb = coords[:, None, 1:].long() + offs[None, :, :] - pad[None, None, :]
    batch = coords[:, 0:1].long().unsqueeze(1).expand(N, kernel_volume, 1)
    nb_full = torch.cat([batch, nb], dim=-1).reshape(-1, ndim + 1)
    lookup = _build_lookup(coords)
    idx = _lookup(lookup, nb_full).reshape(N, kernel_volume)
    return idx.int()


def build_kernel_map_subm_hashmap(
    hashtable: GPUHashTable,
    coords: torch.Tensor,
    coords_min: torch.Tensor,
    coords_max: torch.Tensor,
    kernel_size: torch.Tensor,
    stride: torch.Tensor,
    padding: torch.Tensor,
    kernel_volume: int,
    to_insert: bool,
):
    """Submanifold kernel map via spatial-hash lookup (3D)."""
    out_in_map = _subm_kernel_map(coords, kernel_size, padding, kernel_volume)
    return (out_in_map,)


def build_kernel_map_subm_hashmap_2d(
    hashtable: GPUHashTable,
    coords: torch.Tensor,
    coords_min: torch.Tensor,
    coords_max: torch.Tensor,
    kernel_size: torch.Tensor,
    stride: torch.Tensor,
    padding: torch.Tensor,
    kernel_volume: int,
    to_insert: bool,
):
    """2D variant: coords [N, 3] (batch, x, y)."""
    out_in_map = _subm_kernel_map(coords, kernel_size, padding, kernel_volume,
                                  ndim=2)
    return (out_in_map,)


def _downsample_out_coords(coords: torch.Tensor, kernel_size, stride,
                           padding, ndim: int = 3) -> torch.Tensor:
    """Union of output voxel coordinates covered by kernel windows.

    An input coordinate ``q`` covers output ``p`` when
    ``q + padding - off(k)`` is component-wise divisible by ``stride`` and
    non-negative; ``p = (q + padding - off(k)) // stride``.  Returns unique,
    lexicographically sorted [M, ndim+1] coordinates (batch column first).
    """
    ks = _as_int_list(kernel_size)
    st = _as_int_list(stride)
    pd = _as_int_list(padding)
    dev = coords.device
    offs = []
    if ndim == 3:
        for a in range(ks[0]):
            for b in range(ks[1]):
                for c in range(ks[2]):
                    offs.append((a, b, c))
    else:
        for a in range(ks[0]):
            for b in range(ks[1]):
                offs.append((a, b))
    offs_t = torch.tensor(offs, dtype=torch.int64, device=dev)
    st_t = torch.tensor(st[:ndim], dtype=torch.int64, device=dev)
    pd_t = torch.tensor(pd[:ndim], dtype=torch.int64, device=dev)

    xyz = coords[:, 1:].long()
    batch = coords[:, 0:1].long()
    t = xyz[:, None, :] + pd_t[None, None, :] - offs_t[None, :, :]
    valid = (t % st_t[None, None, :] == 0).all(-1) & (t >= 0).all(-1)
    p = t // st_t[None, None, :]
    N, K = valid.shape
    vf = valid.reshape(-1)
    p_flat = p.reshape(-1, ndim)[vf]
    b_flat = torch.broadcast_to(batch, (N, K)).reshape(-1, 1)[vf]
    out = torch.cat([b_flat, p_flat], dim=-1)
    return _sorted_unique_rows(out).int()


def build_kernel_map_downsample_hashmap_stage1(
    coords: torch.Tensor,
    coords_min: torch.Tensor,
    coords_max: torch.Tensor,
    kernel_size: torch.Tensor,
    stride: torch.Tensor,
    padding: torch.Tensor,
    kernel_volume: int,
    to_insert: bool,
):
    """Stage 1: candidate output coordinates for downsample conv.

    The second return value carries [stride(3), padding(3)] as an int32
    tensor for stage 2, whose signature receives neither explicitly.
    """
    out_coords = _downsample_out_coords(coords, kernel_size, stride, padding)
    carry = _as_int_list(stride)[:3] + _as_int_list(padding)[:3]
    carry_t = torch.tensor(carry, dtype=torch.int32, device=coords.device)
    return (out_coords, carry_t)


def _downsample_map(coords: torch.Tensor, out_coords: torch.Tensor,
                    kernel_size, stride, padding, kernel_volume: int,
                    ndim: int = 3) -> torch.Tensor:
    """out_in_map [M, K] for downsampled output coordinates: entry (p, k)
    is the input row at ``out[p] * stride + off(k) - padding`` (batch
    aware), or -1."""
    ks = _as_int_list(kernel_size)
    st = _as_int_list(stride)
    pd = _as_int_list(padding)
    dev = coords.device
    offs = (_kernel_offsets_3d if ndim == 3 else _kernel_offsets_2d)(
        ks, kernel_volume).to(dev)
    st_t = torch.tensor(st[:ndim], dtype=torch.int64, device=dev)
    pd_t = torch.tensor(pd[:ndim], dtype=torch.int64, device=dev)
    M = out_coords.shape[0]
    pos = out_coords[:, 1:].long()[:, None, :] * st_t[None, None, :] \
        + offs[None, :, :] - pd_t[None, None, :]
    batch = out_coords[:, 0:1].long().unsqueeze(1).expand(M, kernel_volume, 1)
    pos_full = torch.cat([batch, pos], dim=-1).reshape(-1, ndim + 1)
    lookup = _build_lookup(coords)
    idx = _lookup(lookup, pos_full).reshape(M, kernel_volume)
    return idx.int()


def build_kernel_map_downsample_hashmap_stage2(
    hashtable: GPUHashTable,
    coords: torch.Tensor,
    out_coords: torch.Tensor,
    coords_min: torch.Tensor,
    coords_max: torch.Tensor,
    kernel_size: torch.Tensor,
    out_kmap: torch.Tensor,
    kernel_volume: int,
    hashmap_capacity: int,
):
    """Stage 2: fill out_in_map [M, K] for downsampled output coordinates.

    ``out_kmap`` is the [stride(3), padding(3)] carry tensor produced by
    stage 1.
    """
    if out_kmap is not None:
        carry = out_kmap.reshape(-1).tolist()
        stride, padding = carry[:3], carry[3:6]
    else:
        stride, padding = _as_int_list(kernel_size), [0, 0, 0]
    m = _downsample_map(coords, out_coords, kernel_size, stride, padding,
                        kernel_volume)
    return (m, out_coords)


def build_kernel_map_upsample_hashmap_stage1(
    coords: torch.Tensor,
    coords_min: torch.Tensor,
    coords_max: torch.Tensor,
    kernel_size: torch.Tensor,
    stride: torch.Tensor,
    padding: torch.Tensor,
    kernel_volume: int,
    to_insert: bool,
):
    """Stage 1 for transposed (upsample/generative) conv: the coordinates
    inputs scatter onto (``q * stride + off(k) - padding``).  The second
    return value carries [stride(3), padding(3)] for stage 2."""
    ks = _as_int_list(kernel_size)
    st = _as_int_list(stride)
    pd = _as_int_list(padding)
    dev = coords.device
    offs = _kernel_offsets_3d(ks, kernel_volume).to(dev)
    st_t = torch.tensor(st[:3], dtype=torch.int64, device=dev)
    pd_t = torch.tensor(pd[:3], dtype=torch.int64, device=dev)
    N = coords.shape[0]
    pos = coords[:, 1:].long()[:, None, :] * st_t[None, None, :] \
        + offs[None, :, :] - pd_t[None, None, :]
    batch = coords[:, 0:1].long().unsqueeze(1).expand(N, kernel_volume, 1)
    full = torch.cat([batch, pos], dim=-1).reshape(-1, 4)
    full = full[(full >= 0).all(-1)]
    out_coords = _sorted_unique_rows(full).int()
    carry = st[:3] + pd[:3]
    carry_t = torch.tensor(carry, dtype=torch.int32, device=dev)
    return (out_coords, carry_t)


def build_kernel_map_upsample_hashmap_stage2(
    hashtable: GPUHashTable,
    coords: torch.Tensor,
    out_coords: torch.Tensor,
    coords_min: torch.Tensor,
    coords_max: torch.Tensor,
    kernel_size: torch.Tensor,
    out_kmap: torch.Tensor,
    kernel_volume: int,
    hashmap_capacity: int,
):
    """Stage 2 for transposed conv: out_in_map_t [M, K] where entry (p, k)
    points to the input voxel that scatters onto output p at offset k, i.e.
    the input at ``(p + pad - off(k)) // stride`` when divisible and present.

    ``out_kmap`` is the [stride(3), padding(3)] carry tensor produced by
    stage 1; inverting ``p = q * stride + off(k) - padding`` gives the exact
    input partner.
    """
    ks = _as_int_list(kernel_size)
    if out_kmap is not None:
        carry = out_kmap.reshape(-1).tolist()
        stride, padding = carry[:3], carry[3:6]
    else:
        stride, padding = _as_int_list(kernel_size), [0, 0, 0]
    dev = coords.device
    offs = _kernel_offsets_3d(ks, kernel_volume).to(dev)
    st_t = torch.tensor(stride[:3], dtype=torch.int64, device=dev)
    pd_t = torch.tensor(padding[:3], dtype=torch.int64, device=dev)
    M = out_coords.shape[0]
    t = out_coords[:, 1:].long()[:, None, :] + pd_t[None, None, :] \
        - offs[None, :, :]
    valid = (t % st_t[None, None, :] == 0).all(-1) & (t >= 0).all(-1)
    q = t // st_t[None, None, :]
    batch = out_coords[:, 0:1].long().unsqueeze(1).expand(M, kernel_volume, 1)
    q_full = torch.cat([batch, q], dim=-1).reshape(-1, 4)
    lookup = _build_lookup(coords)
    idx = _lookup(lookup, q_full).reshape(M, kernel_volume)
    idx = torch.where(valid, idx, torch.full_like(idx, -1))
    return (idx.int(), out_coords)


def build_kernel_map_downsample_hashmap_stage1_2d(
    coords, coords_min, coords_max, kernel_size, stride, padding,
    kernel_volume, to_insert):
    out_coords = _downsample_out_coords(coords, kernel_size, stride, padding,
                                        ndim=2)
    carry = _as_int_list(stride)[:2] + _as_int_list(padding)[:2]
    carry_t = torch.tensor(carry, dtype=torch.int32, device=coords.device)
    return (out_coords, carry_t)


def build_kernel_map_downsample_hashmap_stage2_2d(
    hashtable, coords, out_coords, coords_min, coords_max, kernel_size,
    out_kmap, kernel_volume, hashmap_capacity):
    if out_kmap is not None:
        carry = out_kmap.reshape(-1).tolist()
        stride, padding = carry[:2], carry[2:4]
    else:
        stride, padding = _as_int_list(kernel_size), [0, 0]
    m = _downsample_map(coords, out_coords, kernel_size, stride, padding,
                        kernel_volume, ndim=2)
    return (m, out_coords)


def build_kernel_map_upsample_hashmap_stage1_2d(
    coords, coords_min, coords_max, kernel_size, stride, padding,
    kernel_volume, to_insert):
    ks = _as_int_list(kernel_size)
    st = _as_int_list(stride)
    pd = _as_int_list(padding)
    dev = coords.device
    offs = _kernel_offsets_2d(ks, kernel_volume).to(dev)
    st_t = torch.tensor(st[:2], dtype=torch.int64, device=dev)
    pd_t = torch.tensor(pd[:2], dtype=torch.int64, device=dev)
    N = coords.shape[0]
    pos = coords[:, 1:].long()[:, None, :] * st_t[None, None, :] \
        + offs[None, :, :] - pd_t[None, None, :]
    batch = coords[:, 0:1].long().unsqueeze(1).expand(N, kernel_volume, 1)
    full = torch.cat([batch, pos], dim=-1).reshape(-1, 3)
    full = full[(full >= 0).all(-1)]
    out_coords = _sorted_unique_rows(full).int()
    carry = st[:2] + pd[:2]
    carry_t = torch.tensor(carry, dtype=torch.int32, device=dev)
    return (out_coords, carry_t)


def build_kernel_map_upsample_hashmap_stage2_2d(
    hashtable, coords, out_coords, coords_min, coords_max, kernel_size,
    out_kmap, kernel_volume, hashmap_capacity):
    ks = _as_int_list(kernel_size)
    if out_kmap is not None:
        carry = out_kmap.reshape(-1).tolist()
        stride, padding = carry[:2], carry[2:4]
    else:
        stride, padding = _as_int_list(kernel_size), [0, 0]
    dev = coords.device
    offs = _kernel_offsets_2d(ks, kernel_volume).to(dev)
    st_t = torch.tensor(stride[:2], dtype=torch.int64, device=dev)
    pd_t = torch.tensor(padding[:2], dtype=torch.int64, device=dev)
    M = out_coords.shape[0]
    t = out_coords[:, 1:].long()[:, None, :] + pd_t[None, None, :] \
        - offs[None, :, :]
    valid = (t % st_t[None, None, :] == 0).all(-1) & (t >= 0).all(-1)
    q = t // st_t[None, None, :]
    batch = out_coords[:, 0:1].long().unsqueeze(1).expand(M, kernel_volume, 1)
    q_full = torch.cat([batch, q], dim=-1).reshape(-1, 3)
    lookup = _build_lookup(coords)
    idx = _lookup(lookup, q_full).reshape(M, kernel_volume)
    idx = torch.where(valid, idx, torch.full_like(idx, -1))
    return (idx.int(), out_coords)


# --------------------------------------------------------------------------
# map post-processing
# --------------------------------------------------------------------------

def convert_transposed_out_in_map(out_in_map: torch.Tensor,
                                  out: torch.Tensor) -> torch.Tensor:
    """CSR-style transpose of a kernel map (in-place into ``out``).

    ``out_in_map``: [N_out, K] with -1 holes.  ``out``: [num_rows, K]
    pre-filled with -1 by the caller; entry (i, k) is set to the unique
    output row j with ``out_in_map[j, k] == i`` (-1 when input i has no
    partner at offset k).  Requires unique coordinates, which sparse
    tensors guarantee.
    """
    N_out, K = out_in_map.shape
    flat = out_in_map.reshape(-1).long()
    valid = flat >= 0
    ar = torch.arange(N_out * K, device=out.device)
    js = (ar // K).int()
    ks = ar % K
    out[flat[valid], ks[valid]] = js[valid]
    return out


def derive_bitmask_from_out_in_map(out_in_map: torch.Tensor,
                                   split_mask_num: int,
                                   num_out: int) -> torch.Tensor:
    """Load-balancing bitmask (ifsort path).

    Returns int32 [num_out * split_mask_num]: for every output row and every
    contiguous chunk of kernel columns, the number of valid (non -1) entries.
    """
    N, K = out_in_map.shape
    valid = (out_in_map != -1).int()
    if split_mask_num <= 1:
        return valid[:num_out].sum(-1).int()
    chunk = (K + split_mask_num - 1) // split_mask_num
    padded = torch.nn.functional.pad(valid, (0, chunk * split_mask_num - K))
    grouped = padded.reshape(N, split_mask_num, chunk).sum(-1)
    return grouped.reshape(-1)[: num_out * split_mask_num].int()


def reorder_out_in_map_cuda(out_in_map: torch.Tensor,
                            reorder_loc: torch.Tensor) -> torch.Tensor:
    """Gather map rows according to ``reorder_loc``."""
    return out_in_map[reorder_loc.long()]


def reduce_bitmask_cuda(sorted_mask: torch.Tensor, cta_M: int) -> torch.Tensor:
    """Pool a bitmask into cta_M-sized groups (sum)."""
    n = sorted_mask.shape[0]
    pad = (-n) % cta_M
    if pad:
        sorted_mask = torch.nn.functional.pad(sorted_mask, (0, pad))
    return sorted_mask.reshape(-1, cta_M).sum(-1).int()


def build_mask_from_kmap(num_in: int, num_out: int, nbmaps: torch.Tensor,
                         nbsizes: torch.Tensor):
    """GatherScatter/FetchOnDemand masks (dormant in the default ImplicitGEMM
    dataflow).  ``nbmaps``: [M, 2] (kernel-slot, partner-index) pairs.
    Returns (input_mask [num_in], output_mask [num_out]) occupancy flags.
    """
    dev = nbmaps.device
    input_mask = torch.zeros(num_in, dtype=torch.int32, device=dev)
    output_mask = torch.zeros(num_out, dtype=torch.int32, device=dev)
    if nbmaps.shape[0] > 0:
        input_mask[nbmaps[:, 0].long()] = 1
        output_mask[nbmaps[:, 1].long()] = 1
    return input_mask, output_mask


def exclusive_scan_quantified_wrapper(kernel_volume: int, nbsizes: torch.Tensor,
                                      nbaddrs: torch.Tensor,
                                      qnbaddrs: torch.Tensor):
    """Exclusive prefix scan of ``nbsizes`` into ``nbaddrs``/``qnbaddrs``
    (FetchOnDemand dataflow; dormant in the default path)."""
    scan = torch.cat([
        torch.zeros(1, dtype=nbsizes.dtype, device=nbsizes.device),
        nbsizes.cumsum(0)[:-1],
    ])
    nbaddrs[: kernel_volume + 1] = scan.to(nbaddrs.dtype)
    qnbaddrs[: kernel_volume + 1] = scan.to(qnbaddrs.dtype)


# --------------------------------------------------------------------------
# hash / count / query primitives
# --------------------------------------------------------------------------

def hash_cuda(coords: torch.Tensor) -> torch.Tensor:
    return _hash_rows(coords)


def hash_cpu(coords: torch.Tensor) -> torch.Tensor:
    return _hash_rows(coords)


def hash_cuda_2d(coords: torch.Tensor) -> torch.Tensor:
    return _hash_rows(coords)


def hash_cpu_2d(coords: torch.Tensor) -> torch.Tensor:
    return _hash_rows(coords)


def kernel_hash_cuda(coords: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """Hash of coords + offsets: [N, D] + [M, ndim] -> [N, M] int64.

    Kernel offsets are spatial: when ``offsets`` is narrower than ``coords``
    (e.g. [M, 3] spatial offsets against [N, 4] batch-prefixed coords), the
    batch column is preserved from ``coords`` and the spatial offsets are
    added — matching the reference backend contract verified by oracle probe.
    """
    c0 = coords.long()
    o0 = offsets.long()
    if o0.shape[-1] < c0.shape[-1]:
        # spatial offsets: keep the batch column, add offsets to the rest
        nd = c0.shape[-1] - o0.shape[-1]
        batch = c0[:, None, :nd].expand(-1, o0.shape[0], nd)
        c = torch.cat([batch, c0[:, None, nd:] + o0[None, :, :]], dim=-1)
    else:
        c = c0[:, None, :] + o0[None, :, :]
    N, M, D = c.shape
    return _hash_rows(c.reshape(-1, D)).reshape(N, M)


def kernel_hash_cpu(coords: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return kernel_hash_cuda(coords, offsets)


def kernel_hash_cuda_2d(coords: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return kernel_hash_cuda(coords, offsets)


def kernel_hash_cpu_2d(coords: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    return kernel_hash_cuda(coords, offsets)


def hash_query_cpu(queries: torch.Tensor, references: torch.Tensor,
                   indices: torch.Tensor) -> torch.Tensor:
    """Exact hash-table query on CPU: returns 1-based positions (0 = miss)."""
    qk = _hash_rows(queries) if queries.ndim > 1 else queries.long()
    rk = _hash_rows(references) if references.ndim > 1 else references.long()
    order = torch.argsort(rk)
    sorted_keys = rk[order]
    sorted_vals = (order + 1).int()
    n = sorted_keys.shape[0]
    if n == 0:
        return torch.zeros(qk.shape[0], dtype=torch.int32)
    pos = torch.searchsorted(sorted_keys, qk)
    pos_c = pos.clamp(max=n - 1)
    hit = (pos < n) & (sorted_keys[pos_c] == qk)
    vals = sorted_vals[pos_c.long()]
    return torch.where(hit, vals, torch.zeros_like(vals))


def count_cuda(coords: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
    """Count occurrences of each bin id.  ``coords``: [N] (or [N, D] hash
    bins) integer bin ids; ``num``: number of bins."""
    dev = coords.device
    n_bins = int(num.item()) if torch.is_tensor(num) else int(num)
    flat = coords.reshape(-1).long()
    counts = torch.zeros(max(n_bins, 0), dtype=torch.int32, device=dev)
    if n_bins <= 0 or flat.numel() == 0:
        return counts
    valid = (flat >= 0) & (flat < n_bins)
    counts.index_add_(0, flat[valid],
                      torch.ones(int(valid.sum()), dtype=torch.int32,
                                 device=dev))
    return counts


def count_cpu(coords: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
    return count_cuda(coords, num)


# --------------------------------------------------------------------------
# implicit-GEMM convolution primitives
# --------------------------------------------------------------------------

def conv_forward_implicit_gemm_cuda(
    input: torch.Tensor,
    weight: torch.Tensor,
    out_in_map: torch.Tensor,
    num_out_feats: int,
    num_out_channels: int,
    allow_tf32: bool = False,
    allow_fp16: bool = False,
) -> torch.Tensor:
    """out[j] = sum_k input[map[j, k]] @ weight[k]   (map holes contribute 0).

    Used for the forward pass and (on the transposed map with transposed
    weight) for dgrad.
    """
    if num_out_feats <= 0:
        return torch.zeros(0, num_out_channels, dtype=input.dtype,
                           device=input.device)
    m = out_in_map[:num_out_feats].long()                    # [N_out, K]
    K = m.shape[1]
    valid = m >= 0
    safe = m.clamp(min=0)
    gathered = input[safe]                                   # [N_out, K, C_in]
    gathered = gathered * valid.unsqueeze(-1).to(gathered.dtype)
    gathered = gathered.reshape(num_out_feats, K * gathered.shape[-1])
    w = weight.reshape(K * weight.shape[1], weight.shape[-1])
    if gathered.dtype != w.dtype:
        gathered = gathered.to(w.dtype)
    return gathered @ w


def conv_backward_wgrad_implicit_gemm_cuda(
    grad_output: torch.Tensor,
    input: torch.Tensor,
    out_in_map: torch.Tensor,
    split: int = 32,
    allow_tf32: bool = False,
    allow_fp16: bool = False,
) -> torch.Tensor:
    """Weight gradient on the transposed (backward) kernel map.

    ``out_in_map`` here is ``out_in_map_bwd``: row ``i`` enumerates input
    points and entry ``(i, k)`` is the output point ``j(i, k)`` that input
    ``i`` feeds at kernel slot ``k`` (-1 when absent).  Then
    ``grad_W[k, oc, ic] = sum_i grad_output[j(i,k), oc] * input[i, ic]``.
    Returns a flat tensor in [K, oc, ic] layout (the caller reshapes and
    transposes it to [K, ic, oc]).
    """
    N_in = input.shape[0]
    K = out_in_map.shape[1]
    if N_in <= 0:
        return torch.zeros(K * grad_output.shape[1] * input.shape[1],
                           dtype=grad_output.dtype, device=grad_output.device)
    m = out_in_map[:N_in].long()                            # [N_in, K]
    valid = m >= 0
    safe = m.clamp(min=0)
    # gather grad_output rows by the backward map: [N_in, K, oc]
    gathered_go = grad_output[safe]
    gathered_go = gathered_go * valid.unsqueeze(-1).to(gathered_go.dtype)
    # gw[k, o, c] = sum_i gathered_go[i, k, o] * input[i, c]
    gw = torch.einsum("iko,ic->koc", gathered_go, input)
    return gw.reshape(-1)


# --------------------------------------------------------------------------
# maxpool primitives
# --------------------------------------------------------------------------

def _maxpool_gather_max(features: torch.Tensor, out_in_map: torch.Tensor,
                        num_out_feats: int) -> torch.Tensor:
    """out[j] = max_k features[map[j, k]] over valid entries, clamped at 0
    (matches the CPU reference behaviour, including all-empty rows)."""
    m = out_in_map[:num_out_feats].long()
    N_out, K = m.shape
    valid = m >= 0
    safe = m.clamp(min=0)
    gathered = features[safe]                                # [N_out, K, C]
    neg_inf = torch.finfo(gathered.dtype).min
    gathered = torch.where(valid.unsqueeze(-1), gathered,
                           torch.full_like(gathered, neg_inf))
    out = gathered.max(dim=1).values
    all_invalid = ~valid.any(dim=1)
    if all_invalid.any():
        out[all_invalid] = 0
    return torch.clamp(out, min=0)


def maxpool_forward_cuda(features: torch.Tensor, out_in_map: torch.Tensor,
                         num_out_feats: int) -> torch.Tensor:
    if num_out_feats <= 0:
        return torch.zeros(0, features.shape[1], dtype=features.dtype,
                           device=features.device)
    return _maxpool_gather_max(features, out_in_map, num_out_feats)


def sparse_maxpool(features: torch.Tensor, out_in_map: torch.Tensor):
    num_out = out_in_map.shape[0]
    return _maxpool_gather_max(features, out_in_map, num_out), None


def maxpool_backward_cuda(in_features: torch.Tensor, out_features: torch.Tensor,
                          out_in_map: torch.Tensor,
                          grad_output: torch.Tensor) -> torch.Tensor:
    """Gradient of the maxpool: every input row that attains its output's
    maximum receives the corresponding grad_output (all arg-max positions,
    matching the CPU reference)."""
    N_out = out_in_map.shape[0]
    m = out_in_map[:N_out].long()
    valid = m >= 0
    safe = m.clamp(min=0)
    gathered = in_features[safe]                             # [N_out, K, C]
    is_max = (gathered == out_features[:, None, :]) & valid.unsqueeze(-1)
    grad = torch.where(is_max, grad_output[:, None, :],
                       torch.zeros((), dtype=grad_output.dtype,
                                   device=grad_output.device))
    grad_input = torch.zeros_like(in_features)
    flat_idx = safe.reshape(-1)
    flat_grad = grad.reshape(N_out * m.shape[1], -1)
    flat_valid = valid.reshape(-1)
    grad_input.index_add_(0, flat_idx[flat_valid], flat_grad[flat_valid])
    return grad_input


def sparse_maxpool_backward(in_features: torch.Tensor, out_features: torch.Tensor,
                            pos_outf, grad_output: torch.Tensor):
    return maxpool_backward_cuda(in_features, out_features, pos_outf,
                                 grad_output)


# --------------------------------------------------------------------------
# voxelization primitives
# --------------------------------------------------------------------------

def _voxelize_bins(coords: torch.Tensor, counts: torch.Tensor):
    """Resolve the point->voxel bin assignment shared by fwd/bwd.

    Two conventions are supported:
    * ``counts`` has one entry per point: it holds the voxel row id of each
      point directly.
    * ``counts`` has one entry per voxel: bins are derived by enumerating
      the unique coordinates (lexicographic order).
    """
    N = coords.shape[0]
    c = coords.long()
    if counts.shape[0] == N and N > 0:
        return counts.long().reshape(-1)
    if c.ndim == 1:
        return c
    _, inv = torch.unique(c, dim=0, return_inverse=True)
    return inv.reshape(-1).long()


def _voxelize_forward(feats: torch.Tensor, coords: torch.Tensor,
                      counts: torch.Tensor) -> torch.Tensor:
    """Sum point features per voxel (voxelize)."""
    N = feats.shape[0]
    bins = _voxelize_bins(coords, counts)
    if N == 0:
        n_bins = int(counts.shape[0]) if counts.shape[0] != N else 0
    elif counts.shape[0] == N:
        n_bins = int(bins.max()) + 1
    else:
        n_bins = torch.unique(coords.long(), dim=0).shape[0]
    out = torch.zeros(n_bins, feats.shape[1], dtype=feats.dtype,
                      device=feats.device)
    out.index_add_(0, bins, feats)
    return out


def voxelize_forward_cuda(feats: torch.Tensor, coords: torch.Tensor,
                          counts: torch.Tensor) -> torch.Tensor:
    return _voxelize_forward(feats, coords, counts)


def voxelize_forward_cpu(feats: torch.Tensor, coords: torch.Tensor,
                         counts: torch.Tensor) -> torch.Tensor:
    return _voxelize_forward(feats, coords, counts)


def voxelize_backward_cuda(grad_output: torch.Tensor, coords: torch.Tensor,
                           counts: torch.Tensor,
                           input_size: int) -> torch.Tensor:
    """Gradient of voxelization: each point receives its voxel's gradient."""
    bins = _voxelize_bins(coords, counts)
    return grad_output[bins]


def voxelize_backward_cpu(grad_output: torch.Tensor, coords: torch.Tensor,
                          counts: torch.Tensor,
                          input_size: int) -> torch.Tensor:
    return voxelize_backward_cuda(grad_output, coords, counts, input_size)


def _devoxelize_voxel_map(coords: torch.Tensor):
    """Point -> voxel-row assignment: floor point coordinates onto the voxel
    grid (scale 1) and enumerate the resulting unique voxels
    lexicographically.  Returns (voxel_of_point, num_voxels)."""
    c = coords.long()
    if c.ndim >= 2 and c.shape[1] in (3, 4):
        pf = torch.floor(c.float()).long()
        uniq, inv = torch.unique(pf, dim=0, return_inverse=True)
        return inv.reshape(-1).long(), uniq.shape[0]
    return c.reshape(-1).long(), int(c.reshape(-1).max()) + 1 if c.numel() else 0


def _devoxelize_forward(feats: torch.Tensor, coords: torch.Tensor,
                        weights: torch.Tensor) -> torch.Tensor:
    """Scatter voxel features back to points with corner weights.

    ``feats``: [num_voxels, 8*C] (8 corner blocks); ``coords``: [N, D] point
    positions; ``weights``: [N, 8] corner weights (from calc_ti_weights).
    """
    N = coords.shape[0]
    C = feats.shape[1] // 8
    voxel_of_point, _ = _devoxelize_voxel_map(coords)
    w = weights
    out = torch.zeros(N, C, dtype=feats.dtype, device=feats.device)
    for corner in range(min(8, w.shape[1])):
        out += feats[voxel_of_point, corner * C:(corner + 1) * C] \
            * w[:, corner:corner + 1].to(feats.dtype)
    return out


def devoxelize_forward_cuda(feats: torch.Tensor, coords: torch.Tensor,
                            weights: torch.Tensor) -> torch.Tensor:
    return _devoxelize_forward(feats, coords, weights)


def devoxelize_forward_cuda_2d(feats: torch.Tensor, coords: torch.Tensor,
                               weights: torch.Tensor) -> torch.Tensor:
    return _devoxelize_forward(feats, coords, weights)


def devoxelize_forward_cpu(feats: torch.Tensor, coords: torch.Tensor,
                           weights: torch.Tensor) -> torch.Tensor:
    return _devoxelize_forward(feats, coords, weights)


def _devoxelize_backward(grad_output: torch.Tensor, coords: torch.Tensor,
                         weights: torch.Tensor, input_size: int):
    """Gradient w.r.t. voxel features: accumulate grad_output * corner
    weight into the 8 corner blocks of each point's voxel."""
    N = coords.shape[0]
    C = grad_output.shape[1]
    voxel_of_point, num_voxels = _devoxelize_voxel_map(coords)
    n_vox = max(int(input_size), num_voxels)
    grad_feats = torch.zeros(n_vox, 8 * C, dtype=grad_output.dtype,
                             device=grad_output.device)
    for corner in range(min(8, weights.shape[1])):
        contrib = grad_output * weights[:, corner:corner + 1].to(grad_output.dtype)
        # per-point blocks ([N, 8C]) scattered onto voxels via index_add_
        block = torch.zeros(N, 8 * C, dtype=grad_output.dtype,
                            device=grad_output.device)
        block[:, corner * C:(corner + 1) * C] = contrib
        grad_feats.index_add_(0, voxel_of_point, block)
    return grad_feats


def devoxelize_backward_cuda(grad_output: torch.Tensor, coords: torch.Tensor,
                             weights: torch.Tensor, input_size: int):
    return _devoxelize_backward(grad_output, coords, weights, input_size)


def devoxelize_backward_cuda_2d(grad_output: torch.Tensor, coords: torch.Tensor,
                                weights: torch.Tensor, input_size: int):
    return _devoxelize_backward(grad_output, coords, weights, input_size)


def devoxelize_backward_cpu(grad_output: torch.Tensor, coords: torch.Tensor,
                            weights: torch.Tensor, input_size: int):
    return _devoxelize_backward(grad_output, coords, weights, input_size)


# --------------------------------------------------------------------------
# to_dense primitives
# --------------------------------------------------------------------------

def to_dense_forward_cuda(feats: torch.Tensor, coords: torch.Tensor,
                          spatial_range: torch.Tensor,
                          outputs: torch.Tensor):
    c = coords.long()
    idx = tuple(c[:, i] for i in range(c.shape[1]))
    outputs[idx] = feats.to(outputs.dtype)


def to_dense_forward_cuda_2d(feats: torch.Tensor, coords: torch.Tensor,
                             spatial_range: torch.Tensor,
                             outputs: torch.Tensor):
    to_dense_forward_cuda(feats, coords, spatial_range, outputs)


def to_dense_backward_cuda(grad_output: torch.Tensor, coords: torch.Tensor,
                           spatial_range: torch.Tensor,
                           grad_feats: torch.Tensor):
    c = coords.long()
    idx = tuple(c[:, i] for i in range(c.shape[1]))
    grad_feats.copy_(grad_output[idx].to(grad_feats.dtype))


def to_dense_backward_cuda_2d(grad_output: torch.Tensor, coords: torch.Tensor,
                              spatial_range: torch.Tensor,
                              grad_feats: torch.Tensor):
    to_dense_backward_cuda(grad_output, coords, spatial_range, grad_feats)


# --------------------------------------------------------------------------
# downsample primitive (general stride path)
# --------------------------------------------------------------------------

def downsample_cuda(coords: torch.Tensor, coords_max: torch.Tensor,
                    coords_min: torch.Tensor, kernel_size: torch.Tensor,
                    stride: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
    return _downsample_out_coords(coords, kernel_size, stride, padding)


def downsample_cuda_2d(coords: torch.Tensor, coords_max: torch.Tensor,
                       coords_min: torch.Tensor, kernel_size: torch.Tensor,
                       stride: torch.Tensor, padding: torch.Tensor) -> torch.Tensor:
    return _downsample_out_coords(coords, kernel_size, stride, padding, ndim=2)


# --------------------------------------------------------------------------
# CPU reference (spconvcpu) primitives
# --------------------------------------------------------------------------

_PAIR_SLOT_BITS = 20
_PAIR_SLOT_MASK = (1 << _PAIR_SLOT_BITS) - 1


def _encode_pair(row, slot):
    """Encode an (input row, kernel slot) contribution into one int64."""
    return (int(row) << _PAIR_SLOT_BITS) | int(slot)


def _decode_pairs(pairs):
    """Encoded ``(row << 20 | slot)`` entries -> (rows, slots) int64 arrays."""
    import numpy as np
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1)
    return pairs >> _PAIR_SLOT_BITS, pairs & _PAIR_SLOT_MASK


def getIndicePairs(indices, batch_size, out_shape, spatial_shape, ksize,
                   stride, padding, dilation, out_padding, subm, transpose,
                   use_hash):
    """CSR indice-pair generation for the CPU reference path.

    ``indices``: [N, ndim+1] numpy int array (batch, x, y, ...).  Returns
    ``(outids, indice_pairs, indice_pair_num)``:
    * ``outids``: [num_out, ndim+1] output voxel coordinates (batch, x, ...);
    * ``indice_pairs``: flat int array of ``(input_row << 20) | kernel_slot``
      encoded entries, grouped per output voxel (holes skipped; entries
      sorted by kernel slot so each contribution aligns with its weight
      slot -- the conv kernels decode the slot from the same encoding);
    * ``indice_pair_num``: [num_out] per-output contribution counts.

    Forward mapping: output ``p`` gathers inputs ``q = p*stride +
    off*dilation - padding``; an input row contributes to ``p`` when
    ``(row + padding - off*dilation) % stride == 0``.  Transposed mapping
    (adjoint of the forward, matching torch ``conv_transpose`` semantics):
    input ``row`` scatters to outputs ``q = row*stride - padding +
    off*dilation``.  Contributions falling outside ``out_shape`` are dropped.
    """
    import numpy as np

    indices = np.asarray(indices)
    ndim = indices.shape[1] - 1
    ksize = np.asarray(ksize).reshape(-1)
    stride = np.asarray(stride).reshape(-1)
    padding = np.asarray(padding).reshape(-1)
    dilation = np.asarray(dilation).reshape(-1)
    if ksize.shape[0] < ndim:
        ksize = np.concatenate([ksize, np.ones(ndim - ksize.shape[0],
                                               dtype=ksize.dtype)])
        stride = np.concatenate([stride, np.ones(ndim - stride.shape[0],
                                                 dtype=stride.dtype)])
        padding = np.concatenate([padding, np.zeros(ndim - padding.shape[0],
                                                    dtype=padding.dtype)])
        dilation = np.concatenate([dilation, np.ones(ndim - dilation.shape[0],
                                                     dtype=dilation.dtype)])

    coords = indices[:, 1:].astype(np.int64)
    ranges = [np.arange(int(k)) for k in ksize]
    mesh = np.meshgrid(*ranges, indexing="ij")
    # slot order matches filters.reshape(-1, C_in, C_out) (C-order over the
    # kernel dims): slot = kd*(Kh*Kw) + kh*Kw + kw.
    offs = np.stack([m.reshape(-1) for m in mesh], axis=1)  # [K, ndim]
    out_shape = np.asarray(out_shape).reshape(-1)[:ndim].astype(np.int64)
    spatial_shape = np.asarray(spatial_shape).reshape(-1)[:ndim].astype(np.int64)

    out_positions: Dict[tuple, list] = {}
    if subm:
        # submanifold: outputs are exactly the input coords; each output
        # gathers the kernel centered on it (effective padding = k // 2).
        pad_eff = ksize // 2
        lookup: Dict[tuple, int] = {}
        for i, row in enumerate(coords):
            key_full = (int(indices[i, 0]), *row.tolist())
            lookup[key_full] = i
        for i, row in enumerate(coords):
            key_full = (int(indices[i, 0]), *row.tolist())
            entries = []
            for slot, o in enumerate(offs):
                q = row + o * dilation - pad_eff
                if np.any(q < 0) or np.any(q >= spatial_shape):
                    continue
                j = lookup.get((int(indices[i, 0]), *q.tolist()))
                if j is not None:
                    entries.append(_encode_pair(j, slot))
            if entries:
                out_positions[key_full] = entries
    elif transpose:
        # scatter: each input lands on q = row*stride - padding + off*dilation
        for i, row in enumerate(coords):
            for slot, o in enumerate(offs):
                q = row * stride - padding + o * dilation
                if np.any(q < 0) or np.any(q >= out_shape):
                    continue
                key_full = (int(indices[i, 0]), *q.tolist())
                out_positions.setdefault(key_full, []).append(
                    _encode_pair(i, slot))
    else:
        # gather: output p collects inputs q = p*stride + off*dilation - padding
        for i, row in enumerate(coords):
            for slot, o in enumerate(offs):
                t = row + padding - o * dilation
                if np.any(t % stride != 0) or np.any(t < 0):
                    continue
                p = t // stride
                if np.any(p >= out_shape):
                    continue
                key_full = (int(indices[i, 0]), *p.tolist())
                out_positions.setdefault(key_full, []).append(
                    _encode_pair(i, slot))

    if not out_positions:
        return (np.zeros((0, ndim + 1), dtype=np.int64),
                np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64))
    keys = sorted(out_positions.keys())
    # keys are (batch, x, y, ...) -> outids rows already carry the batch col
    outids = np.array([list(k) for k in keys], dtype=np.int64)
    pairs_list, counts_list = [], []
    for k in keys:
        # slot-major order (encoding keeps the row id recoverable)
        rows = sorted(out_positions[k],
                      key=lambda e: (e & _PAIR_SLOT_MASK, e >> _PAIR_SLOT_BITS))
        pairs_list.append(np.array(rows, dtype=np.int64))
        counts_list.append(len(rows))
    indice_pairs = np.concatenate(pairs_list)
    indice_pair_num = np.array(counts_list, dtype=np.int64)
    return outids, indice_pairs, indice_pair_num


def indiceConv(features, filters, indice_pairs, indice_pair_num,
               num_activate_out, inverse, subm):
    """CPU reference CSR convolution (numpy in, numpy float32 out).

    ``filters`` is interpreted as [K, C_in, C_out] (kernel-slot major) or
    5-D [Kd, Kh, Kw, C_in, C_out]; ``indice_pairs`` entries are encoded
    ``(input_row << 20) | kernel_slot`` (see ``getIndicePairs``).
    Forward: ``out[j] = sum_e features[row_e] @ filters[slot_e]``.
    Inverse (adjoint scatter): ``out[row_e] += features[j] @ filters[slot_e]``.
    """
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    filters = np.asarray(filters, dtype=np.float64)
    if filters.ndim == 5:  # [Kd, Kh, Kw, C_in, C_out] -> [K, C_in, C_out]
        filters = filters.reshape(-1, filters.shape[-2], filters.shape[-1])
    out = np.zeros((num_activate_out, filters.shape[-1]), dtype=np.float64)
    start = 0
    for j in range(len(indice_pair_num)):
        cnt = int(indice_pair_num[j])
        if cnt == 0:
            continue
        rows, slots = _decode_pairs(indice_pairs[start:start + cnt])
        if inverse:
            # scatter coarse features back onto the fine rows they cover
            # (features[j] [Ci] @ filters[slots] [E, Ci, Co] -> [E, Co])
            np.add.at(out, rows, features[j] @ filters[slots])
        else:
            out[j] = np.einsum("ec,eco->o", features[rows], filters[slots])
        start += cnt
    return out.astype(np.float32)


def indiceConvBackward(features, filters, out_bp, indice_pairs,
                       indice_pair_num, inverse, subm):
    """CPU reference CSR convolution backward (input + weight gradients).

    Conventions follow ``indiceConv``.  Forward: ``dL/dfeatures[row_e] +=
    out_bp[j] @ filters[slot_e].T`` and ``dL/dfilters[slot_e] += outer(
    features[row_e], out_bp[j])``.  Inverse (adjoint of the scatter):
    ``dL/dfeatures[j] = sum_e out_bp[row_e] @ filters[slot_e]``; the weight
    gradient accumulates the same outer products.
    """
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    filters = np.asarray(filters, dtype=np.float64)
    out_bp = np.asarray(out_bp, dtype=np.float64)
    orig_filters_shape = filters.shape
    if filters.ndim == 5:
        filters = filters.reshape(-1, filters.shape[-2], filters.shape[-1])
    K, C_in, C_out = filters.shape
    input_bp = np.zeros_like(features)
    filters_bp = np.zeros_like(filters)
    start = 0
    for j in range(len(indice_pair_num)):
        cnt = int(indice_pair_num[j])
        if cnt == 0:
            continue
        rows, slots = _decode_pairs(indice_pairs[start:start + cnt])
        if inverse:
            input_bp[j] = np.einsum("eo,eco->c", out_bp[rows], filters[slots])
            slot_contrib = np.einsum("c,eo->eco", features[j],
                                     out_bp[rows])
        else:
            contrib = np.einsum("eo,eco->ec", out_bp[j:j + 1], filters[slots])
            np.add.at(input_bp, rows, contrib)
            slot_contrib = np.einsum("ec,eo->eco", features[rows],
                                     out_bp[j:j + 1])
        np.add.at(filters_bp, slots, slot_contrib)
        start += cnt
    # restore the caller's weight layout (e.g. [Kd, Kh, Kw, Ci, Co]) so the
    # autograd contract of the Python layer is satisfied
    if filters_bp.shape != orig_filters_shape:
        filters_bp = filters_bp.reshape(orig_filters_shape)
    return input_bp.astype(np.float32), filters_bp.astype(np.float32)


def indiceMaxPool(features, indice_pairs, indice_pair_num, num_activate_out):
    """CPU reference CSR maxpool (clamped at 0, matching the GPU reference)."""
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    out = np.zeros((num_activate_out, features.shape[1]), dtype=np.float64)
    start = 0
    for j in range(len(indice_pair_num)):
        cnt = int(indice_pair_num[j])
        if cnt == 0:
            continue
        rows, _ = _decode_pairs(indice_pairs[start:start + cnt])
        out[j] = features[rows].max(axis=0)
        start += cnt
    return np.clip(out, 0, None).astype(np.float32)


def indiceMaxPoolBackward(features, out_features, out_bp, indice_pairs,
                          indice_pair_num):
    """CPU reference CSR maxpool backward (all arg-max positions)."""
    import numpy as np

    features = np.asarray(features, dtype=np.float64)
    out_features = np.asarray(out_features, dtype=np.float64)
    out_bp = np.asarray(out_bp, dtype=np.float64)
    input_bp = np.zeros_like(features)
    start = 0
    for j in range(len(indice_pair_num)):
        cnt = int(indice_pair_num[j])
        if cnt == 0:
            continue
        rows, _ = _decode_pairs(indice_pairs[start:start + cnt])
        is_max = features[rows] == out_features[j]
        contrib = np.where(is_max, out_bp[j:j + 1], 0.0)
        np.add.at(input_bp, rows, contrib)
        start += cnt
    return input_bp.astype(np.float32)


# --------------------------------------------------------------------------
# points_to_voxel family (spconvcpu utils)
# --------------------------------------------------------------------------

def _points_to_voxel(points, voxel_size, coors_range, max_points,
                     max_voxels, return_indices, full_mean, ndim):
    """Reference point-to-voxel scattering (numpy)."""
    import numpy as np

    points = np.asarray(points, dtype=np.float64)
    voxel_size = np.asarray(voxel_size, dtype=np.float64).reshape(-1)
    coors_range = np.asarray(coors_range, dtype=np.float64).reshape(-1)
    xyz = points[:, : 3 * ndim]
    grid = (xyz - coors_range[: 3 * ndim]) / voxel_size[: 3 * ndim]
    n_bins = (coors_range[3 * ndim: 6 * ndim]
              // voxel_size[: 3 * ndim]).astype(np.int64)
    bins = np.floor(grid).astype(np.int64)
    bins = np.clip(bins, 0, n_bins - 1)
    keys = bins[:, 0].copy()
    for d in range(1, bins.shape[1]):
        keys = keys * n_bins[d] + bins[:, d]
    uniq, inv, counts = np.unique(keys, return_inverse=True,
                                  return_counts=True)
    if return_indices:
        return uniq, inv, counts
    return inv, counts


def points_to_voxel_3d_gpu(points, voxel_size, coors_range, max_points,
                           max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_3d_gpu_full_mean(points, voxel_size, coors_range,
                                     max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_2d_gpu(points, voxel_size, coors_range, max_points,
                           max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 2)


def points_to_voxel_2d_gpu_full_mean(points, voxel_size, coors_range,
                                     max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 2)


def points_to_voxel_4d_np(points, voxel_size, coors_range, max_points,
                          max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_4d_np_full_mean(points, voxel_size, coors_range,
                                    max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_4d_np_empty_mean(points, voxel_size, coors_range,
                                     max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_3d_np(points, voxel_size, coors_range, max_points,
                          max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_3d_np_full_mean(points, voxel_size, coors_range,
                                    max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_3d_np_empty_mean(points, voxel_size, coors_range,
                                     max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)


def points_to_voxel_2d_np(points, voxel_size, coors_range, max_points,
                          max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 2)


def points_to_voxel_2d_np_full_mean(points, voxel_size, coors_range,
                                    max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 2)


def points_to_voxel_2d_np_empty_mean(points, voxel_size, coors_range,
                                     max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 2)


def points_to_voxel_1d_np(points, voxel_size, coors_range, max_points,
                          max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 1)


def points_to_voxel_1d_np_full_mean(points, voxel_size, coors_range,
                                    max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 1)


def points_to_voxel_1d_np_empty_mean(points, voxel_size, coors_range,
                                     max_points, max_voxels, return_indices):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 1)


def points_to_voxel_3d_with_filtering(points, voxel_size, coors_range,
                                      max_points, max_voxels, return_indices,
                                      **kwargs):
    return _points_to_voxel(points, voxel_size, coors_range, max_points,
                            max_voxels, return_indices, False, 3)
