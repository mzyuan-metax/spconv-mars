from typing import Dict, Tuple, Optional
import numpy as np
import torch

import spconv.backend
import spconv.backends
from spconv.utils import make_tensor


def build_kmap_implicit_GEMM_hashmap_on_the_fly_2d(
    kmap: Dict,
    input_node_num: int,
    _coords: torch.Tensor,
    kernel_volume: int,
    kernel_size: torch.Tensor,
    stride: torch.Tensor,
    padding: torch.Tensor,
    spatial_range: Optional[Tuple[int]] = None,
    cta_M: int = 128,
    subm: bool = False,
    transpose: bool = False,
    ifsort: bool = False,
    split_mask_num: int = 1,
) -> Dict:
    kmap["coords"] = _coords
    # kmap["new_spatial_range"] = spatial_range
    # coords = _coords[:, [3, 0, 1, 2]]
    coords = _coords.contiguous()
    if spatial_range is not None:
        coords_max_tuple = tuple(x - 1 for x in spatial_range)
        coords_max = make_tensor(
            coords_max_tuple, dtype=torch.int, device=coords.device
        )
    else:
        coords_max = coords.max(0).values
        if not subm:
            coords_max[1:] = (
                coords_max[1:] + 2 * padding - (kernel_size - 1)
            ) // stride

    if spconv.tensor.get_allow_negative_coordinates():
        coords_min = coords.min(0).values
        coords_min[1:] = torch.div(
            coords_min[1:] - 2 * padding + (kernel_size - 1), stride
        )
    else:
        coords_min = make_tensor((0, 0, 0), dtype=torch.int, device=coords.device)

    if subm:
        func = spconv.backend.build_kernel_map_subm_hashmap_2d
    # else:
    #     func = spconv.backend.build_kernel_map_downsample_hashmap
        to_insert = False

        assert (
            spconv.backends.hash_rsv_ratio >= 2
        ), f"hash_rsv_ratio should be no less than 2, now {spconv.backends.hash_rsv_ratio}."
        hashmap_capacity = max(
            512, int(spconv.backends.hash_rsv_ratio * _coords.shape[0])
        )
        if kmap["hashmap_keys"] is None:
            kmap["hashmap_keys"] = torch.zeros(
                hashmap_capacity, dtype=torch.int64, device=coords.device
            )
            to_insert = True
        if kmap["hashmap_vals"] is None:
            kmap["hashmap_vals"] = torch.zeros(
                hashmap_capacity, dtype=torch.int32, device=coords.device
            )
        hashtable = spconv.backend.GPUHashTable(
            kmap["hashmap_keys"], kmap["hashmap_vals"]
        )

        out = func(
            hashtable,
            coords,
            coords_min,
            coords_max,
            kernel_size,
            stride,
            padding,
            kernel_volume,
            to_insert,
        )

        # update kernel_map
        out_in_map = out[0]
        kmap["out_in_map"] = out_in_map
        if len(out) != 1:
            coords = out[1]
            # coords = coords[:, [1, 2, 3, 0]]
            kmap["coords"] = coords
        kmap["sizes"] = (input_node_num, coords.shape[0])

    elif transpose:
        func1 = spconv.backend.build_kernel_map_upsample_hashmap_stage1_2d
        to_insert = False
        out1 = func1(
            coords,
            coords_min,
            coords_max,
            kernel_size,
            stride,
            padding,
            kernel_volume,
            to_insert,
        )
        out_coords, out_kmap = out1[0], out1[1]
        hashmap_capacity = out_coords.size(0)
        if kmap["hashmap_keys"] is None:
            kmap["hashmap_keys"] = torch.zeros(
                hashmap_capacity*2, dtype=torch.int64, device=coords.device
            )
            to_insert = True
        if kmap["hashmap_vals"] is None:
            kmap["hashmap_vals"] = torch.zeros(
                hashmap_capacity*2, dtype=torch.int32, device=coords.device
            )
        hashtable = spconv.backend.GPUHashTable(
            kmap["hashmap_keys"], kmap["hashmap_vals"]
        )
        func2 = spconv.backend.build_kernel_map_upsample_hashmap_stage2_2d
        out2 = func2(
            hashtable,
            coords,
            out_coords,
            coords_min,
            coords_max,
            kernel_size,
            out_kmap,
            kernel_volume,
            hashmap_capacity
        )
        # update kernel_map
        out_in_map, out_coords = out2
        kmap["out_in_map"] = out_in_map
        if len(out2) != 1:
            coords = out2[1]
            # coords = coords[:, [1, 2, 3, 0]]
            kmap["coords"] = coords
        kmap["sizes"] = (input_node_num, coords.shape[0])

    else:
        func1 = spconv.backend.build_kernel_map_downsample_hashmap_stage1_2d
        to_insert = False
        out1 = func1(
            coords,
            coords_min,
            coords_max,
            kernel_size,
            stride,
            padding,
            kernel_volume,
            to_insert,
        )
        out_coords, out_kmap = out1[0], out1[1]
        hashmap_capacity = out_coords.size(0)
        if kmap["hashmap_keys"] is None:
            kmap["hashmap_keys"] = torch.zeros(
                hashmap_capacity*2, dtype=torch.int64, device=coords.device
            )
            to_insert = True
        if kmap["hashmap_vals"] is None:
            kmap["hashmap_vals"] = torch.zeros(
                hashmap_capacity*2, dtype=torch.int32, device=coords.device
            )
        hashtable = spconv.backend.GPUHashTable(
            kmap["hashmap_keys"], kmap["hashmap_vals"]
        )
        func2 = spconv.backend.build_kernel_map_downsample_hashmap_stage2_2d
        out2 = func2(
            hashtable,
            coords,
            out_coords,
            coords_min,
            coords_max,
            kernel_size,
            out_kmap,
            kernel_volume,
            hashmap_capacity
        )
        # update kernel_map
        out_in_map = out2[0]
        kmap["out_in_map"] = out_in_map
        if len(out2) != 1:
            coords = out2[1]
            # coords = coords[:, [1, 2, 3, 0]]
            kmap["coords"] = coords
        kmap["sizes"] = (input_node_num, coords.shape[0])

    if ifsort:
        # no need 2d
        bitmask = spconv.backend.derive_bitmask_from_out_in_map(
            out_in_map, split_mask_num, kmap["sizes"][1]
        )
        sorted_mask, reorder_loc = torch.sort(bitmask, descending=True)
        reorder_loc = reorder_loc.to(torch.int32)
        # no need 2d
        reorder_out_in_map = spconv.backend.reorder_out_in_map_cuda(
            out_in_map, reorder_loc
        )
        # no need 2d
        reduced_sorted_mask = spconv.backend.reduce_bitmask_cuda(
            sorted_mask, cta_M
        )
        kmap["reorder_out_in_map"] = reorder_out_in_map
        kmap["reduced_sorted_mask"] = reduced_sorted_mask
        kmap["reorder_loc"] = reorder_loc
        kmap["sorted_mask"] = sorted_mask

    return kmap


def build_kmap_Gather_Scatter_hashmap_on_the_fly_2d(
    kmap: Dict,
    input_node_num: int,
    _coords: torch.Tensor,
    kernel_size: torch.Tensor,
    stride: torch.Tensor,
    padding: torch.Tensor,
    spatial_range: Optional[Tuple[int]] = None,
    cta_M: int = 128,
    subm: bool = False,
) -> Dict:

    kmap = build_kmap_implicit_GEMM_hashmap_on_the_fly_2d(
        kmap,
        input_node_num,
        _coords,
        kernel_size,
        stride,
        padding,
        spatial_range,
        cta_M,
        subm,
        False,
        1,
    )

    results = torch.t(kmap["out_in_map"]).contiguous()
    nbsizes = torch.sum(results != -1, dim=1)
    nbmaps = torch.nonzero(results != -1)
    nbmaps[:, 0] = results.view(-1)[nbmaps[:, 0] * results.size(1) + nbmaps[:, 1]]
    # important for build masks
    nbmaps = nbmaps.contiguous()
    input_mask, output_mask = spconv.backend.build_mask_from_kmap(
        _coords.shape[0],
        kmap["coords"].shape[0],
        nbmaps.int(),
        nbsizes.int()[0 : kmap["coords"].shape[0]],
    )

    kmap["nbmaps"] = nbmaps
    kmap["nbsizes"] = nbsizes
    kmap["input_mask"] = input_mask
    kmap["output_mask"] = output_mask

    return kmap


def build_kmap_Fetch_on_Demand_hashmap_on_the_fly_2d(
    kmap: Dict,
    input_node_num: int,
    _coords: torch.Tensor,
    kernel_size: torch.Tensor,
    stride: torch.Tensor,
    padding: torch.Tensor,
    spatial_range: Optional[Tuple[int]] = None,
    cta_M: int = 128,
    subm: bool = False,
) -> Dict:

    kmap = build_kmap_implicit_GEMM_hashmap_on_the_fly_2d(
        kmap,
        input_node_num,
        _coords,
        kernel_size,
        stride,
        padding,
        spatial_range,
        cta_M,
        subm,
        False,
        1,
    )

    results = torch.t(kmap["out_in_map"]).contiguous()
    nbsizes = torch.sum(results != -1, dim=1).to(torch.int)
    nbmaps = torch.nonzero(results != -1)
    nbmaps[:, 0] = results.view(-1)[nbmaps[:, 0] * results.size(1) + nbmaps[:, 1]]

    kernel_volume = nbsizes.size(0)
    nbaddrs = torch.zeros((kernel_volume + 1), dtype=torch.int, device=nbmaps.device)
    qnbaddrs = torch.zeros((kernel_volume + 1), dtype=torch.int, device=nbmaps.device)

    # Derive quantified arrays
    # no need 2d
    spconv.backend.exclusive_scan_quantified_wrapper(
        kernel_volume, nbsizes, nbaddrs, qnbaddrs
    )

    # nbmaps need to be transposed for Fetch-on-Demand
    kmap["nbmaps"] = nbmaps.transpose(0, 1).int()
    kmap["nbsizes"] = nbsizes

    kmap["nbaddrs"] = nbaddrs
    kmap["qnbaddrs"] = qnbaddrs
    kmap["qmapsize"] = qnbaddrs[-1].cpu().int()

    return kmap
