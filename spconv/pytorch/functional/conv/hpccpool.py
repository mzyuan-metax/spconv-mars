from typing import List, Dict, Optional, Tuple, Union

# import numpy as np
import torch

import spconv
from spconv.pytorch.core import SparseConvTensor
from spconv.utils import make_ntuple

from .func import *

__all__ = ["hpccmaxpool3d"]


def hpccmaxpool3d(
    input: SparseConvTensor,
    kernel_size: Union[int, List[int], Tuple[int, ...]],
    bias: Optional[torch.Tensor] = None,
    stride: Union[int, List[int], Tuple[int, ...]] = 1,
    padding: Union[int, Tuple[int, ...]] = 0,
    dilation: Union[int, Tuple[int, ...]] = 1,
    config: Dict = None,
    subm: bool = False,
    transposed: bool = False,
    generative: bool = False,
    training: bool = False,
    indice_key: str = ""
) -> SparseConvTensor:

    from spconv.pytorch import functional as F

    feats, coords = input.features, input.indices.to("cuda")
    kernel_size = make_ntuple(kernel_size, ndim=3)
    kernel_volume = np.prod(kernel_size)
    stride = make_ntuple(stride, ndim=3)
    dilation = make_ntuple(dilation, ndim=3)
    conv_mode = F.hpcc_get_conv_mode()
    '''
    if config is None:
        config = F.hpcc_config.get_global_conv_config()
        if config is None:
            config = F.hpcc_config.get_default_conv_config(
                conv_mode=conv_mode, training=training
            )
    '''
    # TODO: Deal with kernel volume > 32. (Split mask or unsort)

    dataflow = config.dataflow
    kmap_mode = config.kmap_mode

    kmap = None
    hashmap = None
    if indice_key is not None:
        kmap = input._caches.kmaps.get(indice_key)
        hashmap = input._caches.hashmaps.get(indice_key)
    if hashmap is None:
        hashmap_keys, hashmap_vals = None, None
    else:
        hashmap_keys, hashmap_vals = hashmap

    spatial_range = input.spatial_range
    check_reuse = False
    if kmap is not None and subm:
        origin_kernel_size = kmap["kernel_volume"]
        origin_coords = kmap["origin_coords"]
        if (coords.shape[0] == origin_coords.shape[0]) and (kernel_size == origin_kernel_size):
            check_reuse = True
        assert check_reuse, "invalid subm indice_key"

    if kmap is None and (not check_reuse):
        kmap = F.hpcc_build_kernel_map(
            coords,
            feats.shape[0],
            kernel_volume,
            kernel_size,
            stride,
            padding,
            hashmap_keys,
            hashmap_vals,
            spatial_range,
            kmap_mode,
            dataflow,
            downsample_mode=config.downsample_mode,
            training=training,
            ifsort=config.ifsort,
            split_mask_num=config.split_mask_num,
            split_mask_num_bwd=config.split_mask_num_bwd,
            subm = subm
        )

        hashmap = [kmap["hashmap_keys"], kmap["hashmap_vals"]]

        kmap["origin_coords"] = coords
        kmap["kernel_size"] = kernel_size
        if indice_key is not None:
            input._caches.kmaps[indice_key] = kmap
            input._caches.hashmaps[indice_key] = hashmap

    feats = MaxPool3dFunction.apply(feats, kmap)
    output = SparseConvTensor(
        indices=kmap["coords"].to(feats.device),
        features=feats,
        spatial_shape=kmap["new_spatial_range"],
        batch_size=input.batch_size,
    )
    output._caches = input._caches
    return output
    
