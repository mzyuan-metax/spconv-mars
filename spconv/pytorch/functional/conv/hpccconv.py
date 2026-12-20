from typing import List, Dict, Optional, Tuple, Union

# import numpy as np
import torch

import spconv
from spconv.pytorch.core import SparseConvTensor
from spconv.utils import make_ntuple

from .func import *

__all__ = ["hpccconv3d"]


def hpccconv3d(
    input: SparseConvTensor,
    weight: torch.Tensor,
    kernel_volume: int, 
    kernel_size: Union[int, List[int], Tuple[int, ...]],
    bias: Optional[torch.Tensor] = None,
    stride: Union[int, List[int], Tuple[int, ...]] = 1,
    padding: Union[int, Tuple[int, ...]] = 0,
    dilation: Union[int, Tuple[int, ...]] = 1,
    config: Dict = None,
    subm: bool = True,
    transposed: bool = False,
    generative: bool = False,
    training: bool = False,
    indice_key: str = ""
) -> SparseConvTensor:

    from spconv.pytorch import functional as F

    feats, coords = input.features, input.indices
    kernel_size = make_ntuple(kernel_size, ndim=3)
    # kernel_volume = np.prod(kernel_size)
    stride = make_ntuple(stride, ndim=3)
    dilation = make_ntuple(dilation, ndim=3)

    conv_mode = F.hpcc_get_conv_mode()
    # if config is None:
    #     config = F.conv_config.get_global_conv_config()
    #     if config is None:
    #         config = F.conv_config.get_default_conv_config(
    #             conv_mode=conv_mode, training=training
    #         )

    # TODO: Deal with kernel volume > 32. (Split mask or unsort)

    dataflow = config.dataflow
    kmap_mode = config.kmap_mode

    if dataflow == F.HpccDataflow.ImplicitGEMM:
        ConvolutionFunction = ImplicitGEMMConvolutionFuntion
    # elif dataflow == F.HpccDataflow.GatherScatter:
    #     ConvolutionFunction = GatherScatterConvolutionFuntion
    #     config.ifsort = False
    # elif dataflow == F.HpccDataflow.FetchOnDemand:
    #     ConvolutionFunction = FetchOnDemandConvolutionFuntion
    #     config.ifsort = False
    # elif (
    #     dataflow == F.HpccDataflow.CodedCSR
    # ):  # Placeholder for PCEngine integration. Mode name can be modified.
    #     config.ifsort = False
    #     assert 0, "CodedCSR has not been integrated."
    else:
        raise ValueError("unsupported dataflow: {}".format(dataflow))

    if kernel_size == (1, 1, 1) and stride == (1, 1, 1) and dilation == (1, 1, 1):
        # 1x1x1 Conv Path
        feats = feats.matmul(weight)
        if bias is not None:
            feats += bias
        output = SparseConvTensor(
            indices=coords,
            features=feats,
            spatial_shape=input.spatial_shape,
            batch_size=input.batch_size,
            # spatial_range=input.spatial_range,
        )
    elif not transposed:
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
            origin_coords = kmap["origin_coords"]
            if (coords.shape[0] == origin_coords.shape[0]) and (kernel_size == kmap["kernel_size"]):
                check_reuse = True
            else:
                kmap = None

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


        feats = ConvolutionFunction.apply(
            feats,
            weight,
            kmap,
            config,
            transposed,
        )
        if bias is not None:
            feats += bias
        output = SparseConvTensor(
            indices=kmap["coords"],
            features=feats,
            spatial_shape=kmap["new_spatial_range"],
            batch_size=input.batch_size,
            # spatial_range=kmap["new_spatial_range"],
        )
    else:
        if not generative:
            assert indice_key!=None, "have no downsample indice_key"
            kmap = input._caches.kmaps.get(indice_key)
            assert kmap!=None, "invalid indice_key"
            out_coords = kmap["origin_coords"]
            kmap = F.transpose_kernel_map(
                kmap,
                config.ifsort,
                training=training,
                split_mask_num=config.split_mask_num,
                split_mask_num_bwd=config.split_mask_num_bwd,
            )

            feats = ConvolutionFunction.apply(
                feats,
                weight,
                kmap,
                config,
                transposed,
            )

            if bias is not None:
                feats += bias
            output = SparseConvTensor(
                indices=out_coords,
                features=feats,
                spatial_shape=kmap["origin_spatial_range"],
                batch_size=input.batch_size,
                # spatial_range=kmap["origin_spatial_range"],
            )
        else:
            hashmap_keys, hashmap_vals = None, None
            spatial_range = input.spatial_range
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
                generative=generative,
            )
            # generate output: logically forced to be not transposed
            feats = ConvolutionFunction.apply(
                feats,
                weight,
                kmap,
                config,
                False,
            )
            if bias is not None:
                feats += bias
            output = SparseConvTensor(
                indices=kmap["coords"],
                features=feats,
                spatial_shape=kmap["new_spatial_range"],
                batch_size=input.batch_size,
                # spatial_range=kmap["new_spatial_range"],
            )
            hashmap = [kmap["hashmap_keys"], kmap["hashmap_vals"]]
            if indice_key is not None:
                input._caches.kmaps[indice_key] = kmap
                input._caches.hashmaps[indice_key] = hashmap

    output._caches = input._caches
    return output
