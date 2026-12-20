# The following files may have been Modified by Mars Integrated Circuits (Shanghai) Co., Ltd. in 2024. 

import math
import time
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
from torch.nn import init
from torch.nn.parameter import Parameter

from spconv.pytorch.core import SparseConvTensor

from spconv.pytorch import functional as F
from spconv.utils.layout_config import get_layout_mode, LayoutMode

__all__ = ["SparseConvolution", "SparseConvolution2d", "SparseConv3d",
           "SparseConvTranspose3d", "SparseInverseConv3d", "SubMConv3d", "SparseConv2d",
           "SparseConvTranspose2d", "SparseInverseConv2d", "SubMConv2d"]

def expand_nd(ndim: int, val: Union[int, List[int], Tuple[int, ...], np.ndarray]) -> List[int]:
    if isinstance(val, int):
        res = [val] * ndim
    elif isinstance(val, tuple):
        res = list(val)
    elif isinstance(val, np.ndarray):
        res = list(val)
    else:
        res = val
    assert len(res) == ndim
    return [int(v) for v in res]

# Modified by Mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
class SparseConvolution(nn.Module):
    def __init__(self,
                 ndim: int,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, List[int], Tuple[int, ...]] = 3,
                 stride: Union[int, List[int], Tuple[int, ...]] = 1,
                 padding: Union[int, List[int], Tuple[int, ...]] = 0,
                 dilation: Union[int, List[int], Tuple[int, ...]] = 1,
                 groups: int = 1,
                 bias: bool = False,
                 subm: bool = False,
                 output_padding: Union[int, List[int], Tuple[int, ...]] = 0,
                 transposed: bool = False,
                 inverse: bool = False,
                 indice_key: Optional[str] = None,
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 record_voxel_count: bool = False,
                 act_type=None,
                 act_alpha: float = 0,
                 act_beta: float = 0,
                 large_kernel_fast_algo: bool = False):
        super().__init__()
        assert groups == 1, "don't support groups for now"
        self.ndim = ndim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = expand_nd(ndim, kernel_size)
        self.stride = expand_nd(ndim, stride)
        kv = int(np.prod(self.kernel_size))
        kv_stride = int(np.prod(self.stride))
        self.dilation = expand_nd(ndim, dilation)
        self.padding = expand_nd(ndim, padding)
        self.conv1x1 = kv == 1
        # TODO we should deprecate support for ksize == 1 but stride != 1.
        self.transposed = transposed
        self.inverse = inverse
        self.output_padding = expand_nd(ndim, output_padding)
        self.groups = groups
        self.subm = subm
        self.indice_key = indice_key
        self.record_voxel_count = record_voxel_count
        self.algo = algo
        self.fp32_accum = fp32_accum

        self._layout_mode = get_layout_mode()

        # if self.algo == ConvAlgo.Native and not ALL_WEIGHT_IS_KRSC:
        #     if FILTER_HWIO:
        #         # RSCK
        #         weight_shape = [*self.kernel_size, in_channels, out_channels]
        #     else:
        #         # RSKC
        #         weight_shape = [*self.kernel_size, out_channels, in_channels]
        # else:
        #     # KRSC
        #     weight_shape = [out_channels, *self.kernel_size, in_channels]

        # self.weight_shape = weight_shape
        self.act_type = act_type
        self.act_alpha = act_alpha
        self.act_beta = act_beta
        self.scale = 1.0
        self.zero_point = 0
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_volume = int(np.prod(self.kernel_size))

        # self.weight = nn.Parameter(
        #     torch.zeros(out_channels, *self.kernel_size, in_channels)
        # )

        self.weight = self._create_weight()


        # self.kernel = None

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def _create_weight(self):
        if self._layout_mode == LayoutMode.LEGACY_V1:
            # kernel_volume = math.prod(
            #     self._backend_kernel_size
            # )
            return nn.Parameter(
                torch.empty(
                    self.out_channels,
                    *self.kernel_size,
                    self.in_channels,
                )
            )

        if self._layout_mode == LayoutMode.SPCONV_2X:
            # kz, ky, kx = self.kernel_size
            return nn.Parameter(
                torch.empty(
                    *self.kernel_size,
                    self.in_channels,
                    self.out_channels,
                )
            )

        raise RuntimeError(
            f"Unsupported layout: {self._layout_mode}"
        )

    def _trans_weight_to_backend(self):
        if self._layout_mode == LayoutMode.SPCONV_2X:
            return self.weight.permute(3, 0, 1, 2, 4).contiguous()
        elif self._layout_mode == LayoutMode.LEGACY_V1:
            return self.weight

    def reset_parameters(self) -> None:
        std = 1 / math.sqrt(
            (self.out_channels if self.transposed else self.in_channels)
            * self.kernel_volume
        )
        # self.kernel.data.uniform_(-std, std)
        self.weight.data.uniform_(-std, std)
        if self.bias is not None:
            self.bias.data.uniform_(-std, std)

    def forward(self, input: SparseConvTensor) -> SparseConvTensor:
        self._config = None
        self._config = F.hpccconv_config.hpcc_get_default_conv_config()
        self._config.kmap_mode = "hashmap_on_the_fly"
        self._config.dataflow = F.HpccDataflow.ImplicitGEMM
        self._config.ifsort = False
        self._config.split_mask_num = self.kernel_size[0]
        F.hpccconv_config.hpcc_set_global_conv_config(self._config)

        # permute kernel weights in diffrent version
        trans_weight = self._trans_weight_to_backend()

        if self.kernel_volume == 1 and self.stride == [1, 1, 1]:
            self.kernel = trans_weight.contiguous().view(self.in_channels, self.out_channels)
        elif self.kernel_volume % 2 == 1:
            self.kernel = trans_weight.permute(3, 2, 1, 4, 0).reshape(-1, self.in_channels, self.out_channels)
        else:
            self.kernel = trans_weight.permute(1, 2, 3, 4, 0).reshape(-1, self.in_channels, self.out_channels)

        return F.hpccconv3d(
               input,
               weight=self.kernel,
               kernel_volume=self.kernel_volume,
               kernel_size=self.kernel_size,
               bias=self.bias,
               stride=self.stride,
               padding=self.padding,
               dilation=self.dilation,
               transposed=self.transposed,
               generative=self.inverse,
               config=self._config,
               training=self.training,
               subm=self.subm,
               indice_key = self.indice_key
        )


class SparseConvolution2d(nn.Module):
    def __init__(self,
                 ndim: int,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: Union[int, List[int], Tuple[int, ...]] = 3,
                 stride: Union[int, List[int], Tuple[int, ...]] = 1,
                 padding: Union[int, List[int], Tuple[int, ...]] = 0,
                 dilation: Union[int, List[int], Tuple[int, ...]] = 1,
                 groups: int = 1,
                 bias: bool = False,
                 subm: bool = False,
                 output_padding: Union[int, List[int], Tuple[int, ...]] = 0,
                 transposed: bool = False,
                 inverse: bool = False,
                 indice_key: Optional[str] = None,
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 record_voxel_count: bool = False,
                 act_type=None,
                 act_alpha: float = 0,
                 act_beta: float = 0,
                 large_kernel_fast_algo: bool = False):
        super().__init__()
        assert groups == 1, "don't support groups for now"
        self.ndim = ndim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = expand_nd(ndim, kernel_size)
        self.stride = expand_nd(ndim, stride)
        kv = int(np.prod(self.kernel_size))
        kv_stride = int(np.prod(self.stride))
        self.dilation = expand_nd(ndim, dilation)
        self.padding = expand_nd(ndim, padding)
        self.conv1x1 = kv == 1
        # TODO we should deprecate support for ksize == 1 but stride != 1.
        self.transposed = transposed
        self.inverse = inverse
        self.output_padding = expand_nd(ndim, output_padding)
        self.groups = groups
        self.subm = subm
        self.indice_key = indice_key
        self.record_voxel_count = record_voxel_count
        self.algo = algo
        self.fp32_accum = fp32_accum

        self._layout_mode = get_layout_mode()

        # if self.algo == ConvAlgo.Native and not ALL_WEIGHT_IS_KRSC:
        #     if FILTER_HWIO:
        #         # RSCK
        #         weight_shape = [*self.kernel_size, in_channels, out_channels]
        #     else:
        #         # RSKC
        #         weight_shape = [*self.kernel_size, out_channels, in_channels]
        # else:
        #     # KRSC
        #     weight_shape = [out_channels, *self.kernel_size, in_channels]

        # self.weight_shape = weight_shape
        self.act_type = act_type
        self.act_alpha = act_alpha
        self.act_beta = act_beta
        self.scale = 1.0
        self.zero_point = 0
        self.in_channels = in_channels
        self.out_channels = out_channels

        self.kernel_volume = int(np.prod(self.kernel_size))

        self.weight = nn.Parameter(
            torch.zeros(out_channels, *self.kernel_size, in_channels)
        )


        # self.kernel = None

        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def _create_weight(self):
        if self._layout_mode == LayoutMode.LEGACY_V1:
            # kernel_volume = math.prod(
            #     self._backend_kernel_size
            # )
            return nn.Parameter(
                torch.empty(
                    self.out_channels,
                    *self.kernel_size,
                    self.in_channels,
                )
            )

        if self._layout_mode == LayoutMode.SPCONV_2X:
            # kz, ky, kx = self.kernel_size
            return nn.Parameter(
                torch.empty(
                    *self.kernel_size,
                    self.in_channels,
                    self.out_channels,
                )
            )

        raise RuntimeError(
            f"Unsupported layout: {self._layout_mode}"
        )

    def _trans_weight_to_backend(self):
        if self._layout_mode == LayoutMode.SPCONV_2X:
            return self.weight.permute(2, 0, 1, 3).contiguous()
        elif self._layout_mode == LayoutMode.LEGACY_V1:
            return self.weight

    def reset_parameters(self) -> None:
        std = 1 / math.sqrt(
            (self.out_channels if self.transposed else self.in_channels)
            * self.kernel_volume
        )
        # self.kernel.data.uniform_(-std, std)
        self.weight.data.uniform_(-std, std)
        if self.bias is not None:
            self.bias.data.uniform_(-std, std)

    def forward(self, input: SparseConvTensor) -> SparseConvTensor:
        self._config = None
        self._config = F.hpccconv_config.hpcc_get_default_conv_config()
        self._config.kmap_mode = "hashmap_on_the_fly"
        self._config.dataflow = F.HpccDataflow.ImplicitGEMM
        self._config.ifsort = False
        self._config.split_mask_num = self.kernel_size[0]
        F.hpccconv_config.hpcc_set_global_conv_config(self._config)
        trans_weight = self._trans_weight_to_backend()

        if self.kernel_volume == 1 and self.stride == [1, 1]:
            self.kernel = trans_weight.contiguous().view(self.in_channels, self.out_channels)
        elif self.kernel_volume % 2 == 1:
            self.kernel = trans_weight.permute(2, 1, 3, 0).reshape(-1, self.in_channels, self.out_channels)
        else:
            self.kernel = trans_weight.permute(1, 2, 3, 0).reshape(-1, self.in_channels, self.out_channels)

        return F.hpccconv2d(
               input,
               weight=self.kernel,
               kernel_volume=self.kernel_volume,
               kernel_size=self.kernel_size,
               bias=self.bias,
               stride=self.stride,
               padding=self.padding,
               dilation=self.dilation,
               transposed=self.transposed,
               generative=self.inverse,
               config=self._config,
               training=self.training,
               subm=self.subm,
               indice_key = self.indice_key
        )

class SparseConv3d(SparseConvolution):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=False,
                 indice_key=None,
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 record_voxel_count: bool = False,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        super(SparseConv3d,
              self).__init__(3,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride,
                             padding,
                             dilation,
                             groups,
                             bias,
                             False,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo)

class SparseConv2d(SparseConvolution2d):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=False,
                 indice_key=None,
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 record_voxel_count: bool = False,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        super(SparseConv2d,
              self).__init__(2,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride,
                             padding,
                             dilation,
                             groups,
                             bias,
                             False,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo)

class SparseConvTranspose3d(SparseConvolution):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=False,
                 indice_key=None,
                 algo : Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 record_voxel_count: bool = False,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        super(SparseConvTranspose3d,
              self).__init__(3,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride,
                             padding,
                             dilation,
                             groups,
                             bias,
                             inverse=True,
                             transposed=True,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo,
                             record_voxel_count=record_voxel_count)

class SparseConvTranspose2d(SparseConvolution2d):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=0,
                 dilation=1,
                 groups=1,
                 bias=False,
                 indice_key=None,
                 algo : Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 record_voxel_count: bool = False,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        super(SparseConvTranspose2d,
              self).__init__(2,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride,
                             padding,
                             dilation,
                             groups,
                             bias,
                             inverse=True,
                             transposed=True,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo,
                             record_voxel_count=record_voxel_count)


class SparseInverseConv3d(SparseConvolution):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 bias=False,
                 indice_key="inv001",
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        super(SparseInverseConv3d,
              self).__init__(3,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride = stride,
                             bias=bias,
                             transposed=True,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo)

class SparseInverseConv2d(SparseConvolution2d):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 bias=False,
                 indice_key="inv001",
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        super(SparseInverseConv2d,
              self).__init__(2,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride = stride,
                             bias=bias,
                             transposed=True,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo)

class SubMConv3d(SparseConvolution):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=None,
                 dilation=1,
                 groups=1,
                 bias=False,
                 indice_key=None,
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        if padding is None:
            if isinstance(kernel_size, int):
                padding = max(0, (kernel_size - 1) // 2)
            else:
                padding = max(0, (kernel_size[0] - 1) // 2)
        super(SubMConv3d, self).__init__(3,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride,
                             padding,
                             dilation,
                             groups,
                             bias,
                             True,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo)


class SubMConv2d(SparseConvolution2d):

    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size,
                 stride=1,
                 padding=None,
                 dilation=1,
                 groups=1,
                 bias=False,
                 indice_key=None,
                 algo: Optional[bool] = None,
                 fp32_accum: Optional[bool] = None,
                 large_kernel_fast_algo: bool = False,
                 name=None):
        if padding is None:
            if isinstance(kernel_size, int):
                padding = max(0, (kernel_size - 1) // 2)
            else:
                padding = max(0, (kernel_size[0] - 1) // 2)
        super(SubMConv2d, self).__init__(2,
                             in_channels,
                             out_channels,
                             kernel_size,
                             stride,
                             padding,
                             dilation,
                             groups,
                             bias,
                             True,
                             indice_key=indice_key,
                             algo=algo,
                             fp32_accum=fp32_accum,
                             large_kernel_fast_algo=large_kernel_fast_algo)
