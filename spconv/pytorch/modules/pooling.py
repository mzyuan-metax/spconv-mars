import torch
from torch import nn

from spconv.pytorch.core import SparseConvTensor
from spconv.pytorch import functional as F
from typing import List, Optional, Tuple, Union
import numpy as np


# import ...hctests.spconv_cpu.spconvcpu.pool as spconvpool
# import os
# import sys
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.abspath(os.path.join(current_dir, '..', '..', '..', '..'))
# if parent_dir not in sys.path:
#     sys.path.append(parent_dir)
# import hctests.spconv_cpu.spconvcpu.pool as spconvpool
# import spconv.spconvcpu.pool as spconvpool

# __all__ = ["GlobalAvgPool", "GlobalMaxPool"]
__all__ = ["GlobalAvgPool", "GlobalMaxPool", "SparseMaxPool3d"]


class GlobalAvgPool(nn.Module):
    def forward(self, input: SparseConvTensor) -> torch.Tensor:
        return F.global_avg_pool(input)


class GlobalMaxPool(nn.Module):
    def forward(self, input: SparseConvTensor) -> torch.Tensor:
        return F.global_max_pool(input)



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

class SparseMaxPool(nn.Module):
    def __init__(self,
                 ndim,
                 kernel_size: Union[int, List[int], Tuple[int, ...]] = 3,
                 stride: Optional[Union[int, List[int], Tuple[int, ...]]] = 1,
                 padding: Union[int, List[int], Tuple[int, ...]] = 0,
                 dilation: Union[int, List[int], Tuple[int, ...]] = 1,
                 indice_key: Optional[str] = None,
                 subm: bool = False,
                 algo: bool = None,
                 record_voxel_count: bool = False,
                 name = None):
        super(SparseMaxPool, self).__init__()
        self.ndim = ndim
        self.kernel_size = expand_nd(ndim, kernel_size)
        if stride is None:
            self.stride = self.kernel_size.copy()
        else:
            self.stride = expand_nd(ndim, stride)
        self.padding = expand_nd(ndim, padding)
        self.subm = subm
        if record_voxel_count and not self.subm:
            # we record maximum voxel num in both inference and training if
            # record_voxel_count flag setting.
            self.register_buffer(_MAX_NUM_VOXELS_DURING_TRAINING,
                                 torch.zeros(1, dtype=torch.int32))
        self.record_voxel_count = record_voxel_count
        self.dilation = expand_nd(ndim, dilation)
        self.indice_key = indice_key
        kv = int(np.prod(kernel_size))
        '''
        if algo is None:
            # keep in mind that this algorithm is set for Inverse Sparse Conv
            # maxpool itself don't need mask.
            if kv <= 128 and not CPU_ONLY_BUILD:
                if kv < 8:
                    algo = ConvAlgo.MaskImplicitGemm
                else:
                    algo = ConvAlgo.MaskImplicitGemm
            else:
                algo = ConvAlgo.Native
        if kv > 128:
            assert algo == ConvAlgo.Native, "implicit gemm don't support kv >= 32 for now"
        if CPU_ONLY_BUILD:
            assert algo == ConvAlgo.Native, "cpu only build only support native algorithm"
       
        self.algo = algo
        '''
    def extra_repr(self):
        s = ('kernel_size={kernel_size}' ', stride={stride}')
        if self.padding != (0, ) * len(self.padding):
            s += ', padding={padding}'
        if self.dilation != (1, ) * len(self.dilation):
            s += ', dilation={dilation}'
        if self.algo is not None:
            s += f', algo={self.algo}'
        return s.format(**self.__dict__)

    def get_max_num_voxels(self) -> Optional[torch.Tensor]:
        if hasattr(self, _MAX_NUM_VOXELS_DURING_TRAINING):
            return getattr(self, _MAX_NUM_VOXELS_DURING_TRAINING)
        return None 


    def forward(self, input: SparseConvTensor):
        self._config = None
        self._config = F.hpccconv_config.hpcc_get_default_conv_config()
        self._config.kmap_mode = "hashmap_on_the_fly"
        self._config.dataflow = F.HpccDataflow.ImplicitGEMM
        self._config.ifsort = False
        self._config.split_mask_num = self.kernel_size[0]
        F.hpccconv_config.hpcc_set_global_conv_config(self._config)
        return F.hpccmaxpool3d(
              input,
              kernel_size=self.kernel_size,
              stride=self.stride,
              padding=self.padding,
              dilation=self.dilation,
              training=False,
              subm=self.subm,
              config=self._config,
              indice_key = self.indice_key
              )




class SparseMaxPool3d(SparseMaxPool):
    def __init__(self,
                 kernel_size,
                 stride=None,
                 padding=0,
                 dilation=1,
                 indice_key=None,
                 algo: Optional[bool] = None,
                 record_voxel_count: bool = False,
                 name = None):
        super(SparseMaxPool3d,
              self).__init__(3,
                             kernel_size,
                             stride,
                             padding,
                             dilation,
                             indice_key=indice_key,
                             algo=algo,
                             record_voxel_count=record_voxel_count,
                             name = name)



if __name__ == '__main__':
    pass