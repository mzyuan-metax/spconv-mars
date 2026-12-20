from typing import Any, Dict, Tuple, Union, Optional, List

import torch
import numpy as np
from spconv.utils import make_ntuple, to_dense
from spconv.utils.tensor_cache import (
    TensorCache,
    TensorCacheMode,
    get_global_tensor_cache,
    set_global_tensor_cache,
    get_tensor_cache_mode,
)

__all__ = ["SparseConvTensor"]

_allow_negative_coordinates = False


def get_allow_negative_coordinates():
    global _allow_negative_coordinates
    return _allow_negative_coordinates


def set_allow_negative_coordinates(allow_negative_coordinates):
    global _allow_negative_coordinates
    _allow_negative_coordinates = allow_negative_coordinates


class SparseConvTensor:
    def __init__(self,
                 features: torch.Tensor,
                 indices: torch.Tensor,
                 spatial_shape: Union[List[int], np.ndarray],
                 batch_size: int,
                 grid: Optional[torch.Tensor] = None,
                 voxel_num: Optional[torch.Tensor] = None,
                 indice_dict: Optional[dict] = None,
                 benchmark: bool = False,
                 permanent_thrust_allocator: bool = False,
                 enable_timer: bool = False,
                 force_algo = None,
                 ):
        """
        Args:
            features: [num_points, num_features] feature tensor
            indices: [num_points, ndim + 1] indice tensor. batch index saved in indices[:, 0]
            spatial_shape: spatial shape of your sparse data
            batch_size: batch size of your sparse data
            grid: pre-allocated grid tensor. should be used when the volume of spatial shape
                is very large.
            benchmark: whether to enable benchmark. if enabled, all sparse operators will be record to
                SparseConvTensor.
            enable_timer: if exists, all spconv internal ops run time will be record in _timer.
            force_algo: force conv/pool layers use this algo, should only used for debug.
        """
        ndim = indices.shape[1] - 1
        self.features = features
        self.indices = indices
        self.spatial_shape = [int(v) for v in spatial_shape]
        self.batch_size = batch_size
        self.grid = grid
        self.voxel_num = voxel_num  # for tensorrt
        self.benchmark = benchmark
        self.benchmark_record = {}
        self.thrust_allocator = None
        self.force_algo = force_algo
        self.int8_scale: Optional[np.ndarray] = None
        self.indice_dict = {}
        # self.stride = make_ntuple(stride, ndim=3)
        spatial_range = [batch_size]
        for dim_range in spatial_shape:
            spatial_range.append(dim_range)
        self.spatial_range = make_ntuple(spatial_range, ndim=len(spatial_range))

        if get_tensor_cache_mode() == TensorCacheMode.GLOBAL_TENSOR_CACHE:
            _caches = get_global_tensor_cache()
            if _caches is None:
                _caches = TensorCache()
                set_global_tensor_cache(_caches)
            self._caches = _caches
        else:
            self._caches = TensorCache()

    @property
    def F(self) -> torch.Tensor:
        return self.features

    @F.setter
    def F(self, feats: torch.Tensor) -> None:
        self.features = feats

    @property
    def C(self) -> torch.Tensor:
        return self.indices

    @C.setter
    def C(self, coords: torch.Tensor) -> None:
        self.indices = coords

    @property
    def s(self) -> Tuple[int, ...]:
        return self.stride

    @s.setter
    def s(self, stride: Union[int, Tuple[int, ...]]) -> None:
        self.stride = make_ntuple(stride, ndim=3)

    def cpu(self):
        self.indices = self.indices.cpu()
        self.features = self.features.cpu()
        return self

    def cuda(self):
        self.indices = self.indices.cuda()
        self.features = self.features.cuda()
        return self

    def half(self):
        self.features = self.features.half()
        return self

    def detach(self):
        self.indices = self.indices.detach()
        self.features = self.features.detach()
        return self

    def to(self, device, non_blocking: bool = True):
        self.indices = self.indices.to(device, non_blocking=non_blocking)
        self.features = self.features.to(device, non_blocking=non_blocking)
        return self

    def dense(self):
        assert self.spatial_range is not None
        return to_dense(self.features, self.indices, self.spatial_range)

    def replace_feature(self, feature: torch.Tensor):
        new_spt = SparseConvTensor(feature, self.indices, self.spatial_shape,
                                   self.batch_size, self.grid, self.voxel_num,
                                   self.indice_dict)
        new_spt.benchmark = self.benchmark
        new_spt.benchmark_record = self.benchmark_record
        new_spt.thrust_allocator = self.thrust_allocator
        new_spt.force_algo = self.force_algo
        new_spt.int8_scale = self.int8_scale
        new_spt._caches = self._caches
        return new_spt

    def select_by_index(self, valid_indices: torch.Tensor):
        new_spt = self.shadow_copy()
        new_spt.indices = self.indices[valid_indices] 
        new_spt.features = self.features[valid_indices] 
        # reuse data must be cleared after modify indices
        new_spt.indice_dict.clear()
        return new_spt

    def minus(self):
        return self.replace_feature(-self.features)

    def __add__(self, other: Union["SparseConvTensor", torch.Tensor]):
        assert isinstance(other, (SparseConvTensor, torch.Tensor))
        if isinstance(other, torch.Tensor):
            other_features = other
        else:
            other_features = other.features
        return self.replace_feature(self.features + other_features)
    
    def __iadd__(self, other: Union["SparseConvTensor", torch.Tensor]):
        assert isinstance(other, (SparseConvTensor, torch.Tensor))
        if isinstance(other, torch.Tensor):
            other_features = other
        else:
            other_features = other.features
        self.features += other_features
        return self
        
    def __radd__(self, other: Union["SparseConvTensor", torch.Tensor]):
        assert isinstance(other, (SparseConvTensor, torch.Tensor))
        if isinstance(other, torch.Tensor):
            other_features = other
        else:
            other_features = other.features
        return self.replace_feature(self.features + other_features)

    def shadow_copy(self) -> "SparseConvTensor":
        """create a new spconv tensor with all member unchanged"""
        tensor = SparseConvTensor(self.features, self.indices,
                                  self.spatial_shape, self.batch_size,
                                  self.grid, self.voxel_num, self.indice_dict,
                                  self.benchmark)
        tensor.benchmark_record = self.benchmark_record
        tensor.thrust_allocator = self.thrust_allocator
        tensor.force_algo = self.force_algo
        tensor.int8_scale = self.int8_scale
        tensor._caches = self._caches
        return tensor
