from typing import Any, Dict, Tuple, Union, Optional, List

import torch

from spconv.utils import make_ntuple, to_dense
from spconv.utils.tensor_cache import (
    TensorCache,
    TensorCacheMode,
    get_global_tensor_cache,
    set_global_tensor_cache,
    get_tensor_cache_mode,
)

__all__ = ["SparseTensor"]

_allow_negative_coordinates = False


def get_allow_negative_coordinates():
    global _allow_negative_coordinates
    return _allow_negative_coordinates


def set_allow_negative_coordinates(allow_negative_coordinates):
    global _allow_negative_coordinates
    _allow_negative_coordinates = allow_negative_coordinates


class SparseTensor:
    def __init__(
        self,
        # feats: torch.Tensor,
        features: torch.Tensor,
        # coords: torch.Tensor,
        indices: torch.Tensor,
        stride: Union[int, Tuple[int, ...]] = 1,
        spatial_range: Union[int, Tuple[int, ...]] = None,
    ) -> None:
        # self.feats = feats
        # self.coords = coords
        # self.features = self.feats
        self.features = features
        # self.indices = self.coords
        self.indices = indices
        self.stride = make_ntuple(stride, ndim=3)
        if spatial_range is None:
            self.spatial_range = None
        else:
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

    def __add__(self, other):
        output = SparseTensor(
            indices=self.indices,
            features=self.features + other.features,
            stride=self.stride,
            spatial_range=self.spatial_range,
        )
        output._caches = self._caches
        return output

    def replace_feature(self, feature: torch.Tensor):
        new_spt = SparseTensor(feature, self.indices, self.stride, self.spatial_range)
        new_spt._caches = self._caches
        return new_spt
