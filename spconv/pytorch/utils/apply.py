from typing import Callable

import torch

from spconv import SparseTensor

__all__ = ["fapply"]


def fapply(
    input: SparseTensor, fn: Callable[..., torch.Tensor], *args, **kwargs
) -> SparseTensor:
    feats = fn(input.features, *args, **kwargs)
    output = SparseTensor(
        indices=input.indices,
        features=feats,
        stride=input.stride,
        spatial_range=input.spatial_range,
    )
    output._caches = input._caches
    return output
