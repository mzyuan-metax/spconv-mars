from typing import Tuple, Union

import numpy as np
import torch

from spconv.utils import make_ntuple, make_tensor

__all__ = ["get_kernel_offsets_2d"]


def get_kernel_offsets_2d(
    size: Union[int, Tuple[int, ...]],
    stride: Union[int, Tuple[int, ...]] = 1,
    dilation: Union[int, Tuple[int, ...]] = 1,
    device="cpu",
) -> torch.Tensor:
    size = make_ntuple(size, ndim=2)
    stride = make_ntuple(stride, ndim=2)
    dilation = make_ntuple(dilation, ndim=2)

    offsets = [
        (np.arange(-size[k] // 2 + 1, size[k] // 2 + 1) * stride[k] * dilation[k])
        for k in range(2)
    ]

    # This condition check is only to make sure that our weight layout is
    # compatible with `MinkowskiEngine`.
    if np.prod(size) % 2 == 1:
        offsets = tuple(
            [(x, y) for y in offsets[1] for x in offsets[0]]
        )
    else:
        offsets = tuple(
            [(x, y) for x in offsets[0] for y in offsets[1]]
        )

    offsets = make_tensor(offsets, dtype=torch.int, device=device)
    return offsets
