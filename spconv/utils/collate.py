from typing import Any, List

import numpy as np
import torch

from spconv import SparseTensor

__all__ = ["sparse_collate", "sparse_collate_fn"]


def sparse_collate(inputs: List[SparseTensor]) -> SparseTensor:
    coords, feats = [], []
    stride = inputs[0].stride

    for k, x in enumerate(inputs):
        if isinstance(x.indices, np.ndarray):
            x.indices = torch.tensor(x.indices)
        if isinstance(x.features, np.ndarray):
            x.features = torch.tensor(x.features)

        assert isinstance(x.indices, torch.Tensor), type(x.indices)
        assert isinstance(x.features, torch.Tensor), type(x.features)
        assert x.stride == stride, (x.stride, stride)

        input_size = x.indices.shape[0]
        batch = torch.full((input_size, 1), k, device=x.indices.device, dtype=torch.int)
        coords.append(torch.cat((batch, x.indices), dim=1))
        feats.append(x.features)

    coords = torch.cat(coords, dim=0)
    feats = torch.cat(feats, dim=0)
    output = SparseTensor(indices=coords, features=feats, stride=stride)
    return output


def sparse_collate_fn(inputs: List[Any]) -> Any:
    if isinstance(inputs[0], dict):
        output = {}
        for name in inputs[0].keys():
            if isinstance(inputs[0][name], dict):
                output[name] = sparse_collate_fn([input[name] for input in inputs])
            elif isinstance(inputs[0][name], np.ndarray):
                output[name] = torch.stack(
                    [torch.tensor(input[name]) for input in inputs], dim=0
                )
            elif isinstance(inputs[0][name], torch.Tensor):
                output[name] = torch.stack([input[name] for input in inputs], dim=0)
            elif isinstance(inputs[0][name], SparseTensor):
                output[name] = sparse_collate([input[name] for input in inputs])
            else:
                output[name] = [input[name] for input in inputs]
        return output
    else:
        return inputs
