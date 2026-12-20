import torch

import spconv.backend

__all__ = ["spcount"]


def spcount(coords: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
    coords = coords.contiguous()
    if coords.device.type == "cuda":
        return spconv.backend.count_cuda(coords, num)
    elif coords.device.type == "cpu":
        return spconv.backend.count_cpu(coords, num)
    else:
        device = coords.device
        return spconv.backend.count_cpu(coords.cpu(), num).to(device)
