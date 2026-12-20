import torch
import spconv.backend
import numpy as np
import random
from types import SimpleNamespace
from torch import nn
from torch.autograd import Function

# 正向的python端实现
def get_outf(features, rulebook):
    # 确保输入在CPU上
    features = features.cpu()
    rulebook = rulebook.cpu()
    
    # 确定输出点数
    output_num = rulebook.shape[0]
    for i in range(rulebook.shape[0]):
        if torch.all(rulebook[i] == -1):
            output_num = i
            break
    
    # 初始化输出张量
    out_features = torch.zeros((output_num, features.shape[1]), dtype=features.dtype)
    
    # 逐行处理rulebook
    for i in range(output_num):
        row = rulebook[i]
        mask = row != -1
        valid_indices = row[mask].long()  # 转换为长整型索引
        
        # 获取对应特征并计算最大值
        sub_features = features[valid_indices]
        max_vals = torch.max(sub_features, dim=0).values
        
        # 处理负最大值
        max_vals = torch.where(max_vals < 0, torch.zeros_like(max_vals), max_vals)
        
        out_features[i] = max_vals
    
    return out_features

def get_input_grad(in_features, out_features, rulebook, grad_output):
    # 确保所有张量处于相同设备
    grad_output = grad_output.cpu()
    in_features = in_features.cpu()
    out_features = out_features.cpu()
    rulebook = rulebook.cpu()
    
    # 确定有效输出点数
    output_num = out_features.shape[0]
    
    # 初始化梯度张量
    grad_input = torch.zeros_like(in_features)
    
    # 遍历所有有效输出点
    for i in range(output_num):
        row = rulebook[i]
        mask = row != -1
        valid_indices = row[mask].long()
        
        if len(valid_indices) == 0:
            continue
        
        # 获取对应输入特征
        sub_features = in_features[valid_indices]
        # number = 0
        # if(torch.any(valid_indices == number)):
        #     print(f"idx: {valid_indices}/nnum:{sub_features}")
        
        # 创建最大值掩码（三维广播）
        max_mask = (sub_features == out_features[i])
        
        # 计算梯度贡献
        grad_contribution = torch.where(
            max_mask,
            grad_output[i],
            torch.tensor(0.0, device='cpu')
        )
        
        # 使用index_put实现高效累加
        grad_input.index_put_(
            indices=(valid_indices,),
            values=grad_contribution,
            accumulate=True
        )
    
    return grad_input

class MaxPool3dFunction(Function):
    @staticmethod
    def forward(ctx, features, kmap):
        device = features.device.type
        sizes = kmap["sizes"]
        num_out_feats = sizes[1]
        out_in_map = kmap["out_in_map"]
        if device == "cpu":
            # print("cpu fwd")
            outfeats= get_outf(features, out_in_map)
            out_in_map = kmap["out_in_map"].to("cpu")
            # outfeats, pos_outf = spconv.backend.sparse_maxpool(features, out_in_map)
        else:
            # print("cuda fwd")
            outfeats = spconv.backend.maxpool_forward_cuda(features, out_in_map, num_out_feats)
        # ctx.save_for_backward(features, pos_outf)
        ctx.save_for_backward(features, outfeats, out_in_map)
        return outfeats

    @staticmethod
    def backward(ctx, grad_output):
        grad_output = grad_output.contiguous()
        in_features, out_features, out_in_map = ctx.saved_tensors
        device = in_features.device.type

        if device == "cpu":
        #   print("cpu bwd")
          grad_input = get_input_grad(in_features, out_features, out_in_map, grad_output)
        #   grad_input = spconv.backend.sparse_maxpool_backward(features, pos_outf, grad_output)
        else:
        #   print("cuda bwd")
          grad_input = spconv.backend.maxpool_backward_cuda(in_features, out_features, out_in_map, grad_output)
        return grad_input, None

        # return grad_input.to("cuda:0"), None