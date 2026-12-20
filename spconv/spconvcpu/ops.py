import torch
import spconv.backend

def get_conv_output_size(input_size, kernel_size, stride, padding, dilation):
    ndim = len(input_size)
    output_size = []
    for i in range(ndim):
        size = (input_size[i] + 2 * padding[i] - dilation[i] *
                (kernel_size[i] - 1) - 1) // stride[i] + 1
        if kernel_size[i] == -1:
            output_size.append(1)
        else:
            output_size.append(size)
    return output_size

def get_deconv_output_size(input_size, kernel_size, stride, padding, dilation,
                           output_padding):
    ndim = len(input_size)
    output_size = []
    for i in range(ndim):
        if kernel_size[i] == -1:
            raise ValueError("deconv don't support kernel_size < 0")
        size = (input_size[i] - 1) * stride[i] - 2 * padding[i] + kernel_size[
            i] + output_padding[i]
        output_size.append(size)
    return output_size

def get_indice_pairs(indices,
                     batch_size,
                     out_shape,
                     spatial_shape,
                     ksize=3,
                     stride=1,
                     padding=0,
                     dilation=1,
                     out_padding=0,
                     subm=False,
                     transpose=False,
                     use_hash=True):
    ndim = indices.shape[1] - 1
    if not isinstance(ksize, (list, tuple)):
        ksize = [ksize] * ndim
    if not isinstance(stride, (list, tuple)):
        stride = [stride] * ndim
    if not isinstance(padding, (list, tuple)):
        padding = [padding] * ndim
    if not isinstance(dilation, (list, tuple)):
        dilation = [dilation] * ndim
    if not isinstance(out_padding, (list, tuple)):
        out_padding = [out_padding] * ndim

    for d, s in zip(dilation, stride):
        assert any([s == 1, d == 1]), "don't support this."
    # type(inidces)==tensor
    res = spconv.backend.getIndicePairs(indices.numpy(), batch_size, out_shape,
                                            spatial_shape, ksize, stride,
                                            padding, dilation, out_padding,
                                            int(subm), int(transpose),
                                            int(use_hash))
    return res

def indice_conv(features,
                filters,
                indice_pairs,
                indice_pair_num,
                num_activate_out,
                inverse=False,
                subm=False,
                ):
    return torch.tensor(
            spconv.backend.indiceConv(
                features.numpy(),
                filters.numpy(),
                indice_pairs.numpy(),
                indice_pair_num.numpy(),
                num_activate_out,
                int(inverse), int(subm)
            )
        )

def indice_conv_backward(features,
                         filters,
                         out_bp,
                         indice_pairs,
                         indice_pair_num,
                         inverse=False,
                         subm=False,
                         ):
    input_bp, filters_bp = spconv.backend.indiceConvBackward(features.numpy(), filters.numpy(), out_bp.numpy(),
                                                 indice_pairs.numpy(), indice_pair_num.numpy(),
                                                 int(inverse), int(subm))
    return torch.tensor(input_bp), torch.tensor(filters_bp)

def indice_maxpool(features, indice_pairs, indice_pair_num, num_activate_out):
    return torch.tensor(spconv.backend.indiceMaxPool(features.numpy(), indice_pairs.numpy(),
                                           indice_pair_num.numpy(), num_activate_out))

def indice_maxpool_backward(features, out_features, out_bp, indice_pairs,
                            indice_pair_num):
    return torch.tensor(spconv.backend.indiceMaxPoolBackward(features.numpy(), out_features.numpy(),
                                                    out_bp.numpy(), indice_pairs.numpy(),
                                                    indice_pair_num.numpy()))