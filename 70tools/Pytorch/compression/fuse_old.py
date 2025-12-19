import torch
import torch.nn as nn


class PlaceHolder(nn.Module):

    def forward(self, x):
        return x


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):

    fused_conv = nn.Conv2d(in_channels=conv.in_channels,
                           out_channels=conv.out_channels,
                           kernel_size=conv.kernel_size,
                           stride=conv.stride,
                           padding=conv.padding,
                           dilation=conv.dilation,
                           groups=conv.groups,
                           bias=True,
                           padding_mode=conv.padding_mode).to(conv.weight.device)
    # (cout, cin, h, w)
    w = conv.weight
    # (cout,)
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var_sqrt = torch.sqrt(bn.running_var + bn.eps)

    if conv.bias is not None:
        b = conv.bias
    else:
        b = mean.new_zeros(mean.shape)

    fused_w = w * (gamma / var_sqrt).view(fused_conv.weight.shape)
    fused_b = (b - mean)/var_sqrt * gamma + beta

    fused_conv.weight.copy_(fused_w)
    fused_conv.bias.copy_(fused_b)
    # fused_conv.weight = nn.Parameter(fused_w)
    # fused_conv.bias = nn.Parameter(fused_w)
    return fused_conv


# def fuse_bn_conv(bn, conv):
#     fused_conv = nn.Conv2d(in_channels=conv.in_channels,
#                            out_channels=conv.out_channels,
#                            kernel_size=conv.kernel_size,
#                            stride=conv.stride,
#                            padding=conv.padding,
#                            dilation=conv.dilation,
#                            groups=conv.groups,
#                            bias=True,
#                            padding_mode=conv.padding_mode).to(conv.weight.device)
#
#     # (cout, cin, h, w)
#     w = conv.weight
#     # (cin,)
#     gamma = bn.weigt
#     beta = bn.bias
#     mean = bn.running_mean
#     var_sqrt = torch.sqrt(bn.running_var + bn.eps)
#
#     cin = gamma.shape[0]
#     fused_w = w * (gamma / var_sqrt).view(1, cin, 1, 1)
#     fused_b = (beta - gamma * mean / var_sqrt).view(1, cin, 1, 1).expand(1, cin, h, w)
#     if conv.bias is not None:
#         fused_b += conv.bias


# 对整个网络的bn进行融合
def fuse_module(model, pre_activation=False):
    conv = None
    conv_name = None
    # traverse the network
    for name, child in model.named_children():
        # fuse current BN and pre-marked Conv layer
        if isinstance(child, nn.BatchNorm2d) and conv:
            fuse_conv = fuse_conv_bn(conv, child)
            model._modules[conv_name] = fuse_conv
            model._modules[name] = PlaceHolder()
            conv = None
        # mark the Conv layer
        elif isinstance(child, nn.Conv2d):
            conv = child
            conv_name = name
        else:
            # recursive
            fuse_module(child)

