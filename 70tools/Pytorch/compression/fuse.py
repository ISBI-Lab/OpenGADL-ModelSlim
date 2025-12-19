import copy
import torch
import torch.nn as nn
import torch.fx as fx
from typing import *
from compression.common_utils import _setattr


class PlaceHolder(nn.Module):

    def forward(self, x):
        return x


def fuse_conv_bn(conv, bn):

    fused_conv = conv.__class__(in_channels=conv.in_channels,
                                out_channels=conv.out_channels,
                                kernel_size=conv.kernel_size,
                                stride=conv.stride,
                                padding=conv.padding,
                                dilation=conv.dilation,
                                groups=conv.groups,
                                bias=True,
                                padding_mode=conv.padding_mode).requires_grad_(False).to(conv.weight.device)

    # (cout, cin, h, w)
    w = conv.weight
    # (cout,)
    gamma = bn.weight
    beta = bn.bias
    mean = bn.running_mean
    var_sqrt = torch.sqrt(bn.running_var + bn.eps)
    cout = gamma.shape[0]

    if conv.bias is not None:
        b = conv.bias
    else:
        b = mean.new_zeros(mean.shape)

    shape = [cout] + [1] * (w.ndim - 1)
    fused_w = w * (gamma / var_sqrt).view(shape)
    fused_b = (b - mean)/var_sqrt * gamma + beta

    fused_conv.weight.data.copy_(fused_w)
    fused_conv.bias.data.copy_(fused_b)
    return fused_conv


def matches_module_pattern(pattern: Iterable[Type], node: fx.Node, modules: Dict[str, Any]):
    if len(node.args) == 0:
        return False
    nodes: Tuple[Any, fx.Node] = (node.args[0], node)
    for expected_type, current_node in zip(pattern, nodes):
        if not isinstance(current_node, fx.Node):
            return False
        if current_node.op != 'call_module':
            return False
        if not isinstance(current_node.target, str):  # target 其实就是当前 Node 要调用的对象的全限定名（对于Module实际上就是模块名）
            return False
        if current_node.target not in modules:
            return False
        if type(modules[current_node.target]) is not expected_type:
            return False
    return True


def fuse(model: torch.nn.Module, inplace=False) -> torch.nn.Module:
    """
    Fuses convolution/BN layers for given model. Will deepcopy your
    model by default, but can modify the model inplace as well.
    """
    train = model.training
    model.eval()
    patterns = [(nn.Conv1d, nn.BatchNorm1d),
                (nn.Conv2d, nn.BatchNorm2d),
                (nn.Conv3d, nn.BatchNorm3d)]
    if not inplace:
        model = copy.deepcopy(model)
    fx_model = fx.symbolic_trace(model)
    # modules = dict(fx_model.named_modules())
    modules = dict(model.named_modules())
    new_graph = copy.deepcopy(fx_model.graph)

    # search conv-bn pairs
    fuse_pairs = []
    for pattern in patterns:
        for node in new_graph.nodes:
            # if current node is BN and previous node is Conv
            if matches_module_pattern(pattern, node, modules):
                # Output of conv is shared by other nodes,
                # then we should not fuse this conv-bn pair
                if len(node.args[0].users) > 1:
                    continue
                conv_name = node.args[0].target
                bn_name = node.target
                fuse_pairs.append((conv_name, bn_name))

    # do fuse
    for conv_name, bn_name in fuse_pairs:
        conv = modules[conv_name]
        bn = modules[bn_name]
        fused_conv = fuse_conv_bn(conv, bn)
        _setattr(model, conv_name, fused_conv)
        _setattr(model, bn_name, PlaceHolder())
    model.train(train)
    return model
