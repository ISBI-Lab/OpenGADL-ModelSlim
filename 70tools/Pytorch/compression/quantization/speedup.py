import numpy as np
import torch
import torch.nn as nn
import torch.ao.nn.quantized as nnq
from typing import Union
from compression.quantization.quantizer import *
from compression.quantization.quant_module import BaseQModule, QATModule, PTQModule


class DeployQModule(nn.Module):

    def __init__(self, quant: nnq.Quantize, module: nnq.Conv2d):
        super(DeployQModule, self).__init__()
        self.quant = quant
        self.conv = module
        self.dequant = nnq.DeQuantize()

    def forward(self, x):
        x = self.quant(x)
        x = self.conv(x)
        return self.dequant(x)


class DeployDoReFaModule(nn.Module):

    def __init__(self, module: DeployQModule):
        super(DeployDoReFaModule, self).__init__()
        self.module = module

    def forward(self, x):
        x = torch.clamp(0.1 * x, 0, 1)
        return self.module(x)


class DeployPactModule(nn.Module):

    def __init__(self, module: DeployQModule, upperbound):
        super(DeployPactModule, self).__init__()
        self.module = module
        self.upperbound = upperbound

    def forward(self, x):
        outliers = torch.clamp(x - self.upperbound, 0)
        x = (x - outliers) / self.upperbound
        return self.module(x)


def convert_to_deploy(mod: nn.Module):
    assert isinstance(mod, BaseQModule), "Only support conversion of '{}', but got '{}'".format(BaseQModule.__name__, type(mod).__name__)
    assert mod.input_flag and mod.weight_flag and mod.output_flag, "'input', 'weight' and 'output' should all be quantized"
    qparams = get_qparams(mod)
    deploy_block = _get_deploy_block(mod, qparams)
    return deploy_block


def get_qparams(mod: nn.Module):
    qparams = {}
    if isinstance(mod, PTQModule):
        if mod.input_flag:
            qparams['input_bits'] = mod.input_bits
            qparams['input_scale'] = mod.input_scale
            qparams['input_zp'] = mod.input_zero_point
        if mod.weight_flag:
            qparams['weight_bits'] = mod.weight_bits
            qparams['weight_scale'] = mod.weight_scale
            qparams['weight_zp'] = mod.weight_zero_point
        if mod.output_flag:
            qparams['output_bits'] = mod.output_bits
            qparams['output_scale'] = mod.output_scale
            qparams['output_zp'] = mod.output_zero_point
    if isinstance(mod, QATModule):
        if mod.input_flag:
            qparams['input_bits'] = mod.input_bits
            if isinstance(mod.quantizer, LsqQuantizer):
                qparams['input_scale'], qparams['input_zp'] = mod.input_scale, torch.tensor(0.)
            else:
                qparams['input_scale'], qparams['input_zp'] = mod.quantizer.cal_input_qparams(mod.input_qmax, mod.input_qmin)
            if isinstance(mod.quantizer, PactQuantizer):
                qparams['upperbound'] = mod.upperbound
        if mod.weight_flag:
            qparams['weight_bits'] = mod.weight_bits
            if isinstance(mod.quantizer, LsqQuantizer):
                qparams['weight_scale'], qparams['weight_zp'] = mod.weight_scale, torch.tensor(0.)
            else:
                r_max, r_min = torch.max(mod.module.fp_weight.data), torch.min(mod.module.fp_weight.data)
                qparams['weight_scale'], qparams['weight_zp'] = mod.quantizer.cal_weight_qparams(r_max, r_min, mod.weight_qmax, mod.weight_qmin)
        if mod.output_flag:
            qparams['output_bits'] = mod.output_bits
            if isinstance(mod.quantizer, LsqQuantizer):
                qparams['output_scale'], qparams['output_zp'] = mod.output_scale, torch.tensor(0.)
            else:
                qparams['output_scale'], qparams['output_zp'] = mod.quantizer.cal_output_qparams(mod.output_qmax, mod.output_qmin)
    return qparams


def _get_quantized_weight(weight: torch.Tensor, scale, zp):
    qweight = torch.quantize_per_tensor(weight, float(scale), int(zp), dtype=torch.qint8)
    return qweight


def _get_deploy_block(mod: nn.Module, qparams: dict) -> Union[DeployQModule]:
    fp_mod = mod.module
    quant = nnq.Quantize(qparams['input_scale'].item(), qparams['input_zp'].item(), dtype=torch.quint8)
    qweight = _get_quantized_weight(fp_mod.fp_weight.data, qparams['weight_scale'], qparams['weight_zp'])

    if isinstance(fp_mod, (nn.Conv2d, nn.Conv3d)):
        qmod = _get_qconv(fp_mod, qweight, qparams)
    elif isinstance(fp_mod, nn.Linear):
        qmod = _get_qlinear(fp_mod, qweight, qparams)
    else:
        raise TypeError("unexpected type '{}".format(type(fp_mod).__name__))

    deploy_block = DeployQModule(quant, qmod)

    if isinstance(mod.quantizer, DoReFaQuantizer):
        deploy_block = DeployDoReFaModule(deploy_block)
    if isinstance(mod.quantizer, PactQuantizer):
        deploy_block = DeployPactModule(deploy_block, qparams['upperbound'])

    return deploy_block


def _get_qlinear(mod: nn.Linear, qweight: torch.Tensor, qparams: dict) -> nnq.Linear:
    qlinear = nnq.Linear(mod.in_features, mod.out_features, dtype=torch.qint8)  # weight dtype must be qint8
    qlinear.set_weight_bias(qweight, mod.bias)
    qlinear.scale = qparams['output_scale']
    qlinear.zero_point = qparams['output_zp']
    return qlinear


def _get_qconv(conv: Union[nn.Conv2d, nn.Conv3d], qweight: torch.Tensor, qparams: dict) -> Union[nnq.Conv2d, nnq.Conv3d]:
    if isinstance(conv, nn.Conv2d):
        qconv = nnq.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                           conv.dilation, conv.groups, conv.bias is not None, conv.padding_mode)
    else:
        qconv = nnq.Conv3d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                           conv.dilation, conv.groups, conv.bias is not None, conv.padding_mode)
    qconv.set_weight_bias(qweight, conv.bias)
    qconv.scale = qparams['output_scale']
    qconv.zero_point = qparams['output_zp']
    return qconv
