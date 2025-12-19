import copy
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Function
import torch.ao.nn.quantized as nnq
import onnx
import onnx.helper as helper
from typing import Union
from compression.common_utils import _setattr
from compression.quantization.quantizer import *
from compression.quantization.quant_module import BaseQModule, QATModule, PTQModule


class Indicator(Function):
    @staticmethod
    def forward(ctx, input, name):
        return input.clone()

    @staticmethod
    def symbolic(g, input, name):
        return g.op("Indicator::Indicator", input, name_s=name)


class QuantIndicator(nn.Module):

    def __init__(self, mod: nn.Module, name: str, is_dorefa: bool = False):
        super(QuantIndicator, self).__init__()
        self.mod = mod
        self.name = name
        self.is_dorefa = is_dorefa

    def forward(self, inputs):
        if self.is_dorefa:
            # inputs = torch.clamp(0.1 * inputs, 0, 1)
            inputs = inputs * 0.1
        inputs = self.mod(inputs)
        return Indicator.apply(inputs, self.name)


# class DeployDoReFa(nn.Module):
#
#     def __init__(self, mod: nn.Module, name: str):
#         super(DeployDoReFa, self).__init__()
#         self.indicator = QuantIndicator(mod, name)
#
#     def forward(self, x):
#         x = torch.clamp(0.1 * x, 0, 1)
#         return self.indicator(x)


class SimulatedDeployMod(nn.Module):
    """For test"""

    def __init__(self, mod: nn.Module, wrapper: PTQModule):
        super(SimulatedDeployMod, self).__init__()
        self.mod = mod
        self.input_scale = wrapper.input_scale
        self.input_zp = wrapper.input_zero_point
        self.input_qmax = wrapper.input_qmax
        self.input_qmin = wrapper.input_qmin
        self.weight_scale = wrapper.weight_scale
        self.weight_zp = wrapper.weight_zero_point
        self.weight_qmax = wrapper.weight_qmax
        self.weight_qmin = wrapper.weight_qmin
        self.mod.weight.data = self._quantize(self.mod.weight.data, 1 / self.weight_scale, self.weight_zp, self.weight_qmax, self.weight_qmin)

    def _quantize(self, x, scale, zero_point, q_max, q_min):
        x = x * scale + zero_point
        x = torch.clamp(x, q_min, q_max)
        x = torch.round(x)
        return x

    def forward(self, x):
        x = self._quantize(x, 1 / self.input_scale, self.input_zp, self.input_qmax, self.input_qmin)
        return self.mod(x) * self.input_scale * self.weight_scale


def convert_to_deploy(graph, nodes, name, mod, initializer_map, quant_node_cnt):
    assert isinstance(mod, BaseQModule), "Only support conversion of '{}', but got '{}'".format(BaseQModule.__name__, type(mod).__name__)
    assert mod.input_flag and mod.weight_flag, "'input' and 'weight' should both be quantized to deploy"

    qparams = get_qparams(mod)
    qweight = _get_quantized_weight(mod.module.fp_weight.data, qparams)
    # qbias = None
    # if hasattr(mod.module, 'bias') and getattr(mod.module, 'bias') is not None:
    #     qbias = _get_quantized_bias(mod.module.bias, qparams)

    index = -1
    for i in range(len(nodes)):
        if nodes[i].op_type == 'Indicator' and nodes[i].attribute[0].s.decode() == name:
            index = i
            break

    indicator = nodes[index]
    fp_node = nodes[index-1]

    bias_attr = None
    if hasattr(mod.module, 'bias') and getattr(mod.module, 'bias') is not None:
        bias_attr = {}
        if fp_node.op_type == 'Add':
            bias_add_node = fp_node
            fp_node = nodes[index-2]
            add_input = copy.deepcopy(fp_node.output)[0]
            add_inputs = copy.deepcopy(bias_add_node.input)
            for inp in add_inputs:
                if inp != add_input:
                    bias_attr['bias_name'] = inp
                    break
            # remove Add node from Graph
            nodes.remove(bias_add_node)
            index -= 1
        else:
            bias_attr['bias_name'] = copy.deepcopy(fp_node.input)[2]
        bias_attr['node_name'] = fp_node.name + '_bias_add'
        bias_attr['data'] = mod.module.bias.data.numpy()

    # make TensorProto for reshaped bias if necessary
    if bias_attr is not None and qweight.ndim >= 4:  # conv2d: 4, conv3d: 5
        bias_data = bias_attr['data']
        bias_data = np.expand_dims(bias_data, 0)
        bias_data = np.expand_dims(bias_data, -1)
        bias_data = np.expand_dims(bias_data, -1)
        if qweight.ndim == 5:
            bias_data = np.expand_dims(bias_data, -1)
        new_bias = helper.make_tensor(bias_attr['bias_name'], onnx.TensorProto.FLOAT, bias_data.shape, bias_data)
        bias_init = initializer_map[bias_attr['bias_name']]
        graph.initializer.remove(bias_init)
        graph.initializer.append(new_bias)

    # make TensorProto for quantized int8 weights
    weight_name = fp_node.input[1]
    qweight = helper.make_tensor(weight_name, onnx.TensorProto.INT8, qweight.shape, qweight)
    weight_init = initializer_map[weight_name]
    graph.initializer.remove(weight_init)
    graph.initializer.append(qweight)

    # if qbias is not None:
    #     bias_name = fp_node.input[2]
    #     qbias = helper.make_tensor(bias_name, onnx.TensorProto.INT32, qbias.shape, qbias)
    #     bias_init = initializer_map[bias_name]
    #     graph.initializer.remove(bias_init)
    #     graph.initializer.append(qbias)

    node_quant = _get_node_quant(copy.deepcopy(fp_node.input), qparams, quant_node_cnt)
    node_core = _get_node_core(fp_node, copy.deepcopy(node_quant.output), mod.module)

    if bias_attr is not None:
        node_dequant = _get_node_dequant(graph, copy.deepcopy(node_core.output), copy.deepcopy(indicator.input), qparams)
        node_add = _get_node_add(copy.deepcopy(node_dequant.output), copy.deepcopy(indicator.output), bias_attr)
    else:
        node_dequant = _get_node_dequant(graph, copy.deepcopy(node_core.output), copy.deepcopy(indicator.output),
                                         qparams)

    # if isinstance(mod.module, nn.Linear) and qbias is not None:
    #     node_qadd = _get_node_qadd(copy.deepcopy(node_core.output), )
    # else:
    #     node_dequant = _get_node_dequant(graph, copy.deepcopy(node_core.output), copy.deepcopy(indicator.output), qparams)

    nodes.remove(nodes[index])
    nodes.remove(nodes[index-1])

    nodes.insert(index-1, node_quant)
    nodes.insert(index, node_core)
    nodes.insert(index+1, node_dequant)
    if bias_attr is not None:
        nodes.insert(index+2, node_add)


def get_qparams(mod: nn.Module):
    qparams = {}
    if isinstance(mod, PTQModule):
        if mod.input_flag:
            qparams['input_qmin'] = mod.input_qmin
            qparams['input_qmax'] = mod.input_qmax
            qparams['input_scale'] = mod.input_scale
            qparams['input_zp'] = mod.input_zero_point
        if mod.weight_flag:
            qparams['weight_qmin'] = mod.weight_qmin
            qparams['weight_qmax'] = mod.weight_qmax
            qparams['weight_scale'] = mod.weight_scale
            qparams['weight_zp'] = mod.weight_zero_point
    if isinstance(mod, QATModule):
        if mod.input_flag:
            qparams['input_qmin'] = mod.input_qmin
            qparams['input_qmax'] = mod.input_qmax
            if isinstance(mod.quantizer, LsqQuantizer):
                qparams['input_scale'], qparams['input_zp'] = mod.input_scale.data, torch.tensor(0.)
            else:
                qparams['input_scale'], qparams['input_zp'] = mod.quantizer.cal_input_qparams(mod.input_qmax, mod.input_qmin)
            if isinstance(mod.quantizer, PactQuantizer):
                qparams['upperbound'] = mod.upperbound
        if mod.weight_flag:
            qparams['weight_qmin'] = mod.weight_qmin
            qparams['weight_qmax'] = mod.weight_qmax
            if isinstance(mod.quantizer, LsqQuantizer):
                qparams['weight_scale'], qparams['weight_zp'] = mod.weight_scale.data, torch.tensor(0.)
            else:
                r_max, r_min = torch.max(mod.module.fp_weight.data), torch.min(mod.module.fp_weight.data)
                qparams['weight_scale'], qparams['weight_zp'] = mod.quantizer.cal_weight_qparams(r_max, r_min, mod.weight_qmax, mod.weight_qmin)
    return qparams


def _get_quantized_weight(weight: torch.Tensor, qparams: dict):
    scale = qparams['weight_scale']
    zp = qparams['weight_zp']
    qmin = qparams['weight_qmin']
    qmax = qparams['weight_qmax']

    weight = weight.numpy() / scale.numpy() + zp.numpy()
    weight = np.clip(weight, qmin, qmax)
    weight = np.round(weight)
    qweight = weight.astype(np.int8)

    if qweight.ndim == 2:  # for linear layer
        qweight = qweight.transpose(1, 0)

    return qweight


# def _get_quantized_bias(bias: torch.Tensor, qparams: dict):
#     weight_scale = qparams['weight_scale']
#     input_scale = qparams['input_scale']
#
#     bias = bias.detach().numpy() / weight_scale.numpy() / input_scale.numpy()
#     bias = np.clip(bias, np.iinfo(np.int32).min, np.iinfo(np.int32).max)
#     bias = np.round(bias)
#     qbias = bias.astype(np.int32)
#     return qbias


def _get_node_quant(node_inputs, qparams, quant_node_cnt):
    input_scale = qparams['input_scale']
    input_zp = qparams['input_zp']
    node_input = [node_inputs[0]]
    node_output = [node_inputs[0] + "_quant_{}_output".format(quant_node_cnt)]

    if input_scale == 0:
        raise ZeroDivisionError
    else:
        node_quant = helper.make_node('AscendQuant', inputs=node_input, outputs=node_output,
                                      scale=(1 / input_scale).item(), offset=input_zp.item(), quant_bit=8)
    return node_quant


def _get_node_dequant(graph, node_inputs, node_outputs, qparams):
    input_scale = qparams['input_scale']
    weight_scale = qparams['weight_scale']
    deq_scale = np.array(input_scale) * np.array(weight_scale)
    deq_scale = deq_scale.squeeze()
    # deq_scale = input_scale.numpy() * weight_scale.numpy()
    fp32_deq_scale = np.array(deq_scale, np.float32)
    uint32_deq_scale = np.frombuffer(fp32_deq_scale, np.uint32)
    uint64_result = np.zeros(fp32_deq_scale.shape, np.uint64)
    if len(uint64_result.shape) == 0:
        uint64_result = np.expand_dims(uint64_result, axis=0)
    uint64_result |= np.uint64(uint32_deq_scale)

    node_inputs = [node_inputs[0]]
    deq_scale_name = node_inputs[0] + "_deq_scale"
    deq_scale = helper.make_tensor(deq_scale_name, onnx.TensorProto.UINT64, uint64_result.shape, uint64_result)
    node_inputs.append(deq_scale_name)  # dequant 节点的输入包含 输入激活 和 deq_scale
    graph.initializer.append(deq_scale)  # deq_scale 加入 initializer

    node_dequant = helper.make_node("AscendDequant", inputs=node_inputs, outputs=node_outputs)
    return node_dequant


def _get_node_qconv(fp_node, node_inputs):
    node_inputs = [node_inputs[0]]
    # node_inputs.extend(copy.deepcopy(fp_node.input)[1:])
    node_inputs.append(copy.deepcopy(fp_node.input)[1])  # exclude the bias
    node_outputs = [copy.deepcopy(fp_node.output)[0] + '_qconv_output']
    attributes = {}
    for attr in fp_node.attribute:
        if attr.type == 2:
            attributes[attr.name] = attr.i
        elif attr.type == 7:
            attributes[attr.name] = attr.ints
        elif attr.type == 1:
            attributes[attr.name] = attr.f

    node_qconv = helper.make_node('Conv', name=fp_node.name, inputs=node_inputs, outputs=node_outputs, **attributes)
    return node_qconv


# int8 ConvTranspose is currently not supported by Ascend
def _get_node_qconvtrans(fp_node, node_inputs):
    node_inputs = [node_inputs[0]]
    # node_inputs.extend(copy.deepcopy(fp_node.input)[1:])
    node_inputs.append(copy.deepcopy(fp_node.input)[1])  # exclude the bias
    node_outputs = [copy.deepcopy(fp_node.output)[0] + '_qconvtrans_output']
    attributes = {}
    for attr in fp_node.attribute:
        if attr.type == 2:
            attributes[attr.name] = attr.i
        elif attr.type == 7:
            attributes[attr.name] = attr.ints
        elif attr.type == 1:
            attributes[attr.name] = attr.f

    node_qconv = helper.make_node('ConvTranspose', name=fp_node.name, inputs=node_inputs, outputs=node_outputs, **attributes)
    return node_qconv


# def _get_node_qlinear(fp_node, node_inputs):
#     node_inputs = [node_inputs[0]]
#     node_inputs.extend(copy.deepcopy(fp_node.input)[1:])
#     node_outputs = [copy.deepcopy(fp_node.output)[0] + '_qlinear_output']
#     attributes = {}
#     for attr in fp_node.attribute:
#         if attr.type == 2:
#             attributes[attr.name] = attr.i
#         elif attr.type == 7:
#             attributes[attr.name] = attr.ints
#         elif attr.type == 1:
#             attributes[attr.name] = attr.f
#
#     node_qlinear = helper.make_node('Gemm', inputs=node_inputs, name=fp_node.name, outputs=node_outputs, **attributes)
#     return node_qlinear


def _get_node_qmatmul(fp_node, node_inputs):
    node_inputs = [node_inputs[0]]
    node_inputs.append(copy.deepcopy(fp_node.input)[1])  # exclude the bias
    node_outputs = [copy.deepcopy(fp_node.output)[0] + '_qmatmul_output']
    node_qmatmul = helper.make_node('MatMul', inputs=node_inputs, name=fp_node.name, outputs=node_outputs)
    return node_qmatmul


def _get_node_add(node_inputs, node_outputs, bias_attr):
    node_inputs.append(bias_attr['bias_name'])
    node_add = helper.make_node('Add', inputs=node_inputs, name=bias_attr['node_name'], outputs=node_outputs)
    return node_add


def _get_node_core(fp_node, node_inputs, mod):
    if isinstance(mod, (nn.Conv2d, nn.Conv3d)):
        return _get_node_qconv(fp_node, node_inputs)
    elif isinstance(mod, nn.ConvTranspose3d):
        return _get_node_qconvtrans(fp_node, node_inputs)
    else:
        return _get_node_qmatmul(fp_node, node_inputs)
