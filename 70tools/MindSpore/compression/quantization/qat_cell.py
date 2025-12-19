import numpy as np
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.dataset import Dataset
import logging
from typing import Callable
from compression.utils import LayerInfo, check_dense_input_shape, ste, get_bits_length

__all__ = ['DoReFaCell', 'PactCell', 'LsqCell', 'Q8BERTCell', 'QUANTIZER_2_CELL', 'QUANTIZER_2_INITIALIZER']

_logger = logging.getLogger(__name__)
_logger.setLevel(logging.INFO)


class QATCell(nn.Cell):  # QATCell for Conv2d and Dense which provide different construct method for Conv2d and Dense

    def __init__(self, layer: LayerInfo, config: dict, bn_fuse: bool = False):
        super(QATCell, self).__init__()
        self.cell = layer.cell
        self.name = layer.name
        self.config = config
        self.bn_fuse = bn_fuse

        self.input_quantizer = QATCell.identity
        self.weigh_quantizer = QATCell.identity

        if isinstance(self.cell, nn.Conv2d):
            self._construct = self._run_conv2d
        elif isinstance(self.cell, nn.Dense):
            self._construct = self._run_dense
        else:
            raise TypeError("'cell' should be instance of 'Conv2D' or 'Dense', but got '{}'".format(type(layer).__name__))

        if not hasattr(self.cell, 'weight'):
            raise AttributeError("'{}' has no attribute 'weight'".format(self.name))
        self.insert_param_to_cell('weight', ms.Parameter(self.cell.weight.data, requires_grad=True))
        # MindSpore 没有 buffer，直接将 requires_grad 置 False
        self.cell.weight.requires_grad = False

        if 'input' in self.config['quant_types']:
            self.input_bits = get_bits_length(self.config, 'input')
            self.input_levels = int(2 ** self.input_bits)
            self.input_quantizer = self.input_quantize
        if 'weight' in self.config['quant_types']:
            self.weight_bits = get_bits_length(self.config, 'weight')
            self.weight_levels = int(2 ** self.weight_bits)
            self.weight_quantizer = self.weight_quantize

        # todo: BN fuse

    @staticmethod
    def identity(x):
        return x

    def _run_conv2d(self, x, weight):
        # do Conv2d construct
        output = self.cell.conv2d(x, weight)
        if self.cell.has_bias:
            output = self.bias_add(output, self.cell.bias)
        return output

    def _run_dense(self, x, weight):
        # do Dense layer construct
        x_shape = self.cell.shape_op(x)
        check_dense_input_shape(x_shape, self.cell.cls_name)
        if len(x_shape) != 2:
            x = self.cell.reshape(x, (-1, x_shape[-1]))
        x = self.cell.matmul(x, weight)
        if self.cell.has_bias:
            x = self.cell.bias_add(x, self.cell.bias)
        if self.cell.activation_flag:
            x = self.cell.activation(x)
        if len(x_shape) != 2:
            out_shape = x_shape[:-1] + (-1,)
            x = self.cell.reshape(x, out_shape)
        return x

    def construct(self, x):
        # do quantize
        x = self.input_quantize(x)
        weight = self.weight_quantize(self.weight)
        self.cell.weight.set_data(weight)
        # do Conv2d/Dense
        output = self._construct(x, weight)
        return output

    def input_quantize(self, input):
        raise NotImplementedError("'{}' must override 'input_quantize'".format(type(self).__name__))

    def weight_quantize(self, weight):
        raise NotImplementedError("'{}' must override 'weight_quantize'".format(type(self).__name__))


class DoReFaCell(QATCell):

    def input_quantize(self, input):
        input = ops.clip_by_value(0.1 * input, 0, 1)
        return ste(input * (self.input_levels - 1)) / (self.input_levels - 1)

    # def weight_quantize(self, weight):
    #     weight = ops.tanh(weight)
    #     weight = weight / (2 * ops.abs(weight).max()) + 0.5
    #     weight = ste(weight * (self.weight_levels - 1)) / (self.weight_levels - 1)
    #     weight = (weight - 0.5) * 2
    #     return weight

    def weight_quantize(self, weight):
        scale = (weight.max() - weight.min()) / (self.weight_levels - 1)
        weight = ste(weight / scale)
        return weight * scale


class PactCell(QATCell):

    def __init__(self, layer: LayerInfo, config: dict, bn_fuse: bool = False):
        super(PactCell, self).__init__(layer, config, bn_fuse)
        if 'input' in self.config['quant_types']:
            self.insert_param_to_cell('upper_bound', ms.Parameter([10.]))
            # self.upper_bound = ms.Parameter([10.])

    def input_quantize(self, input):
        outliers = ops.clip_by_value(input - self.upper_bound, ms.Tensor(0))
        input = (input - outliers) / self.upper_bound
        input = ste(input * (self.input_levels - 1)) / (self.input_levels - 1)
        return input * self.upper_bound

    # def weight_quantize(self, weight):
    #     # the paper use DoReFa to quantize weights
    #     weight = ops.tanh(weight)
    #     weight = weight / (2 * ops.abs(weight).max()) + 0.5
    #     weight = ste(weight * (self.weight_levels - 1)) / (self.weight_levels - 1)
    #     weight = (weight - 0.5) * 2
    #     return weight

    def weight_quantize(self, weight):
        scale = (weight.max() - weight.min()) / (self.weight_levels - 1)
        weight = ste(weight / scale)
        return weight * scale


class LsqCell(QATCell):

    def __init__(self, layer: LayerInfo, config: dict, bn_fuse: bool = False):
        super(LsqCell, self).__init__(layer, config, bn_fuse)
        if 'input' in self.config['quant_types']:
            self.insert_param_to_cell('input_scale', ms.Parameter([1.]))
            # self.input_scale = ms.Parameter([1.])
        if 'weight' in self.config['quant_types']:
            self.insert_param_to_cell('weight_scale', ms.Parameter([1.]))
        # self.wieght_scale = ms.Parameter([1.])

    def _grad_scale(self, scale, grad_scale):
        out = scale
        grad_out = scale * grad_scale
        return ops.stop_gradient(out - grad_out) + grad_out

    def _quantize(self, x, scale, qmax, qmin):
        grad_scale = 1.0 / ((qmax * x.numel()) ** 0.5)
        scale = self._grad_scale(scale, grad_scale)
        # print(scale.value() == 0)
        x = x / scale
        # x = op.clip_by_value(x, qmin, qmax)
        x = ste(x.clip(qmin, qmax))
        return x * scale

    def input_quantize(self, input):
        qmax, qmin = self.input_levels - 1, 0
        # print(self.cls_name + ' input_scale ', self.input_scale.value())
        return self._quantize(input, self.input_scale, qmax, qmin)

    def weight_quantize(self, weight):
        qmax = self.weight_levels / 2 - 1
        qmin = -self.weight_levels / 2
        # print(self.cls_name + ' weight_scale ', self.weight_scale.value())
        return self._quantize(weight, self.weight_scale, qmax, qmin)


class Q8BERTCell(QATCell):
    """
        quantization approach introduced in "Q8BERT: Quantized 8Bit BERT".
        apply symmetric linear quantization to both weights and activations.
    """

    def __init__(self, layer: LayerInfo, config: dict, bn_fuse: bool = False, ema_decay=0.9999):
        super(Q8BERTCell, self).__init__(layer, config, bn_fuse)
        self.ema_decay = ema_decay
        if 'input' in self.config['quant_types']:
            # todo: initializer
            self.insert_param_to_cell('input_thresh', ms.Parameter([0.], requires_grad=False))

    def _quantize(self, x, scale, qmax, qmin):
        x = x / scale
        x = ste(x.clip(qmin, qmax))
        return x * scale

    def _ema(self, x):
        # exponential moving average for updating activation scale
        if self.input_thresh.value() == 0:
            self.input_thresh.set_data(ms.Tensor([x.asnumpy()]))
        else:
            thresh = self.input_thresh + (1 - self.ema_decay) * (x - self.input_thresh)
            self.input_thresh.set_data(thresh)

    def input_quantize(self, input):
        # in some occasions, qmin = - qmax, though here we didn't use such setting
        qmax = self.input_levels / 2 - 1
        qmin = -self.input_levels / 2
        self._ema(input.abs().max())
        return self._quantize(input, self.input_thresh / qmax, qmax, qmin)

    def weight_quantize(self, weight):
        qmax = self.weight_levels / 2 - 1
        qmin = -self.weight_levels / 2
        scale = weight.abs().max()
        return self._quantize(weight, scale / qmax, qmax, qmin)


class LsqInitializer:

    @staticmethod
    def _input_initialize(model: nn.Cell, wrappers: list, dataset: Dataset, forward: Callable):  # model shouldn't be wrapped at this thme
        input_datas = {}

        def forward_hook(cell_id, inputs, outputs):
            # print(cell_id)
            assert len(inputs) == 1, "only support quantization of layers with single input"
            input_datas[cell_id] = inputs[0].abs().mean() * 2

        hook_handles = []
        for wrapper in wrappers:
            handle = wrapper.cell.register_forward_hook(forward_hook)
            hook_handles.append(handle)

        training = True if model.phase == 'train' else False
        model.set_train(False)
        for data in dataset.create_tuple_iterator():
            forward(*data)
            break

        for handle in hook_handles:
            handle.remove()

        for wrapper in wrappers:
            data = input_datas[wrapper.cell.cls_name + '(' + str(id(wrapper.cell)) + ')']
            qmax = wrapper.input_levels - 1
            # value = ms.Tensor([(data.abs().mean() * 2 / (qmax ** 0.5)).asnumpy()])
            value = ms.Tensor([(data / (qmax ** 0.5)).asnumpy()])
            if value != 0:
                wrapper.input_scale.set_data(value)
                _logger.info(wrapper.input_scale.name + ' initialized')
        model.set_train(training)

    @staticmethod
    def _weight_initialize(wrappers: list):
        for wrapper in wrappers:
            qmax = wrapper.weight_levels / 2 - 1
            value = ms.Tensor([(wrapper.weight.value().abs().mean() * 2 / (qmax ** 0.5)).asnumpy()])
            if value != 0:
                wrapper.weight_scale.set_data(value)
                _logger.info(wrapper.weight_scale.name + ' initialized')

    @staticmethod
    def initialize(model: nn.Cell, cells_to_compress: list, dataset: Dataset, forward: Callable):
        input_quant_wrapper = []
        weight_quant_wrapper = []
        for layer, wrapper in cells_to_compress:
            if 'input' in wrapper.config['quant_types']:
                input_quant_wrapper.append(wrapper)
            if 'weight' in wrapper.config['quant_types']:
                weight_quant_wrapper.append(wrapper)
        LsqInitializer._input_initialize(model, input_quant_wrapper, dataset, forward)
        LsqInitializer._weight_initialize(weight_quant_wrapper)


QUANTIZER_2_CELL = {'Lsq': LsqCell,
                    'DoReFa': DoReFaCell,
                    'Pact': PactCell,
                    'Q8Bert': Q8BERTCell}

QUANTIZER_2_INITIALIZER = {
    'Lsq': LsqInitializer
}