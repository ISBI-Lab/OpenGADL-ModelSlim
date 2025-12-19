import torch
import torch.nn as nn
import torch.nn.functional as F
from .tools import get_bits_length, STE

__all__ = ["DoReFaQuantizer", "PactQuantizer", "LsqQuantizer", "Q8BertQuantizer"]


class BaseQATQuantizer:  # (nn.Module)
    # ste: STE  # 只定义，没初始化，hasattr()返回 false

    def __init__(self):
        super(BaseQATQuantizer, self).__init__()

    def _fake_quantize(self, x, scale, zero_point, q_max, q_min):
        x = x / scale + zero_point
        x = torch.clamp(x, q_min, q_max)
        x = STE.apply(x)
        x = (x - zero_point) * scale
        return x

    def _cal_act_qparams(self, q_max, q_min):
        scale = 1 / (q_max - q_min)
        return torch.tensor(scale), torch.tensor(0.)

    def cal_input_qparams(self, q_max, q_min):
        return self._cal_act_qparams(q_max, q_min)

    def cal_weight_qparams(self, r_max, r_min, q_max, q_min):
        scale = 2 * torch.where(r_max.abs() > r_min.abs(), r_max.abs(), r_min.abs()) / (q_max - q_min)
        return scale, torch.tensor(0.)

    def cal_output_qparams(self, q_max, q_min):
        return self._cal_act_qparams(q_max, q_min)

    def input_quantize(self, *args):
        raise NotImplementedError()

    def weight_quantize(self, *args):
        raise NotImplementedError()

    def output_quantize(self, *args):
        raise NotImplementedError()


class DoReFaQuantizer(BaseQATQuantizer):

    def __init__(self):
        super(DoReFaQuantizer, self).__init__()

    def input_quantize(self, input, q_max, q_min):
        scale, zp = self.cal_input_qparams(q_max, q_min)
        input = torch.clamp(0.1 * input, 0, 1)
        return self._fake_quantize(input, scale, zp, q_max, q_min)

    def weight_quantize(self, weight, q_max, q_min):
        r_max, r_min = torch.max(weight.data), torch.min(weight.data)
        scale, zp = self.cal_weight_qparams(r_max, r_min, q_max, q_min)
        return self._fake_quantize(weight, scale, zp, q_max, q_min)

    def output_quantize(self, output, q_max, q_min):
        scale, zp = self.cal_output_qparams(q_max, q_min)
        return self._fake_quantize(output, scale, zp, q_max, q_min)


class PactQuantizer(BaseQATQuantizer):

    def __init__(self):
        super(PactQuantizer, self).__init__()
        # self.upperbound = nn.Parameter(data=torch.tensor(10).float())

    def input_quantize(self, input, q_max, q_min, upperbound):
        scale, zp = self.cal_input_qparams(q_max, q_min)
        outliers = torch.clamp(input - upperbound, 0)
        input = (input - outliers) / upperbound
        input = self._fake_quantize(input, scale, zp, q_max, q_min)
        return input * upperbound

    def weight_quantize(self, weight, q_max, q_min):
        r_max, r_min = torch.max(weight.data), torch.min(weight.data)
        scale, zp = self.cal_weight_qparams(r_max, r_min, q_max, q_min)
        return self._fake_quantize(weight, scale, zp, q_max, q_min)

    def output_quantize(self, output, q_max, q_min):
        scale, zp = self.cal_output_qparams(q_max, q_min)
        return self._fake_quantize(output, scale, zp, q_max, q_min)


class LsqQuantizer(BaseQATQuantizer):

    def __init__(self):
        super(LsqQuantizer, self).__init__()
        # 初始化为 0（或者inf），以便在方法中判断并进行真正有效的初始化
        # self.weight_scale = nn.Parameter(torch.zeros(1))
        # self.input_scale = nn.Parameter(torch.zeros(1))
        # self.output_scale = nn.Parameter(torch.zeros(1))

    # forward: y = x；backward: y_grad = x * y_grad_scale
    # 也就是前向恒等映射，反向做梯度缩放
    def _grad_scale(self, x, grad_scale):
        y = x
        y_grad = x * grad_scale
        return (y - y_grad).detach() + y_grad

    def _quantize(self, x, scale, zp, q_max, q_min):
        grad_scale = 1.0 / ((q_max * x.numel()) ** 0.5)
        scale = self._grad_scale(scale, grad_scale)  # .to('cuda:0')
        return self._fake_quantize(x, scale, zp, q_max, q_min)

    def quantize(self, x, scale, zp, q_max, q_min):
        if scale.data == 0:
            # initialize scale parameters
            scale.data = x.data.detach().abs().mean() * 2 / (q_max ** 0.5)
        return self._quantize(x, scale, zp, q_max, q_min)

    def input_quantize(self, input, q_max, q_min, scale):
        return self.quantize(input, scale, torch.tensor(0.), q_max, q_min)

    def weight_quantize(self, weight, q_max, q_min, scale):
        return self.quantize(weight, scale, torch.tensor(0.), q_max, q_min)

    def output_quantize(self, output, q_max, q_min, scale):
        return self.quantize(output, scale, torch.tensor(0.), q_max, q_min)

    # def cal_input_qparams(self, *args):
    #     return self.input_scale, torch.tensor(0.)
    #
    # def cal_weight_qparams(self, *args):
    #     return self.weight_scale, torch.tensor(0.)
    #
    # def cal_output_qparams(self, *args):
    #     return self.output_scale, torch.tensor(0.)


class Q8BertQuantizer(BaseQATQuantizer):
    """
        quantization approach introduced in "Q8BERT: Quantized 8Bit BERT".
        apply symmetric linear quantization to both weights and activations.
    """

    def __init__(self, ema_decay=0.9999):
        super(Q8BertQuantizer, self).__init__()
        self.ema_decay = ema_decay
        # todo: initializer
        self.register_buffer('input_thresh', torch.Tensor([0]))

    def _quantize(self, x, scale, qmax, qmin):
        x = x / scale
        x = STE(x.clip(qmin, qmax))
        return x * scale

    def _ema(self, x):
        # exponential moving average for updating activation scale
        if self.input_thresh.value() == 0:
            self.input_thresh = x.data
        else:
            thresh = self.input_thresh + (1 - self.ema_decay) * (x - self.input_thresh)
            self.input_thresh = thresh

    def input_quantize(self, input, input_levels):
        # in some occasions, qmin = - qmax, though here we didn't use such setting
        qmax = input_levels / 2 - 1
        qmin = -input_levels / 2
        self._ema(input.abs().max())
        return self._quantize(input, self.input_thresh / qmax, qmax, qmin)

    def weight_quantize(self, weight, weight_levels):
        qmax = weight_levels / 2 - 1
        qmin = -weight_levels / 2
        scale = weight.abs().max()
        return self._quantize(weight, scale / qmax, qmax, qmin)


# class LsqInitializer:
#
#     @staticmethod
#     def _input_initialize(model: nn.Module, wrappers: list, data_loader):
#         input_datas = {}
#
#         def forward_hook(wrapper, inputs):
#             # print(cell_id)
#             assert len(inputs) == 1, "only support quantization of layers with single input"
#             input_datas[wrapper.__repr__() + '(' + str(id(wrapper)) + ')'] = inputs[0].abs().mean() * 2
#
#         hook_handles = []
#         for wrapper in wrappers:
#             # handle = wrapper._forward_pre_hook()
#             cell = wrapper.module
#             handle = wrapper.module.register_forward_pre_hook(forward_hook)
#             hook_handles.append(handle)
#
#         data, _ = next(iter(data_loader))
#         data = data.to('cuda:0')
#         model.train(False)
#         model.eval()
#         model(data)
#
#         for handle in hook_handles:
#             handle.remove()
#
#         for wrapper in wrappers:
#             key = wrapper.module.__repr__() + '(' + str(id(wrapper.module)) + ')'
#             data = input_datas[key]
#             qmax = wrapper.input_levels - 1
#             value = torch.tensor([(data.abs().mean() * 2 / (qmax ** 0.5)).detach()])
#             if value.item() != 0:
#                 wrapper.quantizer.input_scale = value
#                 # print(wrapper.module.__repr__() + '(' + str(id(wrapper.module)) + ')' + '.input_scale initialized')
#         model.train()
#
#     @staticmethod
#     def _weight_initialize(wrappers: list):
#         for wrapper in wrappers:
#             qmax = wrapper.weight_levels / 2 - 1
#             value = torch.tensor([(wrapper.module.weight.data.abs().mean() * 2 / (qmax ** 0.5))])
#             if value.item() != 0:
#                 wrapper.quantizer.weight_scale = value
#                 # print(wrapper.module.__repr__() + '(' + str(id(wrapper.module)) + ')' + '.weight_scale initialized')
#
#     @staticmethod
#     def initialize(model: nn.Module, cells_to_compress, data_loader):
#         input_quant_wrapper = []
#         weight_quant_wrapper = []
#         for layer, wrapper in cells_to_compress:
#             if 'input' in wrapper.config['quant_types']:
#                 input_quant_wrapper.append(wrapper)
#             if 'weight' in wrapper.config['quant_types']:
#                 weight_quant_wrapper.append(wrapper)
#         LsqInitializer._input_initialize(model, input_quant_wrapper, data_loader)
#         LsqInitializer._weight_initialize(weight_quant_wrapper)

