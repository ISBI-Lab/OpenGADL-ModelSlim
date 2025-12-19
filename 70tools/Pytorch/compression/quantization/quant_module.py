import torch
import torch.nn as nn
from typing import Dict
from .quantizer import ptq_quantizer, qat_quantizer
# from compression.utils import get_bits_length
from compression.common_utils import get_bits_length


class BaseQModule(nn.Module):

    def __init__(self, module: nn.Module, config: Dict):
        super(BaseQModule, self).__init__()
        self.module = module
        self.config = config
        self.input_flag = False
        self.weight_flag = False
        self.output_flag = False

        if 'input' in self.config['quant_types']:
            self.input_flag = True
            self.input_bits = get_bits_length(config, 'input')
            self.input_qmax, self.input_qmin = 2 ** (self.input_bits - 1) - 1, 0
            self.input_rmax, self.input_rmin = float('-inf'), float('inf')

        if 'weight' in self.config['quant_types']:
            self.weight_flag = True
            self.weight_bits = get_bits_length(config, 'weight')
            self.weight_qmax = 2 ** self.weight_bits / 2 - 1
            self.weight_qmin = -(self.weight_qmax + 1)
            assert hasattr(self.module, 'weight'), "module {} has no attribute 'weight'".format(self.module.name)
            self.module.register_parameter('fp_weight', nn.Parameter(self.module.weight.data))
            delattr(self.module, 'weight')  # 删除 parameter weight，注册 buffer weight，作为量化后 weight
            self.module.register_buffer('weight', torch.zeros_like(self.module.fp_weight.data))
            # buffer 和 普通参数 的区别在于 buffer 在模型保存和加载的时候可以写入和读出，是模型的持久状态

        if 'output' in self.config['quant_types']:
            self.output_flag = True
            self.output_bits = get_bits_length(config, 'output')
            self.output_qmax, self.output_qmin = 2 ** (self.output_bits - 1) - 1, 0
            self.output_rmax, self.output_rmin = float('-inf'), float('inf')


class QATModule(BaseQModule):

    def __init__(self, module, config, quantizer):
        super(QATModule, self).__init__(module, config)

        self.quantizer = qat_quantizer.__dict__[quantizer]()
        self.input_range_inited = False

        if self.input_flag:
            if isinstance(self.quantizer, qat_quantizer.LsqQuantizer):
                self.input_scale = nn.Parameter(torch.zeros(1))
            if isinstance(self.quantizer, qat_quantizer.PactQuantizer):
                self.upperbound = nn.Parameter(data=torch.tensor(10).float())

        if self.weight_flag and isinstance(self.quantizer, qat_quantizer.LsqQuantizer):
            self.weight_scale = nn.Parameter(torch.zeros(1))

        if self.output_flag and isinstance(self.quantizer, qat_quantizer.LsqQuantizer):
            self.output_scale = nn.Parameter(torch.zeros(1))

    def forward(self, *inputs):
        if self.input_flag:
            assert len(inputs) == 1, 'Quantization of inputs only supports module with single input'
            if not self.input_range_inited:
                # change from asymmetric to symmetric quantization if the acts are in fact asymmetric distributed
                if torch.min(inputs[0].detach()) < 0:
                    self.input_qmax = 2 ** (self.input_bits - 1) - 1
                    self.input_qmin = -self.input_qmax - 1
                self.input_range_inited = True
            qparams = (self.input_qmax, self.input_qmin)
            qparams += (self.upperbound,) if isinstance(self.quantizer, qat_quantizer.PactQuantizer) else ()
            qparams += (self.input_scale,) if isinstance(self.quantizer, qat_quantizer.LsqQuantizer) else ()
            inp = self.quantizer.input_quantize(inputs[0], *qparams)
            inputs = (inp,)

        if self.weight_flag:
            qparams = (self.weight_qmax, self.weight_qmin)
            qparams += (self.weight_scale,) if isinstance(self.quantizer, qat_quantizer.LsqQuantizer) else ()
            qweight = self.quantizer.weight_quantize(self.module.fp_weight, *qparams)
            self.module.weight = qweight

        out = self.module(*inputs)

        if self.output_flag:
            qparams = (self.output_qmax, self.output_qmin)
            qparams += (self.output_scale,) if isinstance(self.quantizer, qat_quantizer.LsqQuantizer) else ()
            out = self.quantizer.output_quantize(out, *qparams)
        return out


class PTQModule(BaseQModule):
    def __init__(self, module, config, quantizer):
        super(PTQModule, self).__init__(module, config)
        self.quantizer = ptq_quantizer.__dict__[quantizer]()
        self.calibrated = False
        if self.input_flag:
            self.register_buffer('input_scale', torch.tensor(1.))
            self.register_buffer('input_zero_point', torch.tensor(0))

        if self.weight_flag:
            self.register_buffer('weight_scale', torch.tensor(1.))
            self.register_buffer('weight_zero_point', torch.tensor(0))
            self.weight_rmax, self.weight_rmin = self.quantizer.weight_collect(self.module.fp_weight.data)
            self.weight_scale, self.weight_zero_point = self.quantizer.cal_weight_qparams(self.weight_rmax, self.weight_rmin,
                                                                                          self.weight_qmax, self.weight_qmin)
            self.module.weight = self.quantizer.weight_quantize(self.module.fp_weight.data, self.weight_scale,
                                                                self.weight_zero_point, self.weight_qmax, self.weight_qmin)
        if self.output_flag:
            self.register_buffer('output_scale', torch.tensor(1.))
            self.register_buffer('output_zero_point', torch.tensor(0))

    # 校准更新 rmax, rmin
    def _calibrate_forward(self, *inputs):
        if self.input_flag:
            assert len(inputs) == 1, 'Quantization of inputs only supports module with single input'
            self.input_rmax, self.input_rmin = self.quantizer.input_collect(inputs[0].data, self.input_rmax, self.input_rmin)
            # change from asymmetric to symmetric quantization if the acts are in fact asymmetric distributed
            # if self.input_rmin < 0:
            #     self.input_qmax = 2 ** (self.input_bits - 1) - 1
            #     self.input_qmin = -self.input_qmax - 1

        out = self.module(*inputs)

        if self.output_flag:
            self.output_rmax, self.output_rmin = self.quantizer.output_collect(out.data, self.output_rmax, self.output_rmin )
        return out

    def _forward(self, *inputs):
        if self.input_flag:
            assert len(inputs) == 1, 'Quantization of inputs only supports module with single input'
            inp = self.quantizer.input_quantize(inputs[0], self.input_scale, self.input_zero_point,
                                                self.input_qmax, self.input_qmin)
            inputs = (inp,)

        out = self.module(*inputs)
        if self.output_flag:
            out = self.quantizer.output_quantize(out, self.output_scale, self.output_zero_point,
                                                 self.output_qmax, self.output_qmin)
        return out

    def forward(self, *inputs):
        if self.calibrated:
            return self._forward(*inputs)
        else:
            return self._calibrate_forward(*inputs)

