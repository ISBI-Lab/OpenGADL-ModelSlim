import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from compression.utils import LayerInfo, check_dense_input_shape, ste, get_bits_length
from mindspore import Parameter, Tensor
import copy

from mindspore.ops.primitive import constexpr, Primitive, _primexpr
from mindspore.ops import functional as F


class ObserverBase(nn.Cell):
    def __init__(self):
        super(ObserverBase, self).__init__()

    def update_range(self, min_val, max_val):
        raise NotImplementedError

    def collect(self, input):
        min_val = ops.ReduceMin()(input)    # scalar
        max_val = ops.ReduceMax()(input)    # scalar
        self.update_range(min_val, max_val)


class MinMaxObserver(ObserverBase):
    def __init__(self):
        super(MinMaxObserver, self).__init__()
        self.min_val = ms.ops.zeros(1, ms.float32)
        self.max_val = ms.ops.zeros(1, ms.float32)
        self.first_update = True

    def update_range(self, min_val_cur, max_val_cur):
        if self.first_update:
            min_val = min_val_cur
            max_val = max_val_cur
            self.first_update = False
        else:
            min_val, _ = ms.ops.min(min_val_cur, self.min_val)  # return value, index
            max_val, _ = ms.ops.max(max_val_cur, self.max_val)  # return value, index
        self.min_val = min_val
        self.max_val = max_val


class MoveAvgObserver(ObserverBase):
    def __init__(self, momentum=0.1):
        super(MoveAvgObserver, self).__init__()
        self.min_val = ms.ops.zeros(1, ms.float32)
        self.max_val = ms.ops.zeros(1, ms.float32)
        self.first_update = True    # first update flag after init process
        self.momentum = momentum

    def update_range(self, min_val_cur, max_val_cur):
        if self.first_update:
            min_val = min_val_cur
            max_val = max_val_cur
            self.first_update = False
        else:
            min_val = (1 - self.momentum) * self.min_val + self.momentum * min_val_cur
            max_val = (1 - self.momentum) * self.max_val + self.momentum * max_val_cur
        self.min_val = min_val
        self.max_val = max_val


class PTQCell(nn.Cell):
    def __init__(self, layer: LayerInfo, config: dict):
        super(PTQCell, self).__init__()
        self.cell, self.name = layer.cell, layer.name   # only do change(quantization) in cell.weight and its input
        self.config = config
        # self.input_bits, self.weight_bits = config['input_bits'], config['weight_bits']
        self.input_bits = get_bits_length(self.config, 'input')
        self.weight_bits = get_bits_length(self.config, 'weight')
        self.cali_flag = True   # flag the calibration (collect min max values) process
        if not hasattr(self.cell, 'weight'):
            raise AttributeError("'{}' has no attribute 'weight'".format(self.name))
        '''PTQCell.origin_weight store full-precision cell.weight.data to prepare for usage'''
        # self.insert_param_to_cell('origin_weight', ms.Parameter(self.cell.weight.data, requires_grad=False))
        self.origin_weight = ms.Tensor(self.cell.weight.value(), dtype=ms.float32)
        # print(self.origin_weight)
        self.cell.weight.requires_grad = False
        '''the params needed for input and weight quantized method'''
        # if 'input' in self.config['quan_types']:
        if 'input' in self.config['quant_types']:
            self.input_qmax, self.input_qmin = 2 ** (self.input_bits - 1) - 1, 0
            self.input_rmax, self.input_rmin = None, None
            self.input_scale = ms.Tensor(1.0)
            self.input_zp = ms.Tensor(0.0)  # zp means zero_point
        # if 'weight' in self.config['quan_types']:
        if 'weight' in self.config['quant_types']:
            self.weight_qmax, self.weight_qmin = (2 ** self.weight_bits)/2 - 1, -(2 ** self.weight_bits)/2
            self.weight_rmax, self.weight_rmin = None, None
            self.weight_scale = ms.Tensor(1.0)
            self.weight_zp = ms.Tensor(0.0)  # zp means zero_point
        '''collect input and weight min max values observer init'''
        self.weight_observer = MinMaxObserver()
        self.input_observer = MinMaxObserver()
        '''the weight just need one observation, so set a flag to sign observation over'''
        self.weight_obOver = False

    def input_quantize(self, input):
        raise NotImplementedError("'{}' must override 'input_quantize'".format(type(self).__name__))

    def weight_quantize(self, weight):
        raise NotImplementedError("'{}' must override 'weight_quantize'".format(type(self).__name__))

    def cal_input_qparams(self):
        raise NotImplementedError("'{}' must override 'cal_input_qparams'".format(type(self).__name__))

    def cal_weight_qparams(self):
        raise NotImplementedError("'{}' must override 'cal_input_qparams'".format(type(self).__name__))

    def _quantize(self, x, scale, zero_point, q_max, q_min):
        x = x / scale + zero_point
        x = ops.clip_by_value(x, q_min, q_max)
        x = ops.round(x)
        x = (x - zero_point) * scale
        return x

    def calculate_process(self):
        """calculate scale and zero point"""
        if 'weight' in self.config['quant_types']:
            self.cal_weight_qparams()
        if 'input' in self.config['quant_types']:
            self.cal_input_qparams()
        # if 'weight' in self.config['quan_types']:
        #     self.cal_weight_qparams()
        # if 'input' in self.config['quan_types']:
        #     self.cal_input_qparams()

    def construct(self, x):
        """PTQCell construct process"""
        if self.cali_flag:
            '''
            during calibration, max min values of weight and input are collected by observation.
            Note that the weights should be original version to ensure the activation flow correct.
            '''
            if (not self.weight_obOver) and 'weight' in self.config['quant_types']:
                self.weight_observer.collect(self.cell.weight)      # now weight min max value are stored in weight_observer
                self.weight_obOver = True   # weight observation only do once
            if 'input' in self.config['quant_types']:
                self.input_observer.collect(x)  # now input min max value are stored in weight_observer
            # if (not self.weight_obOver) and 'weight' in self.config['quan_types']:
            #     self.weight_observer.collect(self.cell.weight)      # now weight min max value are stored in weight_observer
            #     self.weight_obOver = True   # weight observation only do once
            # if 'input' in self.config['quan_types']:
            #     self.input_observer.collect(x)  # now input min max value are stored in weight_observer
            out = self.cell(x)
            return out
        else:
            '''
            after calculate process, get scale and zero point, and the cali_flag is set to False, mean calibrate over.
            here is quantized forward process, do quantization first and then cell(quan_input)
            '''
            if 'weight' in self.config['quant_types']:
                self.cell.weight = self.weight_quantize(self.origin_weight)
            if 'input' in self.config['quant_types']:
                x = self.input_quantize(x)  # here x is quantized x
            # if 'weight' in self.config['quan_types']:
            #     self.cell.weight = self.weight_quantize(self.origin_weight)
            # if 'input' in self.config['quan_types']:
            #     x = self.input_quantize(x)  # here x is quantized x
            out = self.cell(x)
            return out


class MinMaxCell(PTQCell):
    def __init__(self, layer: LayerInfo, config: dict):
        super(MinMaxCell, self).__init__(layer, config)
        self.input_observer = MinMaxObserver()
        self.weight_observer = MinMaxObserver()

    def cal_input_qparams(self):
        self.input_rmin, self.input_rmax = self.input_observer.min_val, self.input_observer.max_val
        self.input_scale = (self.input_rmax - self.input_rmin) / (self.input_qmax - self.input_qmin)
        self.input_zp = ops.round(self.input_qmax - self.input_rmax / self.input_scale)

    def cal_weight_qparams(self):
        self.weight_rmin, self.weight_rmax = self.weight_observer.min_val, self.weight_observer.max_val
        rmax, rmin = ops.abs(self.weight_rmax), ops.abs(self.weight_rmin)
        amp_max = ms.numpy.where(rmax > rmin, rmax, rmin)  # amp means amplitude
        self.weight_scale = 2 * amp_max / (self.weight_qmax - self.weight_qmin)
        self.weight_zp = ms.Tensor(0.)

    def input_quantize(self, x):
        return self._quantize(x, self.input_scale, self.input_zp, self.input_qmax, self.input_qmin)

    def weight_quantize(self, weight):
        return self._quantize(weight, self.weight_scale, self.weight_zp, self.weight_qmax, self.weight_qmin)


class MoveAvgCell(PTQCell):
    def __init__(self, layer: LayerInfo, config: dict, moving_rate=0.01):
        super(MoveAvgCell, self).__init__(layer, config)
        self.input_observer = MoveAvgObserver(momentum=moving_rate)
        self.weight_observer = MoveAvgObserver(momentum=moving_rate)

    def cal_input_qparams(self):
        self.input_rmin, self.input_rmax = self.input_observer.min_val, self.input_observer.max_val
        self.input_scale = (self.input_rmax - self.input_rmin) / (self.input_qmax - self.input_qmin)
        self.input_zp = ops.round(self.input_qmax - self.input_rmax / self.input_scale)

    def cal_weight_qparams(self):
        self.weight_rmin, self.weight_rmax = self.weight_observer.min_val, self.weight_observer.max_val
        rmax, rmin = ops.abs(self.weight_rmax), ops.abs(self.weight_rmin)
        amp_max = ms.numpy.where(rmax > rmin, rmax, rmin)  # amp means amplitude
        self.weight_scale = 2 * amp_max / (self.weight_qmax - self.weight_qmin)
        self.weight_zp = ms.Tensor(0.)

    def input_quantize(self, x):
        return self._quantize(x, self.input_scale, self.input_zp, self.input_qmax, self.input_qmin)

    def weight_quantize(self, weight):
        return self._quantize(weight, self.weight_scale, self.weight_zp, self.weight_qmax, self.weight_qmin)


'''-->AdaRound Part Source Code Begin-------------------------------------------------------------->'''
'''
For Quantized Conv, Quantized Linear, Quantized ConvBN module
Before wrapping ConvBN, merge conv + bn within the model first
then do same wrapping and quantization flows for conv, linear, convBN
'''
# def own_hook_fn(cell_id, grad_input, grad_output):
#     print('cell grad_input:', grad_input[0].abs().mean())
#     print('cell grad_out:', grad_output.abs().mean())
#
# class WQCell(nn.Cell):
#     def __init__(self, qmin, qmax):
#         super(WQCell, self).__init__()
#         self.register_forward_hook(own_hook_fn)
#         self.weight_qmin=qmin
#         self.weight_qmax=qmax
#         self.soft_targets = True
#
#     def construct(self, w_floor, alpha):
#         """quantize process, please ensure the sacle and zero_point are calculated over"""
#         if self.soft_targets:
#             '''AdaRound 训练时优化的权重'''
#             w_ada = w_floor + ms.ops.clamp(ms.ops.sigmoid(alpha) * 1.2 - 0.1, 0, 1)
#         else:
#             '''AdaRound 测试时使用的权重, 某个模块优化alpha完成也要将soft_targets置为False'''
#             w_ada = w_floor + (alpha >= 0).float()  # 全是0，1
#         return w_ada


import numpy
class AdaRoundCell(PTQCell):
    def __init__(self, layer: LayerInfo, config: dict):
        super(AdaRoundCell, self).__init__(layer, config)
        '''reconstruct attributes'''
        self.weight_observer = MinMaxObserver()
        self.input_observer = MoveAvgObserver(momentum=0.1)
        '''new added for optimization alpha'''
        self.mode = 'origin'     # two possible choice ('origin', 'quantize')
        self.alpha = Parameter(ms.Tensor(numpy.zeros(self.cell.weight.shape, dtype=numpy.float32)))
        self.ada_init = None
        self.soft_targets = True
        self.gamma, self.zeta = -0.1, 1.1
        self.beta = 2 / 3
        self.input_copy = None
        self.output_copy = None
        self.collect = None

        # self.wq = WQCell(self.weight_qmin, self.weight_qmax)

    '''reconstruct method'''
    def construct(self, x):
        if self.cali_flag:
            '''
            during calibration, max min values of weight and input are collected by observation.
            Note that the weights should be original version to ensure the activation flow correct.
            '''
            if (not self.weight_obOver) and 'weight' in self.config['quant_types']:
                self.weight_observer.collect(self.cell.weight)  # now weight min max value are stored in weight_observer
                self.weight_obOver = True   # weight observation only do once
            if 'input' in self.config['quant_types']:
                self.input_observer.collect(x)  # now input min max value are stored in weight_observer
            out = self.cell(x)
            return out
        else:
            '''
            after calculate process, get scale and zero point, and the cali_flag is set to False, mean calibrate over.
            here is quantized forward process, do quantization first and then cell(quan_input)
            '''
            if self.collect == 'input':
                self.input_copy = x.copy()
            if self.mode == 'origin':
                quan_weight = self.origin_weight
            else:       # quantize mode
                if 'weight' in self.config['quant_types']:
                    quan_weight = self.weight_quantize(self.origin_weight)
                else:
                    quan_weight = self.origin_weight
                if 'input' in self.config['quant_types']:
                    x = self.input_quantize(x)  # here qx is quantized x

            if 'Conv2d' in self.cell.cls_name and 'BN' not in self.cell.cls_name:
                out = self.cell.conv2d(x, quan_weight)
                if self.cell.has_bias:
                    out = self.cell.bias_add(out, self.cell.bias)
            elif 'Dense' in self.cell.cls_name:
                x_shape = self.cell.shape_op(x)
                check_dense_input_shape(x_shape, self.cell.cls_name)
                if len(x_shape) != 2:
                    x = self.cell.reshape(x, (-1, x_shape[-1]))
                out = self.cell.matmul(x, quan_weight)
                if self.cell.has_bias:
                    out = self.cell.bias_add(out, self.cell.bias)
                if self.cell.activation_flag:
                    out = self.cell.activation(out)
                if len(x_shape) != 2:
                    out_shape = x_shape[:-1] + (F.shape(x)[-1],)
                    out = self.cell.reshape(x, out_shape)
            elif 'Conv2dBN' in self.cell.cls_name:
                out = self.cell.conv2d(x, quan_weight)
                if self.cell.has_bias:
                    out = self.cell.bias_add(out, self.cell.bias)
                out = self.cell.bn(out)
            else:
                print('cell class error, not in {Conv2d, Dense, Conv2dBN}')
                out = x
            if self.collect == 'output':
                self.output_copy = out.copy()
            return out

    def cal_input_qparams(self):
        self.input_rmin, self.input_rmax = self.input_observer.min_val, self.input_observer.max_val
        self.input_scale = (self.input_rmax - self.input_rmin) / (self.input_qmax - self.input_qmin)
        self.input_zp = ops.round(self.input_qmax - self.input_rmax / self.input_scale)

    def cal_weight_qparams(self):
        self.weight_rmin, self.weight_rmax = self.weight_observer.min_val, self.weight_observer.max_val
        rmax, rmin = ops.abs(self.weight_rmax), ops.abs(self.weight_rmin)
        amp_max = ms.numpy.where(rmax > rmin, rmax, rmin)  # amp means amplitude
        self.weight_scale = 2 * amp_max / (self.weight_qmax - self.weight_qmin)
        self.weight_zp = ms.Tensor(0.)
        # self.weight_zp = ops.round(self.weight_qmax - self.weight_rmax / self.input_scale)

    def input_quantize(self, x):
        x = x / self.input_scale + self.input_zp
        x = ops.clip_by_value(x, self.input_qmin, self.input_qmax)
        x = ops.round(x)
        x = (x - self.input_zp) * self.input_scale
        return x

    def weight_quantize(self, weight):
        """quantize process, please ensure the sacle and zero_point are calculated over"""
        if self.ada_init:
            w_floor = ms.ops.floor(weight / self.weight_scale)
            if self.soft_targets:
                '''AdaRound 训练时优化的权重'''
                w_ada = w_floor + self.get_soft_targets()  # 完整的是公式22的一部分clamp在底下 #self.get_soft_targets()是标准的公式23 h(V i,j)
            else:
                '''AdaRound 测试时使用的权重, 某个模块优化alpha完成也要将soft_targets置为False'''
                w_ada = w_floor + (self.alpha >= 0).float()  # 全是0，1
            w_out = w_ada + self.weight_zp
            w_out = (w_out.round() - ops.stop_gradient(w_out) + w_out).clamp(self.weight_qmin, self.weight_qmax)
            w_out = (w_out - self.weight_zp) * self.weight_scale
        else:
            w_out = weight / self.weight_scale + self.weight_zp
            w_out = ops.clip_by_value(w_out, self.weight_qmin, self.weight_qmax)
            w_out = ops.round(w_out)
            w_out = (w_out - self.weight_zp) * self.weight_scale
        return w_out

    '''new added method'''
    def init_alpha(self, x):
        scale = self.weight_scale
        x_floor = ms.ops.floor(x / scale)
        rest = (x / scale) - x_floor  # rest of rounding [0, 1)
        '''
        初始化时, 使得h(Vi,j)= w/s - floor(w/s)=rest 解从公式23 省去clip时有h(Vi,j)=sigmoid（Vi,j)=rest
        => sigmoid(alpha) = rest
        => alpha = -torch.log((self.zeta - self.gamma) / (rest - self.gamma) - 1)
        '''
        alpha = -ms.ops.log((self.zeta - self.gamma) / (rest - self.gamma) - 1)
        # self.alpha = Parameter(alpha)
        self.alpha.set_data(alpha)

    def get_soft_targets(self):
        """
        soft target 就是h(Vi,j), self.alpha 就是Vi,j
        """
        return ms.ops.clamp(ms.ops.sigmoid(self.alpha) * (self.zeta - self.gamma) + self.gamma, 0, 1)


def lp_loss(pred, tgt, p=2.0, reduction='none'):
    """
    loss function measured in L_p Norm
    """
    if reduction == 'none':
        return (pred - tgt).abs().pow(p).sum(axis=1).mean()
    else:
        return (pred - tgt).abs().pow(p).mean()


@_primexpr
def check_dense_input_shape(x, prim_name=None):
    """ check the shape of inputs"""
    msg_prefix = f"For '{prim_name}', the" if prim_name else "The"
    if len(x) < 2:
        raise ValueError(f"{msg_prefix} dimension of 'x' should not be less than 2, but got {len(x)}.")

'''-->AdaRound Part End'''
