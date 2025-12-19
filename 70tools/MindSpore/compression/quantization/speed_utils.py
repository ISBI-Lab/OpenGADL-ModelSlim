import numpy as np
from mindspore import nn
import mindspore as ms
import mindspore.ops as ops
from mindspore.ops import operations as P
from mindspore import Tensor
from mindspore.common import dtype as mstype
from mindspore.common.parameter import Parameter
from compression.quantization.qat_cell import PactCell, DoReFaCell, LsqCell
from compression.quantization.ptq_cell import MinMaxCell, MoveAvgCell, AdaRoundCell
from mindspore.ops import functional as F
# from compression.quantization.ptq_cell_c1 import AdaRoundCell
from mindspore.ops.operations import _inner_ops
QAT_CELLS = (PactCell, DoReFaCell, LsqCell)
PTQ_CELLS = (MinMaxCell, MoveAvgCell, AdaRoundCell)



# class Mat(nn.Cell):
#     def __init__(self):
#         super().__init__()
#         self.matmul = P.MatMul()
#         self.reshape = P.Reshape()
#         self.shape_op = P.Shape()
#     def construct(self, x, weight):


#         x_shape = self.shape_op(x)
#         # check_dense_input_shape(x_shape, self.cls_name)
#         if len(x_shape) != 2:
#             x = self.reshape(x, (-1, x_shape[-1]))
#         x = self.matmul(x, weight)
#         # if self.has_bias:
#         #     x = self.bias_add(x, self.bias)
#         # if self.activation_flag:
#         #     x = self.activation(x)
#         if len(x_shape) != 2:
#             out_shape = x_shape[:-1] + (F.shape(x)[-1],)
#             x = self.reshape(x, out_shape)
#         return x
class MatMul(nn.Cell):
    def __init__(self):
        super(MatMul, self).__init__()
        self.matmul = ops.MatMul()

    def construct(self, x, y):
        x = ops.cast(x, ms.int32)
        y = ops.cast(y, ms.int32)
        return ops.cast(self.matmul(x, y), ms.int32)





class DeployCell(nn.Cell):
    r"""
    The deploy block of quantized model

    use the scale and offset quant input float or float16 data to int8 data,
    then use the op core compute wiht input int8 data, output with int32
    dequant layer dequant int32 data to float data

    args:
        op_core: The cube layer
        weight: The quantized int8 weight
        quant_op: The quant layer
        dequant_op: The dequant layer
        dtype: The dtype of op_core compute output
    Inputs:
        Tensor of shape :math:`(N, C_{in}, H_{in}, W_{in})`
    Outputs:
        Tensor of shape :math:`(N, C_{out}, H_{out}, W_{out})`.
    """
    def __init__(self,
                 op_core,
                 weight,
                 quant_op,
                 dequant_op,
                 quant_param,
                 upper_bound,
                 quant_type,
                 compute_cell):
        super().__init__()
        self.op_core = op_core
        self.weight = Parameter(weight, name='weight')
        self.weight_offset = Parameter(
            np.zeros(shape=(1, 1, 1, 1), dtype=np.int8), name='weight_offset')
        self.quant = quant_op
        self.dequant = dequant_op
        self.quant_param = quant_param
        self.quant_type = quant_type
        if upper_bound != None:
            self.upper_bound = Parameter(upper_bound)
        else:
            self.upper_bound = None
        self.cast = ops.Cast()
        self.sub = ops.Sub()
        self.bn = compute_cell.bn if hasattr(compute_cell, 'bn') else None
        self.is_matmul = isinstance(compute_cell, nn.Dense)
        self.has_bias = compute_cell.has_bias
        self.dtype = P.DType()
        if self.has_bias:
            self.bias = compute_cell.bias
            self.bias_add = compute_cell.bias_add
        else:
            self.bias = None
        self.dtype = ops.DType()
        if isinstance(compute_cell, nn.Dense):
            self.activation = compute_cell.activation
            self.activation_flag = compute_cell.activation_flag
        else:
            self.activation = None
            self.activation_flag = False

    def construct(self, input_x):
        # quantizationx
        input_dtype = self.dtype(input_x)
        if self.quant_type is not None:
            if self.quant_type == 'Pact':
                input_x = ops.clip_by_value(input_x, .0, self.upper_bound)
            elif self.quant_type == 'DoReFa':
                input_x = ops.clip_by_value(0.1 * input_x, 0, 1)
            elif self.quant_type == 'Lsq':
                input_x = ops.clip_by_value(input_x, 0, 255)

        input_x = self.quant(input_x)

        # todo: test code
        #input_x = ops.cast(input_x, mstype.float32)
        if not self.is_matmul:
            # is conv2d
            if self.has_bias:
                # weight - weight_offset(all zero) to match FE pattern
                weight = self.sub(self.weight, self.weight_offset)
                #
                output_x = self.op_core(input_x, weight)
            else:

                output_x = self.op_core(input_x, self.weight)

        else:
            # is matmul

            output_x = self.op_core(input_x, self.weight)

            # output_x = ops.cast(output_x, mstype.int32)

        # de-quantization
        output_x = self.dequant(output_x, self.quant_param)
        if self.quant_type == 'adaround':
            output_x = self.bn(output_x)
        output_x = self.cast(output_x, input_dtype)
        if self.has_bias:
            output_x = self.bias_add(output_x , self.bias)
            # output_x = output_x + self.bias

        # output_x = self.dequant(output_x)

        if self.activation_flag:
            output_x = self.activation(output_x)
        return output_x

    # def extend_repr(self):
    #     """representation of subgraph"""
    #     desc = 'quant={}, op_core={}, dequant={}, weight={}, bias={}'.format(
    #         self.quant, self.op_core, self.dequant, self.weight, self.bias)
    #     return desc


def _fuse_bias_tensor(cell, weight_w, offset_d, bias, layer_name):
    if isinstance(cell, nn.Dense):
        weight_w = weight_w.asnumpy().astype(np.int32)
        bias = bias - (weight_w * offset_d).sum(axis=0)

    left_bound = -2**31
    right_bound = 2**31-1
    for item in bias:
        int_bias = round(item)
        if int_bias <= left_bound or int_bias >= right_bound:
            print('Quantized bias {} of layer "{}" exceed int32 ' \
                'range:[{}, {}], please add it to skip layer.'.format(
                    int_bias, layer_name, left_bound, right_bound))
            raise RuntimeError('Do bias quantize failed.')

    return Tensor(bias, mstype.int32)


def is_invalid(value_array):
    """
    check whether there's inf or nan in value_array
    """
    is_array_invalid = np.isnan(value_array) | np.isinf(value_array)
    return is_array_invalid.any()


def convert_weight_to_int8(wrapper_cell, scale_w, weight_levels=None):
    """Convert fake-quantized weight to int8 weight"""
    weight = wrapper_cell.weight.value().asnumpy()

    if weight_levels is not None:
        qmax = weight_levels / 2 - 1
        qmin = - weight_levels / 2
        weight = np.clip(weight, qmin, qmax)

    weight = np.round(weight / scale_w)
    weight_int8 = weight.astype(np.int8)

    if isinstance(wrapper_cell.cell, nn.Dense):
        weight_int8 = np.transpose(weight_int8)

    return weight_int8


def get_params_qat(cell):
    """" get the scale and offset from wrapper cell"""
    if not isinstance(cell, QAT_CELLS):
        raise TypeError("unexpected type '{}'".format(cell.cls_name))

    q_params = {}
    if isinstance(cell, PactCell):
        if hasattr(cell, 'input_bits'):
            q_params['scale_d'] = 1 / (getattr(cell, 'input_levels') - 1)
            q_params['upper_bound'] = getattr(cell, 'upper_bound').value().asnumpy()
        if hasattr(cell, 'weight_bits'):
            weight = cell.weight.value().asnumpy()
            q_params['scale_w'] = (weight.max() - weight.min()) / (getattr(cell, "weight_levels") - 1)

    elif isinstance(cell, DoReFaCell):
        if hasattr(cell, 'input_bits'):
            q_params['scale_d'] = 1 / (getattr(cell, 'input_levels') - 1)
        if hasattr(cell, 'weight_bits'):
            weight = cell.weight.value().asnumpy()
            q_params['scale_w'] = (weight.max() - weight.min()) / (getattr(cell, "weight_levels") - 1)

    elif isinstance(cell, LsqCell):
        if hasattr(cell, 'input_scale'):
            q_params['scale_d'] = cell.input_scale.value().asnumpy()
            q_params['input_levels'] = getattr(cell, 'input_levels')
        if hasattr(cell, 'weight_scale'):
            q_params['scale_w'] = cell.weight_scale.value().asnumpy()
            q_params['weight_levels'] = getattr(cell, 'weight_levels')

    return q_params

def _fuse_quant_param(deq_scale, offset_w, shift_bits):
    """Fuse dequant scale, offset_w and shift_bits to uint64 data"""
    float32_deq_scale = np.array(deq_scale, np.float32)
    uint32_deq_scale = np.frombuffer(float32_deq_scale, np.uint32)

    int8_offset_w = np.array(offset_w, np.int8)
    uint8_offset_w = np.frombuffer(int8_offset_w, np.uint8)

    int8_shift_n = np.array(shift_bits, np.int8)
    uint8_shift_n = np.frombuffer(int8_shift_n, np.uint8)

    # fuse parameter
    # |-----------------|47:40|--------|39:32|--------|31:0|
    #                  offset_w [8]    shift_N [8]    deq_scale [32]
    quant_param = np.zeros(deq_scale.size, dtype=np.uint64)
    for index in range(deq_scale.size):
        quant_param[index] = uint8_offset_w[index]
        quant_param[index] = (quant_param[index] << np.uint32(8))\
                                + uint8_shift_n[index]
        quant_param[index] = (quant_param[index] << np.uint32(32))\
                                + uint32_deq_scale[index]
    return quant_param



def _get_fused_quant_param(scale_d, scale_w, offset_w):
    deq_scale = scale_d * scale_w
    shift_bits = [0] * deq_scale.size
    quant_param = _fuse_quant_param(deq_scale, offset_w, shift_bits)
    return quant_param

# class Conv2dBN(nn.Cell):
#     def __init__(self, compute_cell):
#         super().__init__()
#         self.bn = compute_cell.bn
#         self.conv2d = compute_cell.conv2d
#     def construct(self, x, weight):
#         quant_out = self.conv2d(x, weight)
#         quant_out = ops.cast(quant_out, mstype.float16)
#         out = self.bn(quant_out)
#         out = ops.cast(out, mstype.int32)
#         return out

def convert_to_deploy(wrapper_cell):
    """
    transform wrapper cell to deploy cell
    """
    # def has_bias(cell):
    #     for key in cell.parameters_dict().keys():
    #         if key.endswith('bias'):
    #             return True
    #     return False

    quant_params = get_params_qat(wrapper_cell)
    layer_name = wrapper_cell.name
    compute_cell = wrapper_cell.cell

    if 'scale_d' not in quant_params or 'scale_w' not in quant_params:
        raise ValueError("In order to accelerate, the 'input' and 'weight' should both be quantized!")

    scale_d = quant_params['scale_d']
    scale_w = quant_params['scale_w']
    deq_scale = scale_d * scale_w
    offset_w = .0

    if is_invalid(wrapper_cell.weight.data.asnumpy()):
        raise ValueError('Invalid value(nan or inf) in weight in layer {}'.format(layer_name))

    weight_levels = quant_params['weight_levels'] if isinstance(wrapper_cell, LsqCell) else None
    weight_tensor = Tensor(convert_weight_to_int8(wrapper_cell, scale_w, weight_levels), mstype.int8)
    # todo: test code
    # weight_tensor = Tensor(convert_weight_to_int8(wrapper_cell, scale_w), mstype.float32)

    # bias_tensor = None
    # if has_bias(compute_cell):
    #     if is_invalid(compute_cell.bias.data.asnumpy()):
    #         raise ValueError('Invalid value(nan or inf) in bias in layer {}'.format(layer_name))
    #     bias_tensor = compute_cell.bias.data.asnumpy() / (scale_d * scale_w)
    #     bias_tensor = _fuse_bias_tensor(compute_cell, weight_tensor, offset_d, bias_tensor, layer_name)

    # quant_param = Tensor(_get_fused_quant_param(scale_d, scale_w, offset_w),
    #                      mstype.uint64)

    if isinstance(compute_cell, nn.Dense):
        # op_core = ops.MatMul()
        # op_core = ops.matmul
        # op_core = Mat()
        op_core = ops.matmul
    elif isinstance(compute_cell, nn.Conv2d):
        op_core = compute_cell.conv2d
    else:
        raise RuntimeError('Unsupported compute cell type')

    upper_bound = None
    if isinstance(wrapper_cell, PactCell):
        upper_bound = quant_params['upper_bound']
        quant_param = Tensor(_get_fused_quant_param(scale_d, scale_w*upper_bound, offset_w),
                             mstype.uint64)
        quant_op = _inner_ops.Quant(float(1 / (scale_d * upper_bound)), .0)
        dequant_op = _inner_ops.Dequant()
        quant_type = 'Pact'
    elif isinstance(wrapper_cell, DoReFaCell):
        quant_param = Tensor(_get_fused_quant_param(scale_d, scale_w, offset_w),
                             mstype.uint64)
        quant_op = _inner_ops.Quant(float(1 / scale_d), .0)
        dequant_op = _inner_ops.Dequant()
        quant_type = 'DoReFa'
    elif isinstance(wrapper_cell, LsqCell):
        quant_param = Tensor(_get_fused_quant_param(scale_d, scale_w, offset_w),
                             mstype.uint64)
        quant_op = _inner_ops.Quant(float(1 / scale_d), .0)
        dequant_op = _inner_ops.Dequant()
        quant_type = 'Lsq'
    return DeployCell(op_core, weight_tensor, quant_op, dequant_op, quant_param, upper_bound, quant_type, compute_cell)



def get_params_ptq(cell):
    """" get the scale and offset from wrapper cell"""
    if not isinstance(cell, PTQ_CELLS):
        raise TypeError("unexpected type '{}'".format(cell.cls_name))

    q_params = {}
    q_params['scale_d'] = Tensor(cell.input_scale).value().asnumpy()
    q_params['scale_w'] = Tensor(cell.weight_scale).value().asnumpy()
    q_params['input_zp'] = Tensor(cell.input_zp).value().asnumpy()
    q_params['weight_zp'] = Tensor(cell.weight_zp).value().asnumpy()
    q_params['weight_bits'] = cell.weight_bits
    q_params['input_bits'] = cell.input_bits
    if isinstance(cell, AdaRoundCell):
        q_params['alpha'] = Tensor(cell.alpha).value().asnumpy()


    return q_params


def convert_ptq_weight_to_int8(wrapper_cell, scale_w, weight_levels=None):
    """Convert fake-quantized weight to int8 weight"""
    weight = wrapper_cell.origin_weight.value().asnumpy()

    if weight_levels is not None:
        qmax = weight_levels / 2 - 1
        qmin = - weight_levels / 2
        weight = np.clip(weight, qmin, qmax)

    weight = np.round(weight / scale_w)
    weight_int8 = weight.astype(np.int8)

    if isinstance(wrapper_cell.cell, nn.Dense):
        weight_int8 = np.transpose(weight_int8)

    return weight_int8


def convert_adaround_weight_to_int8(wrapper_cell, scale_w, alpha, weight_levels=None):
    """Convert fake-quantized weight to int8 weight"""
    weight = wrapper_cell.origin_weight.value().asnumpy()

    if weight_levels is not None:
        qmax = weight_levels / 2 - 1
        qmin = - weight_levels / 2
        weight = np.clip(weight, qmin, qmax)

    weight = np.floor(weight / scale_w)
    weight = weight + (alpha >= 0).astype(float)
    weight = np.round(weight)
    weight_int8 = weight.astype(np.int8)

    if isinstance(wrapper_cell.cell, nn.Dense):
        weight_int8 = np.transpose(weight_int8)

    return weight_int8


def convert_ptq_to_deploy(wrapper_cell):
    """
    transform wrapper cell to deploy cell
    """
    # def has_bias(cell):
    #     for key in cell.parameters_dict().keys():
    #         if key.endswith('bias'):
    #             return True
    #     return False

    quant_params = get_params_ptq(wrapper_cell)
    layer_name = wrapper_cell.name
    compute_cell = wrapper_cell.cell

    if 'scale_d' not in quant_params or 'scale_w' not in quant_params:
        raise ValueError("In order to accelerate, the 'input' and 'weight' should both be quantized!")

    scale_d = quant_params['scale_d']
    scale_w = quant_params['scale_w']
    deq_scale = scale_d * scale_w
    offset_w = quant_params['weight_zp']
    offset_d = quant_params['input_zp']

    upper_bound = None
    quant_type = None

    # if is_invalid(wrapper_cell.weight.data.asnumpy()):
    if is_invalid(wrapper_cell.origin_weight.value().asnumpy()):
        raise ValueError('Invalid value(nan or inf) in weight in layer {}'.format(layer_name))

    weight_levels = int(2 ** quant_params['weight_bits'])
    if isinstance(wrapper_cell, AdaRoundCell):
        alpha = quant_params['alpha']
        # print('layer_name:{}'.format(scale_w))
        weight_tensor = Tensor(convert_adaround_weight_to_int8(wrapper_cell, scale_w, alpha, weight_levels), mstype.int8)
        quant_type = 'adaround'
    else:
        weight_tensor = Tensor(convert_ptq_weight_to_int8(wrapper_cell, scale_w, weight_levels), mstype.int8)


    if isinstance(compute_cell, nn.Dense):
        op_core = MatMul()

        # op_core = ops.MatMul()
        # op_core = ops.matmul
    elif isinstance(compute_cell, nn.Conv2d):
        op_core = compute_cell.conv2d
    else:
        raise RuntimeError('Unsupported compute cell type')



    quant_param = Tensor(_get_fused_quant_param(scale_d, scale_w, offset_w),
                             mstype.uint64)
    
    quant_op = _inner_ops.Quant(float(1 / scale_d), float(offset_d))
    dequant_op = _inner_ops.Dequant()

    return DeployCell(op_core, weight_tensor, quant_op, dequant_op, quant_param, upper_bound, quant_type, compute_cell)
