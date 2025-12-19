import torch
import torch.nn as nn

__all__ = ['MinMaxPTQuantizer', 'MovingAvgMinMaxPTQuantizer']


class BasePTQuantizer(nn.Module):

    def __init__(self):
        super(BasePTQuantizer, self).__init__()

    def _cal_qparams(self, r_max, r_min, q_max, q_min):
        scale = (r_max - r_min) / (q_max - q_min)
        # zero_point = q_max - torch.round(r_max / scale)
        zero_point = q_min - torch.round(r_min / scale)
        zero_point = torch.clamp(zero_point, q_min, q_max)
        # zero_point = zero_point if zero_point >= 0 else torch.tensor(0.)
        # todo
        # non-zero zero point leads to performance degradation in Ascend
        # since 1) AscendDequant does not consider zero points
        #       2) even with zero points taken into consideration, error still exists.
        # only non-relu activated layer encounter this problem, for the activation is
        # not only distributed above 0 and should thus be quantized using symmetric scheme
        return scale, zero_point

    def _quantize(self, x, scale, zero_point, q_max, q_min):
        x = x / scale + zero_point
        x = torch.clamp(x, q_min, q_max)
        x = torch.round(x)
        x = (x - zero_point) * scale
        return x

    def input_collect(self, *args):
        raise NotImplementedError()

    def weight_collect(self, weight):
        min, max = torch.aminmax(weight.detach())
        return max, min

    def output_collect(self, *args):
        raise NotImplementedError()

    def cal_input_qparams(self, r_max, r_min, q_max, q_min):
        return self._cal_qparams(r_max, r_min, q_max, q_min)

    def cal_weight_qparams(self, r_max, r_min, q_max, q_min):
        scale = 2 * torch.where(r_max.abs() > r_min.abs(), r_max.abs(), r_min.abs()) / (q_max - q_min)
        return scale, torch.tensor(0.)

    def cal_output_qparams(self, r_max, r_min, q_max, q_min):
        return self._cal_qparams(r_max, r_min, q_max, q_min)

    def input_quantize(self, input, scale, zero_point, q_max, q_min):
        return self._quantize(input, scale, zero_point, q_max, q_min)

    def weight_quantize(self, weight, scale, zero_point, q_max, q_min):
        return self._quantize(weight, scale, zero_point, q_max, q_min)

    def output_quantize(self, output, scale, zero_point, q_max, q_min):
        return self._quantize(output, scale, zero_point, q_max, q_min)


class MinMaxPTQuantizer(BasePTQuantizer):
    """
    Layer-wise uniform quantization for input/output, filter-wise uniform symmetric quantization for weight
    """

    def __init__(self):
        super(MinMaxPTQuantizer, self).__init__()

    def _data_collect(self, x, old_max, old_min):
        min, max = torch.aminmax(x.detach())
        if max > old_max:
            old_max = max
        if min < old_min:
            old_min = min
        return old_max, old_min

    def input_collect(self, input, old_max, old_min):
        return self._data_collect(input, old_max, old_min)

    def output_collect(self, output, old_max, old_min):
        return self._data_collect(output, old_max, old_min)


class MovingAvgMinMaxPTQuantizer(BasePTQuantizer):
    """
    Layer-wise moving average min max uniform quantization for input/output;
    Channel-wise min max uniform symmetric quantization for weights
    """

    def __init__(self, moving_rate=0.01):
        super(MovingAvgMinMaxPTQuantizer, self).__init__()
        self.moving_rate = moving_rate

    def _data_collect(self, data, old_max, old_min):
        max, min = torch.max(data.detach()), torch.min(data.detach())
        if old_max == float('-inf') and old_min == float('inf'):
            return max, min
        max = old_max + self.moving_rate * (max - old_max)
        min = old_min + self.moving_rate * (min - old_min)
        return max, min

    def input_collect(self, input, old_max, old_min):
        return self._data_collect(input, old_max, old_min)

    def output_collect(self, output, old_max, old_min):
        return self._data_collect(output, old_max, old_min)

