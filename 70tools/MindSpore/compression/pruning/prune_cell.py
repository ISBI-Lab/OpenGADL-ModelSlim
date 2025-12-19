import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
# from typing import Dict
from compression.utils import LayerInfo, check_dense_input_shape

__all__ = ['PruneWeightCell', 'PruneBnCell']


class PruneCell(nn.Cell):

    def __init__(self, layer: LayerInfo, config: dict):
        super(PruneCell, self).__init__()
        self.cell = layer.cell
        self.name = layer.name
        self.config = config

        # 注册 weight 和 mask
        if isinstance(self.cell, (nn.Conv2d, nn.Dense)):
            pruning_target_names = ['weight', 'bias']
        elif isinstance(self.cell, nn.BatchNorm2d):  # mindspore 中 BN 层参数名不同
            pruning_target_names = ['gamma', 'beta']
        else:
            raise TypeError("Unsupported type '{}'".format(type(self.cell).__nane__))
        for target_name in pruning_target_names:
            target_mask = '{}_mask'.format(target_name)
            pruning_target = getattr(self.cell, target_name, None)
            if hasattr(self.cell, target_name) and pruning_target is not None:
                self.insert_param_to_cell(target_name, ms.Parameter(mnp.empty_like(pruning_target)))
                self.insert_param_to_cell(target_mask, ms.Parameter(mnp.ones_like(pruning_target), requires_grad=False))

        self._freeze()

    def _freeze(self):
        raise NotImplementedError("'{}' should override method '_freeze()'".format(type(self).__name__))


class PruneWeightCell(PruneCell):  # should provide different construct method for Conv2d and Dense

    def __init__(self, layer: LayerInfo, config: dict):
        super(PruneWeightCell, self).__init__(layer, config)

        if isinstance(self.cell, nn.Conv2d):
            self._construct = self._run_conv2d
        elif isinstance(self.cell, nn.Dense):
            self._construct = self._run_dense
        else:
            raise TypeError(
                "'cell' should be instance of 'Conv2D' or 'Dense', but got '{}'".format(type(layer).__name__))

    def _freeze(self):
        """
        将模型原 cell 的 weight 以及 bias 设为不可训练
        """
        self.weight.set_data(self.cell.weight.value())
        self.cell.weight.requires_grad = False
        if self.cell.has_bias:
            self.bias.set_data(self.cell.bias.value())
            self.cell.bias.requires_grad = False

    def _run_conv2d(self, x):
        # apply mask to weight
        masked_weight = ops.mul(self.weight, self.weight_mask.value())
        self.cell.weight.set_data(masked_weight)  # cpu 上加上这句会异常终止，考虑不再每次更新，只在最终更新一次
        # do Conv2d construct
        output = self.cell.conv2d(x, masked_weight)
        # do bias_add
        if self.cell.has_bias:
            # apply mask to bias
            masked_bias = ops.mul(self.bias, self.bias_mask)
            self.cell.bias.set_data(masked_bias)
            output = self.bias_add(output, masked_bias)
        return output

    def _run_dense(self, x):
        # apply mask to weight
        masked_weight = ops.mul(self.weight, self.weight_mask.value())
        self.cell.weight.set_data(masked_weight)  # cpu 上加上这句会异常终止，考虑不再每次更新，只在最终更新一次
        # do Dense layer construct
        x_shape = self.cell.shape_op(x)
        check_dense_input_shape(x_shape, self.cell.cls_name)
        if len(x_shape) != 2:
            x = self.cell.reshape(x, (-1, x_shape[-1]))
        x = self.cell.matmul(x, masked_weight)
        if self.cell.has_bias:
            # apply mask to bias
            masked_bias = ops.mul(self.bias, self.bias_mask)
            self.cell.bias.set_data(masked_bias)
            x = self.cell.bias_add(x, masked_bias)
        if self.cell.activation_flag:
            x = self.cell.activation(x)
        if len(x_shape) != 2:
            out_shape = x_shape[:-1] + (-1,)
            x = self.cell.reshape(x, out_shape)
        return x

    def construct(self, x):
        return self._construct(x)


class PruneBnCell(PruneCell):

    def __init__(self, layer: LayerInfo, config: dict):
        super(PruneBnCell, self).__init__(layer, config)

        if not isinstance(self.cell, nn.BatchNorm2d):
            raise TypeError("a 'BatchNorm2d' object is required, but got '{}'".
                            format(type(self.cell).__name__))

    def _freeze(self):
        """
        将模型原 cell 的 gamma 以及 beta 设为不可训练
        """
        self.gamma.set_data(self.cell.gamma.value())
        self.cell.gamma.requires_grad = False
        self.beta.set_data(self.cell.beta.value())
        self.cell.beta.requires_grad = False

    # def _unfreeze(self):
    #     self.cell.gamma.requires_grad = True
    #     self.cell.beta.requires_grad = True

    def _run_bn(self, x, gamma, beta):
        self.cell._check_input_dim(self.cell.shape(x), self.cell.cls_name)
        if self.cell.use_batch_statistics is None:
            if self.cell.training:
                return self.cell.bn_train(x,
                                          gamma,
                                          beta,
                                          self.cell.moving_mean,
                                          self.cell.moving_variance)[0]
            if not self.cell.training:
                return self.cell.bn_infer(x,
                                          gamma,
                                          beta,
                                          self.cell.moving_mean,
                                          self.cell.moving_variance)[0]

        if self.cell.use_batch_statistics:
            return self.cell.bn_train(x,
                                      gamma,
                                      beta,
                                      self.cell.moving_mean,
                                      self.cell.moving_variance)[0]

        return self.cell.bn_infer(x,
                                  gamma,
                                  beta,
                                  self.cell.moving_mean,
                                  self.cell.moving_variance)[0]

    def construct(self, x):
        # apply mask to weight, bias
        masked_gamma = ops.mul(self.gamma, self.gamma_mask)
        # self.cell.gamma.set_data(masked_gamma.value())
        masked_beta = ops.mul(self.beta, self.beta_mask)
        # self.cell.beta.set_data(masked_beta.value())
        return self._run_bn(x, masked_gamma, masked_beta)
