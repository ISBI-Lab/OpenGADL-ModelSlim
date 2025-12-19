import math
import logging
import numpy as np
import mindspore as ms
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore.dataset import Dataset
from mindspore.nn.optim import Optimizer
from scipy.spatial import distance
from scipy.sparse.linalg import lsmr
from typing import Callable, Dict, Optional, Tuple, Union
from compression.pruning.prune_cell import *
from compression.utils import LayerInfo, _setattr, _getattr
from compression.pruning.utils import GraphAnalyzer, update_channel_out

__all__ = ['NormFilterPruner', 'FPGMFilterPruner', 'APoZChannelPruner',
           'SlimChannelPruner', 'BertPruner']

logger = logging.getLogger(__name__)
logger.addHandler(logging.StreamHandler())
logger.setLevel(logging.INFO)


class Pruner:

    def __init__(self, config: dict, input_shape: tuple = None, dep_mode: bool = False):
        super(Pruner, self).__init__()
        self.config = config
        self._validate_config()
        self.input_shape = input_shape
        self.dep_mode = dep_mode
        if self.dep_mode and input_shape is None:
            raise ValueError("For 'dep_mode=True', the 'input_shape' must be given!")
        # self.model = None
        self._cells_to_compress = None
        self._prune_idx = None
        self.pruning_groups = None

    def _validate_config(self):
        if not isinstance(self.config, dict):
            raise TypeError("A 'dict' object is required, not '{}'".format(type(self.config).__name__))
        valid_keys = ['ignored_layers', 'prune_layers']
        if valid_keys[1] not in self.config:  # 'pruned_layers' must be given，optionally give 'ignored_layers'
            raise KeyError("'{}' must be specified!".format(valid_keys[1]))
        for key, value in self.config.items():
            if key not in valid_keys:
                raise KeyError("invalid key '{}'".format(key))
            if not isinstance(value, list):
                raise TypeError("A 'list' object is required for the value of '{}', not '{}'".
                                format(key, type(value).__name__))

            if key == valid_keys[0]:  # for 'ignored_layers'
                if not all(isinstance(item, str) for item in value):
                    raise TypeError("The elements of the value of '{}' are required to be all 'str' objects.".format(key))
            else:  # for 'prune_layers'
                if not all(isinstance(item, dict) for item in value):
                    raise TypeError("The elements of the value of '{}' are required to be all 'dict' objects.".format(key))
                _valid_keys = ['sparsity', 'op_types', 'op_names']  # sparsity' + 'op_types' or 'sparsity' + 'op_names'
                for item in value:
                    if _valid_keys[0] not in item:  # 'sparsity' is necessary
                        raise KeyError("'{}' must be specified!".format(_valid_keys[0]))
                    if _valid_keys[1] not in item and _valid_keys[2] in item:  # require at least one of them
                        raise KeyError("'{}' or '{}' must be specified!".format(_valid_keys[1], _valid_keys[2]))

                    for _key, _value in item.items():
                        if _key not in _valid_keys:
                            raise KeyError("invalid key '{}'".format(_key))
                        if _key == _valid_keys[0]:  # for 'sparsity'
                            if not isinstance(_value, float):
                                raise TypeError("A 'float' object is required for the value of '{}'".format(_key))
                            if not (0 < _value < 1):
                                raise ValueError("The value of '{}' must be within (0, 1)".format(_key))
                        else:  # for 'op_types' and 'op_names'
                            if not all(isinstance(item, str) for item in _value):
                                raise TypeError("The elements of the value of '{}' "
                                                "are required to be all 'str' objects.".format(_key))

    def _detect_cells_to_compress(self, model: nn.Cell):
        self._cells_to_compress = {}
        for name, cell in model.cells_and_names():
            if cell == model:
                continue
            layer = LayerInfo(name, cell)
            config = self._match_config(layer)
            if config is not None:
                wrapped_cell = self._get_wrapped_cell(layer, config)
                self._cells_to_compress[layer.name] = wrapped_cell
                #print(layer.name)

    @property
    def cells_to_compress(self):
        return self._cells_to_compress

    def _wrap_model(self, model: nn.Cell):
        for name, wrapped_cell in self._cells_to_compress.items():
            _setattr(model, name, wrapped_cell)


    def _match_config(self, layer: LayerInfo) -> Optional[dict]:
        matched_config = None
        if 'ignored_layers' in self.config and layer.name in self.config['ignored_layers']:
            return matched_config

        for config in self.config['prune_layers']:
            if 'op_names' in config and layer.name in config['op_names']:
                return config
            if 'op_types' in config and layer.type in config['op_types']:
                matched_config = config

        return matched_config

    def _get_wrapped_cell(self, layer: LayerInfo, config: dict) -> nn.Cell:
        if isinstance(layer.cell, (nn.Conv2d, nn.Dense)):
            return PruneWeightCell(layer, config)
        elif isinstance(layer.cell, nn.BatchNorm2d):
            return PruneBnCell(layer, config)
        else:
            raise TypeError("Un expected type '{}'".format(type(layer.cell).__name__))

    # todo
    def bulid_dependency(self, model: nn.Cell):
        dummy_input = ms.Tensor(np.random.randn(*self.input_shape), dtype=ms.dtype.float32)
        graph = GraphAnalyzer(model, dummy_input)
        graph.analyze()
        return graph.groups

    def split_pruning_groups(self, dep_groups):
        self.pruning_groups = []
        for group in dep_groups:
            # out: the layers of which the out channels will be pruned
            # in: the layers behind 'out' of which the input channels will be pruned to match the out channels of 'out'
            # middle: BN layers between 'out' and 'in'
            pruning_group = {"out": [], "middle": [], "in": []}

            # if any([key in self.cells_to_compress.keys() for key in group.ms_starts.keys()]):
            if len(group.ms_starts) > 0:
                if not all(key in self.cells_to_compress.keys() for key in group.ms_starts.keys()):
                    logger.warning("Dependencies exist between certain unselected layers and selected layers!"
                                   " Automatically exclude related layers from pruning.")
                    for key in group.ms_starts.keys():
                        if key in self._cells_to_compress.keys():
                            logger.warning("Layer '{}' excluded!".format(key))
                            self._cells_to_compress.pop(key)

                else:
                    for key in group.ms_starts.keys():
                        pruning_group["out"].append(key)
                    for key in group.ms_middles.keys():
                        pruning_group["middle"].append(key)
                    for key in group.ms_ends.keys():
                        pruning_group["in"].append(key)
                    self.pruning_groups.append(pruning_group)

    def _check_mask_dependency(self):
        # check if masks match the dependencies
        for pruning_group in self.pruning_groups:
            # fetch one key from pruning_group, it is actually not necessary the first key
            first_key = pruning_group["out"][0]
            idx = self._prune_idx[first_key].asnumpy()
            idx = set(idx)
            length = len(idx)
            for key in pruning_group["out"]:
                # within one dep_group, the zero idx should be identical
                # which means their intersection should be themselves
                if key == first_key:
                    continue
                assert len(set(self._prune_idx[key].asnumpy()) & idx) == length, "Error within masks!"

    def convert(self, model: nn.Cell):
        assert self.dep_mode, "Only support 'convert' in 'dep_mode'!"

        # remove redundant channels
        # firstly process the wrappers
        for name, wrapper in self._cells_to_compress.items():
            cell = wrapper.cell
            prune_idx = self._prune_idx[name].asnumpy()
            weight = wrapper.weight.asnumpy()
            weight = np.delete(weight, prune_idx, axis=0)
            # have to replace the Conv2D op core with a new one
            update_channel_out(cell, weight.shape[0])
            # have to replace the parameter 'weight' with a new one
            # simply replace the value of the original parameter will incur error during forward
            cell.weight = ms.Parameter(ms.Tensor(weight), name + '.weight')
            if hasattr(wrapper, "bias") and getattr(wrapper, "bias", None) is not None:
                bias = wrapper.bias.asnumpy()
                bias = np.delete(bias, prune_idx)
                cell.bias = ms.Parameter(ms.Tensor(bias), name + '.bias')
            _setattr(model, name, cell)

        # then process the left
        for pruning_group in self.pruning_groups:
            # fetch one key from pruning_group, it is actually not necessary the first key
            first_key = pruning_group["out"][0]
            prune_idx = self._prune_idx[first_key].asnumpy()
            for key in pruning_group["middle"]:
                cell = _getattr(model, key)
                if not isinstance(cell, nn.BatchNorm2d):
                    continue
                gamma = cell.gamma.asnumpy()
                gamma = np.delete(gamma, prune_idx)
                # update cell attr 'num_features'
                cell.num_features = gamma.shape[0]
                cell.gamma = ms.Parameter(ms.Tensor(gamma), key + '.gamma')
                beta = cell.beta.asnumpy()
                beta = np.delete(beta, prune_idx)
                cell.beta = ms.Parameter(ms.Tensor(beta), key + '.beta')
                moving_mean = cell.moving_mean.asnumpy()
                moving_mean = np.delete(moving_mean, prune_idx)
                cell.moving_mean = ms.Parameter(ms.Tensor(moving_mean), key + '.moving_mean')
                moving_variance = cell.moving_variance.asnumpy()
                moving_variance = np.delete(moving_variance, prune_idx)
                cell.moving_variance = ms.Parameter(ms.Tensor(moving_variance), key + '.moving_variance')

            for key in pruning_group["in"]:
                cell = _getattr(model, key)
                weight = cell.weight.asnumpy()
                weight = np.delete(weight, prune_idx, axis=1)
                # update cell attr 'in_channels'
                cell.in_channels = weight.shape[1]
                cell.weight = ms.Parameter(ms.Tensor(weight), key + '.weight')
                # when pruning the input channels, bias should not be affected as
                # bias size is equivalent to the number of output channels

    def prune(self, model: nn.Cell, *args) -> nn.Cell:
        if not isinstance(model, nn.Cell):
            raise TypeError("a '{}' object is required, not '{}'".format(type(nn.Cell).__name__, type(model).__name__))
        # build dependency
        dep_groups = None
        if self.dep_mode:
            dep_groups = self.bulid_dependency(model)
        self._detect_cells_to_compress(model)
        if dep_groups is not None:
            self.split_pruning_groups(dep_groups)
        self._wrap_model(model)
        self._prune()
        if self.dep_mode:
            self._check_mask_dependency()
        return model

    def _prune(self, *args):
        data = self._data_collect(*args)
        metrics = self._metric_calculate(data)
        self._mask_generate(metrics)

    def _data_collect(self, *args):
        if not self.dep_mode:
            data = {}
            for name, wrapper in self._cells_to_compress.items():
                if hasattr(wrapper, 'weight') and wrapper.weight is not None:  # for Conv2d and Dense layer
                    data[name] = wrapper.weight.value()
                elif hasattr(wrapper, 'gamma') and wrapper.gamma is not None:  # for BN layer
                    data[name] = wrapper.gamma.value()
            return data
        # dep_mode
        data_groups = []
        for pruning_group in self.pruning_groups:
            data_group = {}
            for key in pruning_group["out"]:
                wrapper = self._cells_to_compress[key]
                if hasattr(wrapper, 'weight') and wrapper.weight is not None:  # for Conv2d and Dense layer
                    data_group[key] = wrapper.weight.value()
                elif hasattr(wrapper, 'gamma') and wrapper.gamma is not None:  # for BN layer
                    data_group[key] = wrapper.gamma.value()
            data_groups.append(data_group)
        return data_groups

    def _metric_calculate(self, *args):
        raise NotImplementedError("'{}' must override '_metric_calculate()'".format(type(self).__name__))

    def _mask_generate(self, *args):
        raise NotImplementedError("'{}' must override '_mask_generate()'".format(type(self).__name__))


class ActivationBasedPruner(Pruner):

    def __init__(self, config: dict, input_shape: tuple = None, dep_mode: bool = False):
        super(ActivationBasedPruner, self).__init__(config, input_shape, dep_mode)
        self._hook_handles = None

    def prune(self, model: nn.Cell, dataset: Dataset, forward: Callable) -> nn.Cell:
        if not isinstance(model, nn.Cell):
            raise TypeError("a '{}' object is required, not '{}'".format(type(nn.Cell).__name__, type(model).__name__))
        dep_groups = None
        if self.dep_mode:
            dep_groups = self.bulid_dependency(model)
        self._detect_cells_to_compress(model)
        if dep_groups is not None:
            self.split_pruning_groups(dep_groups)
        self._wrap_model(model)
        self._prune(model, dataset, forward)
        if self.dep_mode:
            self._check_mask_dependency()
        return model

    def _hook(self, cell_id, inputs, outputs):
        raise NotImplementedError("'{}' must override method '_hook()'".format(self.__class__.__name__))

    def _register_hooks(self):
        self._hook_handles = {}
        for name, wrapper in self._cells_to_compress.items():
            handle = wrapper.register_forward_hook(self._hook)
            self._hook_handles[name] = handle

    def _remove_hooks(self):
        for _, handle in self._hook_handles.items():
            handle.remove()

    def _data_collect(self, *args):
        raise NotImplementedError("'{}' must override '_metric_calculate()'".format(self.__class__.__name__))


# 先在特定正则化下训练，再进行剪枝
class TrainingBasedPruner(Pruner):

    def __init__(self, config: dict, input_shape: tuple = None, dep_mode: bool = False):
        super(TrainingBasedPruner, self).__init__(config, input_shape, dep_mode)
        self._layers_and_configs = None

    def _get_layers_and_configs(self, model: nn.Cell):
        self._layers_and_configs = []
        for name, cell in model.cells_and_names():
            if cell == model:
                continue
            layer = LayerInfo(name, cell)
            config = self._match_config(layer)
            if config is not None:
                self._layers_and_configs.append((layer, config))

    @property
    def layers_and_configs(self):
        return self._layers_and_configs

    def _detect_cells_to_compress(self, cells_and_configs: list):
        self._cells_to_compress = {}
        for layer, config in cells_and_configs:
            wrapped_cell = self._get_wrapped_cell(layer, config)
            self._cells_to_compress[layer.name] = wrapped_cell

    def prune(self, model: nn.Cell, forward: Callable, dataset: Dataset, opt: Optimizer, epochs: int = 1):
        if not isinstance(model, nn.Cell):
            raise TypeError("Unexpected type '{}' for 'model', a '{}' object is required".
                            format(type(model).__name__, 'Cell'))
        dep_groups = None
        if self.dep_mode:
            dep_groups = self.bulid_dependency(model)
        self._get_layers_and_configs(model)  # mainly for patching loss
        # self._train(model, forward, dataset, opt, epochs)
        self._detect_cells_to_compress(self.layers_and_configs)  # 不能在训练之前封装模块，会导致参数名改变，训练出错
        if dep_groups is not None:
            self.split_pruning_groups(dep_groups)
        self._wrap_model(model)
        self._prune()
        if self.dep_mode:
            self._check_mask_dependency()
        return model

    def _train(self, model: nn.Cell, forward: Callable, dataset: Dataset, opt: Optimizer, epochs: int):

        def patched_forward(*inputs):
            loss = forward(*inputs)
            loss = self._patch_loss(loss)
            return loss

        grad_fn = ms.value_and_grad(patched_forward, None, weights=opt.parameters, has_aux=False)

        def train_one_step(*inputs):
            loss, grad = grad_fn(*inputs)
            loss = ops.depend(loss, opt(grad))
            return loss

        size = dataset.get_dataset_size()
        phase = model.phase
        model.set_train()
        for ep in range(epochs):
            for batch_idx, inputs in enumerate(dataset.create_tuple_iterator()):
                loss = train_one_step(*inputs)
                logger.info('epoch: {},   \tstep: {},   \tprogress: {:2.2f}% ,   \tLoss: {:.4f}'.
                            format(ep, batch_idx, 100 * batch_idx / size, loss.asnumpy()))

        model.set_train(True if phase == 'train' else False)

    def _patch_loss(self, loss):
        # sub-cells should override this function when necessary
        return loss


class NormFilterPruner(Pruner):

    def __init__(self, config: Dict[str, list], p: int = 1, input_shape: tuple = None, dep_mode: bool = False):
        super(NormFilterPruner, self).__init__(config, input_shape, dep_mode)
        self.p_nrom = p

    def _prune(self):
        data = self._data_collect()
        metrics = self._metric_calculate(data, self.p_nrom)
        self._mask_generate(metrics)

    def _metric_calculate(self, data, p):
        metrics = {}
        if not self.dep_mode:
            for name, da in data.items():
                # metric = ops.norm(da, axis=[3, 2, 1], p=p)
                da = da.reshape(da.shape[0], -1)
                if p == 2:
                    metric = ops.norm(da, ord=None, dim=1)
                elif p == 1:
                    metric = ops.norm(da, ord=p, dim=1)
                else:
                    raise ValueError("The value of p is unrecognized!")
                metrics[name] = metric
            return metrics
        # dep_mode
        for group in data:
            metric = ms.Tensor(np.zeros(list(group.values())[0].shape[0]), dtype=ms.dtype.float32)
            for key, da in group.items():
                da = da.reshape(da.shape[0], -1)
                if p == 2:
                    metric += ops.norm(da, ord=None, dim=1)
                elif p == 1:
                    metric += ops.norm(da, ord=p, dim=1)
                else:
                    raise ValueError("The value of p is unrecognized!")
            # within one group, all layers share the same metric, so that they will be pruned identically
            for key in group.keys():
                metrics[key] = metric

        return metrics

    def _mask_generate(self, metrics):
        self._prune_idx = {}
        targets_name = ['weight_mask', 'bias_mask']
        for name, wrapper in self._cells_to_compress.items():
            # weight_mask = module.weight_mask.data.clone()
            num_prune = int(len(wrapper.weight_mask) * wrapper.config['sparsity'])
            _, idx = ops.sort(metrics[name])
            prune_idx = idx[:num_prune]
            self._prune_idx[name] = prune_idx
            for target_name in targets_name:
                target = getattr(wrapper, target_name, None)
                if hasattr(wrapper, target_name) and target is not None:
                    if len(target.shape) == 1:  # for bias
                        target[prune_idx] = 0
                    else:  # for weight
                        # target[idx[:num_prune], :, :, :] = 0
                        target[prune_idx] = 0  # suitable for both conv2d and dense layer


class FPGMFilterPruner(Pruner):

    def __init__(self, config: Dict[str, list], input_shape: tuple = None, dep_mode: bool = False):
        super(FPGMFilterPruner, self).__init__(config, input_shape, dep_mode)

    def _metric_calculate(self, data):
        metrics = {}
        if not self.dep_mode:
            for name, da in data.items():
                da = da.reshape(da.shape[0], -1)
                da = da.asnumpy()  # cdist 不支持 ms.Tensor
                dist_mat = distance.cdist(da, da, 'euclidean')  # return ndarray
                metric = np.sum(dist_mat, axis=1)  # 对称矩阵，axis=1 或 0 都可
                metrics[name] = metric
            return metrics

        for group in data:
            metric = np.zeros(list(group.values())[0].shape[0], dtype=np.float32)
            for key, da in group.items():
                da = da.reshape(da.shape[0], -1)
                da = da.asnumpy()
                dist_mat = distance.cdist(da, da, 'euclidean')
                metric = np.sum(dist_mat, axis=1)
                metric += metric
            # within one group, all layer share the same metric, so that they will be pruned identically
            for key in group.keys():
                metrics[key] = metric
        return metrics

    def _mask_generate(self, metrics):
        self._prune_idx = {}
        targets_name = ['weight_mask', 'bias_mask']
        for name, wrapper in self._cells_to_compress.items():
            # weight_mask = module.weight_mask.data.clone()
            num_prune = int(len(wrapper.weight_mask) * wrapper.config['sparsity'])
            idx = ms.Tensor(np.argsort(metrics[name]))
            prune_idx = idx[:num_prune]
            self._prune_idx[name] = prune_idx
            for target_name in targets_name:
                target = getattr(wrapper, target_name, None)
                if hasattr(wrapper, target_name) and target is not None:
                    if len(target.data.shape) == 1:  # for bias
                        target[prune_idx] = 0
                    else:  # for weight
                        # target[idx[:num_prune], :, :, :] = 0
                        target[prune_idx] = 0  # 这样对 Conv2d 和 Dense 都适用


class APoZChannelPruner(ActivationBasedPruner):

    def __init__(self, config: dict, act_fn: str = "relu", input_shape: tuple = None, dep_mode: bool = False):
        super(APoZChannelPruner, self).__init__(config, input_shape, dep_mode)
        self._apoz = None
        self.act = act_fn

    def _get_act(self, input: ms.Tensor):
        if self.act == "relu":
            return ops.relu(input)
        elif self.act == "sigmoid":
            return ops.sigmoid(input)
        elif self.act == "tanh":
            return ops.tanh(input)
        elif self.act == "relu6":
            return ops.relu6(input)
        elif self.act == "gelu":
            return ops.gelu(input)
        else:
            raise ValueError("Unsupported activation function type '{}'".format(self.act))

    def _hook(self, cell_id, inputs, output):
        # for conv2d
        if output.ndim == 4:  # [batches, channels, height, width]
            p_zero = (self._get_act(output) == 0).sum(axis=(2, 3), dtype=ms.float32) / (output.shape[2] * output.shape[3])
            p_zero = p_zero.mean(0).asnumpy()
            updated = self._apoz[cell_id] + p_zero
            self._apoz[cell_id] = updated
        # for dense
        elif output.ndim == 2:  # [batches, num_neurons]
            p_zero = (self._get_act(output) == 0).sum(axis=0, dtype=ms.float32) / output.shape[0]
            updated = self._apoz[cell_id] + p_zero.asnumpy()
            self._apoz[cell_id] = updated
        else:
            raise ValueError("Unsupported dimension '{}'".format(output.ndim))

    def _data_collect(self, model: nn.Cell, dataset: Dataset, forward: Callable):
        # initialize apoz
        self._apoz = {}
        for _, wrapper in self._cells_to_compress.items():
            out_channels = wrapper.weight_mask.shape[0]
            self._apoz[wrapper.cls_name + '(' + str(id(wrapper)) + ')'] = np.zeros(out_channels, dtype=np.float32)
        self._register_hooks()
        phase = model.phase
        model.set_train(False)
        for data in dataset.create_tuple_iterator():
            forward(*data)
        model.set_train(True if phase == 'train' else False)
        self._remove_hooks()
        # average over batches
        size = dataset.get_dataset_size()
        for key in self._apoz.keys():
            self._apoz[key] = self._apoz[key] / size

        return self._apoz

    def _metric_calculate(self, data):
        metrics = {}

        for name, wrapper in self._cells_to_compress.items():
            metrics[name] = data[wrapper.cls_name + '(' + str(id(wrapper)) + ')']

        if not self.dep_mode:
            return metrics

        for pruning_group in self.pruning_groups:
            metric = 0
            for key in pruning_group["out"]:
                metric += metrics[key]
            for key in pruning_group["out"]:
                metrics[key] = metric

        return metrics

    def _mask_generate(self, metrics):
        self._prune_idx = {}
        targets_name = ['weight_mask', 'bias_mask']
        for name, wrapper in self._cells_to_compress.items():
            # weight_mask = module.weight_mask.data.clone()
            num_prune = int(len(wrapper.weight_mask) * wrapper.config['sparsity'])
            idx = ms.Tensor(np.argsort(metrics[name]))
            prune_idx = idx[:num_prune]
            self._prune_idx[name] = prune_idx
            for target_name in targets_name:
                target = getattr(wrapper, target_name, None)
                if hasattr(wrapper, target_name) and target is not None:
                    if target.ndim == 1:  # for bias
                        target[prune_idx] = 0
                    else:  # for weight
                        # target[idx[:num_prune], :, :, :] = 0
                        target[prune_idx] = 0  # suitable for both conv2d and dense layer


# 由于 slimPruner 对 BN 层做 global 的剪枝，不需要指定 op_types 以及 为不同层指定 sparsity
# 只需要给出 global_sparsity, max_per_layer, 以及 ignored_layers 指出不想剪的 BN 层的 name
_example_config_simplified = {'global_sparsity': 0.4,
                              'max_per_layer': 0.9,
                              'ignored_layers': ['layer1', 'layer2']}


class SlimChannelPruner(TrainingBasedPruner):
    """
    "Learning Efficient Convolutional Networks through Network Slimming"
    Operating on BN layers to prune redundant channels,
    some output channels of the Conv layer before BN layer will be pruned
    """

    def __init__(self, config: dict, reg_strength: float = 0.000001, input_shape: tuple = None, dep_mode: bool = False):
        super(SlimChannelPruner, self).__init__(config, input_shape, dep_mode)
        self.reg_strength = reg_strength
        if not isinstance(reg_strength, float) and self.reg_strength <= 0:
            raise TypeError("'reg_strength' should be positive float value")

    def _validate_config(self):
        if not isinstance(self.config, dict):
            raise TypeError("A 'dict' object is required, not '{}'".format(type(self.config).__name__))

        valid_keys = ['global_sparsity', 'max_per_layer', 'ignored_layers']
        # check if there exist invalid keys in configuration dict
        if not all(key in valid_keys for key in self.config.keys()):
            raise KeyError("Found invalid key(s) in configuration dict, please use only valid keys in {}".
                           format(valid_keys))
        # 'global_sparsity' and 'max_per_layer' is necessary, 'ignored_layers' is optional
        if valid_keys[0] not in self.config or valid_keys[1] not in self.config:
            raise KeyError("'global_sparsity' and 'max_per_layer' must be specified!")
        # check if the value of 'global_sparsity' be positive float within (0, 1)
        if not isinstance(self.config[valid_keys[0]], float):
            raise TypeError("The value of '{}' must be float, not '{}'".
                            format(valid_keys[0], type(self.config[valid_keys[0]]).__name__))
        if not (0 < self.config[valid_keys[0]] < 1):
            raise ValueError("The value of '{}' must be within (0, 1)".format(valid_keys[0]))
        # check if the value of 'max_per_layer' be positive float within (0, 1)
        if not isinstance(self.config[valid_keys[1]], float):
            raise TypeError("The value of '{}' must be float, not '{}'".
                            format(valid_keys[1], type(self.config[valid_keys[0]]).__name__))
        if not (0 < self.config[valid_keys[1]] < 1):
            raise ValueError("The value of '{}' must be within (0, 1)".format(valid_keys[1]))

        if valid_keys[2] in self.config:
            if not isinstance(self.config[valid_keys[2]], list):
                raise TypeError("The value of '{}' must be list, not '{}'".
                                format(valid_keys[2], type(self.config[valid_keys[2]]).__name__))
            if not all(isinstance(item, str) for item in self.config[valid_keys[2]]):
                raise TypeError("The element of the value of '{}' must be all 'str'".format(valid_keys[2]))

    def _match_config(self, layer: LayerInfo) -> Optional[dict]:
        if not isinstance(layer.cell, nn.BatchNorm2d):
            return None
        if 'ignored_layers' in self.config and layer.name in self.config['ignored_layers']:
            return None

        matched_config = {}
        matched_config.update(global_sparsity=self.config['global_sparsity'],
                              max_per_layer=self.config['max_per_layer'])
        return matched_config

    def split_pruning_groups(self, dep_groups):
        self.pruning_groups = []
        for group in dep_groups:
            # out: the layers of which the out channels will be pruned
            # in: the layers behind 'out' of which the input channels will be pruned to match the out channels of 'out'
            # middle: BN layers between 'out' and 'in'
            pruning_group = {"out": [], "middle": [], "in": []}

            # if any([key in self.cells_to_compress.keys() for key in group.ms_starts.keys()]):
            if len(group.ms_middles) > 0:
                if not all(key in self.cells_to_compress.keys() for key in group.ms_middles.keys()):
                    logger.warning("Dependencies exist between certain unselected layers and selected layers!"
                                   " Automatically exclude related layers from pruning.")
                    for key in group.ms_starts.keys():
                        if key in self._cells_to_compress.keys():
                            logger.warning("Layer '{}' excluded!".format(key))
                            self._cells_to_compress.pop(key)

                else:
                    for key in group.ms_starts.keys():
                        pruning_group["out"].append(key)
                    for key in group.ms_middles.keys():
                        pruning_group["middle"].append(key)
                    for key in group.ms_ends.keys():
                        pruning_group["in"].append(key)
                    self.pruning_groups.append(pruning_group)

    def _data_collect(self, *args):
        if not self.dep_mode:
            data = {}
            for name, wrapper in self._cells_to_compress.items():
                if hasattr(wrapper, 'gamma') and wrapper.gamma is not None:  # for BN layer
                    data[name] = wrapper.gamma.value()
            return data
        # dep_mode
        data_groups = []
        for pruning_group in self.pruning_groups:
            data_group = {}
            for key in pruning_group["middle"]:
                wrapper = self._cells_to_compress[key]
                if hasattr(wrapper, 'gamma') and wrapper.gamma is not None:  # for BN layer
                    data_group[key] = wrapper.gamma.value()
            data_groups.append(data_group)
        return data_groups

    def _metric_calculate(self, data):
        # for dep_mode
        def preprocess(data):
            ret = {}
            for data_group in data:
                da = ms.Tensor(np.zeros(list(data_group.values())[0].shape[0]), dtype=ms.dtype.float32)
                group_size = len(data_group)
                for value in data_group.values():
                    da += value
                da /= group_size
                for key in data_group.keys():
                    ret[key] = da
            return ret

        global_sparsity = self.config['global_sparsity']
        max_sparsity_per_layer = self.config['max_per_layer']

        if self.dep_mode:
            data = preprocess(data)

        data_list = []
        for _, da in data.items():
            data_list.extend(list(da))
        num_pruned_global = int(len(data_list) * global_sparsity)
        metric = sorted(data_list)[num_pruned_global]  # used as pruning threshold

        # 检查各层是否超过最大剪枝率
        metrics = {}
        num_actual_pruned = 0
        for key, value in data.items():
            # num_pruned = (wrapper.gamma.value() < metric).sum()
            gamma = sorted(list(value))
            max_num = int(len(value) * max_sparsity_per_layer)
            if gamma[max_num] < metric:
                metrics[key] = data[key].lt(gamma[max_num])
                num_actual_pruned += max_num
            else:
                metrics[key] = data[key].lt(metric)
                num_actual_pruned += int((value <= metric).sum())
        print("actual global sparsity: {:.2f}%".format(num_actual_pruned / int(len(data_list)) * 100))
        return metrics

    def _mask_generate(self, metrics):
        self._prune_idx = {}
        targets_name = ['gamma_mask', 'beta_mask']
        for name, wrapper in self.cells_to_compress.items():
            metric = metrics[name]
            # mask = metric * [i for i in range(len(metric))]
            mask = [i for i in range(metric.size) if metric[i]]
            self._prune_idx[name] = ms.Tensor(mask)
            for target_name in targets_name:
                target = getattr(wrapper, target_name, None)
                if hasattr(wrapper, target_name) and target is not None:
                    # target.set_data(target.value() * mask)
                    target[mask] = 0

    def _patch_loss(self, loss):
        for layer, _ in self.layers_and_configs:
            loss += self.reg_strength * ops.norm(layer.cell.gamma, ord=1)
        return loss

    def _check_mask_dependency(self):
        # check if masks match the dependencies
        for pruning_group in self.pruning_groups:
            # fetch one key from pruning_group, it is actually not necessary the first key
            first_key = pruning_group["middle"][0]
            idx = self._prune_idx[first_key].asnumpy()
            idx = set(idx)
            length = len(idx)
            for key in pruning_group["middle"]:
                # within one dep_group, the zero idx should be identical
                # which means their intersection should be themselves
                if key == first_key:
                    continue
                assert len(set(self._prune_idx[key].asnumpy()) & idx) == length, "Error within masks!"

    def convert(self, model: nn.Cell):
        assert self.dep_mode, "Only support 'convert' in 'dep_mode'!"

        # remove redundant channels
        # firstly process the wrappers
        for name, wrapper in self._cells_to_compress.items():
            cell = wrapper.cell
            prune_idx = self._prune_idx[name].asnumpy()
            gamma = cell.gamma.asnumpy()
            gamma = np.delete(gamma, prune_idx)
            # update cell attr 'num_features'
            cell.num_features = gamma.shape[0]
            cell.gamma = ms.Parameter(ms.Tensor(gamma), name + '.gamma')
            beta = cell.beta.asnumpy()
            beta = np.delete(beta, prune_idx)
            cell.beta = ms.Parameter(ms.Tensor(beta), name + '.beta')
            moving_mean = cell.moving_mean.asnumpy()
            moving_mean = np.delete(moving_mean, prune_idx)
            cell.moving_mean = ms.Parameter(ms.Tensor(moving_mean), name + '.moving_mean')
            moving_variance = cell.moving_variance.asnumpy()
            moving_variance = np.delete(moving_variance, prune_idx)
            cell.moving_variance = ms.Parameter(ms.Tensor(moving_variance), name + '.moving_variance')
            _setattr(model, name, cell)

        # then process the left
        for pruning_group in self.pruning_groups:
            # fetch one key from pruning_group, it is actually not necessary the first key
            first_key = pruning_group["middle"][0]
            prune_idx = self._prune_idx[first_key].asnumpy()
            for key in pruning_group["out"]:
                cell = _getattr(model, key)
                if not isinstance(cell, (nn.Conv2d, nn.Dense)):
                    continue
                weight = cell.weight.asnumpy()
                weight = np.delete(weight, prune_idx, axis=0)
                # have to replace the Conv2D op core with a new one
                update_channel_out(cell, weight.shape[0])
                # have to replace the parameter 'weight' with a new one
                # simply replace the value of the original parameter will incur error during forward
                cell.weight = ms.Parameter(ms.Tensor(weight), key + '.weight')
                if hasattr(cell, "bias") and getattr(cell, "bias", None) is not None:
                    bias = cell.bias.asnumpy()
                    bias = np.delete(bias, prune_idx)
                    cell.bias = ms.Parameter(ms.Tensor(bias), key + '.bias')

            for key in pruning_group["in"]:
                cell = _getattr(model, key)
                weight = cell.weight.asnumpy()
                weight = np.delete(weight, prune_idx, axis=1)
                # update cell attr 'in_channels'
                cell.in_channels = weight.shape[1]
                cell.weight = ms.Parameter(ms.Tensor(weight), key + '.weight')
                # when pruning the input channels, bias should not be affected as
                # bias size is equivalent to the number of output channels


class BertPruner:

    def __init__(self,
                 config: dict,
                 mha_cell_names: list,
                 ffn_cell_names: list,
                 cls_only: bool = True,
                 num_layers=12,
                 num_heads=12,
                 hidden_size=768,
                 intermediate_size=3072,
                 seq_len=512):
        """
        config: containing names of all modules to be pruned. For an attn layer,
        q, k, v sub-layer and output sub-layer are all necessary; For a ffn layer, the
        two dense layer are both needed;
        e.g. {
              "attn": [{"in": in, "trans": q, k, v, "out": out}, ...],
              "ffn": [{"islast": T/F,"in": in, "ffn-1": ffn-1, "ffn-2": ffn-2}...],
              "constraint": 0.5
             }
        """
        self.config = config
        self.mha_cell_names = mha_cell_names
        self.ffn_cell_names = ffn_cell_names
        self.cls_only = cls_only
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_size = int(hidden_size / num_heads)  # d_k
        self.intermediate_size = intermediate_size
        self.seq_len = seq_len
        self._cells_to_compress = None
        self.num_mha_to_prune = None
        self.num_ffn_to_prune = None
        # mask parameters used to collect grads
        self.head_mask = None
        self.ffn_mask = None
        self.layer_to_head_mask = None
        self.layer_to_ffn_mask = None
        # store computed mask for student and teacher
        self.teacher_head_mask = None
        self.teacher_ffn_mask = None
        self.student_head_mask = None
        self.student_ffn_mask = None
        # mask_handles are used to store hook handles for applying mask
        self.head_mask_handles = None
        self.ffn_mask_handles = None
        # the following handles are used to store hook handles for collecting data
        self.student_hook_handles = None
        self.teacher_hook_handles = None
        # store collected data
        self._student_layer_inputs = []
        self._student_mha_acts = []  # the residual tensor for mha is just the input for the whole layer
        self._student_ffn_acts = {'residual': [], 'hidden': []}
        # teacher 需要残差张量和 ffn2/mha_out 的输出相加得到输出激活
        self._teacher_layer_inputs = []
        self._teacher_mha_acts = []  # store out tensor
        self._teacher_ffn_acts = {'residual': [], 'out': []}

    def _validate_config(self):
        pass

    def prune(self, model: nn.Cell, train_set: Dataset, forward: Callable) -> nn.Cell:
        self._detect_cells_to_compress(model)
        self._prune(model, train_set, forward)
        return model

    def _prune(self, model, sample_set, forward):
        # todo: grads -> teacher_mask, student_mask -> rearrange -> rescale
        # collect grads
        mha_grads, ffn_grads = self.collect_mask_grads(model, sample_set, forward)
        self.student_head_mask, self.student_ffn_mask = \
            self.search_pruning_strategy(self.config['constraint'], mha_grads, ffn_grads)

        teacher_constraint = self.get_pruning_schedule(self.config['constraint'], num_iter=2)[0]
        self.teacher_head_mask, self.teacher_ffn_mask = \
            self.search_pruning_strategy(teacher_constraint, mha_grads, ffn_grads)

        # rearrange student masks
        self.student_head_mask = self.rearrange_mask(self.student_head_mask, mha_grads)
        self.student_ffn_mask = self.rearrange_mask(self.student_ffn_mask, ffn_grads)
        self.update_mask()

        # rescale student masks
        self.rescale_mask(model, sample_set, forward)
        self.update_mask()

    @property
    def cells_to_compress(self):
        return self._cells_to_compress

    def _detect_cells_to_compress(self, model: nn.Cell):
        # {index: {"layer": encoder/decoder layer, "mha": [q, k, v, out], "ffn": [ffn1, ffn2]}}
        # initialize attributes to be updated
        self._cells_to_compress = {}
        self.num_mha_to_prune = 0
        self.num_ffn_to_prune = 0
        self.head_mask = []
        self.ffn_mask = []
        self.layer_to_head_mask = {}
        self.layer_to_ffn_mask = {}

        prefix = self.config["prefix"]
        previous_idx = -1
        for idx, layer_config in self.config["layers"].items():
            assert idx > previous_idx, "please make sure layers in config are ordered"
            previous_idx = idx
            layer_dict = {}
            layer_name = prefix + "." + str(idx)
            # get the encoder/decoder block
            block = _getattr(model, layer_name)
            layer_dict["layer"] = LayerInfo(layer_name, block)
            # get the cells of mha, i.e., q, k, v, out
            if layer_config == "all" or layer_config == "mha":
                # update attributes
                self.layer_to_head_mask[idx] = self.num_mha_to_prune
                self.num_mha_to_prune += 1
                # self.head_mask[idx] = ms.Parameter(np.ones(self.num_heads, dtype=np.float32))
                # get cells
                layer_dict["mha"] = []
                for name in self.mha_cell_names:
                    cell = _getattr(block, name)
                    layer_dict["mha"].append(LayerInfo(layer_name + "." + name, cell))
            # get the cells of ffn, i.e., ffn1, ffn2
            if layer_config == "all" or layer_config == "ffn":
                # update attributes
                self.layer_to_ffn_mask[idx] = self.num_ffn_to_prune
                self.num_ffn_to_prune += 1
                # self.ffn_mask[idx] = ms.Parameter(np.ones(self.intermediate_size, dtype=np.float32))
                # get cells
                layer_dict["ffn"] = []
                for name in self.ffn_cell_names:
                    cell = _getattr(block, name)
                    layer_dict["ffn"].append(LayerInfo(layer_name + "." + name, cell))
            self._cells_to_compress[idx] = layer_dict
        # register mask parameters
        self.head_mask = [ms.Parameter(np.ones(self.num_heads, dtype=np.float32))
                          for _ in range(self.num_mha_to_prune)]
        self.ffn_mask = [ms.Parameter(np.ones(self.intermediate_size, dtype=np.float32))
                         for _ in range(self.num_ffn_to_prune)]

    def mac_per_head(self):
        # the softmax operations are not took into consideration
        per_head_qkv = 3 * self.seq_len * self.hidden_size * self.head_size
        per_head_attn = 2 * self.seq_len * self.seq_len * self.head_size
        per_head_output = self.seq_len * self.head_size * self.hidden_size
        return per_head_qkv + per_head_attn + per_head_output

    def mac_per_neuron(self):
        return 2 * self.seq_len * self.hidden_size

    def compute_mac(self):
        attn_mac_per_layer = self.num_heads * self.mac_per_head()
        ffn_mac_per_layer = self.intermediate_size * self.mac_per_neuron()
        total_mac = self.num_layers * (attn_mac_per_layer + ffn_mac_per_layer)
        # since some attn/ffn layers may not included in pruning process as they are
        # not specified in config, here the mac for these layers are computed
        unprune_mac = (self.num_layers - self.num_mha_to_prune) * attn_mac_per_layer + \
                      (self.num_layers - self.num_ffn_to_prune) * ffn_mac_per_layer
        # # we do not eliminate a entire layer, so at least the pruning layers contribute the
        # # following least mac (at least one head for a attn layer and one neuron for a ffn layer)
        # least_mac_attn = self.num_attn_to_prune * self.mac_per_head()
        # least_mac_ffn = self.num_ffn_to_prune * self.mac_per_neuron()
        return total_mac, unprune_mac

    def pruned_mac(self, head_mask, neuron_mask):
        # compute the mac of the pruned part
        pruned_head_mac = (head_mask == 0).sum() * self.mac_per_head()
        pruned_neuron_mac = (neuron_mask == 0).sum() * self.mac_per_neuron()
        return pruned_head_mac + pruned_neuron_mac

    def get_pruning_schedule(self, target, num_iter):
        p = math.pow(target, 1 / num_iter)
        schedule = [p ** i for i in range(1, num_iter)] + [target]
        return schedule

    def search_pruning_strategy(self, constraint, mha_grads, ffn_grads):
        assert 0 < constraint < 1, "The value of constraint should be within (0, 1)"
        total_mac, unprune_mac = self.compute_mac()
        # since unprune_mac already accounts for part of the remaining mac,
        # here the reserved mac for pruning layers gets fewer
        max_reserved_mac = total_mac * constraint - unprune_mac
        assert max_reserved_mac > 0, "Invalid config"
        # compute importance for heads and neurons
        head_importance = self.compute_fisher_info(mha_grads)
        neuron_importance = self.compute_fisher_info(ffn_grads)
        # rank the heads and neurons globally in ascending order
        # since the ops.sort in mindspore is said to support only fp16, here numpy is used
        sorted_head_importance = np.sort(head_importance.view(-1).asnumpy())
        sorted_head_idx = np.argsort(head_importance.view(-1).asnumpy())
        sorted_neuron_importance = np.sort(neuron_importance.view(-1).asnumpy())
        sorted_neuron_idx = np.argsort(neuron_importance.view(-1).asnumpy())

        max_total_importance = 0
        head_idx = None
        neuron_idx = None
        # 可能某层所有注意力头或神经元都被剪掉，但因为有残差连接存在，是合理的
        for num_heads in range(1, self.num_mha_to_prune * self.num_heads + 1):
            # num_heads denotes the number of remaining heads
            heads_mac = self.mac_per_head() * num_heads
            # if remaining heads_mac is already greater than max_reserved_mac
            # there will be no margin left for ffn, break
            if heads_mac > max_reserved_mac:
                break
            neuron_mac = max_reserved_mac - heads_mac
            # num_neurons denotes the number of remaining neurons
            num_neurons = int(neuron_mac / self.mac_per_neuron())

            total_importance = sorted_head_importance[-num_heads:].sum() + sorted_neuron_importance[-num_neurons:].sum()
            if total_importance > max_total_importance:
                max_total_importance = total_importance
                head_idx = sorted_head_idx[-num_heads:]
                neuron_idx = sorted_neuron_idx[-num_neurons:]

        # just in case, should not encounter this situation
        assert head_idx is not None and neuron_idx is not None
        head_mask = np.zeros(self.num_mha_to_prune * self.num_heads, dtype=np.float32)
        head_mask[head_idx] = 1
        head_mask = head_mask.reshape(self.num_mha_to_prune, self.num_heads)
        neuron_mask = np.zeros(self.num_ffn_to_prune * self.intermediate_size, dtype=np.float32)
        neuron_mask[neuron_idx] = 1
        neuron_mask = neuron_mask.reshape(self.num_ffn_to_prune, self.intermediate_size)
        return head_mask, neuron_mask

    def rearrange_mask(self, mask, grads):
        grads = grads.asnumpy()
        num_layer_to_prune = mask.shape[0]
        for i in range(num_layer_to_prune):
            mask[i] = self.greedy_rearrange(mask[i], grads[:, i, :])
        return mask

    def greedy_rearrange(self, mask, grads):
        """
            this function rearrange the mask of a single mha/ffn layer
        """
        num_unpruned = int(mask.sum())
        num_pruned = mask.shape[0] - num_unpruned
        # 某层全剪或全保留，则不用调整
        if num_pruned == 0 or num_unpruned == 0:
            return mask

        grads = grads.transpose(1, 0)  # [num_heads/intermediate_size, mini_bathes]
        grads_sum = np.square(grads).sum(axis=1)
        indexes = np.argsort(grads_sum)
        indexes = indexes.tolist()

        # greedy search
        mask_indexes = indexes[:num_pruned]
        for idx in indexes[num_pruned:]:
            mask_indexes.append(idx)
            grad_vectors = grads[mask_indexes]  # [num_pruned + 1, mini_batches]
            grad_sum_vector = grad_vectors.sum(axis=0)  # [mini_batches]

            complement = grad_sum_vector - grad_vectors  # [num_pruned + 1, mini_batches]
            complement_sum = np.square(complement).sum(axis=1)  # [num_pruned + 1]

            removed = complement_sum.argmin()
            del mask_indexes[removed]

        new_mask = np.ones_like(mask)
        new_mask[mask_indexes] = 0
        return new_mask

    def remove_padding(self, hidden_states: ms.Tensor, attention_mask: ms.Tensor):
        # hidden_states: （mini_batches, seq_len, d_model）
        # attention_mask: (mini_batches, 1, 1, seq_len)
        attention_mask = attention_mask.view(-1)  # (mini_batches * seq_len,)
        nonzero = attention_mask.nonzero().flatten()  # (num_nonzero, 1) -> (num_non_zero,)
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])  # (mini_batches * seq_len, d_model)
        hidden_states = hidden_states.gather(nonzero, axis=0)
        return hidden_states  # (num_nonzero, d_model)

    def rescale_mask(self, model: nn.Cell, sample_set: Dataset, forward: Callable):
        # self._student_layer_inputs = []
        # self._student_mha_hidden_acts = []
        # self._student_ffn_hidden_acts = {'residual': [], 'hidden': []}
        # self._teacher_layer_inputs = []
        # self._teacher_mha_acts = {'residual': [], 'out': []}
        # self._teacher_ffn_acts = {'residual': [], 'out': []}

        previous_idx = None
        for layer_idx, layer_property in self._cells_to_compress.items():
            self.collect_layer_acts(layer_idx,
                                    model,
                                    # sample_set,
                                    sample_set if previous_idx is None
                                    else (self._teacher_layer_inputs, self._student_layer_inputs),
                                    forward,
                                    previous_idx)
            previous_idx = layer_idx

            if "mha" in layer_property:
                head_mask_idx = self.layer_to_head_mask[layer_idx]
                nonzero_heads = self.student_head_mask[head_mask_idx].nonzero()[0]
                if nonzero_heads.shape[0] != 0:
                    ATA, ATB = self.get_mha_ls_mat(layer_idx)
                    scale_factor, success = self.lsmr(ATA, ATB)
                    if success:
                        scale_factor = scale_factor[:-1]
                    if scale_factor.max() <= 10 and scale_factor.min() >= -10:
                        for index, scale in zip(nonzero_heads, scale_factor):
                            self.student_head_mask[head_mask_idx][index] *= scale

                    # if not success:
                    #     break
                    # scale_factor = scale_factor[:-1]
                    # if not scale_factor.max() <= 10 and scale_factor.min() >= -10:
                    #     break
                    # for index, scale in zip(nonzero_heads, scale_factor):
                    #     self.student_head_mask[head_mask_idx][index] *= scale
                    # # update current mask
                    # self.head_mask[head_mask_idx].set_data(ms.Tensor(self.student_head_mask[head_mask_idx]))

            if "ffn" in layer_property:
                ffn_mask_idx = self.layer_to_ffn_mask[layer_idx]
                nonzero_neurons = self.student_ffn_mask[ffn_mask_idx].nonzero()[0]
                if nonzero_neurons.shape[0] != 0:
                    ATA, ATB = self.get_ffn_ls_mat(layer_idx)
                    scale_factor, success = self.lsmr(ATA, ATB)
                    if success and scale_factor.max() <= 10 and scale_factor.min() >= -10:
                        for index, scale in zip(nonzero_neurons, scale_factor):
                            self.student_ffn_mask[ffn_mask_idx][index] *= scale

                    # if not success and scale_factor.max() > 10 and scale_factor.min() < -10:
                    #     break
                    # for index, scale in zip(nonzero_neurons, scale_factor):
                    #     self.student_ffn_mask[ffn_mask_idx][index] *= scale
                    # # update current mask
                    # self.ffn_mask[ffn_mask_idx].set_data(ms.Tensor(self.student_ffn_mask[ffn_mask_idx]))

    def update_mask(self, student=True):
        self.remove_hooks(True)
        if student:
            for idx, param in enumerate(self.head_mask):
                param.set_data(ms.Tensor(self.student_head_mask[idx]))
            for idx, param in enumerate(self.ffn_mask):
                param.set_data(ms.Tensor(self.student_ffn_mask[idx]))
        else:
            for idx, param in enumerate(self.head_mask):
                param.set_data(ms.Tensor(self.teacher_head_mask[idx]))
            for idx, param in enumerate(self.ffn_mask):
                param.set_data(ms.Tensor(self.teacher_ffn_mask[idx]))
        self.apply_mask()

    def lsmr(self, A, B):
        B = B - A.sum(axis=1)
        # if B.shape[0] == 1:
        #     X = B / A[0, 0]
        # else:
        solution = lsmr(A.asnumpy(), B.asnumpy(), damp=1)
        X = ms.Tensor(solution[0])
        X += 1
        return X, solution[1] < 3

    def get_mha_ls_mat(self, layer_index: int):
        # get heads_mask for corresponding attn layer
        mask_idx = self.layer_to_head_mask[layer_index]
        # param_mask = self.head_mask[mask_idx]
        heads_mask = ms.Tensor(self.student_head_mask[mask_idx])
        nonzero_heads = heads_mask.nonzero().flatten()
        # nonzero_heads = heads_mask.gather(heads_mask, axis=0).flatten()
        num_nonzero_heads = nonzero_heads.shape[0]
        # get the corresponding out sublayer
        out_sublayer = self._cells_to_compress[layer_index]["mha"][3].cell
        # get weight matrix of out sublayer
        # (out_dim, in_dim) -> (in_dim, out_dim) -> (n_head, d_k, d_model)
        weights_headwise = out_sublayer.weight.permute(1, 0).view(self.num_heads, -1, self.hidden_size)
        # (nonzero_head, d_k, d_model)
        weights_headwise = weights_headwise.gather(nonzero_heads, axis=0)

        ATA = ms.Tensor(np.zeros([num_nonzero_heads + 1, num_nonzero_heads + 1], dtype=np.float32))
        ATB = ms.Tensor(np.zeros(num_nonzero_heads + 1, dtype=np.float32))

        teacher_mha_outputs = self._teacher_mha_acts
        teacher_layer_inputs = self._teacher_layer_inputs
        student_mha_hidden = self._student_mha_acts
        student_layer_inputs = self._student_layer_inputs

        for batch in range(len(teacher_mha_outputs)):
            # get the corresponding acts for teacher and student
            teacher_out = teacher_mha_outputs[batch] + teacher_layer_inputs[batch][0]
            attention_mask = student_layer_inputs[batch][1] == 0
            student_residual = student_layer_inputs[batch][0]
            student_hidden = student_mha_hidden[batch]

            teacher_out = self.remove_padding(teacher_out, attention_mask)
            student_residual = self.remove_padding(student_residual, attention_mask)
            student_hidden = self.remove_padding(student_hidden, attention_mask).view(-1, self.num_heads, self.head_size)
            student_hidden = student_hidden.permute(1, 0, 2)
            student_hidden = student_hidden.gather(nonzero_heads, axis=0)

            student_out_headwise = ops.matmul(student_hidden, weights_headwise).view(num_nonzero_heads, -1).permute(1, 0)
            A = ops.concat((student_out_headwise, ms.Tensor(np.ones([student_out_headwise.shape[0], 1], dtype=np.float32))),
                           axis=1)
            B = teacher_out - out_sublayer.bias - student_residual if out_sublayer.bias is not None \
                else teacher_out - student_residual
            B = B.flatten()
            ATA += ops.matmul(A.permute(1, 0), A)
            ATB += ops.matmul(A.permute(1, 0), B)
        return ATA, ATB

    def get_ffn_ls_mat(self, layer_index: int):
        # get ffn_mask
        mask_idx = self.layer_to_ffn_mask[layer_index]
        neuron_mask = ms.Tensor(self.student_ffn_mask[mask_idx])
        nonzero_neuron = neuron_mask.nonzero().flatten()
        num_nonzero_neuron = nonzero_neuron.shape[0]
        # get ffn2 layer
        ffn2 = self._cells_to_compress[layer_index]["ffn"][1].cell
        # (out_size, in_size) -> (in_size, out_size) -> (num_nonzero_neuron, out_size)
        weights_neuronwise = ffn2.weight.permute(1, 0).gather(nonzero_neuron, axis=0)
        # (num_nonzero_neuron, num_nonzero_neuron)
        W = ops.matmul(weights_neuronwise, weights_neuronwise.permute(1, 0))

        ATA = ms.Tensor(np.zeros([num_nonzero_neuron, num_nonzero_neuron], dtype=np.float32))
        ATB = ms.Tensor(np.zeros(num_nonzero_neuron, dtype=np.float32))

        teacher_ffn_outputs = self._teacher_ffn_acts['out']
        teacher_ffn_residual = self._teacher_ffn_acts['residual']
        student_ffn_hidden = self._student_ffn_acts['hidden']
        student_ffn_residual = self._student_ffn_acts['residual']
        student_layer_inputs = self._student_layer_inputs

        # judge whether current ffn layer is the last ffn layer of the model
        islast = layer_index == self.num_layers - 1

        for batch in range(len(teacher_ffn_outputs)):
            # get the corresponding data
            teacher_out = teacher_ffn_outputs[batch] + teacher_ffn_residual[batch]
            student_residual = student_ffn_residual[batch]
            student_hidden = student_ffn_hidden[batch]
            # get attention mask
            attention_mask = student_layer_inputs[batch][1] == 0

            if self.cls_only and islast:
                # (mini_batches, seq_len, d_model) -> (mini_batches, d_model)
                # need only the CLS token
                teacher_out = teacher_out[:, 0, :]
                student_residual = student_residual[:, 0, :]
                # (mini_batches, seq_len, intermediate_size) -> (mini_batches, intermediate_size)
                student_hidden = student_hidden[:, 0, :]
            else:
                # (mini_batches * (seq_len - pad_len), d_model)
                teacher_out = self.remove_padding(teacher_out, attention_mask)
                student_residual = self.remove_padding(student_residual, attention_mask)
                # (mini_batches * (seq_len - pad_len), intermediate_size)
                student_hidden = self.remove_padding(student_hidden, attention_mask)

            # (num_nonzero_neuron, mini_batches * (seq_len - pad_len)/mini_batches)
            student_hidden = student_hidden.permute(1, 0).gather(nonzero_neuron, axis=0)
            # (num_nonzero_neuron, num_nonzero_neuron)
            ATA += W * (ops.matmul(student_hidden, student_hidden.permute(1, 0)))

            # (mini_batches/mini_batches * (seq_len - pad_len), d_model)
            B = teacher_out - ffn2.bias - student_residual if ffn2.bias is not None \
                else teacher_out - student_residual
            ATB += ops.matmul(student_hidden.expand_dims(1),
                              ops.matmul(weights_neuronwise, B.permute(1, 0)).expand_dims(-1)).flatten()
        return ATA, ATB

    def collect_layer_acts(self,
                           layer_index: int,
                           model: nn.Cell,
                           inputs: Union[Dataset, Tuple[list]],
                           forward: Callable = None,
                           previous_layer_idx: int = None
                           ):
        self.clear_acts()
        phase = model.training
        model.set_train(False)
        # for data in inputs.create_tuple_iterator():
        #     self.remove_hooks()
        #     self.register_hooks_for_teacher(layer_index)
        #     forward(*data)
        #     self.remove_hooks()
        #     self.register_hooks_for_student(layer_index)
        #     forward(*data)
        if isinstance(inputs, Dataset):
            for data in inputs.create_tuple_iterator():
                # collect teacher activations
                # self.remove_hooks(True)
                self.update_mask(False)
                self.register_hooks_for_teacher(layer_index)
                forward(*data)
                # collect student activations
                # self.remove_hooks(True)
                self.update_mask()
                self.register_hooks_for_student(layer_index)
                forward(*data)
        elif isinstance(inputs, tuple) and all(isinstance(input, list) for input in inputs):
            layers = _getattr(model, self.config["prefix"])
            # for teacher
            self.remove_hooks()
            self.register_hooks_for_teacher(layer_index)
            for data in inputs[0]:
                remains = data[1:]
                teacher_data = data
                for idx, layer in enumerate(layers):
                    if previous_layer_idx <= idx <= layer_index:
                        teacher_data = layer(*teacher_data)
                        teacher_data = (teacher_data[0],) + remains

            # for student
            self.remove_hooks()
            self.register_hooks_for_student(layer_index)
            for data in inputs[1]:
                remains = data[1:]
                student_data = data
                for idx, layer in enumerate(layers):
                    if previous_layer_idx <= idx <= layer_index:
                        student_data = layer(*student_data)
                        student_data = (student_data[0],) + remains

        self.remove_hooks()
        model.set_train(phase)

    def clear_acts(self):
        self._student_layer_inputs = []
        self._student_mha_acts = []
        self._student_ffn_acts = {'residual': [], 'hidden': []}
        self._teacher_layer_inputs = []
        self._teacher_mha_acts = []
        self._teacher_ffn_acts = {'residual': [], 'out': []}

    def register_hooks_for_teacher(self, index: int):
        self.teacher_hook_handles = []

        assert self.teacher_head_mask is not None and self.teacher_ffn_mask is not None
        layer_property = self._cells_to_compress[index]

        # store inputs for the entire encoder/decoder layer
        def layer_inputs_hook(cell_id, inputs):
            self._teacher_layer_inputs.append(inputs)

        # register hook
        layer = layer_property["layer"]
        layer_inputs_handle = layer.cell.register_forward_pre_hook(layer_inputs_hook)
        self.teacher_hook_handles.append(layer_inputs_handle)

        if "mha" in layer_property:

            # for mha, residual connection tensor is just the input tensor for the whole layer
            # so we just need to connect the out tensor
            def mha_out_hook(cell_id, inputs, outputs):
                self._teacher_mha_acts.append(outputs[0])

            # register hook
            out_sublayer = layer_property["mha"][3]
            mha_out_handle = out_sublayer.cell.register_forward_hook(mha_out_hook)
            self.teacher_hook_handles.append(mha_out_handle)

        if "ffn" in layer_property:
            # hook functions
            def ffn_residual_hook(cell_id, inputs):
                self._teacher_ffn_acts["residual"].append(inputs[0])

            def ffn_out_hook(cell_id, inputs, outputs):
                self._teacher_ffn_acts["out"].append(outputs[0])

            # register hooks
            ffn1 = layer_property["ffn"][0]
            ffn2 = layer_property["ffn"][1]
            ffn_residual_handle = ffn1.cell.register_forward_pre_hook(ffn_residual_hook)
            self.teacher_hook_handles.append(ffn_residual_handle)
            ffn_out_handle = ffn2.cell.register_forward_hook(ffn_out_hook)
            self.teacher_hook_handles.append(ffn_out_handle)

    def register_hooks_for_student(self, index: int):
        """
            this function register hooks for collecting input and output data;
            it also apply mask once again
        """

        self.student_hook_handles = []
        assert self.student_head_mask is not None and self.student_ffn_mask is not None
        layer_property = self._cells_to_compress[index]

        # store inputs for the entire encoder/decoder layer
        def layer_inputs_hook(cell_id, inputs):
            self._student_layer_inputs.append(inputs)

        # register hook
        layer = layer_property["layer"]
        layer_inputs_handle = layer.cell.register_forward_pre_hook(layer_inputs_hook)
        self.student_hook_handles.append(layer_inputs_handle)

        if "mha" in layer_property:
            # # reset head_mask for layer
            # head_mask_idx = self.layer_to_head_mask[index]
            # self.head_mask[head_mask_idx].set_data(ms.Tensor(self.student_head_mask[head_mask_idx]))

            # forward_hook can only modify outputs
            def mha_hidden_hook(cell_id, inputs, outputs):
                # store the hidden states before the output dense layer
                self._student_mha_acts.append(inputs[0])

            # register hook
            out_sublayer = layer_property["mha"][3]
            hidden_handle = out_sublayer.cell.register_forward_hook(mha_hidden_hook)
            self.student_hook_handles.append(hidden_handle)

        if "ffn" in layer_property:
            # # reset ffn mask for layer
            # ffn_mask_idx = self.layer_to_ffn_mask[index]
            # self.ffn_mask[ffn_mask_idx].set_data(ms.Tensor(self.student_ffn_mask[ffn_mask_idx]))

            # hook functions
            def ffn_residual_hook(cell_id, inputs):
                # 用于 ffn1 收集 inputs
                self._student_ffn_acts['residual'].append(inputs[0])

            def ffn_hidden_hook(cell_id, inputs, outputs):
                self._student_ffn_acts['hidden'].append(inputs[0])

            # register hooks
            ffn1 = layer_property["ffn"][0]
            ffn2 = layer_property["ffn"][1]
            ffn_residual_handle = ffn1.cell.register_forward_pre_hook(ffn_residual_hook)
            self.student_hook_handles.append(ffn_residual_handle)
            ffn_hidden_handle = ffn2.cell.register_forward_hook(ffn_hidden_hook)
            self.student_hook_handles.append(ffn_hidden_handle)

    def remove_hooks(self, remove_mask=False):
        """
            if 'remove_mask' is True, remove all handles including mask handles;
            if 'remove_mask' is False, remove all handles except mask handles
        """
        if self.teacher_hook_handles is not None:
            for handle in self.teacher_hook_handles:
                handle.remove()

        if self.student_hook_handles is not None:
            for handle in self.student_hook_handles:
                handle.remove()

        if remove_mask:
            if self.head_mask_handles is not None:
                for handle in self.head_mask_handles:
                    handle.remove()
            if self.ffn_mask_handles is not None:
                for handle in self.ffn_mask_handles:
                    handle.remove()

    def apply_head_mask(self, index: int, out_layer: LayerInfo):
        mask = self.head_mask[index]  # (num_heads,)
        mask_expand = ms.Tensor(np.ones([self.num_heads, self.head_size], dtype=np.float32))
        # inputs[0]: (B, seq_len, d_model)
        # for simulation, we only mask the output layer
        handle = out_layer.cell.register_forward_pre_hook(
            lambda _, inputs: inputs[0] * (mask.expand_dims(-1) * mask_expand).view(-1).expand_dims(0).expand_dims(0))
        return handle

    def apply_ffn_mask(self, index: int, ffn_2: LayerInfo):
        mask = self.ffn_mask[index]  # (intermediate_size,)
        # inputs[0]: (B, seq_len, intermediate_size)
        handle = ffn_2.cell.register_forward_pre_hook(lambda _, inputs: inputs[0] * mask)
        return handle

    def apply_mask(self):
        # apply mask for the beginning 'num_layer' layers
        self.head_mask_handles = []
        self.ffn_mask_handles = []
        for layer_idx, layers in self._cells_to_compress.items():
            if "mha" in layers:
                # register hook in the out sublayer of a mha
                self.head_mask_handles.append(self.apply_head_mask(self.layer_to_head_mask[layer_idx], layers["mha"][3]))
            if "ffn" in layers:
                # register hook in ffn2
                self.ffn_mask_handles.append(self.apply_ffn_mask(self.layer_to_ffn_mask[layer_idx], layers['ffn'][1]))

    def collect_mask_grads(self, model: nn.Cell, sample_set: Dataset, forward: Callable):
        # 输入数据集 sample_set 是一个 2048 sample 大小的子数据集
        # forward 的输入应该是 (*data_batch)，data_batch 中包含 label, attention mask 等
        # apply the mask on model
        # just in case
        self.remove_hooks(True)
        self.apply_mask()

        # function used to generate grads
        grad_fn = ms.grad(lambda *inputs: forward(*inputs), None, weights=(self.head_mask + self.ffn_mask),
                          has_aux=False)

        phase = model.training
        # False 时仍可以求梯度，目的是让某些训练和推理有不同操作的层执行推理操作（Norm）
        model.set_train(False)

        mha_grads = []
        ffn_grads = []
        for data in sample_set.create_tuple_iterator():
            # return a tuple with all the grads of parameters
            grads = grad_fn(*data)
            mha_grads.append(ops.stack(grads[:self.num_mha_to_prune], axis=0))
            ffn_grads.append(ops.stack(grads[self.num_mha_to_prune:], axis=0))

        model.set_train(phase)

        # (mini-batches, num_attn_to_prune, num_heads)
        mha_grads = ops.stack(mha_grads, axis=0)
        # (mini-batches, num_ffn_to_prune, intermediate_size)
        ffn_grads = ops.stack(ffn_grads, axis=0)
        return mha_grads, ffn_grads

    def compute_fisher_info(self, grads):
        # (mini-batches, num_attn_to_prune, num_heads) -> (num_attn_to_prune, num_heads)
        # (mini-batches, num_ffn_to_prune, intermediate_size) -> (num_ffn_to_prune, intermediate_size)
        fisher_info = grads.pow(2).sum(axis=0)
        return fisher_info