import onnx
import torch
import torch.nn as nn
from onnx import helper, OperatorSetIdProto
from typing import Dict, Optional
from compression.quantization.quantizer import *
from compression.quantization.quant_module import QATModule
from compression.quantization.utils import LayerInfo, _setattr
from compression.quantization.speedup_ascend import QuantIndicator, convert_to_deploy


_example_config = {'quant_layers': [{'quant_types': ['input', 'weight', 'output'],
                                     'quant_bits': {'input': 8, 'weight': 8, 'output': 8},  # or just 'quant_bits': 8
                                     'op_types': ['Conv2d', 'Linear']},
                                    {'quant_types': ['weight'],
                                     'quant_bits': 4,
                                     'op_names': ['conv1', 'fc1']}],
                   'ignored_layers': ['conv1', 'fc']
                   }

#
DEFAULT_CONFIG = [{'quant_types': ['input', 'weight'],
                   'quant_bits': 8,  # or just 'quant_bits': 8
                   'quant_layers': ['Conv2d']}]


class QAT:
    
    def __init__(self, config: Dict, quantizer: str):
        super(QAT, self).__init__()
        self.config = config
        # self._validate_config()
        self.quantizer = quantizer
        self.device = None
        self.model = None
        self.prepared = False
        self._modules_to_compress = None

    # todo: complete this method validating the effectiveness of given config
    def _validate_config(self):
        pass

    def prepare(self, model, run_fn=None, dataset=None):
        self._modules_to_compress = {}

        assert isinstance(model, nn.Module), "input 'model' should be instance of 'torch.nn.Module"
        device = next(model.parameters()).device
        if self.device != device:
            self.device = device
        for name, module in model.named_modules():
            if module == model:
                continue
            layer = LayerInfo(name, module)
            config = self._match_config(layer)
            if config is not None:
                qat_module = self._get_qat_module(module, config)
                self._modules_to_compress[name] = qat_module
                _setattr(model, name, qat_module)

        model.to(self.device)

        if self.quantizer == 'LsqQuantizer':
            assert dataset is not None and run_fn is not None, "For 'LsqQuantizer', 'run_fn' and 'dataset' must be provided"
            run_fn(model, dataset)

        self.model = model
        self.prepared = True
        return model

    @property
    def modules_to_compress(self):
        return self._modules_to_compress

    def _match_config(self, layer: LayerInfo) -> Optional[Dict]:

        if 'ignored_layers' in self.config and layer.name in self.config['ignored_layers']:
            return None

        matched_config = None
        for config in self.config['quant_layers']:
            if 'op_names' in config and layer.name in config['op_names']:
                return config
            if 'op_types' in config and layer.type in config['op_types']:
                matched_config = config
        return matched_config

    def _get_qat_module(self, module: nn.Module, config: Dict) -> nn.Module:
        # quantizer = self.quantizer(config)
        # return QATModule(module, config, quantizer)
        return QATModule(module, config, self.quantizer)

    def _convert_to_export(self, model):
        # model = copy.deepcopy(model)
        for name, wrapper in self.modules_to_compress.items():
            indicator = QuantIndicator(wrapper.module, name, isinstance(wrapper.quantizer, DoReFaQuantizer))
            _setattr(model, name, indicator)

    def export(self, model, input, f, input_names=None, output_names=None, dynamic_axes=None):
        assert self.prepared is True, "method 'export()' should be called after method 'prepare()'"
        assert self.model == model, "The input model should be the one processed by method 'prepare()' and 'calibrate()'"

        model.to(torch.device('cpu'))
        model.eval()

        self._convert_to_export(model)
        torch.onnx.export(model, input, f, input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=11)
        onnx_model = onnx.load(f)

        graph = onnx_model.graph
        nodes = graph.node

        initializer_map = {}
        for item in graph.initializer:
            initializer_map[item.name] = item

        cnt = 1
        for name, wrapper in self.modules_to_compress.items():
            convert_to_deploy(graph, nodes, name, wrapper, initializer_map, cnt)
            cnt += 1

        graph = helper.make_graph(nodes, graph.name, graph.input, graph.output, graph.initializer)
        # opset_imports = [helper.make_operatorsetid('', 11)]
        operatorsetid = OperatorSetIdProto()
        operatorsetid.version = 11
        opset_imports = [operatorsetid]
        int_onnx_model = helper.make_model(graph, opset_imports=opset_imports)
        # int_onnx_model = onnx.shape_inference.infer_shapes(int_onnx_model)
        # onnx.checker.check_model(int_onnx_model)
        onnx.save(int_onnx_model, f)
