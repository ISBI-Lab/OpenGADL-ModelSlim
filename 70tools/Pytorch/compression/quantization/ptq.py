import copy
import onnx
import torch
import torch.nn as nn
from onnx import helper, OperatorSetIdProto
from typing import Dict, Optional, Tuple
from compression.quantization.quant_module import PTQModule
from compression.fuse import fuse
from compression.common_utils import LayerInfo, _setattr, get_bits_length
from compression.quantization.speedup_ascend import QuantIndicator, SimulatedDeployMod, convert_to_deploy


class PTQ:
    def __init__(self, config: Dict, quantizer: str):

        super(PTQ, self).__init__()
        self.config = config
        self._validate_config()
        # assert quantizer in PTQ_QUANTIZER, 'ptq quantizer should be within'
        self.quantizer = quantizer
        self._modules_to_compress = None
        self.device = None
        self.fp_model = None
        self.model = None
        self.prepared = False
        self.calibrated = False

        # todo: complete this method validating the effectiveness of given config
    def _validate_config(self):
        pass

    def get_compression_rate(self, model: nn.Module) -> Tuple[float, float]:

        def get_params_numel(module: nn.Module):
            params_numel = 0
            for param in module.parameters():
                params_numel += param.data.numel()
            for buffer in module.buffers():
                params_numel += buffer.data.numel()
            return params_numel

        all_params = get_params_numel(model) * 32
        qparams = 0
        bn_params = 0
        for name, module in model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm3d)):
                bn_params += get_params_numel(module) * 32
            else:
                layer = LayerInfo(name, module)
                config = self._match_config(layer)
                if config is not None:
                    # only the weight params are quantized
                    qparams += module.weight.data.numel() * (32 - get_bits_length(config, 'weight'))
        # (bn fused compression rate, none bn fused compression rate)
        return (qparams + bn_params) / all_params, qparams / all_params

    def prepare(self, model: nn.Module, fuse_bn: bool = True) -> nn.Module:
        assert isinstance(model, nn.Module), "input 'model' should be instance of 'torch.nn.Module"
        if fuse_bn:
            model = fuse(model, inplace=True)
        self.fp_model = copy.deepcopy(model).to(torch.device('cpu'))
        device = next(model.parameters()).device
        self._modules_to_compress = {}
        if self.device != device:
            self.device = device
        for name, module in model.named_modules():
            if module == model:
                continue
            layer = LayerInfo(name, module)
            config = self._match_config(layer)
            if config is not None:
                ptq_module = self._get_ptq_module(module, config)
                self._modules_to_compress[name] = ptq_module
                _setattr(model, name, ptq_module)
        self.prepared = True
        self.model = model
        return model.to(self.device)

    def calibrate(self, model: nn.Module,  data_loader, forward_fn=None, batch_nums=10) -> nn.Module:
        assert self.prepared is True, "method 'calibrate()' should be called after method 'prepare()'"
        assert self.model == model, "The input model should be the one processed by method 'prepare()'"

        # do calibration
        model.eval()
        with torch.no_grad():
            if forward_fn is not None:
                for cnt, datas in enumerate(data_loader):
                    datas = [data.to(self.device) if isinstance(data, torch.Tensor) else data for data in datas]
                    forward_fn(model, datas)
                    if (cnt + 1) >= batch_nums:
                        break
            else:
                for cnt, (data, _) in enumerate(data_loader):
                    data = data.to(self.device)
                    # data = list(da.to(self.device) for da in data)
                    model(data)
                    if (cnt + 1) >= batch_nums:
                        break

        # calculate quantization params
        for mod in self._modules_to_compress.values():
            assert isinstance(mod, PTQModule)

            if mod.input_flag:
                # change from asymmetric to symmetric quantization if the acts are in fact asymmetric distributed
                if mod.input_rmin < 0:
                    mod.input_qmax = 2 ** (mod.input_bits - 1) - 1
                    mod.input_qmin = -mod.input_qmax - 1
                scale, zero_point = mod.quantizer.cal_input_qparams(mod.input_rmax, mod.input_rmin, mod.input_qmax, mod.input_qmin)
                mod.input_scale = scale.to(self.device)
                mod.input_zero_point = zero_point.to(self.device)

            if mod.output_flag:
                scale, zero_point = mod.quantizer.cal_output_qparams(mod.output_rmax, mod.output_rmin, mod.output_qmax, mod.output_qmin)
                mod.output_scale = scale.to(self.device)
                mod.output_zero_point = zero_point.to(self.device)

            mod.calibrated = True

        self.calibrated = True

        return model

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

    def _get_ptq_module(self, module: nn.Module, config: Dict) -> nn.Module:
        return PTQModule(module, config, self.quantizer)

    @property
    def modules_to_compress(self):
        return self._modules_to_compress

    def _convert_to_export(self, model):
        # model = copy.deepcopy(model)
        for name, module in model.named_modules():
            if name in self.modules_to_compress:
                indicator = QuantIndicator(module, name).to(module.weight.device)
                _setattr(model, name, indicator)

    def export(self, model, input, f, input_names=None, output_names=None, dynamic_axes=None):
        assert self.calibrated is True, "method 'export()' should be called after method 'calibrate()'"
        assert self.model == model, "The input model should be the one processed by method 'prepare()' and 'calibrate()'"

        device = next(self.fp_model.parameters()).device
        model.to(device)
        self._convert_to_export(self.fp_model)

        if isinstance(input, dict):
            input = {key: val.to(device) for key, val in input.items()}
        elif isinstance(input, tuple):
            input = (inp.to(device) for inp in input)
        elif isinstance(input, list):
            input = [inp.to(device) for inp in input]
        else:
            input = input.to(device)

        torch.onnx.export(self.fp_model, input, f, input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=11)
        fp_onnx_model = onnx.load(f)

        graph = fp_onnx_model.graph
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

    def _convert_to_simulated_export(self, model):
        model = copy.deepcopy(self.fp_model)
        for name, module in model.named_modules():
            if name in self.modules_to_compress:
                simulatedDeployMod = SimulatedDeployMod(module, self.modules_to_compress[name])
                _setattr(model, name, simulatedDeployMod)
        return model

    def simulated_export(self, model, input, f, input_names=None, output_names=None, dynamic_axes=None):
        assert self.calibrated is True, "method 'export()' should be called after method 'calibrate()'"
        assert self.model == model, "The input model should be the one processed by method 'prepare()' and 'calibrate()'"

        model.to(torch.device('cpu'))

        model = self._convert_to_simulated_export(self.fp_model)
        torch.onnx.export(model, input, f, input_names=input_names, output_names=output_names,
                          dynamic_axes=dynamic_axes, opset_version=11)

