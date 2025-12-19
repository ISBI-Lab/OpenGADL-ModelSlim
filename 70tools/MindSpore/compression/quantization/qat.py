import mindspore.nn as nn
from mindspore.dataset import Dataset
from typing import Dict, Optional, Callable
from .qat_cell import *
from compression.utils import LayerInfo, _setattr
from .speed_utils import convert_to_deploy
_example_config = {'quant_layers': [{'quant_types': ['input', 'weight', 'output'],
                                     'quant_bits': {'input': 8, 'weight': 8, 'output': 8},  # or just 'quant_bits': 8
                                     'op_types': ['Conv2d', 'Linear']},
                                    {'quant_types': ['weight'],
                                     'quant_bits': 4,
                                     'op_names': ['conv1', 'fc1']}],
                   'ignored_layers': ['conv1', 'fc']
                   }


DEFAULT_CONFIG = [{'quant_types': ['input', 'weight'],
                   'quant_bits': 8,
                   'quant_layers': ['Conv2d']}]


class QAT:

    def __init__(self, config: Dict, quantizer: str):
        super(QAT, self).__init__()
        self.config = config
        self._validate_config()
        self.quantizer = QUANTIZER_2_CELL[quantizer]
        self.initializer = QUANTIZER_2_INITIALIZER[quantizer] if quantizer in QUANTIZER_2_INITIALIZER else None
        self._cells_to_compress = None

    # todo: complete this method validating the effectiveness of given config
    def _validate_config(self):
        pass

    def quantize(self, model, dataset: Dataset = None, forward: Callable = None):
        if not isinstance(model, nn.Cell):
            raise TypeError("Unexpected type '{}' for 'model', a '{}' object is required".
                            format(type(model).__name__, 'Cell'))

        self._detect_cells_to_compress(model)

        if self.initializer is not None:
            assert dataset is not None
            self.initializer.initialize(model, self.cells_to_compress, dataset, forward)

        model = self._wrap_model(model)
        return model

    def _detect_cells_to_compress(self, model: nn.Cell):
        self.layer_names = []
        self._cells_to_compress = []
        for name, cell in model.cells_and_names():
            if cell == model:
                continue
            layer = LayerInfo(name, cell)
            config = self._match_config(layer)
            if config is not None:
                wrapped_cell = self._get_wrapped_cell(layer, config)
                self._cells_to_compress.append((layer, wrapped_cell))
                #print(layer.name)

    def _wrap_model(self, model: nn.Cell) -> nn.Cell:
        for layer, wrapped_cell in self.cells_to_compress:
            _setattr(model, layer.name, wrapped_cell)
        return model

    def _match_config(self, layer: LayerInfo) -> Optional[dict]:
        if 'ignored_layers' in self.config and layer.name in self.config['ignored_layers']:
            return None

        matched_config = None
        for config in self.config['quant_layers']:
            if 'op_names' in config and layer.name in config['op_names']:
                return config
            if 'op_types' in config and layer.type in config['op_types']:
                matched_config = config
        return matched_config

    def _get_wrapped_cell(self, layer: LayerInfo, config: Dict) -> nn.Cell:
        return self.quantizer(layer, config)

    @property
    def cells_to_compress(self):
        return self._cells_to_compress
    
    def convert(self, model: nn.Cell):
        for _, wrapped_cell in self.cells_to_compress:
            deploy_cell = convert_to_deploy(wrapped_cell)
            _setattr(model, wrapped_cell.name, deploy_cell)