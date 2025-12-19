import torch
import torch.nn as nn
from typing import Any, List, Dict, Optional, Tuple


class LayerInfo:
    def __init__(self, name, module):
        self.module = module
        self.name = name
        self.type = type(module).__name__


def _setattr(model, name, substitute_module):  # 将 model 中的 name 命名的模块改为给定 module
    name_list = name.split(".")  # "a.b.c" -> ['a', 'b', 'c']
    for name in name_list[:-1]:  # 从首位到倒数第二位遍历，这样得到的 model 就是 module 的上级模块 parent module
        model = getattr(model, name)
    setattr(model, name_list[-1], substitute_module)  # todo: 和 nn.add_module() 有啥区别


def _check_weight(module):
    try:
        return isinstance(module.weight.data, torch.Tensor)
    except AttributeError:
        return False


def get_bits_length(config, quant_type):
    if isinstance(config["quant_bits"], int):
        return config["quant_bits"]
    else:
        return config["quant_bits"].get(quant_type)  # {'quant_bits': {'weight': bits1, 'input': bits2, ..}}


