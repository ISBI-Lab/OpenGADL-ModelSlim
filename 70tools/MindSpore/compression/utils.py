import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
from typing import Any, List, Dict, Optional, Tuple
from mindspore.ops.primitive import constexpr, Primitive


@constexpr
def check_dense_input_shape(x, prim_name=None):
    msg_prefix = f"For '{prim_name}', the" if prim_name else "The"
    if len(x) < 2:
        raise ValueError(f"{msg_prefix} dimension of 'x' should not be less than 2, but got {len(x)}.")


def _setattr(model: nn.Cell, name: str, wrapped_cell: nn.Cell):
    name_list = name.split(".")  # "a.b.c" -> ['a', 'b', 'c']
    for name in name_list[:-1]:  # 从首位到倒数第二位遍历，这样得到的 model 就是 module 的上级模块 parent module
        model = getattr(model, name)
    setattr(model, name_list[-1], wrapped_cell)

    if len(name_list) > 1:
        prefix = ''
        for s in name_list[:-1]:
            prefix += s + '.'
        model.update_parameters_name(prefix)  # 更新 prefix

    if isinstance(model, nn.SequentialCell):
        model.cell_list = list(model._cells.values())


def _getattr(model: nn.Cell, name: str):
    name_list = name.split(".")  # "a.b.c" -> ['a', 'b', 'c']
    for name in name_list:  # 从首位到末位逐层取出模块，
        model = getattr(model, name)
    return model


def ste(x):
    grad = x
    y = ops.round(x)
    return ops.stop_gradient(y - grad) + grad


def get_bits_length(config, quant_type):
    if isinstance(config["quant_bits"], int):
        return config["quant_bits"]
    else:
        return config["quant_bits"].get(quant_type)  # {'quant_bits': {'weight': bits1, 'input': bits2, ..}}


class LayerInfo:
    def __init__(self, name, cell):
        self.cell = cell
        self.name = name
        self.type = type(cell).__name__
