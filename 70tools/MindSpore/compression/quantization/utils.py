import mindspore.ops as ops

# class STE(nn.Cell):
#
#     def construct(self, input):
#         return op.round(input)
#
#     def bprop(self, input, output, grad_output):
#         return grad_output
#
#
# def ste(x):
#     return STE()(x)


def ste(x):
    grad = x
    y = ops.round(x)
    return ops.stop_gradient(y - grad) + grad


def get_bits_length(config, quant_type):
    if isinstance(config["quant_bits"], int):
        return config["quant_bits"]
    else:
        return config["quant_bits"].get(quant_type)  # {'quant_bits': {'weight': bits1, 'input': bits2, ..}}
