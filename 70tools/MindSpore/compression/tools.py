from mindspore import nn


class caculate_bits:
    def __init__(self, task):
        """
        初始化caculate_compress_ratio类
        :param task: 任务类型，可以是'q'（量化）或'p'（剪枝）
        """
        if task not in ['q', 'p']:
            raise ValueError("task must be 'q' or 'p'")
        self.task = task
        self.compress_ratio = 0.0
    def caculate_pre_model(self, model):
        if not isinstance(model, nn.Cell):
            raise TypeError("model type is not nn.Cell.")
        self.model_bits = 0
        for param in model.get_parameters():
            self.model_bits += param.size * 32
            # print(param.size)
        # print("model_bits: ", model_bits)
    def caculate_compress_ratio(self, model, cells_to_compress=None):
        if self.task == 'p':
            self.pruned_model_bits = 0
            for param in model.get_parameters():
                self.pruned_model_bits += param.size * 32

            print("compress ratio:{}".format(1 - self.pruned_model_bits / self.model_bits))

        elif self.task == 'q':
            self.quantized_model_bits = 0
            self.quantized_layer = []
            self.cells_to_compress = cells_to_compress

            for cell in self.cells_to_compress:
                self.quantized_layer.append(cell[0].name)
            
            for param in model.get_parameters():
                param_name = param.name.split('.')
                final_name = param_name[-1]
                if final_name == 'bias':
                    #print(param)
                    self.quantized_model_bits += param.size * 32
                    continue
                param_name = '.'.join(param_name[:-1])
                if param_name in self.quantized_layer:
                    self.quantized_model_bits += param.size * 8
                    # print(param_name)
                    #print(param)
                else:
                    self.quantized_model_bits += param.size * 32

            print("compress ratio:{}".format(1 - self.quantized_model_bits / self.model_bits))
        else:
            raise NotImplementedError
        
