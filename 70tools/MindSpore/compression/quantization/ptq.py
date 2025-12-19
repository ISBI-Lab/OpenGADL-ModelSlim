import mindspore.nn as nn
from typing import Dict, Optional, Callable
from compression.quantization.ptq_cell import *
from compression.utils import LayerInfo, _setattr
import time
from tqdm import tqdm
from .speed_utils import convert_ptq_to_deploy

Quantizer2Cell_Dict = {'MinMax': MinMaxCell, 'MoveAvg': MoveAvgCell, 'AdaRound': AdaRoundCell}


def is_leaf_cell(detect_cell):
    if any(isinstance(detect_cell, parent_cell) for parent_cell in {nn.Conv2d, nn.BatchNorm2d, nn.Dense}):
        return True
    else:
        return False


class PTQ:
    def __init__(self, config: Dict, quantizer: str, mergeConvBN=False):
        super(PTQ, self).__init__()
        self.config = config
        self.quantizer = quantizer
        self._validate_config()
        self.ptq_cell = Quantizer2Cell_Dict[quantizer]
        self.cells_to_compress = []
        self.mergeConvBN = mergeConvBN

    def _validate_config(self):
        pass
    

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

    

    def _detect_cells(self, model: nn.Cell):
        for name, cell in model.cells_and_names():
            if is_leaf_cell(cell):
                layer = LayerInfo(name, cell)
                layer_config = self._match_config(layer)
                if layer_config is not None:
                    wrapped_cell = self.ptq_cell(layer, layer_config)
                    self.cells_to_compress.append((layer, wrapped_cell))
                    #print(layer.name)

    def _wrap_model(self, model: nn.Cell) -> nn.Cell:
        for layer, wrapped_cell in self.cells_to_compress:
            _setattr(model, layer.name, wrapped_cell)
        return model

    def wrap(self, model):
        if not isinstance(model, nn.Cell):
            raise TypeError("Unexpected type '{}' for 'model', a '{}' object is required".
                            format(type(model).__name__, 'Cell'))
        '''merge convBN if needed, such as AdaRound'''
        if self.mergeConvBN:
            merge_ConvBn(model)
        self._detect_cells(model)
        model = self._wrap_model(model)
        return model

    def calibrate(self, model, cali_dataset, batch_num, forward: Callable, act_dict=None):
        """ensure model is wrapped already, then can do calibration"""
        # if opti_config is None:     # used for AdaRound optimize process
        #     opti_config = {}
        '''normal ptq method: observation by forward only'''
        print('calibration start --------------->')
        model.set_train(False)
        for _, wrap_cell in self.cells_to_compress:
            wrap_cell.cali_flag = True
        cnt=0
        for data in cali_dataset.create_tuple_iterator(num_epochs=1):
            forward(*data)
            cnt +=1
            # print(cnt)
            if (cnt+1)>=batch_num:
                break

        # for cnt, data in enumerate(cali_dataset):
        #     forward(*data)
        #     print(cnt)
        #     if (cnt + 1) >= batch_num:
        #         break
        '''normal ptq method: calculate quantized params(qparams) '''
        for _, wrap_cell in self.cells_to_compress:
            wrap_cell.calculate_process()
            wrap_cell.cali_flag = False     # calibrate over
        print('calibration over!')
        if self.quantizer == 'AdaRound':
            for _, cell in self.cells_to_compress:
                cell.mode = 'quantize'
        if self.quantizer == 'AdaRound':
            print('AdaRound: optimize alpha phase -------------->')
            opti_config = {'batch_num': 100, 'beta_start': 20.,
                     'beta_end': 2., 'beta_warm_up': 0.2, 'adaround_iter': 100,
                     'load_ckpt': False, 'opt_batch_num': 5}

            # make train_loader slice
            loader_slice = []
            for idx, (pic, _) in enumerate(cali_dataset):
                if idx == opti_config['opt_batch_num']:
                    break
                loader_slice.append(pic)
            adaround_optimize(model, self.cells_to_compress, opti_config['adaround_iter'],
                              opti_config['beta_start'], opti_config['beta_end'], opti_config['beta_warm_up'],
                              loader_slice, load_ckpt=opti_config['load_ckpt'], act_dict=act_dict)
            for _, wrap_cell in self.cells_to_compress:
                wrap_cell.mode = 'quantize'
                wrap_cell.cali_flag = False
                wrap_cell.soft_targets = False
                wrap_cell.collect = None
                wrap_cell.ada_init = True
            print('optimization over!')

    def convert(self, model: nn.Cell):
        for _, wrapped_cell in self.cells_to_compress:
            deploy_cell = convert_ptq_to_deploy(wrapped_cell)
            _setattr(model, wrapped_cell.name, deploy_cell)


# class Conv2dBN(ms.nn.Conv2d):
#     def __init__(self, bn, in_channels, out_channels, kernel_size, stride=1, padding=0, pad_mode="same",
#                  dilation=1, group=1, has_bias=False):
#         super(Conv2dBN, self).__init__(in_channels, out_channels, kernel_size, stride=stride, pad_mode=pad_mode,
#                                      padding=padding, dilation=dilation, group=group, has_bias=has_bias)
#         self.moving_mean = copy.deepcopy(bn.moving_mean)
#         self.moving_variance = copy.deepcopy(bn.moving_variance)
#         self.gamma = copy.deepcopy(bn.gamma)
#         self.beta = copy.deepcopy(bn.beta)
#         self.eps = bn.eps
#
#     def construct(self, x):
#         if self.has_bias is not None:  # BN folding
#             bias_fused = (self.beta + (self.bias - self.moving_mean) * (
#                     self.gamma / ms.ops.sqrt(self.moving_variance + self.eps))).reshape(-1)
#         else:
#             bias_fused = (self.beta - self.moving_mean * (
#                     self.gamma / ms.ops.sqrt(self.moving_variance + self.eps))).reshape(-1)
#
#         weight_fused = self.weight * (self.gamma / ms.ops.sqrt(self.moving_variance + self.eps)).reshape(-1, 1, 1, 1)
#         # self.conv2d getting from nn.Conv2D, which is initialed ready
#         output = self.conv2d(x, weight_fused)
#         if self.has_bias:
#             output = self.bias_add(output, bias_fused)
#         return output

def inplace_conv_bn(conv, bn):
    new_layer = Conv2dBN(bn, conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride, conv.padding,
                         conv.pad_mode, conv.dilation, conv.group, conv.has_bias)
    new_layer.weight = conv.weight  # transfer weights
    if conv.bias is not None:
        new_layer.bias = conv.bias  # transfer bias
    return new_layer


class Conv2dBN(ms.nn.Conv2d):
    def __init__(self, bn, in_channels, out_channels, kernel_size, stride=1, padding=0, pad_mode="same",
                 dilation=1, group=1, has_bias=False):
        super(Conv2dBN, self).__init__(in_channels, out_channels, kernel_size, stride=stride, pad_mode=pad_mode,
                                     padding=padding, dilation=dilation, group=group, has_bias=has_bias)
        self.bn = bn

    def construct(self, x):
        # self.conv2d getting from nn.Conv2D, which is initialed ready
        output = self.conv2d(x, self.weight)
        if self.has_bias:
            output = self.bias_add(output, self.bias)
        output = self.bn(output)
        return output


def merge_ConvBn(model):
    """detect conv+bn in model, and merge it"""
    last_cell = None
    last_conv_flag = False
    last_conv_name = None
    for name, cell in model.cells_and_names():
        if is_leaf_cell(cell):
            if last_conv_flag and isinstance(cell, nn.BatchNorm2d):
                new_conv = inplace_conv_bn(last_cell, cell)
                _setattr(model, last_conv_name, new_conv)
                _setattr(model, name, nn.Identity())
                last_conv_flag = False
                last_cell = None
                last_conv_name = None

            if isinstance(cell, nn.Conv2d):
                last_cell = cell
                last_conv_name = name
                last_conv_flag = True

    return model


# used in AdaRound method
def switch_mode(cells_to_compress, mode: str):
    for _, wrap_cell in cells_to_compress:
        wrap_cell.mode = mode


def switch_soft_targets(cells_to_compress, flag: bool):
    for _, wrap_cell in cells_to_compress:
        wrap_cell.soft_targets = flag


def clear_collect(cells_to_compress):
    for _, wrap_cell in cells_to_compress:
        wrap_cell.collect = None


class StopForwardException(Exception):
    """
    Dummy exception to early-terminate forward-pass
    """


def prepare_inout(model, cell, model_input, collect_input=False, collect_output=False):
    model.set_train(False)
    # Custom injected exception is raised when the activations data from desired module is collected.
    try:
        model(model_input)
    except StopForwardException:
        pass
    except AssertionError as e:
        print(str(e))
        pass
    inp_data, out_data = cell.input_copy, ops.stop_gradient(cell.output_copy)
    # model.set_train(True)
    return inp_data, out_data


def prepare_data_for_layer(train_loader, model, cells_to_compress, cell):
    origin = []  # output
    quant = []  # input
    switch_mode(cells_to_compress, mode='origin')
    cell.collect = 'output'
    for inputx in train_loader:
        _, origin_out = prepare_inout(model, cell, inputx, collect_output=True)
        origin.append(origin_out)
    switch_mode(cells_to_compress, mode='quantize')
    cell.collect = 'input'
    for inputx in train_loader:
        quant_in, _ = prepare_inout(model, cell, inputx, collect_input=True)
        quant.append(quant_in)
    return quant, origin  # input(hat(x)), output(wx)


class LinearTempDecay:
    def __init__(self, t_max: int, rel_start_decay: float = 0.2, start_b: int = 10, end_b: int = 2):
        self.t_max = t_max
        self.start_decay = rel_start_decay * t_max
        self.start_b = start_b
        self.end_b = end_b

    def __call__(self, t):
        """
        Linear annealing scheduler for temperature b.
        :param t: the current time step
        :return: scheduled temperature
        """
        if t < self.start_decay:
            return self.start_b
        else:
            rel_t = (t - self.start_decay) / (self.t_max - self.start_decay)
            return self.end_b + (self.start_b - self.end_b) * max(0.0, (1 - rel_t))


def cal_recon_loss(orig, quan):
    # orig_c1 = orig.reshape(orig.shape[1], -1)
    # quan_c1 = quan.reshape(orig.shape[1], -1)
    # return (ms.ops.norm(quan_c1 - orig_c1, ord=None, dim=1) ** 2).mean()
    return (ms.ops.norm(quan - orig, ord=None, dim=1) ** 2).mean()


def cal_round_loss(round_vals, b):
    return (1 - ((round_vals - .5).abs() * 2).pow(b)).sum()


import os

# def adaround_optimize(model, cells_to_compress, adaround_iter, b_start, b_end, warm_up, train_loader,
#                       load_ckpt=False, logger=None, act_dict=None):
#     """这一部分就是在ti梯度下降求 公式25 21的 argmin"""
#     '''全部alpha设置成requires_grad为False，方便下一步逐层设置为True进行优化'''
#     # logger.info("adaround_iter: {}".format(adaround_iter))
#     print("adaround_iter: {}".format(adaround_iter))
#     model.set_train(False)
#     '''init alpha'''
#     # txt_name = f'./ckpt/round_{model_name}_msg.txt'
#     txt_name = f'./round_msg.txt'
#     if os.path.exists(txt_name):
#         record = open(txt_name, 'r')
#     else:
#         print(f"文件 {txt_name} 不存在。正在创建新文件...")
#         record = open(txt_name, 'w')

#     '''get all leaf modules name and module（actually, leaf is quantized module） [[module_name, module],[], []]'''
#     # 需要优化的模块列表 list_cells
#     list_cells = []
#     for _, wrap_cell in cells_to_compress:
#         list_cells.append([wrap_cell.name, wrap_cell])
#         if not wrap_cell.ada_init:
#             wrap_cell.init_alpha(wrap_cell.origin_weight)  # 初始化 Vi,j
#             wrap_cell.ada_init = True

#     '''
#     获取量化层（叶层）配套的激活函数，对应AdaRound论文公式25的激活函数的优化思路
#     示例 act_dict = {'module_name': module_activation_fun, 'conv1': nn.ReLU()}
#     act_dict中的act_fun不一定在和模型相同的设备上，注意配置
#     '''

#     '''load check point， 如果有之前优化过alpha的checkpoint文件，则重新规划需要优化的模块列表list_modules'''
#     if load_ckpt:
#         path = f'./ckpt/round_{model_name}.ckpt'     # 上次alpha优化完成的ckpt文件地址
#         param_dict = ms.load_checkpoint(path)     # 包括模型参数state_dict和上一次优化alpha完成的模块名字，AdaRound是逐层优化的，以及迭代的次数
#         param_not_load = ms.load_param_into_net(model, param_dict)
#         logger.info('param_not_load: {}'.format(param_not_load))
#         path = f'./ckpt/round_{model_name}_msg.txt'
#         record = open(path, 'r')
#         msg_dict = eval(record.readline())
#         optimized_cell_name = msg_dict['cell_name']     # 上一次优化alpha完成的模块名字'cell_name'
#         assert adaround_iter == msg_dict['adaround_iter']   # 两次的迭代次数必须要相同
#         for idx, (name, module) in enumerate(list_cells):
#             module.weight_quantizer.alpha.requires_grad = False   # 将优化完成的模块的alpha获取梯度更新置为False，即禁止更新
#             if name == optimized_cell_name:
#                 list_cells = list_cells[idx + 1:]   # 对list_modules进行切片，获取到下一步需要优化的模块
#                 break

#     '''
#     开始逐层（模块）优化，从浅到深进行优化
#     '''
#     switch_mode(cells_to_compress, mode='origin')  # two possible choice {'origin', 'quantize'}
#     switch_soft_targets(cells_to_compress, flag=True)  # before optimized, the soft_targets of AdaRoundQuantizers are used
#     clear_collect(cells_to_compress)
#     for name, cell in list_cells:
#         # logger.info('start optimize {} | cell type {} |activation fun is {}'.format(name, cell.cell.cls_name, act_dict[name]))
#         print('start optimize {} | cell type {} |activation fun is {}'.format(name, cell.cell.cls_name, act_dict[name]))
#         cell.alpha.requires_grad = True
#         start_time = time.time()
#         recon_list = []     # reconstruction loss重构损失，即公式（25）的 Frobenius norm 损失
#         m_input, m_output = prepare_data_for_layer(train_loader, model, cells_to_compress, cell)
#         cell.collect = None
#         '''
#         在prepare_data_for_layer first do enable_origin, then do disable_origin(model), so model is quantized now
#         这意味这关注的当前层的前面的浅层在这条语句之后都是量化的
#         '''
#         cell.mode = 'quantize'   # 模块进入量化模式，原始模式False，前面已disable_origin, this step意义不大
#         optimizer = ms.nn.Adam([cell.alpha])   # only optimize alpha of current module
#         # logger.info('alpha: {}'.format(cell.alpha))
#         temp_decay = LinearTempDecay(adaround_iter, rel_start_decay=warm_up, start_b=b_start, end_b=b_end) # beta 公式（24）
#         # act_func = act_dict[name] if name in act_dict.keys() else None  # 获取该模块的激活函数
#         act_func = act_dict[name]  # 获取该模块的激活函数

#         def forward_fn(pre_input, orig_output, b):
#             quan_output = cell(pre_input)  # module进入了量化模式, so obtained quantized output
#             if act_func is not None:  # formula (25)
#                 quan_output = act_func(quan_output)
#                 orig_output = act_func(orig_output)

#             # x = (quan_output, orig_output)
#             # recon_loss = recon_cell(x)   # recon_loss has problems
#             recon_loss = cal_recon_loss(orig_output, quan_output)  # recon_loss has problems
#             round_loss = cal_round_loss(cell.get_soft_targets(), b)
#             total_loss = recon_loss + round_loss

#             return total_loss, recon_loss, round_loss
#         grad_fn = ms.value_and_grad(forward_fn, None, weights=optimizer.parameters, has_aux=True)
#         # total_loss
#         with tqdm(total=adaround_iter, leave=False, desc='adaround') as pbar:
#             for j in range(adaround_iter):
#                 b = temp_decay(j)   # b is beta
#                 recon_loss_iter = []
#                 '''
#                 each iteration optimize alpha on m_input and m_output; (optimized on small DataSet)
#                 m_input and m_output are obtained by module_hook model(data);
#                 data's batch_size is num_batch, got form some batches of DataSet; 
#                   # print(f'grad:{grad}')   
#                  '''
#                 for idx in range(len(m_input)):     # range(len(m_input)) = num_batch
#                     pre_input = m_input[idx]   # quantized input with all preceding layer quantized
#                     orig_output = m_output[idx]  # origin output with all preceding layer original
#                     (loss, recon_loss, round_loss), grad = grad_fn(pre_input.copy(), orig_output.copy(), b)
#                     recon_loss_iter.append(loss)
#                     # Back propagate and Update the parameter 'alpha'
#                     optimizer(grad)
#                 recon_loss_iter = sum(recon_loss_iter)  # 求和
#                 recon_list.append(recon_loss_iter)
#                 pbar.set_postfix({'recon_loss': recon_loss_iter, 'round_loss': round_loss})
#                 pbar.update(1)
#         '''
#         after optimization over, alpha of current module is no longer needed to update
#         soft_target of current module is no longer needed, since alpha is optimized over
#         '''
#         cell.alpha.requires_grad = False
#         cell.soft_targets = False

#         # logger.info('{} over! time:{} recon_loss_init:{}, recon_loss_last:{}'.format(name, time.time() - start_time,
#         #                                                                              recon_list[0], recon_list[-1]))

        
#         print('{} over! time:{} recon_loss_init:{}, recon_loss_last:{}'.format(name, time.time() - start_time,
#                                                                                      recon_list[0], recon_list[-1]))
#         # ms.save_checkpoint(model, f'./ckpt/round_{model_name}.ckpt')
#         record_dict = {'adaround_iter': adaround_iter, 'cell_name': name}
#         record.write(str(record_dict))

#     '''优化结束后，不需要soft_targets的松弛作用'''

#     for _, cell in list_cells:
#         cell.soft_targets = False
#         cell.mode = 'quantize'


def adaround_optimize(model, cells_to_compress, adaround_iter, b_start, b_end, warm_up, train_loader,
                      load_ckpt=False, logger=None, act_dict=None):
    """这一部分就是在ti梯度下降求 公式25 21的 argmin"""
    '''全部alpha设置成requires_grad为False，方便下一步逐层设置为True进行优化'''
    print("adaround_iter: {}".format(adaround_iter))
    model.set_train(False)
    '''init alpha'''

    txt_name = f'./round_msg.txt'
    if os.path.exists(txt_name):
        record = open(txt_name, 'r')
    else:
        print(f"文件 {txt_name} 不存在。正在创建新文件...")
    record = open(txt_name, 'a')
    '''get all leaf modules name and module（actually, leaf is quantized module） [[module_name, module],[], []]'''
    # 需要优化的模块列表 list_cells
    list_cells = []
    for _, wrap_cell in cells_to_compress:
        list_cells.append([wrap_cell.name, wrap_cell])
        if not wrap_cell.ada_init:
            wrap_cell.init_alpha(wrap_cell.origin_weight)  # 初始化 Vi,j
            wrap_cell.ada_init = True
    # for name, param in model.parameters_and_names():
    #     print(name)
    '''
    获取量化层（叶层）配套的激活函数，对应AdaRound论文公式25的激活函数的优化思路
    示例 act_dict = {'module_name': module_activation_fun, 'conv1': nn.ReLU()}
    act_dict中的act_fun不一定在和模型相同的设备上，注意配置
    '''
    # act_dict = ms.nn.ReLU()
    act_dict = act_dict

    '''load check point， 如果有之前优化过alpha的checkpoint文件，则重新规划需要优化的模块列表list_modules'''
    if load_ckpt:
        path = f'./ckpt/round_{model_name}.ckpt'     # 上次alpha优化完成的ckpt文件地址
        param_dict = ms.load_checkpoint(path)     # 包括模型参数state_dict和上一次优化alpha完成的模块名字，AdaRound是逐层优化的，以及迭代的次数
        param_not_load = ms.load_param_into_net(model, param_dict)
        print('param_not_load: {}'.format(param_not_load))
        path = f'./ckpt/round_{model_name}_msg.txt'
        record = open(path, 'r')
        msg_dict = eval(record.readline())
        optimized_cell_name = msg_dict['cell_name']     # 上一次优化alpha完成的模块名字'cell_name'
        assert adaround_iter == msg_dict['adaround_iter']   # 两次的迭代次数必须要相同
        for idx, (name, module) in enumerate(list_cells):
            module.weight_quantizer.alpha.requires_grad = False   # 将优化完成的模块的alpha获取梯度更新置为False，即禁止更新
            if name == optimized_cell_name:
                list_cells = list_cells[idx + 1:]   # 对list_modules进行切片，获取到下一步需要优化的模块
                break

    '''
    开始逐层（模块）优化，从浅到深进行优化
    '''
    switch_mode(cells_to_compress, mode='origin')  # two possible choice {'origin', 'quantize'}
    switch_soft_targets(cells_to_compress, flag=True)  # before optimized, the soft_targets of AdaRoundQuantizers are used
    clear_collect(cells_to_compress)
    for name, cell in list_cells:
        print('start {}'.format(name))
        cell.alpha.requires_grad = True
        start_time = time.time()
        recon_list = []     # reconstruction loss重构损失，即公式（25）的 Frobenius norm 损失
        m_input, m_output = prepare_data_for_layer(train_loader, model, cells_to_compress, cell)
        cell.collect = None
        '''
        在prepare_data_for_layer first do enable_origin, then do disable_origin(model), so model is quantized now
        这意味这关注的当前层的前面的浅层在这条语句之后都是量化的
        '''
        cell.mode = 'quantize'   # 模块进入量化模式，原始模式False，前面已disable_origin, this step意义不大
        optimizer = ms.nn.Adam([cell.alpha])   # only optimize alpha of current module
        # logger.info('alpha: {}'.format(cell.alpha))
        temp_decay = LinearTempDecay(adaround_iter, rel_start_decay=warm_up, start_b=b_start, end_b=b_end) # beta 公式（24）
        # act_func = act_dict[name] if name in act_dict.keys() else None  # 获取该模块的激活函数
        act_func = act_dict[name] # 获取该模块的激活函数
        # total_loss
        with tqdm(total=adaround_iter, leave=False, desc='adaround') as pbar:
            for j in range(adaround_iter):
                b = temp_decay(j)   # b is beta
                def forward_fn(pre_input, orig_output):
                    quan_output = cell(pre_input)  # module进入了量化模式, so obtained quantized output
                    if act_func is not None:  # formula (25)
                        quan_output = act_func(quan_output)
                        orig_output = act_func(orig_output)

                    # x = (quan_output, orig_output)
                    # recon_loss = recon_cell(x)   # recon_loss has problems
                    recon_loss = cal_recon_loss(orig_output, quan_output)   # recon_loss has problems
                    round_loss = cal_round_loss(cell.get_soft_targets(), b)
                    total_loss = recon_loss + round_loss

                    return total_loss, recon_loss, round_loss

                grad_fn = ms.value_and_grad(forward_fn, None, weights=optimizer.parameters, has_aux=True)
                recon_loss_iter = []
                '''
                each iteration optimize alpha on m_input and m_output; (optimized on small DataSet)
                m_input and m_output are obtained by module_hook model(data);
                data's batch_size is num_batch, got form some batches of DataSet; 
                '''
                for idx in range(len(m_input)):     # range(len(m_input)) = num_batch
                    pre_input = m_input[idx]   # quantized input with all preceding layer quantized
                    orig_output = m_output[idx]  # origin output with all preceding layer original
                    (loss, recon_loss, round_loss), grad = grad_fn(pre_input.copy(), orig_output.copy())
                    recon_loss_iter.append(recon_loss)
                    # Back propagate and Update the parameter 'alpha'
                    optimizer(grad)
                recon_loss_iter = sum(recon_loss_iter)  # 求和
                recon_list.append(recon_loss_iter)
                pbar.set_postfix({'recon_loss': recon_loss_iter, 'round_loss': round_loss})
                pbar.update(1)
        '''
        after optimization over, alpha of current module is no longer needed to update
        soft_target of current module is no longer needed, since alpha is optimized over
        '''
        cell.alpha.requires_grad = False
        cell.soft_targets = False

        print('{} over! time:{} recon_loss_init:{}, recon_loss_last:{}'.format(name, time.time() - start_time,
                                                                                     recon_list[0], recon_list[-1]))
        # ms.save_checkpoint(model, f'./ckpt/round_{model_name}.ckpt')
        record_dict = {'adaround_iter': adaround_iter, 'cell_name': name}
        record.write(str(record_dict))

    '''优化结束后，不需要soft_targets的松弛作用'''

    for _, cell in list_cells:
        cell.soft_targets = False
        cell.mode = 'quantize'