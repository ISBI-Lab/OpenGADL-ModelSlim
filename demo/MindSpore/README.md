- [使用示例](#使用示例)
  - [训练后量化](#训练后量化)
    - [操作步骤](#操作步骤)
  - [量化感知训练](#量化感知训练)
    - [操作步骤](#操作步骤-1)
  - [模型剪枝](#模型剪枝)
    - [操作步骤](#操作步骤-2)
  - [模型转换与推理部署](#模型转换与推理部署)
    - [示例](#示例)



# 使用示例

注：

1. 使用压缩工具前，需参考 [mindspore官网](https://www.mindspore.cn/install)安装mindspore框架，并完成配套CANN环境的部署及Python环境变量配置。
2. 压缩工具**量化部分**只支持使用mindspore的**动态图模式**。
3. 需要导入**70tools**压缩工具中**mindspore**框架下的**compression**库。
4. **mindspore2.2.10**版本下**AdaRound**算法在使用**Ascend**训练时，算法优化过程中会出现损失异常，精度很差的问题，建议使用**CPU**。

## 训练后量化

训练后量化过程中，用户需自行提供训练好的权重文件和一小批验证集用来矫正量化因子，调用API接口完成模型的调优过程。模型量化期间，用户可手动配置参数，并使用部分数据完成对模型的校准，获取一个量化后的模型。

### 操作步骤

1. 用户可自行准备预训练模型和数据集。本样例以ResNet18为例，提供完整的ResNet18全精度模型训练代码train_fp.py和模型结构定义代码（./models/resnet.py），ResNet18模型[预训练权重](https://www.mindspore.cn/resources/hub/details?MindSpore/1.9/resnet18_cifar10)需用户自行下载，使用[CIFAR10数据集](http://www.cs.toronto.edu/~kriz/cifar.html)，用户需自行下载并放在./data/CIFAR10文件夹下。

2. 新建模型量化代码train_ptq_demo.py，将train_fp.py内容复制到该文件中，删除main函数中定义损失，定义优化器，训练模型相关的代码，保留如下初始化模型和数据加载以及预处理的代码。

   ```python
   import mindspore as ms
   import mindspore.nn as nn
   import mindspore.ops as ops
   import mindspore.dataset as ds
   from mindspore.dataset import vision
   import os
   import logging
   import argparse
   from models.resnet import ResNet18
   
   def str2bool(v):
       if isinstance(v, bool):
           return v
       if v.lower() in ('yes', 'true', 't', 'y', '1'):
           return True
       elif v.lower() in ('no', 'false', 'f', 'n', '0'):
           return False
       else:
           raise argparse.ArgumentTypeError('Boolean value expected.')
   
   def parse_args():
       parser = argparse.ArgumentParser(description="Training of the FP ResNet-18 model")
       parser.add_argument('--batch_size', type=int, default=128, help='size of mini-batch for training')
       parser.add_argument('--epochs', type=int, default=50, help='number of training epochs')
       parser.add_argument('--lr', type=float, default=.1, help='initial learning rate for training')
       parser.add_argument('--lr_end', type=float, default=0.01, help='ending learning rate for training')
       parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay for optimizers')
       parser.add_argument('--momentum', type=float, default=.9, help='momentum for SGD')
       parser.add_argument('--save_dir', type=str, default='./saved/fp/',help='path for storing saved model and log files')
   
       args = parser.parse_args()
       return args
   
   def create_dataset(dataset_path, do_train, batch_size=32, image_size=(224, 224)):
       if do_train:
           data_set = ds.Cifar10Dataset(dataset_path, usage='train', num_parallel_workers=1,
                                        shuffle=True)
       else:
           data_set = ds.Cifar10Dataset(dataset_path, usage='test', num_parallel_workers=1,
                                        shuffle=True)
       # define map operations
       trans = []
       if do_train:
           trans += [
               vision.RandomCrop((32, 32), (4, 4, 4, 4)),
               vision.RandomHorizontalFlip(prob=0.5)
           ]
   
       trans += [
           vision.Resize(image_size),
           vision.Rescale(1.0 / 255.0, 0.0),
           vision.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
           vision.HWC2CHW()
       ]
   
       type_cast_op = ds.transforms.transforms.TypeCast(ms.int32)
   
       data_set = data_set.map(operations=trans, input_columns='image')
       data_set = data_set.map(operations=type_cast_op, input_columns="label")
       # apply batch operations
       data_set = data_set.batch(batch_size, drop_remainder=True) 
       return data_set
   
   def test(model, test_set):
       size = test_set.get_dataset_size()
       model.set_train(False)
       total, correct = 0, 0
       for images, labels in test_set.create_tuple_iterator():
           pred = model(images)
           total += len(images)
           correct += (pred.argmax(axis=1) == labels).sum().asnumpy()
       correct /= total
       print("Test: \n Accuracy: {:2.0f}%\n".format(100 * correct))
       return 100 * correct
   
   def main():
   
       ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend",device_id=0)
   
       args = parse_args()
       args_dict = args.__dict__
   
       # make directory for storing pretrained model and log file
       if not os.path.exists(args.save_dir):
           os.makedirs(args.save_dir)
   
       # logging config
       logging.basicConfig(filename=os.path.join(args.save_dir, 'log.txt'),
                           level=logging.INFO,
                           format='')
   
       # save configs in log file
       config_str = 'configs: \n'
       for k, v in args_dict.items():
           config_str += "{}: {} \t".format(k, v)
       logging.info(config_str + "\n")
   
       train_set = create_dataset('./data/CIFAR10', do_train=True, batch_size=args.batch_size)
       test_set = create_dataset('./data/CIFAR10', do_train=False, batch_size=args.batch_size)
   
       model = ResNet18()
       
   if __name__ == '__main__':
       main()
   
   ```

3. 在模型定义之后，导入下载的ResNet18模型预训练权重

   ```python
       # load pretrained
       param_dict = ms.load_checkpoint("./saved/fp/resnet18_ascend_v190_cifar10_official_cv_acc94.02.ckpt")
       ms.load_param_into_net(model, param_dict)
   
   ```

4. 加载预训练权重后，调用工具中计算参数bit数的接口，统计原始模型的bit数，其中**task = 'q'**，表示计算量化任务的压缩率。

   ```python
       from compression.tools import caculate_bits
           
       cal = caculate_bits(task = 'q')
       cal.caculate_pre_model(model)
   ```

5. 在train_ptq_demo.py中导入量化接口，接口说明参考 [MindSpore框架下接口说明](../../docs/MindSpore框架下接口说明.md)

   ```python
       from compression.quantization.ptq import PTQ
   ```

6. 用户可通过configs自行配置量化器的具体量化参数，如量化类型、量化bit数、量化层类型以及配置ignored_layers，即不量化的层。根据configs配置和选择的量化算法MinMax，初始化量化器。具体参数说明见 [MindSpore框架下接口说明](../../docs/MindSpore框架下接口说明.md)。

   ```python
       # compress
       configs = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                  'ignored_layers': ['conv1']}
                  
       quantizer = 'MinMax'
       ptq = PTQ(configs, quantizer)
   ```

7. 然后使用量化器，根据用户配置的configs参数，修改原模型，对模型中需要量化的层进行量化算子插入。

   ```python
       ptq.wrap(model)
   ```

8. **非必要步骤**：ignored_layers参数设置。在量化过程中，模型中有些层可能比较敏感，量化之后会使模型性能下降非常严重，因此压缩工具config_list中设置ignored_layers这一参数，通过跳过这些敏感层，以保持模型量化后的性能。在模型进行量化算子插入后，可以通过量化器ptq获取到已经被量化的层名。若当前配置量化后模型性能下降严重，可以根据打印的结果，调整ignored_layers参数。（测试发现，分类模型中第一个卷积、检测模型中的检测头和分割模型中的分割头等对模型性能影响较大，实际量化过程中可选择不量化）

   ```python
       for layer, cell in ptq.cells_to_compress:
           print(layer.name)
   ```

9. 使用测试集test_set进行模型的校准。在校准过程中，模型会使用部分数据，并使用校准数据集进行量化参数的计算。其中前向传播操作由 forward 函数定义。

   ```python
       def forward(image, label):
         model(image)
       ptq.calibrate(model, test_set, 100, forward)
   ```

10. 量化后的模型数据实际仍为浮点数，需通过convert接口将量化后的模型数据转化为定点，并插入AscendQuant、AscendDequant等算子。

   ```python
       ptq.convert(model)
   ```

11. 模型数据转换为定点后，统计量化后模型的参数bit数，计算量化后的模型压缩率。

    ```python
        cal.caculate_compress_ratio(model, ptq.cells_to_compress)
    ```

12. 使用export接口导出得到量化后可部署的air模型格式。

   ```python
       import numpy as np
       inputs = ms.Tensor(np.ones([32,3,224,224]), ms.float32)
       ms.export(model, inputs, file_name='./resnet18_minmax', file_format='AIR')
       print("Export AIR success!")
   ```

11. 启动训练后量化任务，用户可在步骤9中通过file_name设置可部署模型的导出位置，得到一个量化完成的模型

    ```
    python train_ptq_demo.py
    ```

    

## 量化感知训练

QAT（Quantization-Aware Training）即量化感知训练，量化感知训练会重新训练量化模型，从而减小模型大小，并且加快推理过程。量化后的模型保存为.air文件，量化过程中，需要用户自行提供模型与数据集，调用API接口完成模型的量化调优。

### 操作步骤

1. 用户可自行准备模型文件、预训练权重、训练代码和数据集。本样例仍以提供的ResNet18为例说明，预训练权重、数据集下载见 [训练后量化部分操作步骤1](#操作步骤)

2. qat量化只需在原模型训练文件上添加几行代码。在本样例中，用户可以直接在原ResNet18训练代码上进行修改，也可以复制其中的代码并创建新的训练代码，本样例创建train_qat_demo.py进行qat量化。

3. 在定义好模型结构之后，导入下载的ResNet18模型预训练权重

   ```python
   def main():
   
       ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend",device_id=0)
   
       args = parse_args()
       args_dict = args.__dict__
   
       # make directory for storing pretrained model and log file
       if not os.path.exists(args.save_dir):
           os.makedirs(args.save_dir)
   
       # logging config
       logging.basicConfig(filename=os.path.join(args.save_dir, 'log.txt'),
                           level=logging.INFO,
                           format='')
   
       # save configs in log file
       config_str = 'configs: \n'
       for k, v in args_dict.items():
           config_str += "{}: {} \t".format(k, v)
       logging.info(config_str + "\n")
   
       train_set = create_dataset('./data/CIFAR10', do_train=True, batch_size=args.batch_size)
       test_set = create_dataset('./data/CIFAR10', do_train=False, batch_size=args.batch_size)
   
       model = ResNet18()
       
       # load pretrained
       param_dict = ms.load_checkpoint("./saved/fp/resnet18_ascend_v190_cifar10_official_cv_acc94.02.ckpt")
       ms.load_param_into_net(model, param_dict)
       
       loss_fn = nn.CrossEntropyLoss()
       lr_decay = nn.CosineDecayLR(args.lr_end, args.lr, args.epochs)
       optimzier = nn.SGD(model.trainable_params(), learning_rate=lr_decay,
                          momentum=args.momentum, weight_decay=args.weight_decay)
   
       best_acc = 0
       for ep in range(args.epochs):
           print('-'*10 + 'epoch {:03d}'.format(ep) + '-'*10)
           train(model, train_set, loss_fn, optimzier)
           acc = test(model, test_set, loss_fn)
           logging.info('current epoch: {}, \t acc: {}%'.format(ep, acc))
           if acc > best_acc:
               best_acc = acc
               ms.save_checkpoint(model, os.path.join(args.save_dir, 'best_checkpoint.ckpt'))
           logging.info("best acc: {}".format(best_acc))
   ```

4. 加载预训练权重后，调用工具中计算参数bit数的接口，统计原始模型的bit数，其中**task = 'q'**，表示计算量化任务的压缩率。

   ```python
       from compression.tools import caculate_bits
           
       cal = caculate_bits(task = 'q')
       cal.caculate_pre_model(model)
   ```

5. 在train_qat_demo.py中导入量化接口，接口说明参考 [MindSpore框架下接口说明](../../docs/MindSpore框架下接口说明.md)

   ```python
       from compression.quantization.qat import QAT
   ```

6. 用户可通过configs自行配置量化器的具体量化参数，如量化类型、量化bit数、量化层类型以及配置ignored_layers，即不量化的层。根据configs配置和选择的qat量化算法Pact，初始化量化器。具体参数说明见 [MindSpore框架下接口说明](../../docs/MindSpore框架下接口说明.md)。

   ```python
       configs = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                  'ignored_layers': ['conv1']}
   
       quantizer = 'Pact'
       qat = QAT(configs, quantizer)
   ```

7. 然后使用量化器，根据用户配置的configs参数，修改原模型，对模型中需要量化的层进行量化算子插入。

   ```python
     model = qat.quantize(model)
   ```

8. **非必要步骤**：ignored_layers参数设置。在量化过程中，模型中有些层可能比较敏感，量化之后会使模型性能下降非常严重，因此压缩工具config_list中设置ignored_layers这一参数，通过跳过这些敏感层，以保持模型量化后的性能。在模型进行量化算子插入后，可以通过量化器ptq获取到已经被量化的层名。若当前配置量化后模型性能下降严重，可以根据打印的结果，调整ignored_layers参数。（测试发现，分类模型中第一个卷积、检测模型中的检测头和分割模型中的分割头等对模型性能影响较大，实际量化过程中可选择不量化）

   ```python
       for layer, cell in qat.cells_to_compress:
           print(layer.name)
   ```

9. 在模型按照设置的epochs训练完成后，即可通过convert接口将量化后的模型数据转化为定点，并插入AscendQuant、AscendDequant等算子。

   ```python
       loss_fn = nn.CrossEntropyLoss()
       lr_decay = nn.CosineDecayLR(args.lr_end, args.lr, args.epochs)
       optimzier = nn.SGD(model.trainable_params(), learning_rate=lr_decay,
                          momentum=args.momentum, weight_decay=args.weight_decay)
   
       best_acc = 0
       for ep in range(args.epochs):
           print('-'*10 + 'epoch {:03d}'.format(ep) + '-'*10)
           train(model, train_set, loss_fn, optimzier)
           acc = test(model, test_set, loss_fn)
           logging.info('current epoch: {}, \t acc: {}%'.format(ep, acc))
           if acc > best_acc:
               best_acc = acc
               ms.save_checkpoint(model, os.path.join(args.save_dir, 'best_checkpoint.ckpt'))
           logging.info("best acc: {}".format(best_acc))
           
   
       qat.convert(model)
   ```

10. 模型数据转换为定点后，统计量化后模型的参数bit数，计算量化后的模型压缩率。

   ```python
       cal.caculate_compress_ratio(model, qat.cells_to_compress)
   ```

11. 使用export接口导出得到量化后可部署的air模型格式。

    ```python
        import numpy as np
        inputs = ms.Tensor(np.ones([32,3,224,224]), ms.float32)
        ms.export(model, inputs, file_name='./resnet18_pact', file_format='AIR')
        print("Export AIR success!")
    ```

12. 启动量化任务，用户可在步骤8中通过file_name设置可部署模型的导出位置，得到一个量化完成的模型

   ```python
   python train_qat_demo.py
   ```



## 模型剪枝

压缩工具提供了基于重要性评估的模型剪枝调优API，用户只需要提供模型实例，即可调用剪枝API完成模型的剪枝。剪枝后的模型提升了一定的性能，减少了模型的大小，提升推理过程中的效率。

### 操作步骤

1. 用户可自行准备模型文件、预训练权重、训练代码和数据集。本样例仍以提供的ResNet18为例说明，预训练权重、数据集下载见 [训练后量化部分操作步骤1](#操作步骤)

2. 与qat量化相似，剪枝也只需在原模型训练文件上添加几行代码。在本样例中，用户可以直接在原ResNet18训练代码上进行修改，也可以复制其中的代码并创建新的训练代码，本样例创建train_pruning_demo.py进行剪枝。

3. 在定义好模型结构之后，导入下载的ResNet18模型预训练权重

   ```python
   def main():
   
       ms.set_context(mode=ms.PYNATIVE_MODE, device_target="Ascend",device_id=0)
   
       args = parse_args()
       args_dict = args.__dict__
   
       # make directory for storing pretrained model and log file
       if not os.path.exists(args.save_dir):
           os.makedirs(args.save_dir)
   
       # logging config
       logging.basicConfig(filename=os.path.join(args.save_dir, 'log.txt'),
                           level=logging.INFO,
                           format='')
   
       # save configs in log file
       config_str = 'configs: \n'
       for k, v in args_dict.items():
           config_str += "{}: {} \t".format(k, v)
       logging.info(config_str + "\n")
   
       train_set = create_dataset('./data/CIFAR10', do_train=True, batch_size=args.batch_size)
       test_set = create_dataset('./data/CIFAR10', do_train=False, batch_size=args.batch_size)
   
       model = ResNet18()
       
       # load pretrained
       param_dict = ms.load_checkpoint("./saved/fp/resnet18_ascend_v190_cifar10_official_cv_acc94.02.ckpt")
       ms.load_param_into_net(model, param_dict)
       
       loss_fn = nn.CrossEntropyLoss()
       lr_decay = nn.CosineDecayLR(args.lr_end, args.lr, args.epochs)
       optimzier = nn.SGD(model.trainable_params(), learning_rate=lr_decay,
                          momentum=args.momentum, weight_decay=args.weight_decay)
   
       best_acc = 0
       for ep in range(args.epochs):
           print('-'*10 + 'epoch {:03d}'.format(ep) + '-'*10)
           train(model, train_set, loss_fn, optimzier)
           acc = test(model, test_set, loss_fn)
           logging.info('current epoch: {}, \t acc: {}%'.format(ep, acc))
           if acc > best_acc:
               best_acc = acc
               ms.save_checkpoint(model, os.path.join(args.save_dir, 'best_checkpoint.ckpt'))
           logging.info("best acc: {}".format(best_acc))
   ```

4. 加载预训练权重后，调用工具中计算参数bit数的接口，统计原始模型参数量，其中**task = 'p'**，表示计算剪枝任务的压缩率。

   ```python
       from compression.tools import caculate_bits
           
       cal = caculate_bits(task = 'p')
       cal.caculate_pre_model(model)
   ```

5. 在train_pruning_demo.py中导入剪枝接口，接口说明参考 [MindSpore框架下接口说明](../../docs/MindSpore框架下接口说明.md)

   ```python
      import compression.pruning.pruner as _pruner
   ```

6. 用户可通过configs自行配置剪枝器参数，如剪枝率、剪枝层类型以及配置ignored_layers，即不剪枝的层。根据configs配置和选择的剪枝算法L1Norm，初始化剪枝器。具体参数说明见 [MindSpore框架下接口说明](../../docs/MindSpore框架下接口说明.md)。

   ```python
        # compress
       configs = {'prune_layers': [{'sparsity': 0.3, 'op_types': ['Conv2d']}],
                  'ignored_layers': ['conv1', 'linear']}
   
       input_shape = (args.batch_size, 3, 224, 224)
       pruner = _pruner.NormFilterPruner(configs, p=1, input_shape=input_shape, dep_mode=True)
   ```

7. 然后使用剪枝器，根据用户配置的configs参数，修改原模型，对模型中需要剪枝的层进行算子插入，同时建立模型各个层之间的依赖。然后基于算法的重要性评估准则以及层之间的依赖关系，确定并删除掉冗余的通道，实现剪枝加速。

   ```python
       model = pruner.prune(model)
       pruner.convert(model)    
   ```

8. 模型剪枝完成后，统计剪枝后模型的参数量，计算量化后的模型压缩率。

   ```python
       cal.caculate_compress_ratio(model)
   ```

9. 按照全精度模型的训练设置进行剪枝后模型的微调训练

   ```python
       loss_fn = nn.CrossEntropyLoss()
       lr_decay = nn.CosineDecayLR(args.lr_end, args.lr, args.epochs)
       optimzier = nn.SGD(model.trainable_params(), learning_rate=lr_decay,
                          momentum=args.momentum, weight_decay=args.weight_decay)
   
       best_acc = 0
       for ep in range(args.epochs):
           print('-'*10 + 'epoch {:03d}'.format(ep) + '-'*10)
           train(model, train_set, loss_fn, optimzier)
           acc = test(model, test_set, loss_fn)
           logging.info('current epoch: {}, \t acc: {}%'.format(ep, acc))
           if acc > best_acc:
               best_acc = acc
               ms.save_checkpoint(model, os.path.join(args.save_dir, 'best_checkpoint.ckpt'))
           logging.info("best acc: {}".format(best_acc))
   ```

10. 使用export接口导出得到剪枝后的air模型格式。

   ```python
       import numpy as np
       inputs = ms.Tensor(np.ones([32,3,224,224]), ms.float32)
       ms.export(model, inputs, file_name='./resnet18_l1', file_format='AIR')
       print("Export AIR success!")
   ```

11. 启动剪枝任务，用户可在步骤8中通过file_name设置可部署模型的导出位置。

    ```python
    python train_pruning_demo.py
    ```



## 剪枝+量化

在前面剪枝、量化的基础上，压缩工具同样支持剪枝+量化联合优化进行模型压缩，用户只需要提供模型实例，即可调用剪枝、量化相关API完成。

### 操作步骤

1. 用户可自行准备模型文件、预训练权重、训练代码和数据集。本样例仍以提供的ResNet18为例说明。
2. 首先进行模型模型剪枝，剪枝部分代码参考[模型剪枝](#模型剪枝)（剪枝部分剪枝率可调小一点，以保证剪枝后模型ptq量化效果）

3. 模型剪枝训练完成后，可加载剪枝后的模型，同时计算原始模型参数bit数。

```python
    model = ResNet18()
    
    # load pretrained
    param_dict = ms.load_checkpoint("./saved/fp/resnet18_ascend_v190_cifar10_official_cv_acc94.02.ckpt")
    ms.load_param_into_net(model, param_dict)
    
    from compression.tools import caculate_bits
        
    cal = caculate_bits('q')
    cal.caculate_pre_model(model)
    
    import compression.pruning.pruner as _pruner
    
     # compress
    configs = {'prune_layers': [{'sparsity': 0.3, 'op_types': ['Conv2d']}],
               'ignored_layers': ['conv1', 'linear']}

    input_shape = (args.batch_size, 3, 224, 224)
    pruner = _pruner.NormFilterPruner(configs, p=2, input_shape=input_shape, dep_mode=True)
    
    model = pruner.prune(model)
    pruner.convert(model)
    
    
    param_dict = ms.load_checkpoint("./saved/pruning/ResNet18-L2/best_checkpoint.ckpt")
    ms.load_param_into_net(model, param_dict)
```

4. 导入剪枝模型后，ptq量化部分即可按照[训练后量化](#训练后量化)部分内容操作，进行量化器配置、量化算法选择、模型封装、量化算子插入、模型校准、模型加速等。

   ```python
       from compression.quantization.ptq import PTQ
       
       # compress
       configs = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                  'ignored_layers': ['conv1']}
                  
       quantizer = 'MinMax'
       ptq = PTQ(configs, quantizer)
       
       ptq.wrap(model)
       
       def forward(image, label):
         model(image)
       ptq.calibrate(model, test_set, 1000, forward)
   
       ptq.convert(model)
   ```

5. 计算剪枝+量化联合优化后的模型压缩率。

   ```
       cal.caculate_compress_ratio(model)
   ```
   
6. 最终导出得到剪枝+量化联合优化后的air模型。

   ```python
       import numpy as np
       inputs = ms.Tensor(np.ones([32,3,224,224]), ms.float32)
       file_name = os.path.join(args.save_dir, 'resnet18_l2_minmax')
       ms.export(model, inputs, file_name=file_name, file_format='AIR')
       print("Export AIR success!")
   ```

   

## 模型转换与推理部署

通过工具得到压缩后可部署的模型之后，部署到昇腾910芯片上需要使用CANN的ATC工具将模型转换为om离线模型，具体可见 [昇腾官网ATC工具快速使用](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/700alpha003/infacldevg/atctool/atlasatc_16_0003.html)。获取到om模型后，需要使用昇腾官方提供的ACL库编写代码进行离线推理。

### 示例

1. mindspore框架下，以[训练后量化](#训练后量化)导出的air格式可部署模型为例，使用Ascend910B4芯片，转换为om离线模型，ATC转换命令如下，转换成功即可在当前目录下获取到resnet18_minmax.om模型

   ```
   atc --model=resnet18_minmax.air --framework=1 --output=resnet18_minmax --soc_version=Ascend910B4
   ```

2. 获取到om离线模型后，用户需参考昇腾官方提供的[推理教学案例](https://gitee.com/ascend/samples/tree/master/python/level2_simple_inference)，利用ACL库进行资源调用和释放、模型加载、执行等操作，并根据不同任务，撰写性能指标计算代码。

