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

​	需要导入**70tools**压缩工具中**Pytorch**框架下的**compression**库。

## 训练后量化

训练后量化过程中，用户需自行提供训练好的权重文件和一小批验证集用来矫正量化因子，调用API接口完成模型的调优过程。模型量化期间，用户可手动配置参数，并使用部分数据完成对模型的校准，获取一个量化后的模型。

### 操作步骤

1. 用户可自行准备预训练模型和数据集。本样例以ResNet18为例，提供完整的ResNet18全精度模型训练代码train_fp.py和模型结构定义代码（./models/cifar10/resnet.py），使用[CIFAR10数据集](http://www.cs.toronto.edu/~kriz/cifar.html)，用户需自行下载并放在./data/CIFAR10文件夹下。

2. 新建模型量化代码train_ptq_demo.py，将train_fp.py内容复制到该文件中，删除main函数中定义损失，定义优化器，训练模型相关的代码，保留如下初始化模型和数据加载以及预处理的代码。

   ```python
   def main():
   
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
   
       os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
       device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   
       # train/test datasets
       if args.dataset == 'CIFAR-10':
           transform_train = transforms.Compose([
               transforms.RandomCrop(32, padding=4),
               transforms.RandomHorizontalFlip(),
               transforms.ToTensor(),
               transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
           ])
           transform_test = transforms.Compose([
               transforms.ToTensor(),
               transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
           ])
   
           train_loader = torch.utils.data.DataLoader(dataset=datasets.CIFAR10(root='./data/CIFAR10',
                                                                               train=True,
                                                                               transform=transform_train,
                                                                               download=True),
                                                      batch_size=args.batch_size,
                                                      shuffle=True)
   
           test_loader = torch.utils.data.DataLoader(dataset=datasets.CIFAR10(root='./data/CIFAR10',
                                                                              train=False,
                                                                              transform=transform_test),
                                                     batch_size=100,
                                                     shuffle=False)
   
   
       # define model
       model = resnet.ResNet18()
       model.to(device)
   
   
   ```

3. 在模型定义之后，导入下载的ResNet18模型预训练权重。

   ```python
       # load pretrained
       print(model.load_state_dict(torch.load('./saved/fp/resnet18/best_checkpoint.pth')['model']))
   ```

4. 加载预训练权重后，导入工具中统计bit数的接口，计算原始模型bit数。

   ```python
       from compression.tools import cpt_bitNum
       ori_bitNum, ori_checkname = cpt_bitNum(model)
   ```

5. 在train_ptq_demo.py中导入量化接口，接口说明参考 [Pytorch框架下接口说明](../../docs/Pytorch框架下接口说明.md)。

   ```python
       from compression.quantization.ptq import PTQ
   ```

6. 用户可通过configs自行配置量化器的具体量化参数，如量化类型、量化bit数、量化层类型以及配置ignored_layers，即不量化的层。根据configs配置和选择的量化算法MinMaxPTQuantizer，初始化量化器。具体参数说明见 [Pytorch框架下接口说明](../../docs/Pytorch框架下接口说明.md)。

   ```python
       # compress
       config_list = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits':8,
                                        'op_types': ['Conv2d']}],
                      'ignored_layers': ['conv1', 'linear']}
   
       quantizer = 'MinMaxPTQuantizer'
       ptq = PTQ(config_list, quantizer)
   ```

7. 然后使用量化器，根据用户配置的configs参数，修改原模型，对模型中需要量化的层进行量化算子插入。

   ```python
       model = ptq.prepare(model)
   ```

8. **非必要步骤**：ignored_layers参数设置。在量化过程中，模型中有些层可能比较敏感，量化之后会使模型性能下降非常严重，因此压缩工具config_list中设置ignored_layers这一参数，通过跳过这些敏感层，以保持模型量化后的性能。在模型进行量化算子插入后，可以通过量化器ptq获取到已经被量化的层名。若当前配置量化后模型性能下降严重，可以根据打印的结果，调整ignored_layers参数。（测试发现，分类模型中第一个卷积，检测模型中的检测头和分割模型中的分割头等对模型性能影响较大，实际量化过程中可选择不量化）

   ```python
       for key, _ in ptq.modules_to_compress.items():
           print(key)
   ```

9. 使用测试集test_loader进行模型的校准。在校准过程中，模型会使用部分数据，并使用校准数据集进行量化参数的计算。

   ```python
       model = ptq.calibrate(model, test_loader)
   ```

10. 量化后模型校准完成后，统计量化后模型bit数，计算模型量化前后的压缩率。

   ```python
       quan_bitNum, quan_checkname = cpt_bitNum(model)
   
       print("the number of bits of original model: {} quantized model: {}, decline percentage {}%".format(ori_bitNum, quan_bitNum, (1 - quan_bitNum/ori_bitNum)* 100))
   ```

11. 量化后的模型数据实际仍为浮点数，需通过ptq.export接口将量化后的模型数据转化为定点，并插入AscendQuant、AscendDequant等算子，最后导出得到可部署的onnx模型。

    ```python
        # export
        rand_input = torch.randn(64, 3, 32, 32).to(device)
        ptq.export(model, rand_input, os.path.join(args.save_dir, 'resnet18_minmax.onnx'), input_names=['input'],
                   output_names=['output'])
    ```

12. 启动训练后量化任务，即可得到一个量化完成的模型

   ```
   python train_ptq_demo.py
   ```

  

## 量化感知训练

QAT（Quantization-Aware Training）即量化感知训练，量化感知训练会重新训练量化模型，从而减小模型大小，并且加快推理过程。量化后的模型保存为.onnx文件，量化过程中，需要用户自行提供模型与数据集，调用API接口完成模型的量化调优。

### 操作步骤

1. 用户可自行准备模型文件、预训练权重、训练代码和数据集。本样例仍以提供的ResNet18为例说明，预训练权重、数据集下载见 [训练后量化部分操作步骤1](#操作步骤)

2. qat量化只需在原模型训练文件上添加几行代码。在本样例中，用户可以直接在原ResNet18训练代码上进行修改，也可以复制其中的代码并创建新的训练代码，本样例创建train_qat_demo.py进行qat量化。

3. 在定义好模型结构之后，导入下载的ResNet18模型预训练权重

   ```python
   def main():
   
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
   
       os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
       device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   
       # train/test datasets
       if args.dataset == 'CIFAR-10':
           transform_train = transforms.Compose([
               transforms.RandomCrop(32, padding=4),
               transforms.RandomHorizontalFlip(),
               transforms.ToTensor(),
               transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
           ])
           transform_test = transforms.Compose([
               transforms.ToTensor(),
               transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
           ])
   
           train_loader = torch.utils.data.DataLoader(dataset=datasets.CIFAR10(root='./data/CIFAR10',
                                                                               train=True,
                                                                               transform=transform_train,
                                                                               download=True),
                                                      batch_size=args.batch_size,
                                                      shuffle=True)
   
           test_loader = torch.utils.data.DataLoader(dataset=datasets.CIFAR10(root='./data/CIFAR10',
                                                                              train=False,
                                                                              transform=transform_test),
                                                     batch_size=100,
                                                     shuffle=False)
   
   
       # define model
       model = resnet.ResNet18()
       model.to(device)
   
       # load pretrained
       print(model.load_state_dict(torch.load('./saved/fp/resnet18/best_checkpoint.pth')['model']))
   
   
       # define loss
       loss = nn.CrossEntropyLoss()
   
       # define optimizer
       if args.optimizer == "SGD":
           optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                       weight_decay=args.weight_decay)
   
       # define lr_scheduler
       if args.lr_decay == "Cosine":
           lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0)
   
       best_acc = 0
       for ep in range(args.epochs):
           print('Current epochs: {:03d}'.format(ep))
           print('Traing process: ')
           train(model, device, optimizer, loss, train_loader)
   
           lr_scheduler.step()
   
           print('Test result:')
           test_loss, acc = test(model, device, loss, test_loader)
           print('loss: {}, \t acc: {}%'.format(test_loss, acc))
           logging.info('current epoch: {}, \t loss: {}, \t acc: {}%'.format(ep, test_loss, acc))
   
           if acc > best_acc:
               best_acc = acc
               torch.save({
                   "epoch": ep,
                   "model": model.state_dict(),
               }, os.path.join(args.save_dir, 'best_checkpoint.pth'))
   
           print("best acc: {}".format(best_acc))
           logging.info("best acc: {}".format(best_acc))
   ```

4. 加载预训练权重后，导入工具中统计bit数的接口，计算原始模型bit数。

   ```
       from compression.tools import cpt_bitNum
       ori_bitNum, ori_checkname = cpt_bitNum(model)
   ```

5. 预训练权重加载后，在train_qat_demo.py中导入量化接口，接口说明参考 [Pytorch框架下接口说明](../../docs/Pytorch框架下接口说明.md)。

   ```python
       from compression.quantization.qat import QAT
   ```

6. 用户可通过configs自行配置量化器的具体量化参数，如量化类型、量化bit数、量化层类型以及配置ignored_layers，即不量化的层。根据configs配置和选择的qat量化算法PactQuantizer，初始化量化器。具体参数说明见 [Pytorch框架下接口说明](../../docs/Pytorch框架下接口说明.md)。

   ```python
       # compress
       config_list = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                      'ignored_layers': ['conv1', 'linear']}
   
       quantizer = 'PactQuantizer'
       qat = QAT(config_list, quantizer)
   ```

7. 然后使用量化器，根据用户配置的configs参数，修改原模型，对模型中需要量化的层进行量化算子插入。

   ```python
       model = qat.prepare(model)
   ```

8. **非必要步骤**：ignored_layers参数设置。在量化过程中，模型中有些层可能比较敏感，量化之后会使模型性能下降非常严重，因此压缩工具config_list中设置ignored_layers这一参数，通过跳过这些敏感层，以保持模型量化后的性能。在模型进行量化算子插入后，可以通过量化器ptq获取到已经被量化的层名。若当前配置量化后模型性能下降严重，可以根据打印的结果，调整ignored_layers参数。（测试发现，分类模型中第一个卷积、检测模型中的检测头和分割模型中的分割头等对模型性能影响较大，实际量化过程中可选择不量化）

   ```python
       for key, _ in qat.modules_to_compress.items():
           print(key)
   ```

9. 在模型按照设置的epochs训练完成后，即可通过export接口将量化后的模型数据转化为定点，并插入AscendQuant、AscendDequant等算子，同时导出得到量化后可部署的onnx模型。

   ```python
       # export
       rand_input = torch.randn(64, 3, 32, 32)
       qat.export(model, rand_input, os.path.join(args.save_dir, 'resnet18_pact.onnx'), input_names=['input'],
                  output_names=['output'])
   
   ```

10. 模型量化训练完成后，计算量化前后模型压缩率。

   ```python
       quan_bitNum, quan_checkname = cpt_bitNum(model)
   
       print("the number of bits of original model: {} quantized model: {}, decline percentage {}%".format(ori_bitNum, quan_bitNum, (1 - quan_bitNum/ori_bitNum)* 100))
   ```

11. 启动量化任务，即得到一个量化完成的模型。

    ```python
    python train_qat_demo.py
    ```



## 模型剪枝

压缩工具提供了基于重要性评估的模型剪枝调优API，用户只需要提供模型实例，即可调用剪枝API完成模型的剪枝。剪枝后的模型提升了一定的性能，减少了模型的大小，提升推理过程中的效率。

### 操作步骤

1. 用户可自行准备模型文件、预训练权重、训练代码和数据集。本样例仍以提供的ResNet18为例说明。

2. pytorch下剪枝分为两步，第一步对原始模型进行剪枝，第二步加载剪枝后的模型进行微调训练。在本样例中，用户可以直接在原ResNet18训练代码上进行修改，也可以复制其中的代码并创建新的训练代码，本样例创建prune_1.py、finetune_2.py进行剪枝。

3. prune_1.py代码中，在定义好模型结构之后，导入下载的ResNet18模型预训练权重

   ```python
   import os
   import sys
   cur_path = os.path.abspath(os.path.dirname(__file__))
   root_path = os.path.split(os.path.split(os.path.split(cur_path)[0])[0])[0]
   sys.path.append(root_path)
   import torch
   import torchvision
   import torch.nn as nn
   import torchvision.transforms as transforms
   
   # device
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   
   # origin model
   state = torch.load('checkpoint/original_model.pth')
   BatchNorm2d = nn.BatchNorm2d
   net_ori = torchvision.models.resnet18(norm_layer=BatchNorm2d, num_classes=10)
   net_ori = torch.nn.DataParallel(net_ori).to(device)import os
   import sys
   cur_path = os.path.abspath(os.path.dirname(__file__))
   root_path = os.path.split(os.path.split(os.path.split(cur_path)[0])[0])[0]
   sys.path.append(root_path)
   import torch
   import torchvision
   import torch.nn as nn
   import torchvision.transforms as transforms
   
   # device
   device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
   
   # origin model
   state = torch.load('checkpoint/original_model.pth')
   BatchNorm2d = nn.BatchNorm2d
   net_ori = torchvision.models.resnet18(norm_layer=BatchNorm2d, num_classes=10)
   net_ori = torch.nn.DataParallel(net_ori).to(device)
   net_ori.load_state_dict(state['net'])
   ```
   
4. 预训练权重加载后，导入剪枝接口，并计算剪枝前模型参数量，接口说明参考 [Pytorch框架下接口说明](../../docs/Pytorch框架下接口说明.md)。

   ```python
   from compression import prune
   
   example_inputs = torch.randn(1, 3, 224, 224).to(device)
   ori_ops, ori_params = prune.utils.count_ops_and_params(net_ori, example_inputs)
   net_ori.load_state_dict(state['net'])
   ```

5. 用户可通过configs自行配置剪枝器参数，如剪枝率、剪枝层类型以及ignored_layers，即不剪枝的层。

   ```python
   imp = prune.importance.MagnitudeImportance(p=1)
   example_inputs = torch.randn(1, 3, 224, 224).to(device)
   ignored_layers = [net_ori.module.fc]
   pruner = prune.pruner.MagnitudePruner(
           net_ori.module,
           example_inputs=example_inputs,
           importance=imp,
           iterative_steps=50,
           ch_sparsity=0.8,
           global_pruning=True,
           round_to=None,
           unwrapped_parameters=None,
           ignored_layers=ignored_layers,
           channel_groups={},
       )
   ```

6. 然后使用剪枝器，根据用户设定的剪枝率，进行progressive_pruning，使得模型达到真正剪枝率要求。

   ```python
   def progressive_pruning(pruner, model, example_inputs, speed_up=2., prune_ratio=0.5, flag='param'):
       model.eval()
       base_ops, base_params = prune.utils.count_ops_and_params(model, example_inputs=example_inputs)
       current_speed_up = 1.0
       current_prune_ratio = 0.0
       if flag == 'param':
           while current_prune_ratio < prune_ratio:
               pruner.step(interactive=False)
               pruned_ops, pruned_params = prune.utils.count_ops_and_params(model, example_inputs=example_inputs)
               current_prune_ratio = 1 - pruned_params / base_params 
               if pruner.current_step == pruner.iterative_steps:
                   break
       elif flag == 'ops':
           while current_speed_up < speed_up:
               pruner.step(interactive=False)
               pruned_ops, _ = prune.utils.count_ops_and_params(model, example_inputs=example_inputs)
               current_speed_up = float(base_ops) / pruned_ops
               if pruner.current_step == pruner.iterative_steps:
                   break
       output = current_prune_ratio if flag=='param' else current_speed_up
       return output
   
   # prune start
   print('test performance before prune')
   test(net_ori)
   print('prune start')
   out = progressive_pruning(pruner=pruner, model=net_ori, example_inputs=example_inputs, prune_ratio=0.8, flag='param')
   ```
   
7. 加载剪枝后的模型，计算其参数量，获取到剪枝前后的模型压缩率。

   ```python
   torch.save(net_save, 'checkpoint/model_prune_wo_finetune.pth')
   net_pru = torch.load('checkpoint/model_prune_wo_finetune.pth').to(device)
   pru_ops, pru_params = prune.utils.count_ops_and_params(net_pru, example_inputs)
   print('origin params {} prune params {} compression_ratio {}%'.format(ori_params, pru_params, (1 - pru_params/ori_params) * 100))
   ```
   
8. 按照全精度模型的训练设置进行剪枝后模型的微调训练

   ```python
   '''Train CIFAR10 with PyTorch.'''
   import torch
   import torch.nn as nn
   import torch.optim as optim
   import torch.nn.functional as F
   import torch.backends.cudnn as cudnn
   
   import torchvision
   import torchvision.transforms as transforms
   
   import os
   import argparse
   
   from models import *
   from utils import progress_bar
   
   
   parser = argparse.ArgumentParser(description='PyTorch CIFAR10 Training')
   parser.add_argument('--lr', default=0.1, type=float, help='learning rate')
   parser.add_argument('--resume', '-r', action='store_true',
                       help='resume from checkpoint')
   args = parser.parse_args()
   
   device = 'cuda' if torch.cuda.is_available() else 'cpu'
   best_acc = 0  # best test accuracy
   start_epoch = 0  # start from epoch 0 or last checkpoint epoch
   
   # Data
   print('==> Preparing data..')
   data_root = './data/CIFAR10'
   transform_train = transforms.Compose([
       transforms.RandomCrop(32, padding=4),
       transforms.RandomHorizontalFlip(),
       transforms.ToTensor(),
       transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
   ])
   
   transform_test = transforms.Compose([
       transforms.ToTensor(),
       transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
   ])
   
   trainset = torchvision.datasets.CIFAR10(
       root=data_root, train=True, download=True, transform=transform_train)
   trainloader = torch.utils.data.DataLoader(
       trainset, batch_size=128, shuffle=True, num_workers=2)
   
   testset = torchvision.datasets.CIFAR10(
       root=data_root, train=False, download=True, transform=transform_test)
   testloader = torch.utils.data.DataLoader(
       testset, batch_size=100, shuffle=False, num_workers=2)
   
   classes = ('plane', 'car', 'bird', 'cat', 'deer',
              'dog', 'frog', 'horse', 'ship', 'truck')
   
   # Model
   print('==> Building model..')
   
   net = torch.load('checkpoint/model_prune_wo_finetune.pth')
   net = net.to(device)
   if device == 'cuda':
       # net = torch.nn.DataParallel(net)
       cudnn.benchmark = True
   
   if args.resume:
       # Load checkpoint.
       print('==> Resuming from checkpoint..')
       assert os.path.isdir('checkpoint'), 'Error: no checkpoint directory found!'
       checkpoint = torch.load('checkpoint/model_pruned_finetuned.pth')
       net.load_state_dict(checkpoint['net'])
       best_acc = checkpoint['acc']
       start_epoch = checkpoint['epoch']
   
   criterion = nn.CrossEntropyLoss()
   optimizer = optim.SGD(net.parameters(), lr=args.lr,
                         momentum=0.9, weight_decay=5e-4)
   scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
   
   
   # Training
   def train(epoch):
       print('\nEpoch: %d' % epoch)
       net.train()
       train_loss = 0
       correct = 0
       total = 0
       for batch_idx, (inputs, targets) in enumerate(trainloader):
           inputs, targets = inputs.to(device), targets.to(device)
           optimizer.zero_grad()
           outputs = net(inputs)
           loss = criterion(outputs, targets)
           loss.backward()
           optimizer.step()
   
           train_loss += loss.item()
           _, predicted = outputs.max(1)
           total += targets.size(0)
           correct += predicted.eq(targets).sum().item()
   
           progress_bar(batch_idx, len(trainloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                        % (train_loss/(batch_idx+1), 100.*correct/total, correct, total))
   
   
   def test(epoch):
       global best_acc
       net.eval()
       test_loss = 0
       correct = 0
       total = 0
       with torch.no_grad():
           for batch_idx, (inputs, targets) in enumerate(testloader):
               inputs, targets = inputs.to(device), targets.to(device)
               outputs = net(inputs)
               loss = criterion(outputs, targets)
   
               test_loss += loss.item()
               _, predicted = outputs.max(1)
               total += targets.size(0)
               correct += predicted.eq(targets).sum().item()
   
               progress_bar(batch_idx, len(testloader), 'Loss: %.3f | Acc: %.3f%% (%d/%d)'
                            % (test_loss/(batch_idx+1), 100.*correct/total, correct, total))
   
       # Save checkpoint.
       acc = 100.*correct/total
       if acc > best_acc:
           print('Saving..')
           if not os.path.isdir('checkpoint'):
               os.mkdir('checkpoint')
           if hasattr(net, 'module'):
               net_save = net.module
           else:
               net_save = net
           torch.save(net_save, 'checkpoint/model_pruned_finetuned.pth')
           best_acc = acc
   
   
   for epoch in range(start_epoch, start_epoch+200):
       train(epoch)
       test(epoch)
       scheduler.step()
   
   ```

9. 最后创建to_onnx.py文件导出得到剪枝后的onnx模型格式。

   ```python
   import torch
   import os
   
   config_dict = {'save_dir': 'onnx', 
                  'model_name': 'model_pruned_finetune',
                  'pth': 'checkpoint/model_pruned_finetune.pth'}
   
   torch.cuda.set_device('cuda:0')
   inputs = torch.randn([100, 3, 32, 32]).cuda()
   model = torch.load(config_dict['pth']).to(torch.device('cuda'))
   onnx_file_path = os.path.join(config_dict['save_dir'], '{}.onnx'.format(config_dict['model_name']))
   torch.onnx.export(model, inputs, onnx_file_path, verbose=False, opset_version=11,
                       do_constant_folding=True,
                       input_names=['input'] # the model's input names
                   )
   ```




## 模型转换与推理部署

通过工具得到压缩后可部署的模型之后，部署到昇腾910芯片上需要使用CANN的ATC工具将模型转换为om离线模型，具体可见 [昇腾官网ATC工具快速使用](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/700alpha003/infacldevg/atctool/atlasatc_16_0003.html)。获取到om模型后，需要使用昇腾官方提供的ACL库编写代码进行离线推理。

### 示例

1. pytorch框架下，以[训练后量化](#训练后量化)导出的onnx格式可部署模型为例，使用Ascend910B4芯片，转换为om离线模型，ATC转换命令如下，转换成功即可在当前目录下获取到resnet18_minmax.om模型

   ```
   atc --model=resnet18_minmax.onnx --framework=5 --output=resnet18_minmax --soc_version=Ascend910B4
   ```

2. 获取到om离线模型后，用户需参考昇腾官方提供的[推理教学案例](https://gitee.com/ascend/samples/tree/master/python/level2_simple_inference)，利用ACL库进行资源调用和释放、模型加载、执行等操作，并根据不同任务，撰写性能指标计算代码。

