# **OpenGADL-ModelSlim**

## 简介

- **OpenGADL-ModelSlim**是一个加速、压缩、适配昇腾芯片为目的的压缩工具。**支持Mindspore、Pytorch、PaddlePaddle**三种深度学习框架。**支持分类、检测、分割、NLP四大类任务**，同时已验证**支持包括但不限于ResNet18、ResNet50、VGG16、FCN、YOLOv3、Bert等多达10余种模型**。支持各类模型压缩技术，**包括模型剪枝、训练后量化、量化感知训练、剪枝+量化等功能**。用户可以根据需求调用不同框架下的Python API接口，对模型进行压缩，**并支持导出不同格式模型**，在昇腾AI处理器上部署运行。

- **整体运行流程为**：

  ![图1 模型压缩工具流程图](./picture/70工具框架图.png)

- **压缩工具针对不同框架，提供了以下模型压缩方案:**

  训练后量化（Mindspore、Pytorch）、量化感知训练（Mindspore、Pytorch）、模型剪枝（Mindspore、Pytorch、PaddlePaddle）

  

  **训练后量化**

  PTQ（Post-Training Quantization）即训练后量化，训练后量化会量化预训练的浮点模型和使用部分训练数据来校准模型。包含Data-Free和Label-Free算法，压缩工具目前支持Label-Free算法，使用部分校准数据集的PTQ量化场景，可将Float浮点模型转换为定点INT8模型，达到模型压缩、减少计算量、缩短推理时延的目的。

  **量化感知训练**

  QAT（Quantization Aware Training ）即量化感知训练，是在模型中插入伪量化模块（quantizer）模拟量化模型在推理过程中进行的舍入（rounding）和钳位（clamping）操作，从而在训练过程中提高模型对量化效应的适应能力，获得更高的量化模型精度 。在这个过程中，所有计算（包括模型正反向传播计算和伪量化节点计算）都是以浮点计算实现的，在训练完成后才量化为真正的INT8模型。

  **模型剪枝**

  模型剪枝（Model Pruning）是一种用于减小深度学习模型规模、提高模型效率的技术。其基本思想是通过去除神经网络中的冗余参数、连接或层，从而减小模型的复杂度，加速推理速度，降低计算成本。

  

- **具体支持算法为**:

  |     框架     |                           模型剪枝                           |   量化感知训练    |   训练后量化    |
  | :----------: | :----------------------------------------------------------: | :---------------: | :-------------: |
  |  Mindspore   | NormFilterPruner、FPGMFilterPruner、APoZChannelPruner、SlimChannelPruner | PACT、DoreFa、LSQ | MinMax、MoveAvg、AdaRound |
  |   Pytorch    | L1Norm + MagnitudePruner、L2Norm + MagnitudePruner、GroupNorm + GrowingRegPruner | PACT、DoreFa、LSQ | MinMax、MoveAvg |
  | PaddlePaddle |            L1NormPruner、L2NormPruner、FPGMPruner            |         /         |        /        |

- **测试结果**：

  **Mindspore**框架下部分测试测试结果（**Ascend910B4**）

  |      **任务/数据集/模型**       | 性能指标 |   **算法**    |    性能变化    | **参数bit数压缩率** |
  | :-----------------------------: | :------: | :-----------: | :------------: | :-----------------: |
  |      分类/CIFAR10/ResNet18      |   acc    |     Pact      | 94.02%->93.60% |       74.77%        |
  |      分类/CIFAR10/ResNet18      |   acc    | L1Norm+MinMax | 94.02%->93.56% |       87.37%        |
  |   检测/coco2017/SSD300(vgg16)   |   mAP    |    MinMax     | 23.39%->23.05% |       45.37%        |
  | 分割/PASCAL VOC 2017+ SBD/Fcn8s |   mIou   |    MoveAvg    | 63.90%->63.25% |       74.84%        |
  
  **Pytorch**框架下部分测试测试结果（**Ascend910B4**）
  
  |       **任务/数据集/模型**         |  性能指标  |   **算法**    |    性能变化    | **参数bit数压缩率** |
  | :---------------------------------: | :--------: | :-----------: | :------------: | :-----------------: |
  |      分类/Cifar10/Resnet18          |    acc     |    L1Norm     | 88.44%->88.75% |       74.56%        |
  |          分割/Carvana/Unet          | Dice score |    L1Norm     | 96.83%->97.82% |       52.96%        |
  |          分割/Carvana/Unet          | Dice score | L1Norm+MinMax | 96.83%->96.96% |       73.89%        |
  | 检测/Pascal voc07+12/SSD300 (vgg16) |    mAP     | L1Norm+MinMax |  41.8%->45.6%  |       62.38%        |
  
  **PaddlePaddle**框架下部分测试测试结果（**Ascend910B4**）
  
  |      **任务/数据集/模型**      | 性能指标 | **算法** |    性能变化    | **参数bit数压缩率** |
  | :----------------------------: | :------: | :------: | :------------: | :-----------------: |
  |     分类/CIFAR10/ResNet18      |   acc    |  L1Norm  | 93.31%->93.23% |       47.50%        |
  |     分类/CIFAR10/ResNet18      |   acc    |  L2Norm  | 93.31%->93.17% |        47.5%        |
  | 检测/ICDAR2015/DBNet(resnet18) |  hmean   |  L1Norm  | 79.15%->78.82% |       58.71%        |
  | 检测/ICDAR2015/DBNet(resnet18) |  hmean   |   FPGM   | 79.15%->78.67% |       58.71%        |

## 环境准备

- **硬件**
  - 训练环境：使用Ascend910、GPU或CPU处理器
  - 推理部署：使用Ascend910处理器
- **框架**
  - MindSpore>=2.0.0、Pytorch>=2.0.1、PaddlePaddle==2.4.2

## 快速使用

具体使用见 [demo](./demo/README.md)

## API文档

见 [Mindspore框架接口说明](./docs/MindSpore框架下接口说明.md)、[Pytorch框架接口说明](./docs/Pytorch框架下接口说明.md)、[PaddlePaddle框架接口说明](./docs/PaddlePaddle框架下接口说明.md)

