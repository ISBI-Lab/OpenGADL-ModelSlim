- [使用示例](#使用示例)
  - [剪枝](#剪枝)
    - [操作步骤](#操作步骤)
  - [模型转换与推理部署](#模型转换与推理部署)

# 使用示例

注：

1. **PaddlePaddle**框架下压缩工具只支持使用**剪枝算法**进行压缩。
2. **PaddlePaddle**框架下压缩工具只支持使用**动态图模式**。
3. 需要导入**70tools**压缩工具中**PaddlePaddle**框架下的**compression**库。

## 剪枝

### 操作步骤

1. 用户可自行准备模型文件、预训练权重、训练代码和数据集。本样例以提供的ResNet18为例说明

2. 剪枝枝只需在原模型训练文件上添加几行代码。在本样例中，用户可以直接在原ResNet18训练代码上进行修改，也可以复制其中的代码并创建新的训练代码，本样例创建train_pruning_demo.py进行剪枝。

3. 在定义好模型结构之后，通过paddle.summary接口，统计剪枝前模型的参数量，同时导入下载的ResNet18模型预训练权重

   ```python
   def main():
       net = models.resnet18(pretrained=False,num_classes=10)
       epoch_num = 100
       batch_size = 32
       learning_rate = 0.001
       paddle.summary(net, (1, 3, 224,224))
   
    
       train_dataset = ImageNetDataset(
           mode='train',
           crop_size=224,
           resize_size=256)
   
       train_loader = DataLoader(
           train_dataset,
           batch_size=batch_size,
           num_workers=0)
   
       val_reader = ImageNetDataset(
           mode='val',
           crop_size=224,
           resize_size=256)
       valid_loader = DataLoader(
           val_reader,
           batch_size=1,
           shuffle=False,
           drop_last=False,
           num_workers=0)
       
   
       opt = paddle.optimizer.Adam(learning_rate=learning_rate,
                                   parameters=net.parameters())
   
   
   
       # 载入模型参数、优化器参数和最后一个epoch保存的检查点
       layer_state_dict = paddle.load("./fp_d/model.pdparams")
   
       # 将load后的参数与模型关联起来
       net.set_state_dict(layer_state_dict)
   
       train(net, opt, train_loader, valid_loader, epoch_num)
   ```

4. 预训练权重加载后，在train_pruning_demo.py中导入剪枝接口，接口说明参考 [PaddlePaddle框架下接口说明](../../docs/PaddlePaddle框架下接口说明.md)

   ```python
   from compression.slim.dygraph import L1NormFilterPruner,L2NormFilterPruner,FPGMFilterPruner
   ```

5. 通过传递模型、用于前向的模型随机输入的形状以及优化器，初始化用户选择的剪枝器。

   ```python
       pruner = L1NormFilterPruner(net, [1, 3, 224,224], opt=opt)
   ```

6. 使用剪枝器，通过重要性评估函数，对模型的每一层进行重要性评估分析，并将结果保存到sen.pickle文件中

   ```python
       def eval_fn():
           result = test(net, valid_loader)
           return result
   
       pruner.sensitive(eval_func=eval_fn, sen_file="./sen.pickle")
   ```

7. 然后使用剪枝器，基于用户给定的剪枝率以及设置的需要跳过的层名，确定并删除掉冗余的通道，对模型进行剪枝。

   ```
       pruner.sensitive_prune(0.4, skip_vars=["conv2d_0.w_0"])
   ```

8. 通过paddle.summary接口，统计剪枝后模型的参数量，得到剪枝前后的压缩率

   ```python
       paddle.summary(net, (1, 3, 224,224))
   ```

9. 按照全精度模型的训练设置进行剪枝后模型的微调训练

   ```python
       train(net, opt, train_loader, valid_loader, epoch_num)
   ```

10. 使用paddle.jit接口导出得到剪枝后的可用于推理的静态图模型。

   ```python
       # save inferece model
       model = paddle.jit.to_static(
           net,
           input_spec=[paddle.static.InputSpec(shape=[None, 3, 224,224], dtype="float32")],
       )
       paddle.jit.save(model, "./fp_fpgm/model")
   ```

11. 启动剪枝任务，用户可在步骤8中通过file_name设置可部署模型的导出位置。

    ```python
    python train_pruning_demo.py
    ```



## 模型转换与推理部署

通过工具得到压缩后可部署的模型之后，部署到昇腾910芯片上需要使用CANN的ATC工具将模型转换为om离线模型，具体可见 [昇腾官网ATC工具快速使用](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/700alpha003/infacldevg/atctool/atlasatc_16_0003.html)。获取到om模型后，需要使用昇腾官方提供的ACL库编写代码进行离线推理。

### 示例

1. paddlepaddle框架下保存的静态图模型可通过[paddle2onnx](https://github.com/PaddlePaddle/Paddle2ONNX/tree/develop)工具将模型转换为onnx格式，同时可以调整模型input_shape，命令分别为

   ```
   paddle2onnx --model_dir ./ --model_filename inference.pdmodel --params_filename inference.pdiparams --save_file model.onnx --enable_dev_version True
   
   python -m paddle2onnx.optimize --input_model model.onnx \
                                  --output_model new_model.onnx \
                                  --input_shape_dict "{'x':[1,3,224,224]}"
   ```

2. paddlepaddle框架下，以[剪枝](#剪枝)导出的onnx格式可部署模型为例，使用Ascend910B4芯片，转换为om离线模型，ATC转换命令如下，转换成功即可在当前目录下获取到resnet18_minmax.om模型

   ```
   atc --model=resnet18_fpgm.onnx --framework=5 --output=resnet18_fpgm --soc_version=Ascend910B4
   ```

3. 获取到om离线模型后，用户需参考昇腾官方提供的[推理教学案例](https://gitee.com/ascend/samples/tree/master/python/level2_simple_inference)，利用ACL库进行资源调用和释放、模型加载、执行等操作，并根据不同任务，撰写性能指标计算代码。