- [Python API接口说明（MindSpore）](#python-api接口说明mindspore)
  - [1. 量化](#1-量化)
    - [1.1 训练后量化](#11-训练后量化)
      - [PTQ](#ptq)
    - [1.2 量化感知训练](#12-量化感知训练)
      - [QAT](#qat)
  - [2. 剪枝](#2-剪枝)
      - [2.1 Pruner](#21-pruner)
      - [2.2 NormFilterPruner](#22-normfilterpruner)
      - [2.3 FPGMFilterPruner](#23-fpgmfilterpruner)
      - [2.4 APoZChannelPruner](#24-apozchannelpruner)
      - [2.5 SlimChannelPruner](#25-slimchannelpruner)


# Python API接口说明（MindSpore）

## 1. 量化

### 1.1 训练后量化

#### PTQ

- **功能说明**

  训练后量化类，根据用户配置的configs参数和量化算法选择，初始化量化器，并执行模型量化、校准、转换加速等功能。

  参考论文：[Quantizing deep convolutional networks for efficient inference: A whitepaper](https://arxiv.org/abs/1806.08342)

- **PTQ类原型**

  ```python
  class PTQ:
      def __init__(self, config: Dict, quantizer: str, mergeConvBN=False):
          super(PTQ, self).__init__()
          self.config = config
          self.quantizer = quantizer
          self._validate_config()
          self.ptq_cell = Quantizer2Cell_Dict[quantizer]
          self.cells_to_compress = []
          self.mergeConvBN = mergeConvBN
      def wrap(self, model):
          ...
      def calibrate(self, model, cali_dataset, batch_num, forward: Callable):
          ...
      def convert(self, model: nn.Cell):
          ...
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |                             说明                             |             使用限制              |
  | :---------: | :---------: | :----------------------------------------------------------: | :-------------------------------: |
  |   config    |    输入     | 量化器配置参数。用户可以设置**quant_layers**和**ignored_layers**。**quant_layers**中可以通过**quant_types**指定需要量化的类型，压缩工具提供**input**和**weight**量化两种方案。同时可通过**quant_bits**指定量化的bit数，目前压缩后部署仅支持**8bit**量化。工具支持对**Conv2d和Dense**进行量化，可以通过**op_types**设置，在使用**AdaRound**算法时，会对部分卷积层进行BN融合，因此此时量化卷积层需设置**op_types**为**Conv2dBN**、**Conv2d**。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[]。 |        必选。数据类型:Dict        |
  |  quantizer  |    输入     | 量化算法配置参数。压缩工具支持量化部署的ptq算法：**MinMax**、**MoveAvg**，**AdaRound** |       必选。数据类型:String       |
  | mergeConvBN |    输入     |        BN融合参数，使用**AdaRound**算法时需设置为True        | 可选，默认为False。数据类型：Bool |

- **调用示例**

  ```python
      from compression.quantization.ptq import PTQ
      
      # compress
      configs = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                 'ignored_layers': []}
                 
      quantizer = 'MinMax'
      ptq = PTQ(configs, quantizer)
  ```

**主要函数**

- **wrap**

  - **功能说明**

    根据cofig中的设置，将模型中需要进行量化的层进行封装，即用量化算子替换原始层。

  - **函数原型**

    ```python
        def wrap(self, model):
    ```

  - **参数说明**

    | 参数名 | 输入/返回值 |      说明      |        使用限制         |
    | :----: | :---------: | :------------: | :---------------------: |
    | model  |    输入     | 需要量化的模型 | 必选。数据类型：nn.Cell |

  - **调用示例**

    ```python
        ptq.wrap(model)
    ```

- **calibrate**

  - **功能说明**

    对封装后的模型进行校准，以确定量化参数

  - **函数原型**

    ```python
        def calibrate(self, model, cali_dataset, batch_num, forward: Callable, act_dict=None):
    ```

  - **参数说明**

    |    参数名    | 输入/返回值 |                             说明                             |             使用限制             |
    | :----------: | :---------: | :----------------------------------------------------------: | :------------------------------: |
    |    model     |    输入     |                         封装后的模型                         |     必选。数据类型：nn.Cell      |
    | cali_dataset |    输入     |                       用于校准的数据集                       |     必选。数据类型：Dataset      |
    |  batch_num   |    输入     |                         校准的批次数                         |       必选。数据类型：int        |
    |   forward    |    输入     |                         前向传播函数                         |     必选。数据类型：Callable     |
    |   act_dict   |    输入     | 模型中每个卷积层使用的激活函数字典，使用**AdaRound**算法时需提供 | 可选，默认为None。数据类型：Dict |

  - **调用示例**

    ```python
        def forward(image, label):
          model(image)
        ptq.calibrate(model, test_set, 100, forward)
    ```

- **convert**

  - **功能说明**

    将经过前向校准后的的模型转换为可以部署的模型

  - **函数原型**

    ```python
        def convert(self, model: nn.Cell):
    ```

  - **参数说明**

    | 参数名 | 输入/返回值 |        说明        |        使用限制         |
    | :----: | :---------: | :----------------: | :---------------------: |
    | model  |    输入     | 前向校准后的的模型 | 必选。数据类型：nn.Cell |

  - **调用示例**

    ```python
        ptq.convert(model)
    ```



### 1.2 量化感知训练

#### QAT

- **功能说明**

  量化感知训练类，根据用户配置的configs参数和量化算法选择，初始化量化器，并执行模型量化、转换加速等功能。

  参考论文：

  |  算法  |                             论文                             |
  | :----: | :----------------------------------------------------------: |
  |  Pact  | [Pact: Parameterized clipping activation for  quantized neural networks](https://arxiv.org/abs/1805.06085) |
  | DoReFa | [DoReFa-Net: Training Low Bitwidth Convolutional  Neural Networks with Low Bitwidth Gradients](https://arxiv.org/abs/1606.06160) |
  |  Lsq   | [Learned step size  quantization](https://arxiv.org/abs/1902.08153) |

  

- **QAT类原型**

  ```python
  class QAT:
  
      def __init__(self, config: Dict, quantizer: str):
          super(QAT, self).__init__()
          self.config = config
          self._validate_config()
          self.quantizer = QUANTIZER_2_CELL[quantizer]
          self.initializer = QUANTIZER_2_INITIALIZER[quantizer] if quantizer in QUANTIZER_2_INITIALIZER else None
          self._cells_to_compress = None
          
      def quantize(self, model, dataset: Dataset = None, forward: Callable = None):
          ...
      def convert(self, model: nn.Cell):
          ...
  ```

- **参数说明**

  |  参数名   | 输入/返回值 |                             说明                             |       使用限制       |
  | :-------: | :---------: | :----------------------------------------------------------: | :------------------: |
  |  config   |    输入     | 量化器配置参数。用户可以设置**quant_layers**和**ignored_layers**。**quant_layers**中可以通过**quant_types**指定需要量化的类型，压缩工具提供**input**和**weight**量化两种方案。同时可通过**quant_bits**指定量化的bit数，目前压缩后部署仅支持**8bit**量化。工具支持对**Conv2d和Dense**进行量化，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] | 必选。数据类型：Dict |
  | quantizer |    输入     | 量化算法配置参数。压缩工具支持量化部署的qat算法：**Pact**、**DoReFa**、**Lsq** | 必选。数据类型：str  |

- **调用示例**

  ```python
      from compression.quantization.qat import QAT
      
      # compress
      configs = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                 'ignored_layers': ['conv1']}
  
      quantizer = 'Pact'
      qat = QAT(configs, quantizer)
  ```

**主要函数**

- **quantize**

  - **功能说明**

    根据config参数设置，检测需要进行量化的层，对原模型进行修改，对需要量化的层进行替换，得到量化后的模型

  - **函数原型**

    ```python
        def quantize(self, model, dataset: Dataset = None, forward: Callable = None):
    ```

  - **参数说明**

    | 参数名  | 输入/返回值 |                             说明                             |         使用限制         |
    | :-----: | :---------: | :----------------------------------------------------------: | :----------------------: |
    |  model  |    输入     |                        需要量化的模型                        | 必选。数据类型：nn.Cell  |
    | dataset |    输入     | 用于量化训练的数据集，使用**Lsq**算法时需提供，利用数据集的信息来计算初始化参数 | 可选。数据类型：Dataset  |
    | forward |    输入     | 前向传播函数，使用**Lsq**算法时需提供，用于执行前向传播操作以获取初始化参数。 | 可选。数据类型：Callable |

  - **调用示例**

    ```python
        def forward(image, label):
            model(image)
    
        # compress
        configs = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                   'ignored_layers': ['conv1']}
       
    	quantizer = 'Lsq'
        qat = QAT(configs, quantizer)
        model = qat.quantize(model, train_set, forward)
    ```

- **convert**

  - **功能说明**

    将经过量化训练后的的模型转换为可以部署的模型

  - **函数原型**

    ```python
      def convert(self, model: nn.Cell):
    ```
  
  - **参数说明**

    | 参数名 | 输入/返回值 |          说明          |        使用限制         |
    | :----: | :---------: | :--------------------: | :---------------------: |
    | model  |    输入     | 再训练完成后的量化模型 | 必选。数据类型：nn.Cell |
  
  - **调用示例**

    ```python
        qat.convert(model)
    ```



## 2. 剪枝

#### 2.1 Pruner

- **功能说明**

  模型剪枝基类，根据用户配置的configs参数实例化具体的剪枝器，并对需要剪枝的层进行检测，定义模型封装、建立依赖、删除冗余通道等功能。

- **剪枝类原型**

  ```python
  class Pruner:
  
      def __init__(self, config: dict, input_shape: tuple = None, dep_mode: bool = False):
          super(Pruner, self).__init__()
          self.config = config
          self._validate_config()
          self.input_shape = input_shape
          self.dep_mode = dep_mode
          if self.dep_mode and input_shape is None:
              raise ValueError("For 'dep_mode=True', the 'input_shape' must be given!")
          # self.model = None
          self._cells_to_compress = None
          self._prune_idx = None
          self.pruning_groups = None
          
      def convert(self, model: nn.Cell):
          ...
  
      def prune(self, model: nn.Cell, *args) -> nn.Cell:
         	...
  ```

- **参数说明**

  

  |   参数名    | 输入/返回值 |                             说明                             |             使用限制              |
  | :---------: | :---------: | :----------------------------------------------------------: | :-------------------------------: |
  |   config    |    输入     | 剪枝器配置参数。用户可以设置**prune_layers**和**ignored_layers**。**prune_layers**中可以通过**sparsity**设置模型的剪枝率。工具支持对**Conv2d和Dense**进行剪枝，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] |        必选。数据类型:Dict        |
  | input_shape |    输入     |               提供构建模型计算图的随机输入形状               | 可选。默认为None。数据类型:tuple  |
  |  dep_mode   |    输入     |                       模型建立依赖参数                       | 可选，默认为False。数据类型：Bool |

- **调用示例**

  参考 NormFilterPruner调用示例

**主要函数**

- **prune**

  - **功能说明**

    根据config参数设置，检测模型各个层之间的依赖关系以及需要剪枝的层，同时利用剪枝算子封装需要剪枝的层

  - **函数原型**

    ```python
        def prune(self, model: nn.Cell, *args) -> nn.Cell:
    ```

  - **参数说明**

    | 参数名  | 输入/返回值 |                    说明                    |                       使用限制                       |
    | :-----: | :---------: | :----------------------------------------: | :--------------------------------------------------: |
    |  model  |    输入     |               需要剪枝的模型               |               必选。数据类型：nn.Cell                |
    | forward |    输入     |    Slim剪枝算法中用于训练的前向传播函数    |   可选，使用Slim剪枝算法时需要。数据类型：Callable   |
    | dataset |    输入     |       Slim剪枝算法中训练需要的数据集       |   可选，使用Slim剪枝算法时需要。数据类型：Dataset    |
    |   opt   |    输入     | Slim剪枝算法中训练期间更新模型参数的优化器 |  可选，使用Slim剪枝算法时需要。数据类型：Optimizer   |
    | epochs  |    输入     |          Slim剪枝算法中训练的轮数          | 可选，使用Slim剪枝算法时需要，默认为1。数据类型：int |

  - **调用示例**

    参考 NormFilterPruner调用示例

- **convert**

  - **功能说明**

    在进行模型剪枝后，将模型中冗余的通道移除，并更新模型参数，以确保模型仍然能够正确运行。

  - **函数原型**

    ```python
        def convert(self, model: nn.Cell):
    ```

  - **参数说明**

    | 参数名 | 输入/返回值 |       说明       |        使用限制         |
    | :----: | :---------: | :--------------: | :---------------------: |
    | model  |    输入     | 剪枝完成后的模型 | 必选。数据类型：nn.Cell |

  - **调用示例**

    参考NormFilterPruner调用示例

    

#### 2.2 NormFilterPruner

- **功能说明**

  对于模型中的每个层，将其数据进行 reshape，并计算 L1 或 L2 范数作为剪枝指标，根据指标选择性地对权重进行剪枝，生成剪枝索引，并再dep_mode=True模式下，删除冗余通道。

  参考论文：[Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710)

- **剪枝器类原型**

  ```python
  class NormFilterPruner(Pruner):
  
      def __init__(self, config: Dict[str, list], p: int = 1, input_shape: tuple = None, dep_mode: bool = False):
          super(NormFilterPruner, self).__init__(config, input_shape, dep_mode)
          self.p_nrom = p
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |                             说明                             |             使用限制              |
  | :---------: | :---------: | :----------------------------------------------------------: | :-------------------------------: |
  |   config    |    输入     | 剪枝器配置参数。用户可以设置**prune_layers**和**ignored_layers**。**prune_layers**中可以通过**sparsity**设置模型的剪枝率。工具支持对**Conv2d和Dense**进行剪枝，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] |        必选。数据类型:Dict        |
  |      p      |    输入     | 使用L1或L2范数作为剪枝指标。p=1，代表L1；p=2，代表使用L2范数。 |    必选。默认为1.数据类型：int    |
  | input_shape |    输入     |               提供构建模型计算图的随机输入形状               | 可选。默认为None。数据类型:tuple  |
  |  dep_mode   |    输入     |                       模型建立依赖参数                       | 可选，默认为False。数据类型：Bool |

- **调用示例**

  ```python
      import compression.pruning.pruner as _pruner
      
       # compress
      configs = {'prune_layers': [{'sparsity': 0.3, 'op_types': ['Conv2d']}],
                 'ignored_layers': ['conv1', 'linear']}
  
      input_shape = (args.batch_size, 3, 224, 224)
      pruner = _pruner.NormFilterPruner(configs, p=1, input_shape=input_shape, dep_mode=True)
      
      model = pruner.prune(model)
      pruner.convert(model)
  ```

  

#### 2.3 FPGMFilterPruner

- **功能说明**

  剪枝器类，基于几何中位数的滤波器剪枝方法。 对于每个卷积层，将滤波器的参数视为点集，计算这些点的几何中位数。通过计算这些点的几何中位数来确定滤波器的重要性，以保留对网络性能贡献较大的滤波器，减少网络中的冗余参数，从而实现模型的压缩。

  参考论文：[  Filter Pruning via Geometric Median for Deep  Convolutional Neural Networks Acceleration  ](https://openaccess.thecvf.com/content_CVPR_2019/html/He_Filter_Pruning_via_Geometric_Median_for_Deep_Convolutional_Neural_Networks_CVPR_2019_paper.html)

- **函数原型**

  ```python
  class FPGMFilterPruner(Pruner):
  
      def __init__(self, config: Dict[str, list], input_shape: tuple = None, dep_mode: bool = False):
          super(FPGMFilterPruner, self).__init__(config, input_shape, dep_mode)
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |                             说明                             |             使用限制              |
  | :---------: | :---------: | :----------------------------------------------------------: | :-------------------------------: |
  |   config    |    输入     | 剪枝器配置参数。用户可以设置**prune_layers**和**ignored_layers**。**prune_layers**中可以通过**sparsity**设置模型的剪枝率。工具支持对**Conv2d和Dense**进行剪枝，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] |        必选。数据类型:Dict        |
  | input_shape |    输入     |               提供构建模型计算图的随机输入形状               | 可选。默认为None。数据类型:tuple  |
  |  dep_mode   |    输入     |                       模型建立依赖参数                       | 可选，默认为False。数据类型：Bool |

- **调用示例**

  ```python
      import compression.pruning.pruner as _pruner
      
       # compress
  
      configs = {'prune_layers': [{'sparsity': 0.3, 'op_types': ['Conv2d']}],
                 'ignored_layers': ['conv1', 'linear']}
      input_shape = (args.batch_size, 3, 224, 224)
      pruner = _pruner.FPGMFilterPruner(configs, input_shape, dep_mode=True)
  ```

  

#### 2.4 APoZChannelPruner

- **功能说明**

  剪枝器类，通过计算激活值为零的比例，来判断每个通道的重要性，并进行通道剪枝。

  参考论文：[  Network Trimming: A Data-Driven Neuron Pruning  Approach towards Efficient Deep Architectures  ](https://arxiv.org/abs/1607.03250)

- **函数原型**

  ```python
  class APoZChannelPruner(ActivationBasedPruner):
  
      def __init__(self, config: dict, act_fn: str = "relu", input_shape: tuple = None, dep_mode: bool = False):
          super(APoZChannelPruner, self).__init__(config, input_shape, dep_mode)
          self._apoz = None
          self.act = act_fn
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |                             说明                             |             使用限制              |
  | :---------: | :---------: | :----------------------------------------------------------: | :-------------------------------: |
  |   config    |    输入     | 剪枝器配置参数。用户可以设置**prune_layers**和**ignored_layers**。**prune_layers**中可以通过**sparsity**设置模型的剪枝率。工具支持对**Conv2d和Dense**进行剪枝，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] |        必选。数据类型:Dict        |
  |   act_fn    |    输入     | 指定激活函数的类型，目前支持**relu、sigmoid、tanh、relu6、gelu** | 必选，默认为"relu"。数据类型：str |
  | input_shape |    输入     |               提供构建模型计算图的随机输入形状               | 可选。默认为None。数据类型:tuple  |
  |  dep_mode   |    输入     |                       模型建立依赖参数                       | 可选，默认为False。数据类型：Bool |

- **调用示例**

  ```python
      import compression.pruning.pruner as _pruner
      
       # compress
      configs = {'prune_layers': [{'sparsity': 0.3, 'op_types': ['Conv2d']}],
                 'ignored_layers': ['conv1', 'linear']}
      input_shape = (args.batch_size, 3, 224, 224)
      pruner = _pruner.APoZChannelPruner(configs, 'relu', input_shape, dep_mode=True)
  ```

  

#### 2.5 SlimChannelPruner

- **功能说明**

  剪枝器类，基于全局和每层最大剪枝率的阈值，结合 L1 正则化项，对 BatchNorm2d 层进行通道剪枝。

  参考论文：[  Learning Efficient Convolutional Networks through  Network Slimming  ](http://openaccess.thecvf.com/content_iccv_2017/html/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.html)

- **函数原型**

  ```python
  class SlimChannelPruner(TrainingBasedPruner):
      """
      "Learning Efficient Convolutional Networks through Network Slimming"
      Operating on BN layers to prune redundant channels,
      some output channels of the Conv layer before BN layer will be pruned
      """
  
      def __init__(self, config: dict, reg_strength: float = 0.000001, input_shape: tuple = None, dep_mode: bool = False):
          super(SlimChannelPruner, self).__init__(config, input_shape, dep_mode)
          self.reg_strength = reg_strength
          if not isinstance(reg_strength, float) and self.reg_strength <= 0:
              raise TypeError("'reg_strength' should be positive float value")
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |                             说明                             |             使用限制              |
  | :---------: | :---------: | :----------------------------------------------------------: | :-------------------------------: |
  |   config    |    输入     | 剪枝器配置参数。用户可以设置**prune_layers**和**ignored_layers**。**prune_layers**中可以通过**sparsity**设置模型的剪枝率。工具支持对**Conv2d和Dense**进行剪枝，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] |        必选。数据类型:Dict        |
  | input_shape |    输入     |               提供构建模型计算图的随机输入形状               | 可选。默认为None。数据类型:tuple  |
  |  dep_mode   |    输入     |                       模型建立依赖参数                       | 可选，默认为False。数据类型：Bool |

- **调用示例**

  ```python
      import compression.pruning.pruner as _pruner
      
       # compress
  
      input_shape = (args.batch_size, 3, 224, 224)
      def forward(image, label):
          model(image)
      configs = {'global_sparsity': 0.4,
                 'max_per_layer': 0.9,
                 'ignored_layers': ['conv1', 'linear']}
      pruner = _pruner.SlimChannelPruner(config=configs, input_shape=input_shape, dep_mode=True)
      step = train_set.get_dataset_size()
      lr_decay = nn.CosineDecayLR(args.lr_end, args.lr, args.epochs * step)
      optimizer = nn.SGD(model.trainable_params(), learning_rate=lr_decay,
                         momentum=args.momentum, weight_decay=args.weight_decay)
  
      model = pruner.prune(model, forward, train_set, optimizer)
      pruner.convert(model)
  ```






