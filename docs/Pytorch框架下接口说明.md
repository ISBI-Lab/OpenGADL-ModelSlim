- [Python API接口说明（Pytorch）](#python-api接口说明pytorch)
  - [1. 量化](#1-量化)
    - [1.1 训练后量化](#11-训练后量化)
      - [PTQ](#ptq)
    - [1.2 量化感知训练](#12-量化感知训练)
      - [QAT](#qat)
  - [2. 剪枝](#2-剪枝)
      - [2.1 MagnitudeImportance](#21-magnitudeimportance)
      - [2.2 MagnitudePruner](#22-magnitudepruner)


# Python API接口说明（Pytorch）

## 1. 量化

### 1.1 训练后量化

#### PTQ

- **功能说明**

  训练后量化类，根据用户配置的configs参数和量化算法选择，初始化量化器，并执行模型量化、校准、转换加速等功能。

  参考论文：[Quantizing deep convolutional networks for efficient inference: A whitepaper](https://arxiv.org/abs/1806.08342)

- **PTQ类原型**

  ```python
  class PTQ:
      def __init__(self, config: Dict, quantizer: str):
  
          super(PTQ, self).__init__()
          self.config = config
          self._validate_config()
          # assert quantizer in PTQ_QUANTIZER, 'ptq quantizer should be within'
          self.quantizer = quantizer
          self._modules_to_compress = None
          self.device = None
          self.fp_model = None
          self.model = None
          self.prepared = False
          self.calibrated = False
  
      def prepare(self, model: nn.Module) -> nn.Module:
  		...
  
      def calibrate(self, model: nn.Module,  data_loader, forward_fn=None, batch_nums=10) -> nn.Module:		...
  
      def export(self, model, input, f, input_names=None, output_names=None, dynamic_axes=None):
  		...
  ```
  
- **参数说明**

  |  参数名   | 输入/返回值 |                             说明                             |       使用限制        |
  | :-------: | :---------: | :----------------------------------------------------------: | :-------------------: |
  |  config   |    输入     | 量化器配置参数。用户可以设置**quant_layers**和**ignored_layers**。**quant_layers**中可以通过**quant_types**指定需要量化的类型，压缩工具提供**input**和**weight**量化两种方案。同时可通过**quant_bits**指定量化的bit数，目前压缩后部署仅支持**8bit**量化。工具支持对**Conv2d和Dense**进行量化，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] |  必选。数据类型:Dict  |
  | quantizer |    输入     | 量化算法配置参数。压缩工具支持量化部署的ptq算法：**MinMaxPTQuantizer**、**MovingAveMinMaxPTQuantizer** | 必选。数据类型:String |
  
- **调用示例**

  ```python
      from compression.quantization.ptq import PTQ
  
      # compress
      config_list = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits':8,
                                       'op_types': ['Conv2d']}],
                     'ignored_layers': ['conv1', 'linear']}
  
      quantizer = 'MinMaxPTQuantizer'
      ptq = PTQ(config_list, quantizer)
  ```

**主要函数**

- **prepare**

  - **功能说明**

    根据cofig中的设置，将模型中需要进行量化的层进行封装，即用量化算子替换原始层。

  - **函数原型**

    ```python
        def prepare(self, model: nn.Module) -> nn.Module:
    ```

  - **参数说明**

    | 参数名 | 输入/返回值 |      说明      |         使用限制          |
    | :----: | :---------: | :------------: | :-----------------------: |
    | model  |    输入     | 需要量化的模型 | 必选。数据类型：nn.Module |

  - **调用示例**

    ```python
        ptq.prepare(model)
    ```

- **calibrate**

  - **功能说明**

    对封装后的模型进行校准，以确定量化参数

  - **函数原型**

    ```python
        def calibrate(self, model: nn.Module,  data_loader, forward_fn=None, batch_nums=10) -> nn.Module:
    ```

  - **参数说明**

    |   参数名    | 输入/返回值 |        说明        |               使用限制               |
    | :---------: | :---------: | :----------------: | :----------------------------------: |
    |    model    |    输入     |    封装后的模型    |      必选。数据类型：nn.Module       |
    | data_loader |    输入     |  用于校准的数据集  |       必选。数据类型：Dataset        |
    | forward_fn  |    输入     | 用于校准的前向函数 | 可选，默认为None。数据类型：Callable |
    | batch_nums  |    输入     |    校准的批次数    |    可选，默认为10。数据类型：int     |
  
- **调用示例**
  
  ```python
      def forward_fn(model, data):
          model(data[0])
      model = ptq.calibrate(model, test_loader, forward_fn)
  ```
  
- **export**

  - **功能说明**

    将经过前向校准后的的模型转换为可以部署的模型

  - **函数原型**

    ```python
        def export(self, model, input, f, input_names=None, output_names=None, dynamic_axes=None):
    ```

  - **参数说明**

    |    参数名    | 输入/返回值 |                   说明                   |                           使用限制                           |
    | :----------: | :---------: | :--------------------------------------: | :----------------------------------------------------------: |
    |    model     |    输入     |              校准后的的模型              |                  必选。数据类型：nn.Module                   |
  |    input     |    输入     |        用于导出onnx模型的随机输入        |                 必选。数据类型：torch.Tensor                 |
    |      f       |    输入     |         导出的ONNX文件的文件路径         | 必选。数据类型：Union[str, torch._C.File, io.TextIOWrapper, io.BufferedWriter] |
  | input_names  |    输入     | 输入张量的名称，可以是字符串或字符串列表 |            必选。数据类型：Union[str, List[str]]             |
    | output_names |    输入     | 输出张量的名称，可以是字符串或字符串列表 |            必选。数据类型：Union[str, List[str]]             |
    | dynamic_axes |    输入     |          一个字典，指定了动态轴          |            可选，默认为None。Dict[str, List[int]]            |
  
  - **调用示例**
  
    ```python
        rand_input = torch.randn(64, 3, 32, 32).to('cpu')
        ptq.export(model, rand_input, 'ptq.onnx'), input_names=['input'],
                   output_names=['output'])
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
          # self._validate_config()
          self.quantizer = quantizer
          self.device = None
          self.model = None
          self.prepared = False
          self._modules_to_compress = None
      def prepare(self, model, run_fn=None, dataset=None):
  		...
  
      def export(self, model, input, f, input_names=None, output_names=None, dynamic_axes=None):
  		...
  
  ```

- **参数说明**

  |  参数名   | 输入/返回值 |                             说明                             |       使用限制       |
  | :-------: | :---------: | :----------------------------------------------------------: | :------------------: |
  |  config   |    输入     | 量化器配置参数。用户可以设置**quant_layers**和**ignored_layers**。**quant_layers**中可以通过**quant_types**指定需要量化的类型，压缩工具提供**input**和**weight**量化两种方案。同时可通过**quant_bits**指定量化的bit数，目前压缩后部署仅支持**8bit**量化。工具支持对**Conv2d和Dense**进行量化，可以通过**op_types**设置。用户可通过**ignored_layers**中指定不进行量化的层，若无，可设置为[] | 必选。数据类型：Dict |
  | quantizer |    输入     | 量化算法配置参数。压缩工具支持量化部署的qat算法：**PactQuantizer**、**DoReFaQuantizer**、**LsqQuantizer** | 必选。数据类型：str  |

- **调用示例**

  ```python
      from compression.quantization.qat import QAT
  
      # compress
      config_list = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                     'ignored_layers': ['conv1', 'linear']}
  
      quantizer = 'PactQuantizer'
      qat = QAT(config_list, quantizer)
  ```

**主要函数**

- **prepare**

  - **功能说明**

    根据config参数设置，检测需要进行量化的层，对原模型进行修改，对需要量化的层进行替换，得到量化后的模型

  - **函数原型**

    ```python
        def prepare(self, model, run_fn=None, dataset=None):
    ```

  - **参数说明**

    | 参数名  | 输入/返回值 |                             说明                             |                使用限制                |
    | :-----: | :---------: | :----------------------------------------------------------: | :------------------------------------: |
    |  model  |    输入     |                        需要量化的模型                        |        必选。数据类型：nn.Cell         |
    | run_fn  |    输入     | 前向函数，使用**LsqQuantizer**算法时需提供，用于执行前向操作以获取初始化参数。 |  可选，默认为None。数据类型：function  |
    | dataset |    输入     | 用于量化训练的数据集，使用**LsqQuantizer**算法时需提供，利用数据集的信息来计算初始化参数 | 可选，默认为None。数据类型：DataLoader |

  - **调用示例**

    ```python
        def run_fn(model, dataset):
            data, _ = next(iter(dataset))
            device = next(model.parameters()).device
            data = data.to(device)
            model.eval()
            model(data)
    
        # compress
        config_list = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                       'ignored_layers': ['conv1', 'linear']}
    	
        quantizer = 'LsqQuantizer'
        qat = QAT(config_list, quantizer)
    
        model = qat.prepare(model, run_fn, train_loader )
    ```

- **export**

  - **功能说明**

    将经过前向校准后的的模型转换为可以部署的模型

  - **函数原型**

    ```python
        def export(self, model, input, f, input_names=None, output_names=None, dynamic_axes=None):
    ```

  - **参数说明**

    |    参数名    | 输入/返回值 |                   说明                   |                           使用限制                           |
    | :----------: | :---------: | :--------------------------------------: | :----------------------------------------------------------: |
    |    model     |    输入     |              校准后的的模型              |                  必选。数据类型：nn.Module                   |
    |    input     |    输入     |        用于导出onnx模型的随机输入        |                 必选。数据类型：torch.Tensor                 |
    |      f       |    输入     |         导出的ONNX文件的文件路径         | 必选。数据类型：Union[str, torch._C.File, io.TextIOWrapper, io.BufferedWriter] |
    | input_names  |    输入     | 输入张量的名称，可以是字符串或字符串列表 |            必选。数据类型：Union[str, List[str]]             |
    | output_names |    输入     | 输出张量的名称，可以是字符串或字符串列表 |            必选。数据类型：Union[str, List[str]]             |
    | dynamic_axes |    输入     |          一个字典，指定了动态轴          |            可选，默认为None。Dict[str, List[int]]            |

  - **调用示例**

    ```python
        rand_input = torch.randn(64, 3, 32, 32)
        qat.export(model, rand_input, 'qat.onnx'), input_names=['input'],
                   output_names=['output'])
    ```

## 2. 剪枝

#### 2.1 MagnitudeImportance

- **功能说明**

  模型层级重要性类。该类通过遍历模型的层级和对应的剪枝函数，计算了每个组（group）的重要性

- **类原型**

  ```python
  class MagnitudeImportance(Importance):
      """ A general implementation of magnitude importance. By default, it calculates the group L2-norm for each channel/dim.
          MagnitudeImportance supports several variants:
              - Standard L1-norm for single layer: MagnitudeImportance(p=1, normalizer=None, group_reduction="first")
              - Group L1-Norm: MagnitudeImportance(p=1, normalizer=None, group_reduction="mean")
              - BN Scaling Factor: MagnitudeImportance(p=1, normalizer=None, group_reduction="mean", target_types=[nn.modules.batchnorm._BatchNorm])
  
          Args:
              * p (int): the norm degree. Default: 2
              * group_reduction (str): the reduction method for group importance. Default: "mean"
              * normalizer (str): the normalization method for group importance. Default: "mean"
              * target_types (list): the target types for importance calculation. Default: [nn.modules.conv._ConvNd, nn.Linear, nn.modules.batchnorm._BatchNorm]
      """
      def __init__(self, 
                   p: int=2, 
                   group_reduction: str="mean", 
                   normalizer: str='mean', 
                   bias=False,
                   target_types:list=[nn.modules.conv._ConvNd, nn.Linear, nn.modules.batchnorm._BatchNorm, nn.LayerNorm]):
          self.p = p
          self.group_reduction = group_reduction
          self.normalizer = normalizer
          self.target_types = target_types
          self.bias = bias
  
      def _lamp(self, imp): # Layer-adaptive Sparsity for the Magnitude-based Pruning
  		...
      
      def _normalize(self, group_importance, normalizer):
  		...
      def _reduce(self, group_imp: typing.List[torch.Tensor], group_idxs: typing.List[typing.List[int]]):
  		...
      @torch.no_grad()
      def __call__(self, group: Group, ch_groups: int=1):
  		...
  ```

- **参数说明**

  |     参数名      | 输入/返回值 |                             说明                             |                           使用限制                           |
  | :-------------: | :---------: | :----------------------------------------------------------: | :----------------------------------------------------------: |
  |        p        |    输入     |         正则化的阶数，用于计算 L1-norm 或 L2-norm 等         |                 可选，默认为2。数据类型:int                  |
  | group_reduction |    输入     | 用于组内重要性聚合的方法，可以是 "**sum**"、"**mean**"、"**max**"、"**prod**" 或其他自定义的方法。 |             可选。默认为 "mean"。。数据类型:str:             |
  |   normalizer    |    输入     | 用于对组重要性进行规范化的方法，可以是 "**sum**"、"**standarization**"、"**mean**"、"**max**"、"**gaussian**"、"**sentinel**" 或 "**lamp**"。 |              可选，默认为 "mean"。数据类型：str              |
  |      bias       |    输入     |                  是否考虑层的偏置项（bias）                  |               可选，默认为 False。数据类型bool               |
  |  target_types   |    输入     | 用于指定计算重要性的目标层的类型列表，默认包括卷积层、全连接层、BatchNorm 层和 LayerNorm 层。 | 可选，默认为[nn.modules.conv._ConvNd, nn.Linear, nn.modules.batchnorm._BatchNorm, nn.LayerNorm]。数据类型list |

- **调用示例**

  ```
  import torch_pruning as tp
  
  imp = tp.importance.MagnitudeImportance(p=1)
  ```

#### 2.2 MagnitudePruner

- **功能说明**

  执行结构剪枝的元剪枝器。可实现在神经网络模型上执行通道/维度剪枝。

- **剪枝器类原型**

  ```python
  
  class MagnitudePruner(MetaPruner):
      """
          Meta pruner for structural pruning. 
  	"""
  
      def __init__(
          self,
          # Basic
          model: nn.Module, # a simple pytorch model
          example_inputs: torch.Tensor, # a dummy input for graph tracing. Should be on the same 
          importance: typing.Callable, # tp.importance.Importance for group importance estimation
          global_pruning: bool = False, # https://pytorch.org/tutorials/intermediate/pruning_tutorial.html#global-pruning.
          pruning_ratio: float = 0.5,  # channel/dim pruning ratio, also known as pruning ratio
          pruning_ratio_dict: typing.Dict[nn.Module, float] = None, # layer-specific pruning ratio, will cover pruning_ratio if specified
          max_pruning_ratio: float = 1.0, # maximum pruning ratio. useful if over-pruning happens.
          iterative_steps: int = 1,  # for iterative pruning
          iterative_pruning_ratio_scheduler: typing.Callable = linear_scheduler, # scheduler for iterative pruning.
          ignored_layers: typing.List[nn.Module] = None, # ignored layers
          round_to: int = None,  # round channels to the nearest multiple of round_to
  		...
  
      def step(self, interactive=False)-> typing.Union[typing.Generator, None]:
  		...
      def estimate_importance(self, group, ch_groups=1) -> torch.Tensor:
  		...
      def pruning_history(self) -> typing.List[typing.Tuple[str, bool, typing.Union[list, tuple]]]:
  		...
      def load_pruning_history(self, pruning_history) -> None:
  		...
      def get_target_pruning_ratio(self, module) -> float:
          ...
      def get_target_head_pruning_ratio(self, module) -> float:
  		...
      def reset(self) -> None:
  		...
      def update_regularizer(self) -> None:
          pass
  
      def regularize(self, model, loss) -> typing.Any:
          """ Model regularizor for sparse training
          """
          pass
  
      def _check_pruning_ratio(self, group) -> bool:
  		...
      def _is_attn_group(self, group) -> bool:
  		...
      def _get_channel_groups(self, group) -> int:
  		...
      def _downstream_node_as_root_if_attention(self, group):
  		...
  
      def _round_to(self, n_pruned, current_channels, round_to):
  		...
      def prune_local(self) -> typing.Generator:
  		...
  
      def prune_global(self) -> typing.Generator:
  		...
  
  ```

- **参数说明**

  |       参数名       | 输入/返回值 |                             说明                             |                      使用限制                      |
  | :----------------: | :---------: | :----------------------------------------------------------: | :------------------------------------------------: |
  |       model        |    输入     |                    待剪枝的 PyTorch 模型                     |              必选。数据类型:nn.Module              |
  |   example_inputs   |    输入     |   用于图追踪的虚拟输入。应该与模型输入的形状和类型相匹配。   |        必选。数据类型：torch.Tensor或者List        |
  |     importance     |    输入     |            重要性评估器，用于估算组的重要性分数。            |              必选。数据类型:Callable               |
  |   global_pruning   |    输入     |                      是否启用全局剪枝。                      |         可选，默认为False。数据类型：Bool          |
  |   pruning_ratio    |    输入     |                    全局通道/维度剪枝比例                     |          可选，默认为0.5。数据类型：float          |
  | pruning_ratio_dict |    输入     | 层特定的剪枝比例字典，用于覆盖全局剪枝比例。指定了该参数时，将忽略 pruning_ratio。 | 可选，默认为None。数据类型：Dict[nn.Module, float] |
  | max_pruning_ratio  |    输入     |               最大剪枝比例，用于避免过度剪枝。               |          可选，默认为1.0。数据类型：float          |
  |  iterative_steps   |    输入     |   迭代剪枝的步骤数。用于在多个步骤中逐渐达到目标剪枝比例。   |            可选，默认为1。数据类型：int            |
  |   ignored_layers   |    输入     |                被忽略的模块列表，不参与剪枝。                |   可选，默认为或None。数据类型：List[nn.Module]    |

- **调用示例**

  ```python
  import torch_pruning as tp
  imp = tp.importance.MagnitudeImportance(p=1)
  example_inputs = torch.randn(1, 3, 224, 224).to(device)
  ignored_layers = [net_ori.module.fc]
  
  pruner = tp.pruner.MagnitudePruner(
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

  
