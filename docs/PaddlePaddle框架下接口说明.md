- [Python API接口说明（PaddlePaddle）](#python-api接口说明paddlepaddle)
  - [剪枝](#剪枝)
      - [1. L1NormFilterPruner](#1-l1normfilterpruner)
      - [2. L2NormFilterPruner](#2-l2normfilterpruner)
      - [3. FPGMFilterPrune](#3-fpgmfilterprune)

# Python API接口说明（PaddlePaddle）

## 剪枝

#### 1. L1NormFilterPruner

- **功能说明**

  对于模型中的每个层，以L1范数作为剪枝指标，通过重要性分析函数，根据指标选择性地对权重进行剪枝，删除冗余通道。

  参考论文：[Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710)

- **剪枝器类原型**

  ```python
  class L1NormFilterPruner(FilterPruner):
      def __init__(self, model, inputs, sen_file=None, opt=None,
                   skip_leaves=True):
          super(L1NormFilterPruner, self).__init__(
              model, inputs, sen_file=sen_file, opt=opt, skip_leaves=skip_leaves)
  
      def sensitive(self,
                    eval_func=None,
                    sen_file=None,
                    target_vars=None,
                    skip_vars=[]):
          ...
      def sensitive_prune(self, pruned_flops, skip_vars=[], align=None):  
  		...
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |           说明           |               使用限制                |
  | :---------: | :---------: | :----------------------: | :-----------------------------------: |
  |    model    |    输入     |    需要进行剪枝的模型    |        必选。数据类型:nn.Layer        |
  |   inputs    |    输入     |      模型的输入形状      |         必选。数据类型：List          |
  |  sen_file   |    输入     | 敏感性信息保存的文件路径 |  可选，默认为None。数据类型：String   |
  |     opt     |    输入     |       模型的优化器       | 可选，默认为None。数据类型：Optimizer |
  | skip_leaves |    输入     |     是否跳过叶子节点     |   可选，默认为True。数据类型：Bool    |

**主要函数**

- **sensitive**

  - **功能说明**

    用于计算或获取模型在当前剪枝器中的敏感性

  - **函数原型**

    ```python
        def sensitive(self,
                      eval_func=None,
                      sen_file=None,
                      target_vars=None,
                      skip_vars=[]):
    ```

  - **参数说明**

    |   参数名    | 输入/返回值 |            说明            |               使用限制               |
    | :---------: | :---------: | :------------------------: | :----------------------------------: |
    |  eval_func  |    输入     |       评估模型的函数       | 可选，默认为None。数据类型：function |
    |  sen_file   |    输入     |  敏感性信息保存的文件路径  |  可选，默认为None。数据类型：String  |
    | target_vars |    输入     | 要计算敏感性的目标变量列表 |   可选，默认为None。数据类型：List   |
    |  skip_vars  |    输入     | 要跳过计算敏感性的变量列表 |    可选，默认为[]。数据类型：List    |

  - **调用示例**

    ```python
        from compression.dygraph import L1NormFilterPruner
    
       	pruner = L1NormFilterPruner(net, [1, 3, 224,224], opt=opt)
    
    
        def eval_fn():
            result = test(net, valid_loader)
            return result
    
        pruner.sensitive(eval_func=eval_fn, sen_file="./sen.pickle")
    ```

- **sensitive_prune**

  - **功能说明**

    根据敏感性信息进行剪枝。

  - **函数原型**

    ```python
        def sensitive_prune(self, pruned_flops, skip_vars=[], align=None):  
    ```

  - **参数说明**

    |    参数名    | 输入/返回值 |             说明             |            使用限制             |
    | :----------: | :---------: | :--------------------------: | :-----------------------------: |
    | pruned_flops |    输入     |     期望的 FLOPs 压缩率      |      必选。数据类型：float      |
    |  skip_vars   |    输入     |     要跳过剪枝的变量列表     | 可选，默认为[]。数据类型：List  |
    |    align     |    输入     | 对剪枝后的尺寸进行舍入的倍数 | 可选，默认为None。数据类型：int |

  - **调用示例**

    ```python
        pruner.sensitive_prune(0.4, skip_vars=["conv2d_0.w_0"])
    ```




#### 2. L2NormFilterPruner

- **功能说明**

  对于模型中的每个层，以L2范数作为剪枝指标，通过重要性分析函数，根据指标选择性地对权重进行剪枝，删除冗余通道。

  参考论文：[Pruning Filters for Efficient ConvNets](https://arxiv.org/abs/1608.08710)

- **剪枝器类原型**

  ```python
  class L2NormFilterPruner(FilterPruner):
      def __init__(self, model, inputs, sen_file=None, opt=None,
                   skip_leaves=True):
          super(L1NormFilterPruner, self).__init__(
              model, inputs, sen_file=sen_file, opt=opt, skip_leaves=skip_leaves)
  
      def sensitive(self,
                    eval_func=None,
                    sen_file=None,
                    target_vars=None,
                    skip_vars=[]):
          ...
      def sensitive_prune(self, pruned_flops, skip_vars=[], align=None):  
  		...
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |           说明           |               使用限制                |
  | :---------: | :---------: | :----------------------: | :-----------------------------------: |
  |    model    |    输入     |    需要进行剪枝的模型    |        必选。数据类型:nn.Layer        |
  |   inputs    |    输入     |      模型的输入形状      |         必选。数据类型：List          |
  |  sen_file   |    输入     | 敏感性信息保存的文件路径 |  可选，默认为None。数据类型：String   |
  |     opt     |    输入     |       模型的优化器       | 可选，默认为None。数据类型：Optimizer |
  | skip_leaves |    输入     |     是否跳过叶子节点     |   可选，默认为True。数据类型：Bool    |

**主要函数**

- **sensitive**

  - **功能说明**

    用于计算或获取模型在当前剪枝器中的敏感性

  - **函数原型**

    ```python
        def sensitive(self,
                      eval_func=None,
                      sen_file=None,
                      target_vars=None,
                      skip_vars=[]):
    ```

  - **参数说明**

    |   参数名    | 输入/返回值 |            说明            |               使用限制               |
    | :---------: | :---------: | :------------------------: | :----------------------------------: |
    |  eval_func  |    输入     |       评估模型的函数       | 可选，默认为None。数据类型：function |
    |  sen_file   |    输入     |  敏感性信息保存的文件路径  |  可选，默认为None。数据类型：String  |
    | target_vars |    输入     | 要计算敏感性的目标变量列表 |   可选，默认为None。数据类型：List   |
    |  skip_vars  |    输入     | 要跳过计算敏感性的变量列表 |    可选，默认为[]。数据类型：List    |

  - **调用示例**

    ```python
        from compression.dygraph import L2NormFilterPruner
    
       	pruner = L2NormFilterPruner(net, [1, 3, 224,224], opt=opt)
    
    
        def eval_fn():
            result = test(net, valid_loader)
            return result
    
        pruner.sensitive(eval_func=eval_fn, sen_file="./sen.pickle")
    ```

- **sensitive_prune**

  - **功能说明**

    根据敏感性信息进行剪枝。

  - **函数原型**

    ```python
        def sensitive_prune(self, pruned_flops, skip_vars=[], align=None):  
    ```

  - **参数说明**

    |    参数名    | 输入/返回值 |             说明             |            使用限制             |
    | :----------: | :---------: | :--------------------------: | :-----------------------------: |
    | pruned_flops |    输入     |     期望的 FLOPs 压缩率      |      必选。数据类型：float      |
    |  skip_vars   |    输入     |     要跳过剪枝的变量列表     | 可选，默认为[]。数据类型：List  |
    |    align     |    输入     | 对剪枝后的尺寸进行舍入的倍数 | 可选，默认为None。数据类型：int |

  - **调用示例**

    ```python
        pruner.sensitive_prune(0.4, skip_vars=["conv2d_0.w_0"])
    ```

#### 3. FPGMFilterPrune

- **功能说明**

  剪枝器类，基于几何中位数的滤波器剪枝方法。 对于每个卷积层，将滤波器的参数视为点集，计算这些点的几何中位数。通过计算这些点的几何中位数来确定滤波器的重要性，以保留对网络性能贡献较大的滤波器，减少网络中的冗余参数，从而实现模型的压缩。

  参考论文：[  Filter Pruning via Geometric Median for Deep  Convolutional Neural Networks Acceleration  ](https://openaccess.thecvf.com/content_CVPR_2019/html/He_Filter_Pruning_via_Geometric_Median_for_Deep_Convolutional_Neural_Networks_CVPR_2019_paper.html)

- **剪枝器类原型**

  ```python
  class FPGMFilterPrune(FilterPruner):
      def __init__(self, model, inputs, sen_file=None, opt=None,
                   skip_leaves=True):
          super(L1NormFilterPruner, self).__init__(
              model, inputs, sen_file=sen_file, opt=opt, skip_leaves=skip_leaves)
  
      def sensitive(self,
                    eval_func=None,
                    sen_file=None,
                    target_vars=None,
                    skip_vars=[]):
          ...
      def sensitive_prune(self, pruned_flops, skip_vars=[], align=None):  
  		...
  ```

- **参数说明**

  |   参数名    | 输入/返回值 |           说明           |               使用限制                |
  | :---------: | :---------: | :----------------------: | :-----------------------------------: |
  |    model    |    输入     |    需要进行剪枝的模型    |        必选。数据类型:nn.Layer        |
  |   inputs    |    输入     |      模型的输入形状      |         必选。数据类型：List          |
  |  sen_file   |    输入     | 敏感性信息保存的文件路径 |  可选，默认为None。数据类型：String   |
  |     opt     |    输入     |       模型的优化器       | 可选，默认为None。数据类型：Optimizer |
  | skip_leaves |    输入     |     是否跳过叶子节点     |   可选，默认为True。数据类型：Bool    |

**主要函数**

- **sensitive**

  - **功能说明**

    用于计算或获取模型在当前剪枝器中的敏感性

  - **函数原型**

    ```python
        def sensitive(self,
                      eval_func=None,
                      sen_file=None,
                      target_vars=None,
                      skip_vars=[]):
    ```

  - **参数说明**

    |   参数名    | 输入/返回值 |            说明            |               使用限制               |
    | :---------: | :---------: | :------------------------: | :----------------------------------: |
    |  eval_func  |    输入     |       评估模型的函数       | 可选，默认为None。数据类型：function |
    |  sen_file   |    输入     |  敏感性信息保存的文件路径  |  可选，默认为None。数据类型：String  |
    | target_vars |    输入     | 要计算敏感性的目标变量列表 |   可选，默认为None。数据类型：List   |
    |  skip_vars  |    输入     | 要跳过计算敏感性的变量列表 |    可选，默认为[]。数据类型：List    |

  - **调用示例**

    ```python
        from compression.dygraph import FPGMFilterPruner
    
       	pruner = FPGMFilterPrune(net, [1, 3, 224,224], opt=opt)
    
    
        def eval_fn():
            result = test(net, valid_loader)
            return result
    
        pruner.sensitive(eval_func=eval_fn, sen_file="./sen.pickle")
    ```

- **sensitive_prune**

  - **功能说明**

    根据敏感性信息进行剪枝。

  - **函数原型**

    ```python
        def sensitive_prune(self, pruned_flops, skip_vars=[], align=None):  
    ```

  - **参数说明**

    |    参数名    | 输入/返回值 |             说明             |            使用限制             |
    | :----------: | :---------: | :--------------------------: | :-----------------------------: |
    | pruned_flops |    输入     |     期望的 FLOPs 压缩率      |      必选。数据类型：float      |
    |  skip_vars   |    输入     |     要跳过剪枝的变量列表     | 可选，默认为[]。数据类型：List  |
    |    align     |    输入     | 对剪枝后的尺寸进行舍入的倍数 | 可选，默认为None。数据类型：int |

  - **调用示例**

    ```python
        pruner.sensitive_prune(0.4, skip_vars=["conv2d_0.w_0"])
    ```

