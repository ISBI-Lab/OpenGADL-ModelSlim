from compression.quantization.quant_module import PTQModule
import matplotlib.pyplot as plt
import torch
def isLeafModule(name: str, mod: torch.nn.Module): 
    Flag = True
    for modName, _ in mod.named_modules():  # 每一个module的named_modules都有一个''空代表它self自己，然后是其他子模块
        if modName!='':
            Flag = False    # 如果是叶节点，其named_modules只有自己''，不会进入这里，Flag会保持True
            break
    if name=='':    # 如果mod本身的名字就是''，那说明其是模型本身，返回False，不是叶节点
        Flag = False
    return Flag

def cpt_bitNum(model: torch.nn.Module):
    bitNum = 0
    checkName = {}
    for name, mod in model.named_modules():
        curBit = 0  # current Bits
        if name=='':
            pass
        elif isinstance(mod, PTQModule):
            if 'weight' in mod.config['quant_types']:
                curBit += mod.module.weight.numel() * mod.weight_bits
                bitNum += mod.module.weight.numel() * mod.weight_bits
            else:
                curBit += mod.module.weight.numel() * 32
                bitNum += mod.module.weight.numel() * 32
            for pName, param in mod.module.named_parameters():
                if 'weight' not in pName:
                    curBit += param.numel() * 32
                    bitNum += param.numel() * 32
            checkName[name+'.module']=curBit
        elif isLeafModule(name, mod) and name not in checkName and 'quantizer' not in name:
            for pName, param in mod.named_parameters():
                curBit += param.numel() * 32
                bitNum += param.numel() * 32
            checkName[name]=curBit
    return bitNum, checkName

def analyze_bitNum(checkName, bitNum, picName):
    plt.figure(0)
    x = range(len(checkName.keys()))
    y = checkName.values()
    plt.bar(x, y)
    plt.savefig(picName)
    sorted_list = sorted(checkName.items(), key=lambda e:e[1], reverse=True)
    print('Top 10:')
    for idx, modItem in enumerate(sorted_list[0:10]):
        print('idx {0} name {1} bitNum {2} percentage {2}/{3}={4:.4f}%'.format(idx, modItem[0], modItem[1], bitNum, modItem[1]/bitNum*100))