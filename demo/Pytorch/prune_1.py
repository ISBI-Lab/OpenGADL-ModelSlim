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
net_ori = torch.nn.DataParallel(net_ori).to(device)
net_ori.load_state_dict(state['net'])

from compression import prune

example_inputs = torch.randn(1, 3, 224, 224).to(device)
ori_ops, ori_params = prune.utils.count_ops_and_params(net_ori, example_inputs)
net_ori.load_state_dict(state['net'])

# val_dataloader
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

# test
from utils import progress_bar
def test(net_test):
    net_test.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(testloader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = net_test(inputs)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            progress_bar(batch_idx, len(testloader), 'Acc: %.3f%% (%d/%d)'
                         %(100.*correct/total, correct, total))
    print('acc: {} %'.format(100.*correct/total))


#pruner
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
print('prune ratio {}%'.format(out * 100))
print('prune end')
if hasattr(net_ori, 'module'):
    net_save = net_ori.module
else:
    net_save = net_ori
torch.save(net_save, 'checkpoint/model_prune_wo_finetune.pth')
net_pru = torch.load('checkpoint/model_prune_wo_finetune.pth').to(device)
pru_ops, pru_params = prune.utils.count_ops_and_params(net_pru, example_inputs)
print('origin params {} prune params {} compression_ratio {}%'.format(ori_params, pru_params, (1 - pru_params/ori_params) * 100))
print('test performance after prune but without fintune')
print(net_pru)
test(net_pru)



