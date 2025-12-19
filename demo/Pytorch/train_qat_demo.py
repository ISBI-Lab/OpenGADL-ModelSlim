import torch
import torch.nn as nn
import argparse
import logging
import os
from torchvision import datasets, transforms
import models.cifar10.resnet as resnet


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
    parser.add_argument('--model', type=str, default='ResNet18', help='model architecture to use')
    parser.add_argument('--dataset', type=str, default='CIFAR-10', help='dataset to use')
    parser.add_argument('--batch_size', type=int, default=128, help='size of mini-batch for training')
    parser.add_argument('--epochs', type=int, default=100, help='number of training epochs')
    parser.add_argument('--optimizer', type=str, default='SGD', choices=('SGD', 'Adam'), help='optimizer for updating model parameters')
    parser.add_argument('--lr_decay', type=str, default='Cosine', choices=('Step', 'Cosine'), help='learning decay scheduler')
    parser.add_argument('--lr', type=float, default=.01, help='initial learning rate for training')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='weight decay for optimizers')
    parser.add_argument('--momentum', type=float, default=.9, help='momentum for SGD')
    parser.add_argument('--gpu_id', type=str, default='1', help='GPU to use')
    parser.add_argument('--save_dir', type=str, default='./saved/fp/resnet18')
    parser.add_argument('--pretrain_path', type=str, default='', help='path for pretrained FP model')

    args = parser.parse_args()
    # arg_dict = vars(args)
    # arg_dict2 = args.__dict__  # 效果一样的

    return args #, arg_dict


def train(model, device, optimizer, criterion, train_loader):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % 100 == 0:
            print('{:2.0f}%  Loss {}'.format(100 * batch_idx / len(train_loader), loss.item()))


def test(model, device, criterion, test_loader):
    model.eval()
    loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
    loss /= len(test_loader.dataset)
    acc = 100 * correct / len(test_loader.dataset)

    return loss, acc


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

    from compression.quantization.qat import QAT

    # compress
    config_list = {'quant_layers': [{'quant_types': ['input', 'weight'], 'quant_bits': 8, 'op_types': ['Conv2d']}],
                   'skip_layers': ['conv1', 'linear']}

    quantizer = 'PactQuantizer'
    qat = QAT(config_list, quantizer)

    model = qat.prepare(model)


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


    # export
    rand_input = torch.randn(64, 3, 32, 32)
    qat.export(model, rand_input, os.path.join(args.save_dir, 'resnet18_pact.onnx'), input_names=['input'],
               output_names=['output'])

if __name__ == '__main__':
    main()
