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
    parser.add_argument('--save_dir', type=str, default='./saved/L2_MinMax/')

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


def train(model, train_set, loss_fn, optimizer):

    def forward_fn(images, labels):
        out = model(images)
        loss = loss_fn(out, labels)
        return loss, out

    grad_fn = ms.value_and_grad(forward_fn, None, weights=optimizer.parameters, has_aux=True)

    def train_one_step(images, labels):
        (loss, _), grad = grad_fn(images, labels)
        loss = ops.depend(loss, optimizer(grad))
        return loss

    size = train_set.get_dataset_size()
    model.set_train()
    for batch_idx, (images, labels) in enumerate(train_set.create_tuple_iterator()):
        loss = train_one_step(images, labels)
        if batch_idx % 100 == 0:
            print('{:2.0f}%  Loss {}'.format(100 * batch_idx / size, loss.asnumpy()))


def test(model, test_set, loss_fn):
    size = test_set.get_dataset_size()
    model.set_train(False)
    total, test_loss, correct = 0, 0, 0
    for images, labels in test_set.create_tuple_iterator():
        pred = model(images)
        total += len(images)
        test_loss += loss_fn(pred, labels).asnumpy()
        correct += (pred.argmax(axis=1) == labels).sum().asnumpy()
    test_loss /= size
    correct /= total
    print("Test: \n Accuracy: {:2.0f}%, Avg loss: {} \n".format(100 * correct, test_loss))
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
    

    cal.caculate_compress_ratio(model)
    
    param_dict = ms.load_checkpoint("./saved/pruning/ResNet18-L2/best_checkpoint.ckpt")
    ms.load_param_into_net(model, param_dict)
    
    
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
    
    cal.caculate_compress_ratio(model, ptq.cells_to_compress)

    import numpy as np
    inputs = ms.Tensor(np.ones([32,3,224,224]), ms.float32)
    file_name = os.path.join(args.save_dir, 'resnet18_l2_minmax')
    ms.export(model, inputs, file_name=file_name, file_format='AIR')
    print("Export AIR success!")


        
 


if __name__ == '__main__':
    main()
