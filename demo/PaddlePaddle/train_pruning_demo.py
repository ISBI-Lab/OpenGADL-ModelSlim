

import paddle
import paddle.vision.models as models
from paddle.static import InputSpec as Input
from paddle.vision.datasets import Cifar10
import paddle.vision.transforms as T
from compression.slim.dygraph import L1NormFilterPruner,L2NormFilterPruner,FPGMFilterPruner
import paddle
import paddle.nn.functional as F
import numpy as np
from imagenet_reader import ImageNetDataset
from paddle.io import DataLoader
def test(model, valid_loader):
# evaluate model after one epoch
    model.eval()
    accuracies = []
    losses = []
    for batch_id, data in enumerate(valid_loader()):
        x_data = data[0]
        y_data = paddle.to_tensor(data[1])
        # y_data = paddle.unsqueeze(y_data, 1)

        logits = model(x_data)
        loss = F.cross_entropy(logits, y_data)
        acc = paddle.metric.accuracy(logits, y_data)
        accuracies.append(acc.numpy())
        losses.append(loss.numpy())

    avg_acc, avg_loss = np.mean(accuracies), np.mean(losses)
    print("[validation] accuracy/loss: {}/{}".format(avg_acc, avg_loss))
    model.train()
    return avg_acc


def train(model, opt, train_loader, valid_loader, epoch_num):

    print('start training ... ')
    # turn into training mode
    model.train()
    best_acc = 0
    for epoch in range(epoch_num):
        for batch_id, data in enumerate(train_loader()):
            x_data = data[0]
            y_data = paddle.to_tensor(data[1])
            # y_data = paddle.unsqueeze(y_data, 1)

            logits = model(x_data)
            loss = F.cross_entropy(logits, y_data)

            if batch_id % 1000 == 0:
                print("epoch: {}, batch_id: {}, loss is: {}".format(epoch, batch_id, loss.numpy()))
            loss.backward()
            opt.step()
            opt.clear_grad()

        # evaluate model after one epoch
        acc = test(model, valid_loader)
        if acc >= best_acc:
            best_acc = acc
                # 保存Layer参数
            paddle.save(model.state_dict(), "./fp_d/model.pdparams")
            # 保存优化器参数
            paddle.save(opt.state_dict(), "./fp_d/opt.pdopt")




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
    # opt_state_dict = paddle.load("./fp/opt.pdopt")

    # 将load后的参数与模型关联起来
    net.set_state_dict(layer_state_dict)


    from compression.slim.dygraph import L1NormFilterPruner,L2NormFilterPruner,FPGMFilterPruner

    pruner = L1NormFilterPruner(net, [1, 3, 224,224], opt=opt)
    # pruner = L2NormFilterPruner(net, [1, 3, 224,224], opt=opt)
    # pruner = FPGMFilterPruner(net, [1, 3, 224,224], opt=opt)

    def eval_fn():
        result = test(net, valid_loader)
        return result
        # result = model.evaluate(
        #     val_dataset,
        #     batch_size=128)
        # return result['acc_top1']
    pruner.sensitive(eval_func=eval_fn, sen_file="./sen.pickle")

    pruner.sensitive_prune(0.4, skip_vars=["conv2d_0.w_0"])

    paddle.summary(net, (1, 3, 224,224))
    # train(net, opt, train_loader, valid_loader, epoch_num)

    # save inferece model
    # model = paddle.jit.to_static(
    #     net,
    #     input_spec=[paddle.static.InputSpec(shape=[None, 3, 224,224], dtype="float32")],
    # )
    # paddle.jit.save(model, "./fp_fpgm/model")

if __name__ == "__main__":
    paddle.set_device("{}:{}".format('gpu', str(0)))
    main()