import time

import torch
from torch import nn, optim
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import dataloader, DataLoader
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from data_function_1 import label_to_binary
from get_config import get_config
from model import DeepRX

args = get_config()
batch_size = args.batch_size
epoch = args.epoch
lr = args.lr
out_channel = 4
in_channel = args.in_channel

print("开始生成数据")
# train_dir , test_dir, val_dir = generate_data(args)

train_dir = "2025_02_28_18_46_09_Train_100000TTI_4mod_2Nr_0MAXDOP_10SNR.pth"
# test_dir = ""
val_dir = "2025_02_28_18_46_15_Val_1000TTI_4mod_2Nr_0MAXDOP_10SNR.pth"

train_dataset = torch.load(f'.\\data\\{train_dir}',weights_only=False)
# test_dataset = torch.load(f'./data/{test_dir}',weights_only=False)
val_dataset = torch.load(f'.\\data\\{val_dir}',weights_only=False)
train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
# test_loader = DataLoader(test_dataset, batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size, shuffle=True)
print(len(val_dataset))
dataset_val_size = len(val_dataset)*14*12

writer = SummaryWriter("../logs")
model = DeepRX(in_channel, out_channel)
# loss_fn = torch.nn.CrossEntropyLoss()
# loss_fn = nn.BCEWithLogitsLoss()  # 适用于未经过 Sigmoid 的 logits
loss_fn = nn.BCELoss()  # 适用于经过 Sigmoid 的概率
if torch.cuda.is_available():
    model = model.cuda()
    loss_fn = loss_fn.cuda()
print(model)
    # 优化器配置（严格按论文参数）
optimizer = optim.AdamW(
    model.parameters(),
    lr=1e-4,              # 初始学习率
    weight_decay=1e-5      # 权重衰减（与论文一致）
)


def lr_lambda(current_step):
    warmup_steps = 800  # 预热步数（论文800 iterations）
    total_steps = 30000  # 总步数（论文30k iterations）
    if current_step < warmup_steps:
        return float(current_step) / float(max(1, warmup_steps))  # 线性预热
    return max(0.0, float(total_steps - current_step) / float(max(1, total_steps - warmup_steps))) # 线性衰减
scheduler = LambdaLR(optimizer, lr_lambda)



    # 训练步骤开始
start_time_train = time.time()
total_train_step = 0
total_val_step = 0
for i in range(epoch):
    start_time_epoch = time.time()
    print("-----第{}轮训练开始-----".format(i+1))
    # 训练步骤开始
    model.train() # 训练模式，会启用BatchNormalization和Dropout
    for data in train_loader:
        rx, targets = data # 取出一个batch的数据
        targets = label_to_binary(targets) # 标签转换为二进制形式
        targets = targets.long()
        if torch.cuda.is_available():
            rx = rx.cuda()
            targets = targets.cuda()
        outputs = model(rx) # 前向传播
        loss = loss_fn(outputs, targets) # 计算损失函数
        # 优化器优化模型
        optimizer.zero_grad()  # 梯度清零
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        # scheduler.step()  # 更新学习率
        total_train_step += 1  # 训练次数加1
        if total_train_step % 100 == 0: # 每100次打印一次
            print("训练次数：{}，Loss：{}".format(total_train_step, loss.item()))
            writer.add_scalar("train_loss", loss.item(), total_train_step)

    total_test_loss = 0
    total_accuracy = 0
    model.eval() # 测试模式，不会启用BatchNormalization和Dropout
    with torch.no_grad(): # 测试模式
        for data in val_loader:
            rx, targets = data
            targets = targets.long()
            if torch.cuda.is_available():
                rx = rx.cuda()
                targets = targets.cuda()
            outputs = model(rx)
            # print(outputs.shape)
            loss = loss_fn(outputs, targets)
            total_test_loss += loss.item()
            accuracy = ((outputs > 0.5).int() == targets).sum() # 计算准确率
            total_accuracy += accuracy # 计算准确率
    print("整体测试集上的正确率：{}".format(total_accuracy / dataset_val_size))
    print("整体测试集上的Loss：{}".format(total_test_loss))
    writer.add_scalar("test_loss", total_test_loss, total_val_step)
    writer.add_scalar("test_accuracy", total_accuracy / dataset_val_size, total_val_step)
    total_val_step += 1
    if (i+1) % 50 == 0:
        torch.save(model.state_dict(), f"./model_save/model_{i+1}_loss{total_test_loss}_accuracy_{total_accuracy / dataset_val_size}.pth") # 保存模型
        print("模型已保存")
    end_time_ = time.time()
    print("第{}次训练时间：{}".format(i+1,end_time_ - start_time_epoch))

end_time = time.time()
print("总训练时间：{}".format(end_time - start_time_train))
writer.close() # 关闭tensorboard
