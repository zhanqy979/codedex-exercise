import torch.optim as optim
from torch import nn
from torch.utils.data import DataLoader


def train():
    # 加载数据
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    # 初始化模型
    model = DeepRx()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()  # 假设标签已转换为比特

    # 训练循环
    for epoch in range(30):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)

            # 转换为比特标签（示例简化，实际需将符号映射为比特）
            bits = qam_symbols_to_bits(labels, modulation_order=16)  # 需自定义函数
            loss = criterion(outputs, bits)

            loss.backward()
            optimizer.step()

        # 验证步骤
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                outputs = model(inputs)
                bits = qam_symbols_to_bits(labels, modulation_order=16)
                val_loss += criterion(outputs, bits).item()
        print(f"Epoch {epoch + 1}, Val Loss: {val_loss / len(val_loader):.4f}")


if __name__ == "__main__":
    train()