import torch

# 创建一个形状为 (100, 14, 12) 的随机整数张量（假设值在 0-15 之间）
tensor = torch.randint(0, 16, (100, 14, 12))

# 计算二进制表示
shifts = torch.tensor([8, 4, 2, 1], dtype=torch.uint8).view(4, 1, 1)  # 形状 (4, 1, 1)
binary_tensor = ((tensor.unsqueeze(1) & shifts) > 0).byte()  # 形状 (100, 4, 14, 12)

print(binary_tensor.shape)  # 输出: torch.Size([100, 4, 14, 12])
