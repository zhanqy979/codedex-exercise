import numpy as np
import torch
# from torchvision import transforms
import datetime

# 5G DMRS配置类型（示例：Type1，符号间隔=2）
def get_pilot_positions(symbol_idx, num_subcarriers=12):
    """根据符号索引返回导频子载波位置（Type1配置）"""
    if symbol_idx % 2 == 0:  # 每隔一个符号插入导频
        return [3, 9]  # 示例位置（需按标准调整）
    else:
        return []

def qam_modulate(bits, modulation_type):
    """QAM调制（简化示例）"""
    constellation = {
        4: [-1-1j, -1+1j, 1-1j, 1+1j],  # QPSK
        16: [x + 1j*y for x in [-3, -1, 1, 3] for y in [-3, -1, 1, 3]]  # 16-QAM
    }
    return np.array([constellation[modulation_type][b] for b in bits])


def generate_tti(num_symbols=14, num_subcarriers=12, modulation_type=16, num_rx_antennas=2):
    """生成一个TTI（14符号×12子载波）"""
    # 生成发送符号（含数据和导频）
    tx_grid = np.zeros((num_symbols, num_subcarriers), dtype=np.complex64)
    pilot_grid = np.zeros((num_symbols, num_subcarriers), dtype=np.complex64)
    data_bits = np.zeros((num_symbols, num_subcarriers), dtype=np.float64)

    for i in range(num_symbols):
        # 生成数据符号（16-QAM）
        data_bit = np.random.randint(0, modulation_type, num_subcarriers)
        tx_symbols = qam_modulate(data_bit, modulation_type)
        data_bits[i,:] = data_bit

        # 插入导频
        pilot_pos = get_pilot_positions(i,num_subcarriers)
        pilot_symbols = np.random.choice([1 + 1j, -1 + 1j, -1 - 1j, 1 - 1j], len(pilot_pos))  # QPSK导频
        tx_symbols[pilot_pos] = pilot_symbols
        tx_grid[i, :] = tx_symbols
        pilot_grid[i, pilot_pos] = pilot_symbols  # 导频位置矩阵

    return tx_grid, pilot_grid ,data_bits


def apply_time_varying_channel(tx_signal, snr_db=20, max_doppler=500):
    """应用时变多径信道（简化3GPP CDL模型）"""
    num_symbols, num_subcarriers = tx_signal.shape
    h_grid = np.zeros_like(tx_signal)

    # 生成时变信道（每个符号独立衰落）
    for i in range(num_symbols):
        # 多径信道（3径，瑞利衰落）
        h = (np.random.randn(3) + 1j * np.random.randn(3)) * np.exp(-np.arange(3) / 2.0)
        h /= np.sqrt(np.sum(np.abs(h) ** 2))  # 功率归一化
        h_grid[i, :] = np.fft.fft(h, num_subcarriers)  # 频域信道响应

    # 添加多普勒效应（简化：线性相位变化）
    t = np.linspace(0, 1, num_symbols)
    doppler_shift = np.exp(1j * 2 * np.pi * max_doppler * t)
    h_grid *= doppler_shift[:, np.newaxis]

    # 通过信道并加噪声
    rx_signal = tx_signal * h_grid
    signal_power = np.mean(np.abs(rx_signal) ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise = np.sqrt(noise_power / 2) * (np.random.randn(*rx_signal.shape) + 1j * np.random.randn(*rx_signal.shape))
    return rx_signal + noise, h_grid



# def generate_dataset(num_symbols, num_subcarriers, modulation_type, num_rx_antennas,max_dop ,snr_db,num_tti=1000):
def generate_dataset(num_symbols = 14, num_subcarriers = 12, modulation_type = 16, num_rx_antennas = 2, max_dop = 500, snr_db = 20,num_tti=1000,datatype="Train"):
    """生成符合论文要求的数据集"""
    dataset = []
    # data_bits = np.zeros((num_symbols, num_subcarriers,num_tti), dtype=np.complex64)
    for _ in range(num_tti):
        # 生成发送信号和导频网格
        tx_grid, pilot_grid ,data_bits= generate_tti(num_symbols, num_subcarriers, modulation_type, num_rx_antennas)

        # 通过时变信道（每个接收天线独立）
        rx_signals = []
        for _ in range(num_rx_antennas):
            rx_signal, _ = apply_time_varying_channel(tx_grid, snr_db, max_doppler=np.random.uniform(0, max_dop))
            rx_signals.append(rx_signal)
        rx_grid = np.stack(rx_signals, axis=-1)  # Shape: (14, 12, 2)

        # 构建输入特征：[Y, X_p, H_hat]
        pilot_grid = np.expand_dims(pilot_grid, 2)  # 导频网格
        raw_channel = rx_grid * np.conj(pilot_grid)  # 原始信道估计

        # 转换为PyTorch张量（实虚分离，通道维度）
        input_real = np.concatenate([np.real(rx_grid), np.real(pilot_grid), np.real(raw_channel)], axis=2)
        input_imag = np.concatenate([np.imag(rx_grid), np.imag(pilot_grid), np.imag(raw_channel)], axis=2)
        input_tensor = torch.FloatTensor(np.concatenate([input_real, input_imag], axis=2))  # Shape: (14,12,10)
        input_tensor = input_tensor.permute(2, 0, 1)  # 通道优先：(10,14,12)

        # 标签：发送符号的比特（示例简化，实际需展开为比特流）
        # labels = tx_grid.flatten()
        labels = data_bits
        dataset.append((input_tensor, labels))

    # 获取当前时间
    now = datetime.datetime.now()
    # 格式化输出
    now = now.strftime("%Y_%m_%d_%H_%M_%S")
    save_dir = f'./data/{now}_{datatype}_{num_tti}TTI_{modulation_type}mod_{num_rx_antennas}Nr_{max_dop}MAXDOP_{snr_db}SNR.pth'
    torch.save(dataset, save_dir)
    print("数据保存完毕")
    return save_dir

def label_to_binary(label):
    """将标签转换为二进制形式（示例简化，实际需根据具体情况）"""
    shifts = torch.tensor([8, 4, 2, 1], dtype=torch.uint8).view(4, 1, 1)  # 形状 (4, 1, 1)
    binary_tensor = ((label.unsqueeze(1) & shifts) > 0).byte()  # 形状 (100, 4, 14, 12)
    print(binary_tensor.shape)  # 输出: torch.Size([100, 4, 14, 12])

