


class get_config():
    def __init__(self):
        self.num_symbols = 14   # 一个tti的OFDM符号数
        self.num_subcarriers = 12   # 子载波数
        self.modulation_type = 4   # 调制类型
        self.num_rx_antennas = 2    # 接收天线数
        self.max_dop = 0  # 最大多普勒频移
        self.snr_db = 10    # 信噪比
        self.num_tti_train = int(1e5)     # 生成tti数
        self.num_tti_test = int(10)
        self.num_tti_val = int(1e3)

        self.batch_size = 50
        self.epoch = 150
        self.lr = 1e-3
        self.in_channel = (2*self.num_rx_antennas+1)*2