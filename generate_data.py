from DeepRX_zqy.data_function import generate_dataset
from DeepRX_zqy.get_config import get_config

def generate_data(args):
    # args = get_config()
    num_symbols = args.num_symbols
    num_subcarriers = args.num_subcarriers
    modulation_type = args.modulation_type
    num_rx_antennas = args.num_rx_antennas
    max_dop = args.max_dop
    snr_db = args.snr_db
    num_tti_train = args.num_tti_train
    num_tti_test = args.num_tti_test
    num_tti_val = args.num_tti_val

    train_dir = generate_dataset(num_symbols, num_subcarriers, modulation_type, num_rx_antennas, max_dop, snr_db, num_tti_train,datatype="Train")
    test_dir = generate_dataset(num_symbols, num_subcarriers, modulation_type, num_rx_antennas, max_dop, snr_db, num_tti_test,datatype="Test")
    val_dir = generate_dataset(num_symbols, num_subcarriers, modulation_type, num_rx_antennas, max_dop, snr_db, num_tti_val,datatype="Val")

    return train_dir, test_dir, val_dir