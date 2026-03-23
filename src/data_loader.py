import pandas as pd

def load_data(file_path):
    """Hàm load dữ liệu giao dịch Amazon"""
    return pd.read_csv(file_path)