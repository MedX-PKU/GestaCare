import os
from pathlib import Path
import pandas as pd


def get_los_info(dataset_dir):
    path = Path(dataset_dir) / 'los_info.pkl'
    print(f"正在加载: {path}")
    los_info = pd.read_pickle(path)
    return los_info
