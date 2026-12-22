import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from src.data_preprocessing import (
    load_uiprmd_data,
    interpolate_missing_values,
    apply_moving_average_filter
)

class RehabWindowDataset(Dataset):
    def __init__(self, windows, labels, n_features=132, window_size=24):
        if len(windows) > 0:
            self.windows = np.array(windows, dtype=np.float32)
            self.labels = np.array(labels, dtype=np.int64)
        else:
            self.windows = np.empty((0, window_size, n_features), dtype=np.float32)
            self.labels = np.empty((0,), dtype=np.int64)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, idx):
        return torch.tensor(self.windows[idx], dtype=torch.float32), torch.tensor(self.labels[idx], dtype=torch.long)

def extract_windows(seq, label, window_size=24, step_size=4):
    windows, labels = [], []
    n_frames = len(seq)
    if n_frames < window_size:
        pad = np.pad(seq, ((0, window_size - n_frames), (0, 0)), mode='edge')
        windows.append(pad)
        labels.append(label)
    else:
        for start in range(0, n_frames - window_size + 1, step_size):
            windows.append(seq[start:start + window_size])
            labels.append(label)
    return windows, labels

def get_dataloaders(
    data_dir=None,
    window_size=24,
    step_size=4,
    batch_size=16,
    val_split=0.25,
    data_type='both',
    return_stats=False
):
    if data_dir is None:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    X_list, y_list, class_names = load_uiprmd_data(data_dir, data_type=data_type, apply_filter=False)
    n_features = X_list[0].shape[1]

    train_windows, train_labels = [], []
    val_windows, val_labels = [], []

    for seq, label in zip(X_list, y_list):
        n = len(seq)
        split_point = int(n * (1.0 - val_split))
        train_seq = apply_moving_average_filter(interpolate_missing_values(seq[:split_point]))
        val_seq = apply_moving_average_filter(interpolate_missing_values(seq[split_point:]))

        tw, tl = extract_windows(train_seq, label, window_size, step_size)
        vw, vl = extract_windows(val_seq, label, window_size, step_size)

        train_windows.extend(tw)
        train_labels.extend(tl)
        val_windows.extend(vw)
        val_labels.extend(vl)

    train_dataset = RehabWindowDataset(train_windows, train_labels, n_features=n_features, window_size=window_size)
    val_dataset = RehabWindowDataset(val_windows, val_labels, n_features=n_features, window_size=window_size)

    mean = np.zeros((1, 1, n_features), dtype=np.float32)
    std = np.ones((1, 1, n_features), dtype=np.float32)
    if len(train_dataset) > 0:
        mean = train_dataset.windows.mean(axis=(0, 1), keepdims=True)
        std = train_dataset.windows.std(axis=(0, 1), keepdims=True) + 1e-7
        train_dataset.windows = (train_dataset.windows - mean) / std
        if len(val_dataset) > 0:
            val_dataset.windows = (val_dataset.windows - mean) / std

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    n_classes = len(class_names)

    if return_stats:
        return train_loader, val_loader, n_features, n_classes, class_names, mean, std
    return train_loader, val_loader, n_features, n_classes, class_names
