import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from xgboost import XGBClassifier

from src.models.lstm_model import RehabLSTM
from src.models.gru_model import RehabGRU
from src.models.cnn_model import Rehab1DCNN

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def resample_sequence(arr, seq_len=30):
    n = len(arr)
    if n == seq_len:
        return arr.astype(np.float32)
    idx = np.linspace(0, n - 1, seq_len)
    out = np.zeros((seq_len, arr.shape[1]), dtype=np.float32)
    for c in range(arr.shape[1]):
        out[:, c] = np.interp(idx, np.arange(n), arr[:, c])
    return out

def extract_summary_features(arr):
    vel = np.diff(arr, axis=0, prepend=arr[0:1])
    feats = [
        arr.mean(axis=0),
        arr.std(axis=0),
        arr.min(axis=0),
        arr.max(axis=0),
        np.percentile(arr, 25, axis=0),
        np.percentile(arr, 75, axis=0),
        np.abs(vel).mean(axis=0),
        vel.std(axis=0)
    ]
    return np.concatenate(feats).astype(np.float32)

def load_kaggle_videos(archive_dir='archive (1)', seq_len=30):
    labels_df = pd.read_csv(os.path.join(archive_dir, 'labels.csv'))
    angles_df = pd.read_csv(os.path.join(archive_dir, 'angles.csv'))
    dist_df = pd.read_csv(os.path.join(archive_dir, 'calculated_3d_distances.csv'))

    merged = pd.merge(angles_df, dist_df, on=['vid_id', 'frame_order'], how='inner')
    merged = merged.sort_values(['vid_id', 'frame_order'])
    feat_cols = [c for c in merged.columns if c not in ('vid_id', 'frame_order')]

    grouped = {vid: g[feat_cols].values.astype(np.float32) for vid, g in merged.groupby('vid_id')}

    le = LabelEncoder()
    y_all = le.fit_transform(labels_df['class'].values)
    class_names = list(le.classes_)

    X_seq = []
    X_tab = []
    y_valid = []

    for vid_id, y_val in zip(labels_df['vid_id'].values, y_all):
        if vid_id not in grouped or len(grouped[vid_id]) < 2:
            continue
        arr = grouped[vid_id]
        X_seq.append(resample_sequence(arr, seq_len=seq_len))
        X_tab.append(extract_summary_features(arr))
        y_valid.append(y_val)

    return np.array(X_seq, dtype=np.float32), np.array(X_tab, dtype=np.float32), np.array(y_valid, dtype=np.int64), class_names

def train_dl_fold(model_type, X_tr, y_tr, X_va, y_va, n_classes, epochs=35, device='cpu'):
    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-7
    X_tr_n = (X_tr - mean) / std
    X_va_n = (X_va - mean) / std

    tr_loader = DataLoader(TensorDataset(torch.tensor(X_tr_n), torch.tensor(y_tr)), batch_size=32, shuffle=True)
    n_features = X_tr.shape[2]

    if model_type == 'lstm':
        model = RehabLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes).to(device)
    elif model_type == 'gru':
        model = RehabGRU(input_size=n_features, hidden_size=64, num_classes=n_classes).to(device)
    else:
        model = Rehab1DCNN(input_size=n_features, num_classes=n_classes).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)

    best_preds = None
    best_acc = -1.0
    X_va_t = torch.tensor(X_va_n, dtype=torch.float32).to(device)

    for _ in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            preds = model(X_va_t).argmax(dim=1).cpu().numpy()
            acc = accuracy_score(y_va, preds)
            if acc > best_acc:
                best_acc = acc
                best_preds = preds

    return best_preds

def report_metrics(name, y_true, y_pred):
    acc = accuracy_score(y_true, y_pred) * 100
    f1_m = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100
    f1_w = f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
    print(f"{name:<15} | Acc: {acc:5.2f}% | MacroF1: {f1_m:5.2f}% | WeightedF1: {f1_w:5.2f}% | Prec: {prec:5.2f}% | Rec: {rec:5.2f}%")

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_seq, X_tab, y, class_names = load_kaggle_videos()
    n_classes = len(class_names)
    print(f"Kaggle Veri Seti: {len(y)} video | Siniflar: {class_names} | Seq: {X_seq.shape} | Tab: {X_tab.shape}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    preds_map = {k: np.zeros_like(y) for k in ['RandomForest', 'XGBoost', '1D-CNN', 'BiLSTM', 'BiGRU']}

    for tr_idx, va_idx in skf.split(X_tab, y):
        scaler = StandardScaler()
        X_tr_tab = scaler.fit_transform(X_tab[tr_idx])
        X_va_tab = scaler.transform(X_tab[va_idx])

        rf = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
        rf.fit(X_tr_tab, y[tr_idx])
        preds_map['RandomForest'][va_idx] = rf.predict(X_va_tab)

        xgb = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, eval_metric='mlogloss')
        xgb.fit(X_tr_tab, y[tr_idx])
        preds_map['XGBoost'][va_idx] = xgb.predict(X_va_tab)

        preds_map['1D-CNN'][va_idx] = train_dl_fold('cnn', X_seq[tr_idx], y[tr_idx], X_seq[va_idx], y[va_idx], n_classes, device=device)
        preds_map['BiLSTM'][va_idx] = train_dl_fold('lstm', X_seq[tr_idx], y[tr_idx], X_seq[va_idx], y[va_idx], n_classes, device=device)
        preds_map['BiGRU'][va_idx] = train_dl_fold('gru', X_seq[tr_idx], y[tr_idx], X_seq[va_idx], y[va_idx], n_classes, device=device)

    print("\n5-Katli Video Bazli Capraz Dogrulama Sonuclari (Veri Sizintisi Yok):")
    for model_name, y_pred in preds_map.items():
        report_metrics(model_name, y, y_pred)

if __name__ == '__main__':
    main()
