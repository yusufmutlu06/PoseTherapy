import os
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    cohen_kappa_score,
    roc_auc_score
)
from xgboost import XGBClassifier

from src.models.lstm_model import RehabLSTM
from src.models.gru_model import RehabGRU
from src.models.cnn_model import Rehab1DCNN
from src.models.cnn_lstm_model import RehabCNNLSTM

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
    vid_ids = []

    for vid_id, y_val in zip(labels_df['vid_id'].values, y_all):
        if vid_id not in grouped or len(grouped[vid_id]) < 2:
            continue
        arr = grouped[vid_id]
        X_seq.append(resample_sequence(arr, seq_len=seq_len))
        X_tab.append(extract_summary_features(arr))
        y_valid.append(y_val)
        vid_ids.append(vid_id)

    return (
        np.array(X_seq, dtype=np.float32),
        np.array(X_tab, dtype=np.float32),
        np.array(y_valid, dtype=np.int64),
        class_names,
        vid_ids
    )

def build_dl_model(model_type, n_features, n_classes):
    if model_type == 'lstm':
        return RehabLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif model_type == 'gru':
        return RehabGRU(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif model_type == 'cnn_lstm':
        return RehabCNNLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    return Rehab1DCNN(input_size=n_features, num_classes=n_classes)

def train_dl_fold(model_type, X_tr, y_tr, X_te, n_classes, epochs=45, device='cpu', seed=42):
    set_seed(seed)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    in_tr_idx, in_va_idx = next(sss.split(X_tr, y_tr))

    X_in_tr, y_in_tr = X_tr[in_tr_idx], y_tr[in_tr_idx]
    X_in_va, y_in_va = X_tr[in_va_idx], y_tr[in_va_idx]

    mean = X_in_tr.mean(axis=(0, 1), keepdims=True)
    std = X_in_tr.std(axis=(0, 1), keepdims=True) + 1e-7
    X_in_tr_n = (X_in_tr - mean) / std
    X_in_va_n = (X_in_va - mean) / std
    X_te_n = (X_te - mean) / std

    tr_loader = DataLoader(
        TensorDataset(torch.tensor(X_in_tr_n, dtype=torch.float32), torch.tensor(y_in_tr, dtype=torch.long)),
        batch_size=32,
        shuffle=True
    )
    n_features = X_tr.shape[2]
    model = build_dl_model(model_type, n_features, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    X_va_t = torch.tensor(X_in_va_n, dtype=torch.float32).to(device)
    y_va_t = torch.tensor(y_in_va, dtype=torch.long).to(device)
    X_te_t = torch.tensor(X_te_n, dtype=torch.float32).to(device)

    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float('inf')
    no_improve = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for _ in range(epochs):
        model.train()
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss_sum += loss.item() * xb.size(0)
            tr_correct += (out.argmax(dim=1) == yb).sum().item()
            tr_total += xb.size(0)

        model.eval()
        with torch.no_grad():
            va_out = model(X_va_t)
            va_loss = float(criterion(va_out, y_va_t).item())
            va_acc = float((va_out.argmax(dim=1) == y_va_t).float().mean().item())

        scheduler.step(va_loss)
        history['train_loss'].append(tr_loss_sum / max(1, tr_total))
        history['val_loss'].append(va_loss)
        history['train_acc'].append(tr_correct / max(1, tr_total))
        history['val_acc'].append(va_acc)

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 12:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(X_te_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

    return preds, probs, history

def report_metrics(name, y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred) * 100
    f1_m = f1_score(y_true, y_pred, average='macro', zero_division=0) * 100
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0) * 100
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0) * 100
    kappa = cohen_kappa_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro') * 100
    print(f"{name:<12} | Acc: {acc:5.2f}% | Prec: {prec:5.2f}% | Rec: {rec:5.2f}% | MacroF1: {f1_m:5.2f}% | Kappa: {kappa:.4f} | AUC: {auc:5.2f}%")

def main():
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    X_seq, X_tab, y, class_names, _ = load_kaggle_videos()
    n_classes = len(class_names)
    print(f"Kaggle Veri Seti: {len(y)} video | Siniflar: {class_names} | Seq: {X_seq.shape} | Tab: {X_tab.shape}")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_names = ['1D-CNN', 'BiLSTM', 'BiGRU', 'CNN-BiLSTM', 'XGBoost']
    preds_map = {k: np.zeros_like(y) for k in model_names}
    probs_map = {k: np.zeros((len(y), n_classes), dtype=np.float32) for k in model_names}

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_tab, y)):
        scaler = StandardScaler()
        X_tr_tab = scaler.fit_transform(X_tab[tr_idx])
        X_te_tab = scaler.transform(X_tab[te_idx])

        xgb = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, eval_metric='mlogloss')
        xgb.fit(X_tr_tab, y[tr_idx])
        preds_map['XGBoost'][te_idx] = xgb.predict(X_te_tab)
        probs_map['XGBoost'][te_idx] = xgb.predict_proba(X_te_tab)

        for label, mtype in [('1D-CNN', 'cnn'), ('BiLSTM', 'lstm'), ('BiGRU', 'gru'), ('CNN-BiLSTM', 'cnn_lstm')]:
            pr, pb, _ = train_dl_fold(mtype, X_seq[tr_idx], y[tr_idx], X_seq[te_idx], n_classes, device=device, seed=42 + fold_idx)
            preds_map[label][te_idx] = pr
            probs_map[label][te_idx] = pb

    print("\n5-Katli Video Bazli Capraz Dogrulama Sonuclari (Ic Dogrulama ile Sifir Veri Sizintisi):")
    for model_name in model_names:
        report_metrics(model_name, y, preds_map[model_name], probs_map[model_name])

if __name__ == '__main__':
    main()
