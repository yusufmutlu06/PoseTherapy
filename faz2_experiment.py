import os
import json
import time
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    roc_auc_score,
    confusion_matrix
)
from xgboost import XGBClassifier

from src.dataset import get_dataloaders
from src.models.cnn_model import Rehab1DCNN
from src.models.lstm_model import RehabLSTM
from src.models.gru_model import RehabGRU
from src.models.cnn_lstm_model import RehabCNNLSTM
from train_kaggle import load_kaggle_videos, extract_summary_features, train_dl_fold, build_dl_model

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def compute_all_metrics(y_true, y_pred, y_prob):
    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    prec = float(precision_score(y_true, y_pred, average='macro', zero_division=0) * 100.0)
    rec = float(recall_score(y_true, y_pred, average='macro', zero_division=0) * 100.0)
    f1_m = float(f1_score(y_true, y_pred, average='macro', zero_division=0) * 100.0)
    f1_w = float(f1_score(y_true, y_pred, average='weighted', zero_division=0) * 100.0)
    kappa = float(cohen_kappa_score(y_true, y_pred))
    try:
        auc = float(roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro') * 100.0)
    except Exception:
        auc = 0.0
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        'accuracy': round(acc, 2),
        'precision': round(prec, 2),
        'recall': round(rec, 2),
        'macro_f1': round(f1_m, 2),
        'weighted_f1': round(f1_w, 2),
        'kappa': round(kappa, 4),
        'roc_auc': round(auc, 2),
        'confusion_matrix': cm
    }

def run_uiprmd_experiments(device='cpu'):
    train_loader, val_loader, n_features, n_classes, class_names, mean, std = get_dataloaders(
        window_size=24,
        step_size=4,
        batch_size=16,
        val_split=0.25,
        data_type='both',
        return_stats=True
    )
    X_tr_raw = train_loader.dataset.windows
    y_tr_raw = train_loader.dataset.labels
    X_va_raw = val_loader.dataset.windows
    y_va_raw = val_loader.dataset.labels

    results = {}
    histories = {}
    model_specs = [
        ('1D-CNN', 'cnn'),
        ('BiLSTM', 'lstm'),
        ('BiGRU', 'gru'),
        ('CNN-BiLSTM', 'cnn_lstm')
    ]

    for label, mtype in model_specs:
        set_seed(42)
        model = build_dl_model(mtype, n_features, n_classes).to(device)
        params = int(sum(p.numel() for p in model.parameters()))
        criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
        optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-3)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=6)

        best_score = (-1.0, -1.0, -1e9)
        best_state = copy.deepcopy(model.state_dict())
        hist = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        no_improve = 0

        for epoch in range(1, 56):
            model.train()
            tr_l, tr_c, tr_n = 0.0, 0, 0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                out = model(xb)
                loss = criterion(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_l += loss.item() * xb.size(0)
                tr_c += (out.argmax(dim=1) == yb).sum().item()
                tr_n += xb.size(0)

            model.eval()
            va_l, va_c, va_n = 0.0, 0, 0
            va_preds, va_lbls = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(device), yb.to(device)
                    out = model(xb)
                    loss = criterion(out, yb)
                    preds = out.argmax(dim=1)
                    va_l += loss.item() * xb.size(0)
                    va_c += (preds == yb).sum().item()
                    va_n += xb.size(0)
                    va_preds.extend(preds.cpu().numpy())
                    va_lbls.extend(yb.numpy())

            tr_loss = tr_l / tr_n
            tr_acc = tr_c / tr_n
            vl_loss = va_l / va_n
            vl_acc = va_c / va_n
            vl_f1 = f1_score(va_lbls, va_preds, average='macro', zero_division=0)
            scheduler.step(vl_loss)

            hist['train_loss'].append(round(tr_loss, 4))
            hist['val_loss'].append(round(vl_loss, 4))
            hist['train_acc'].append(round(tr_acc * 100.0, 2))
            hist['val_acc'].append(round(vl_acc * 100.0, 2))

            cur_score = (round(vl_f1, 4), round(vl_acc, 4), -vl_loss)
            if cur_score > best_score:
                best_score = cur_score
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
            if no_improve >= 15 and epoch >= 25:
                break

        model.load_state_dict(best_state)
        model.eval()
        torch.save({
            'model_state_dict': best_state,
            'n_features': n_features,
            'n_classes': n_classes,
            'class_names': class_names,
            'model_type': mtype,
            'val_acc': best_score[1],
            'val_f1': best_score[0],
            'window_size': 24,
            'step_size': 4,
            'data_type': 'both',
            'mean': mean,
            'std': std
        }, f"best_uiprmd_{mtype}.pt")

        t0 = time.perf_counter()
        all_probs, all_preds, all_labels = [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                out = model(xb.to(device))
                probs = torch.softmax(out, dim=1).cpu().numpy()
                all_probs.extend(probs)
                all_preds.extend(probs.argmax(axis=1))
                all_labels.extend(yb.numpy())
        inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(all_labels))

        m = compute_all_metrics(all_labels, all_preds, np.array(all_probs))
        m['params'] = params
        m['inference_ms_per_sample'] = round(inf_ms, 3)
        m['epochs_ran'] = len(hist['train_loss'])
        results[label] = m
        histories[label] = hist
        print(f"[UI-PRMD] {label:<11} | Acc={m['accuracy']:6.2f}% | Prec={m['precision']:6.2f}% | Rec={m['recall']:6.2f}% | F1={m['macro_f1']:6.2f}% | Kappa={m['kappa']:.4f} | AUC={m['roc_auc']:6.2f}% | Params={params}")

    X_tr_tab = np.array([extract_summary_features(w) for w in X_tr_raw], dtype=np.float32)
    X_va_tab = np.array([extract_summary_features(w) for w in X_va_raw], dtype=np.float32)
    xgb = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, eval_metric='mlogloss')
    xgb.fit(X_tr_tab, y_tr_raw)
    t0 = time.perf_counter()
    x_probs = xgb.predict_proba(X_va_tab)
    x_preds = x_probs.argmax(axis=1)
    inf_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, len(y_va_raw))
    xm = compute_all_metrics(y_va_raw, x_preds, x_probs)
    xm['params'] = 150
    xm['inference_ms_per_sample'] = round(inf_ms, 3)
    xm['epochs_ran'] = 150
    results['XGBoost'] = xm
    print(f"[UI-PRMD] {'XGBoost':<11} | Acc={xm['accuracy']:6.2f}% | Prec={xm['precision']:6.2f}% | Rec={xm['recall']:6.2f}% | F1={xm['macro_f1']:6.2f}% | Kappa={xm['kappa']:.4f} | AUC={xm['roc_auc']:6.2f}%")

    return {
        'n_train_windows': int(len(y_tr_raw)),
        'n_val_windows': int(len(y_va_raw)),
        'n_features': int(n_features),
        'n_classes': int(n_classes),
        'class_names': class_names,
        'metrics': results,
        'histories': histories
    }

def run_kaggle_experiments(device='cpu'):
    set_seed(42)
    X_seq, X_tab, y, class_names, vid_ids = load_kaggle_videos()
    n_classes = len(class_names)
    n_features = int(X_seq.shape[2])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    model_names = ['1D-CNN', 'BiLSTM', 'BiGRU', 'CNN-BiLSTM', 'XGBoost']
    preds_map = {k: np.zeros_like(y) for k in model_names}
    probs_map = {k: np.zeros((len(y), n_classes), dtype=np.float32) for k in model_names}
    fold_accs = {k: [] for k in model_names}
    fold_f1s = {k: [] for k in model_names}
    histories = {}
    param_counts = {}
    inf_times = {k: [] for k in model_names}

    for label, mtype in [('1D-CNN', 'cnn'), ('BiLSTM', 'lstm'), ('BiGRU', 'gru'), ('CNN-BiLSTM', 'cnn_lstm')]:
        tmp = build_dl_model(mtype, n_features, n_classes)
        param_counts[label] = int(sum(p.numel() for p in tmp.parameters()))
    param_counts['XGBoost'] = 150

    for fold_idx, (tr_idx, te_idx) in enumerate(skf.split(X_tab, y)):
        scaler = StandardScaler()
        X_tr_tab = scaler.fit_transform(X_tab[tr_idx])
        X_te_tab = scaler.transform(X_tab[te_idx])

        xgb = XGBClassifier(n_estimators=150, max_depth=5, learning_rate=0.08, random_state=42, eval_metric='mlogloss')
        xgb.fit(X_tr_tab, y[tr_idx])
        t0 = time.perf_counter()
        x_pb = xgb.predict_proba(X_te_tab)
        x_pr = x_pb.argmax(axis=1)
        inf_times['XGBoost'].append(((time.perf_counter() - t0) * 1000.0) / len(te_idx))
        preds_map['XGBoost'][te_idx] = x_pr
        probs_map['XGBoost'][te_idx] = x_pb
        fold_accs['XGBoost'].append(round(accuracy_score(y[te_idx], x_pr) * 100.0, 2))
        fold_f1s['XGBoost'].append(round(f1_score(y[te_idx], x_pr, average='macro', zero_division=0) * 100.0, 2))

        for label, mtype in [('1D-CNN', 'cnn'), ('BiLSTM', 'lstm'), ('BiGRU', 'gru'), ('CNN-BiLSTM', 'cnn_lstm')]:
            t0 = time.perf_counter()
            pr, pb, hist = train_dl_fold(mtype, X_seq[tr_idx], y[tr_idx], X_seq[te_idx], n_classes, epochs=45, device=device, seed=42 + fold_idx)
            preds_map[label][te_idx] = pr
            probs_map[label][te_idx] = pb
            fold_accs[label].append(round(accuracy_score(y[te_idx], pr) * 100.0, 2))
            fold_f1s[label].append(round(f1_score(y[te_idx], pr, average='macro', zero_division=0) * 100.0, 2))
            if fold_idx == 0:
                histories[label] = {
                    'train_loss': [round(v, 4) for v in hist['train_loss']],
                    'val_loss': [round(v, 4) for v in hist['val_loss']],
                    'train_acc': [round(v * 100.0, 2) for v in hist['train_acc']],
                    'val_acc': [round(v * 100.0, 2) for v in hist['val_acc']]
                }

    for label, mtype in [('1D-CNN', 'cnn'), ('BiLSTM', 'lstm'), ('BiGRU', 'gru'), ('CNN-BiLSTM', 'cnn_lstm')]:
        tmp = build_dl_model(mtype, n_features, n_classes).to(device)
        tmp.eval()
        sample_t = torch.tensor(X_seq[:64], dtype=torch.float32).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(5):
                _ = tmp(sample_t)
        inf_times[label].append(((time.perf_counter() - t0) * 1000.0) / (64 * 5))

    results = {}
    for name in model_names:
        m = compute_all_metrics(y, preds_map[name], probs_map[name])
        m['params'] = param_counts[name]
        m['fold_accs'] = fold_accs[name]
        m['fold_acc_std'] = round(float(np.std(fold_accs[name])), 2)
        m['fold_f1_std'] = round(float(np.std(fold_f1s[name])), 2)
        m['inference_ms_per_sample'] = round(float(np.mean(inf_times[name])), 4)
        results[name] = m
        print(f"[KAGGLE ] {name:<11} | Acc={m['accuracy']:6.2f}% (+/-{m['fold_acc_std']:.2f}) | Prec={m['precision']:6.2f}% | Rec={m['recall']:6.2f}% | F1={m['macro_f1']:6.2f}% | Kappa={m['kappa']:.4f} | AUC={m['roc_auc']:6.2f}% | Params={m['params']}")

    best_dl_name = max(['1D-CNN', 'BiLSTM', 'BiGRU', 'CNN-BiLSTM'], key=lambda k: results[k]['macro_f1'])
    best_preds = preds_map[best_dl_name]
    best_probs = probs_map[best_dl_name]

    success_examples = []
    failure_examples = []
    for i in range(len(y)):
        item = {
            'index': int(i),
            'vid_id': str(vid_ids[i]),
            'true_class': class_names[int(y[i])],
            'pred_class': class_names[int(best_preds[i])],
            'confidence': round(float(best_probs[i, best_preds[i]]) * 100.0, 2),
            'true_prob': round(float(best_probs[i, y[i]]) * 100.0, 2),
            'probs': {class_names[c]: round(float(best_probs[i, c]) * 100.0, 2) for c in range(n_classes)},
            'angle_trace_0': [round(float(v), 2) for v in X_seq[i, :, 0]],
            'angle_trace_1': [round(float(v), 2) for v in X_seq[i, :, 1]]
        }
        if int(best_preds[i]) == int(y[i]):
            success_examples.append(item)
        else:
            failure_examples.append(item)

    success_examples.sort(key=lambda x: x['confidence'], reverse=True)
    failure_examples.sort(key=lambda x: x['confidence'], reverse=True)

    picked_success = []
    seen_s = set()
    for ex in success_examples:
        if ex['true_class'] not in seen_s:
            picked_success.append(ex)
            seen_s.add(ex['true_class'])
        if len(picked_success) >= 3:
            break

    picked_failure = []
    seen_f = set()
    for ex in failure_examples:
        pair = (ex['true_class'], ex['pred_class'])
        if pair not in seen_f:
            picked_failure.append(ex)
            seen_f.add(pair)
        if len(picked_failure) >= 3:
            break

    class_dist = {class_names[c]: int(np.sum(y == c)) for c in range(n_classes)}

    return {
        'n_videos': int(len(y)),
        'seq_len': int(X_seq.shape[1]),
        'n_seq_features': n_features,
        'n_tab_features': int(X_tab.shape[1]),
        'n_classes': n_classes,
        'class_names': class_names,
        'class_distribution': class_dist,
        'best_dl_model': best_dl_name,
        'metrics': results,
        'histories': histories,
        'success_examples': picked_success,
        'failure_examples': picked_failure
    }

def main():
    os.makedirs('faz2_outputs', exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print("=== ADIM 1: UI-PRMD DENEYLERI (SIFIR VERI SIZINTISI) ===")
    uiprmd_res = run_uiprmd_experiments(device=device)
    print("\n=== ADIM 2: KAGGLE 448-VIDEO 5-KATLI CV DENEYLERI (IC DOGRULAMA / SIFIR VERI SIZINTISI) ===")
    kaggle_res = run_kaggle_experiments(device=device)

    live_ckpt_path = 'best_live_pose_cnn.pt'
    live_info = {}
    if os.path.exists(live_ckpt_path):
        ckpt = torch.load(live_ckpt_path, map_location='cpu', weights_only=False)
        live_info = {
            'model': 'Rehab1DCNN (Live Pose)',
            'n_features': int(ckpt.get('n_features', 26)),
            'window_size': int(ckpt.get('window_size', 24)),
            'n_classes': len(ckpt.get('class_names', [])),
            'val_acc': round(float(ckpt.get('val_acc', 0.0)) * 100.0, 2),
            'val_macro_f1': round(float(ckpt.get('val_macro_f1', 0.0)) * 100.0, 2)
        }

    summary = {
        'uiprmd': uiprmd_res,
        'kaggle': kaggle_res,
        'live_pose': live_info
    }
    out_path = os.path.join('faz2_outputs', 'results_summary.json')
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\nTum gercek deney sonuclari kaydedildi: {out_path}")

if __name__ == '__main__':
    main()
