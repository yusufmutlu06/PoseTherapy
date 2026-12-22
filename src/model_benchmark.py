import os
import time
import glob
import torch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from src.dataset import get_dataloaders
from src.models.lstm_model import RehabLSTM
from src.models.gru_model import RehabGRU
from src.models.cnn_model import Rehab1DCNN
from src.models.cnn_lstm_model import RehabCNNLSTM
from src.data_preprocessing import (
    load_uiprmd_file,
    interpolate_missing_values,
    apply_moving_average_filter,
    load_paired_sample
)

def build_model(model_type, n_features, n_classes):
    t = model_type.lower()
    if t == 'lstm':
        return RehabLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif t == 'gru':
        return RehabGRU(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif t == 'cnn':
        return Rehab1DCNN(input_size=n_features, num_classes=n_classes)
    elif t == 'cnn_lstm':
        return RehabCNNLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    raise ValueError("Gecersiz model")

def evaluate_all_models():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    results = []

    for model_type in ['lstm', 'gru', 'cnn', 'cnn_lstm']:
        model_path = f"best_uiprmd_{model_type}.pt"
        if not os.path.exists(model_path):
            continue

        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        is_dict = isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint
        state_dict = checkpoint['model_state_dict'] if is_dict else checkpoint
        win_size = checkpoint.get('window_size', 30) if is_dict else 30
        step_size = checkpoint.get('step_size', 5) if is_dict else 5
        data_type = checkpoint.get('data_type', 'angles') if is_dict else 'angles'

        _, val_loader, n_features, n_classes, class_names = get_dataloaders(
            window_size=win_size,
            step_size=step_size,
            data_type=data_type
        )

        model = build_model(model_type, n_features, n_classes).to(device)
        model.load_state_dict(state_dict)
        model.eval()

        param_count = sum(p.numel() for p in model.parameters())
        all_preds = []
        all_labels = []

        t0 = time.perf_counter()
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                out = model(X)
                preds = out.argmax(dim=1).cpu().numpy()
                all_preds.extend(preds)
                all_labels.extend(y.numpy())
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        acc = float(accuracy_score(all_labels, all_preds))
        f1 = float(f1_score(all_labels, all_preds, average='macro', zero_division=0))
        cm = confusion_matrix(all_labels, all_preds).tolist()

        results.append({
            "model": model_type.upper(),
            "file": model_path,
            "accuracy": round(acc * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "params": int(param_count),
            "inference_ms": round(elapsed_ms, 2),
            "confusion_matrix": cm,
            "class_names": class_names
        })

    return results

def list_sample_files():
    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    files = sorted(glob.glob(os.path.join(data_dir, '*_angles.txt')))
    return [os.path.basename(f) for f in files]

def predict_sample_file(model_type, filename):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = f"best_uiprmd_{model_type.lower()}.pt"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model bulunamadi: {model_path}")

    data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data'))
    filepath = os.path.join(data_dir, os.path.basename(filename))
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Veri dosyasi bulunamadi: {filename}")

    class_names = [
        "Derin Squat",
        "Engel Adimlama",
        "Duz Cizgi Lunge",
        "Yan Lunge",
        "Otur-Kalk",
        "Bacak Kaldirma",
        "Omuz Abduksiyon",
        "Omuz Ekstansiyon",
        "Omuz Rotasyonu",
        "Omuz Skapsiyon"
    ]

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    is_dict = isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint
    state = checkpoint['model_state_dict'] if is_dict else checkpoint
    n_features = checkpoint.get('n_features', 66) if is_dict else 66
    window_size = checkpoint.get('window_size', 30) if is_dict else 30
    data_type = checkpoint.get('data_type', 'angles') if is_dict else 'angles'
    saved_mean = checkpoint.get('mean', None) if is_dict else None
    saved_std = checkpoint.get('std', None) if is_dict else None

    model = build_model(model_type, n_features=n_features, n_classes=len(class_names)).to(device)
    model.load_state_dict(state)
    model.eval()

    if data_type == 'both':
        data = load_paired_sample(filepath, apply_filter=True)
    else:
        raw_data = load_uiprmd_file(filepath)
        data = interpolate_missing_values(raw_data)
        data = apply_moving_average_filter(data)

    if len(data) < window_size:
        pad = np.pad(data, ((0, window_size - len(data)), (0, 0)), mode='edge')
        inp = pad[:window_size]
    else:
        inp = data[:window_size]

    if saved_mean is not None and saved_std is not None:
        inp = (inp - saved_mean[0]) / saved_std[0]
    else:
        inp = (inp - inp.mean(axis=0, keepdims=True)) / (inp.std(axis=0, keepdims=True) + 1e-7)

    tensor = torch.tensor(inp, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        out = model(tensor)
        probs = torch.softmax(out, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))

    top_probs = []
    for i, name in enumerate(class_names):
        top_probs.append({"name": name, "prob": round(float(probs[i]) * 100, 2)})
    top_probs.sort(key=lambda x: x["prob"], reverse=True)

    return {
        "file": os.path.basename(filepath),
        "model": model_type.upper(),
        "prediction": class_names[pred_idx],
        "confidence": round(float(probs[pred_idx]) * 100, 2),
        "probabilities": top_probs[:5]
    }
