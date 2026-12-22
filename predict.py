import os
import argparse
import torch
import numpy as np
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
    if model_type.lower() == 'lstm':
        return RehabLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif model_type.lower() == 'gru':
        return RehabGRU(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif model_type.lower() == 'cnn':
        return Rehab1DCNN(input_size=n_features, num_classes=n_classes)
    elif model_type.lower() == 'cnn_lstm':
        return RehabCNNLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    raise ValueError("Gecersiz model")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'gru', 'cnn', 'cnn_lstm'])
    parser.add_argument('--file', type=str, default='data/m07_s01_e01_angles.txt')
    args = parser.parse_args()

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

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = f"best_uiprmd_{args.model}.pt"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model bulunamadi: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    is_dict = isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint
    state = checkpoint['model_state_dict'] if is_dict else checkpoint
    n_features = checkpoint.get('n_features', 66) if is_dict else 66
    window_size = checkpoint.get('window_size', 30) if is_dict else 30
    data_type = checkpoint.get('data_type', 'angles') if is_dict else 'angles'
    saved_mean = checkpoint.get('mean', None) if is_dict else None
    saved_std = checkpoint.get('std', None) if is_dict else None

    model = build_model(args.model, n_features=n_features, n_classes=len(class_names)).to(device)
    model.load_state_dict(state)
    model.eval()

    if data_type == 'both':
        data = load_paired_sample(args.file, apply_filter=True)
    else:
        raw_data = load_uiprmd_file(args.file)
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

    print(f"Test Dosyasi: {args.file}")
    print(f"Tahmin Edilen Hareket: {class_names[pred_idx]}")
    print(f"Guven: %{probs[pred_idx] * 100:.2f}")

if __name__ == '__main__':
    main()
