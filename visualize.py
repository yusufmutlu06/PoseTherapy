import os
import argparse
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from src.dataset import get_dataloaders
from src.models.lstm_model import RehabLSTM
from src.models.gru_model import RehabGRU
from src.models.cnn_model import Rehab1DCNN
from src.models.cnn_lstm_model import RehabCNNLSTM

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
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_path = f"best_uiprmd_{args.model}.pt"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    is_dict = isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint
    state = checkpoint['model_state_dict'] if is_dict else checkpoint
    win_size = checkpoint.get('window_size', 30) if is_dict else 30
    step_size = checkpoint.get('step_size', 5) if is_dict else 5
    data_type = checkpoint.get('data_type', 'angles') if is_dict else 'angles'

    _, val_loader, n_features, n_classes, class_names = get_dataloaders(
        window_size=win_size,
        step_size=step_size,
        data_type=data_type
    )

    model = build_model(args.model, n_features, n_classes).to(device)
    model.load_state_dict(state)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in val_loader:
            X = X.to(device)
            out = model(X)
            all_preds.extend(out.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    unique_labels = sorted(set(all_labels))
    names = [class_names[i] for i in unique_labels]

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f"Karmasiklik Matrisi ({args.model.upper()})")
    plt.colorbar()
    tick_marks = np.arange(len(names))
    plt.xticks(tick_marks, names, rotation=45, ha='right')
    plt.yticks(tick_marks, names)

    for i in range(len(names)):
        for j in range(len(names)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.ylabel('Gercek Sinif')
    plt.xlabel('Tahmin Edilen Sinif')
    plt.tight_layout()
    save_path = f"confusion_matrix_{args.model}.png"
    plt.savefig(save_path)
    plt.close()
    print(f"Grafik kaydedildi: {save_path}")

if __name__ == '__main__':
    main()
