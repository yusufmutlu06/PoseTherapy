import os
import argparse
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, classification_report
from src.dataset import get_dataloaders
from src.models.lstm_model import RehabLSTM
from src.models.cnn_model import Rehab1DCNN
from src.models.gru_model import RehabGRU

def build_model(model_type, n_features, n_classes):
    if model_type.lower() == 'lstm':
        return RehabLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif model_type.lower() == 'cnn':
        return Rehab1DCNN(input_size=n_features, num_classes=n_classes)
    elif model_type.lower() == 'gru':
        return RehabGRU(input_size=n_features, hidden_size=64, num_classes=n_classes)
    raise ValueError("Gecersiz model")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'cnn', 'gru'])
    parser.add_argument('--model_path', type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_filename = args.model_path or f"best_uiprmd_{args.model}.pt"

    if not os.path.exists(model_filename):
        raise FileNotFoundError(f"Model dosyasi bulunamadi: {model_filename}")

    checkpoint = torch.load(model_filename, map_location=device, weights_only=False)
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

    model = build_model(args.model, n_features, n_classes).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X, y in val_loader:
            X = X.to(device)
            out = model(X)
            preds = out.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1_w = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1_m = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    prec = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    rec = recall_score(all_labels, all_preds, average='macro', zero_division=0)

    print(f"Model: {model_filename}")
    print(f"Dogruluk (Accuracy): {acc:.4f}")
    print(f"Macro F1 Skoru:      {f1_m:.4f}")
    print(f"Agirlikli F1 Skoru:  {f1_w:.4f}")
    print(f"Precision (Macro):   {prec:.4f}")
    print(f"Recall (Macro):      {rec:.4f}")
    print("\nSiniflandirma Raporu:")
    unique_labels = sorted(set(all_labels))
    target_names = [class_names[i] for i in unique_labels]
    print(classification_report(all_labels, all_preds, labels=unique_labels, target_names=target_names, zero_division=0))

if __name__ == '__main__':
    main()
