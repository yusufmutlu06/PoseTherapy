import os
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import f1_score
from src.dataset import get_dataloaders
from src.models.lstm_model import RehabLSTM
from src.models.cnn_model import Rehab1DCNN
from src.models.gru_model import RehabGRU
from src.models.cnn_lstm_model import RehabCNNLSTM

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def build_model(model_type, n_features, n_classes):
    if model_type.lower() == 'lstm':
        return RehabLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif model_type.lower() == 'cnn':
        return Rehab1DCNN(input_size=n_features, num_classes=n_classes)
    elif model_type.lower() == 'gru':
        return RehabGRU(input_size=n_features, hidden_size=64, num_classes=n_classes)
    elif model_type.lower() == 'cnn_lstm':
        return RehabCNNLSTM(input_size=n_features, hidden_size=64, num_classes=n_classes)
    raise ValueError("Gecersiz model tipi")

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(X)
        loss = criterion(out, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item() * X.size(0)
        correct += (out.argmax(dim=1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, correct / total

def evaluate_epoch(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            out = model(X)
            loss = criterion(out, y)
            preds = out.argmax(dim=1)
            total_loss += loss.item() * X.size(0)
            correct += (preds == y).sum().item()
            total += X.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return total_loss / total, correct / total, f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'cnn', 'gru', 'cnn_lstm'])
    parser.add_argument('--epochs', type=int, default=55)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--window_size', type=int, default=24)
    parser.add_argument('--step_size', type=int, default=4)
    parser.add_argument('--data_type', type=str, default='both', choices=['angles', 'positions', 'both'])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_filename = f"best_uiprmd_{args.model}.pt"

    train_loader, val_loader, n_features, n_classes, class_names, mean, std = get_dataloaders(
        window_size=args.window_size,
        step_size=args.step_size,
        batch_size=args.batch_size,
        data_type=args.data_type,
        return_stats=True
    )

    print(f"Model: {args.model.upper()} | Cihaz: {device} | Veri: {args.data_type}")
    print(f"Ozellik: {n_features} | Sinif sayisi: {n_classes}")
    print(f"Egitim ornek: {len(train_loader.dataset)} | Dogrulama: {len(val_loader.dataset)}")

    model = build_model(args.model, n_features, n_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=6)

    best_score = (-1.0, -1.0, -1e9)
    best_val_acc = 0.0
    best_val_f1 = 0.0
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_acc, vl_f1 = evaluate_epoch(model, val_loader, criterion, device)
        scheduler.step(vl_loss)

        cur_score = (round(vl_f1, 4), round(vl_acc, 4), -vl_loss)
        if cur_score > best_score:
            best_score = cur_score
            best_val_acc = vl_acc
            best_val_f1 = vl_f1
            no_improve = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'n_features': n_features,
                'n_classes': n_classes,
                'class_names': class_names,
                'model_type': args.model,
                'val_acc': best_val_acc,
                'val_f1': best_val_f1,
                'window_size': args.window_size,
                'step_size': args.step_size,
                'data_type': args.data_type,
                'mean': mean,
                'std': std
            }, save_filename)
        else:
            no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{args.epochs:02d} - Train Loss: {tr_loss:.4f} Acc: {tr_acc:.2f} | Val Loss: {vl_loss:.4f} Acc: {vl_acc:.2f} F1: {vl_f1:.2f}")

        if no_improve >= 15 and epoch >= 25:
            print(f"Erken durdurma uygulandi (Epoch {epoch})")
            break

    print(f"Egitim bitti. En iyi Dogruluk: {best_val_acc:.4f} | Macro F1: {best_val_f1:.4f} ({save_filename})")

if __name__ == '__main__':
    main()
