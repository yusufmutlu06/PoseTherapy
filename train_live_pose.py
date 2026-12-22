import os
import math
import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.pose_estimator import PoseEstimator
from src.angle_calculator import AngleCalculator
from src.exercise_recognition import LIVE_CLASSES, extract_pose_features, mirror_pose_features
from src.models.cnn_model import Rehab1DCNN

VIDEO_LABELS = [
    ("Omuz_Abdüksiyon_Egzersizi.mp4", "Shoulder Abduction"),
    ("Omuz_Fleksiyon_Shoulder_Flexion.mp4", "Shoulder Flexion"),
    ("Omuz_Ekstansiyon_Egzersizi.mp4", "Shoulder Extension"),
    ("Omuz_Rotasyon_Shoulder_Rotation.mp4", "Shoulder Rotation"),
    ("DB_Shoulder_Scaption.mp4", "Shoulder Scaption"),
    ("Duvar_Kaydirma_Wall_Slide.mp4", "Wall Slide"),
    ("Biceps_Curl.mp4", "Biceps Curl"),
    ("Triceps_Extension.mp4", "Triceps Extension"),
    ("Squat.mp4", "Squat"),
    ("Side_Lunge.mp4", "Side Lunge"),
    ("Tek_Bacak_Denge_Single_Leg_Balance.mp4", "Single Leg Balance"),
    ("Kalca_Abduksiyon_Hip_Abduction.mp4", "Standing Hip Abduction"),
    ("Duz_Bacak_Kaldirma_SLR.mp4", "Straight Leg Raise"),
    ("Parmak_Ucu_Calf_Raise.mp4", "Calf Raise"),
    ("Otur_Kalk_Sit_to_Stand.mp4", "Sit to Stand"),
]

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def make_idle_sequence(n_frames=60, noise=0.015):
    calc = AngleCalculator()
    seq = []
    for _ in range(n_frames):
        lm = {i: {'x': 0.5, 'y': 0.5, 'z': 0.0, 'vis': 0.99} for i in range(33)}
        lm[0]  = {'x': 0.50, 'y': 0.14, 'z': 0.0, 'vis': 0.99}
        lm[11] = {'x': 0.58, 'y': 0.25, 'z': 0.0, 'vis': 0.99}
        lm[12] = {'x': 0.42, 'y': 0.25, 'z': 0.0, 'vis': 0.99}
        lm[13] = {'x': 0.60, 'y': 0.40, 'z': 0.0, 'vis': 0.99}
        lm[14] = {'x': 0.40, 'y': 0.40, 'z': 0.0, 'vis': 0.99}
        lm[15] = {'x': 0.60, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[16] = {'x': 0.40, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[23] = {'x': 0.56, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[24] = {'x': 0.44, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[25] = {'x': 0.56, 'y': 0.74, 'z': 0.0, 'vis': 0.99}
        lm[26] = {'x': 0.44, 'y': 0.74, 'z': 0.0, 'vis': 0.99}
        lm[27] = {'x': 0.56, 'y': 0.92, 'z': 0.0, 'vis': 0.99}
        lm[28] = {'x': 0.44, 'y': 0.92, 'z': 0.0, 'vis': 0.99}
        lm[29] = {'x': 0.56, 'y': 0.94, 'z': 0.0, 'vis': 0.99}
        lm[30] = {'x': 0.44, 'y': 0.94, 'z': 0.0, 'vis': 0.99}
        lm[31] = {'x': 0.58, 'y': 0.94, 'z': 0.0, 'vis': 0.99}
        lm[32] = {'x': 0.42, 'y': 0.94, 'z': 0.0, 'vis': 0.99}
        for k in lm:
            lm[k]['x'] += random.gauss(0, noise)
            lm[k]['y'] += random.gauss(0, noise)
        seq.append(extract_pose_features(lm, calc))
    return np.array(seq, dtype=np.float32)

def make_synthetic_sequence(ex, n_frames=72):
    calc = AngleCalculator()
    seq = []
    for f_i in range(n_frames):
        phase = (f_i / max(1, n_frames - 1)) * 2.0 * math.pi
        t = (1.0 - math.cos(phase)) / 2.0
        lm = {i: {'x': 0.5, 'y': 0.5, 'z': 0.0, 'vis': 0.99} for i in range(33)}
        lm[0]  = {'x': 0.50, 'y': 0.14, 'z': 0.0, 'vis': 0.99}
        lm[11] = {'x': 0.58, 'y': 0.25, 'z': 0.0, 'vis': 0.99}
        lm[12] = {'x': 0.42, 'y': 0.25, 'z': 0.0, 'vis': 0.99}
        lm[13] = {'x': 0.60, 'y': 0.40, 'z': 0.0, 'vis': 0.99}
        lm[14] = {'x': 0.40, 'y': 0.40, 'z': 0.0, 'vis': 0.99}
        lm[15] = {'x': 0.60, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[16] = {'x': 0.40, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[23] = {'x': 0.56, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[24] = {'x': 0.44, 'y': 0.55, 'z': 0.0, 'vis': 0.99}
        lm[25] = {'x': 0.56, 'y': 0.74, 'z': 0.0, 'vis': 0.99}
        lm[26] = {'x': 0.44, 'y': 0.74, 'z': 0.0, 'vis': 0.99}
        lm[27] = {'x': 0.56, 'y': 0.92, 'z': 0.0, 'vis': 0.99}
        lm[28] = {'x': 0.44, 'y': 0.92, 'z': 0.0, 'vis': 0.99}
        lm[29] = {'x': 0.56, 'y': 0.94, 'z': 0.0, 'vis': 0.99}
        lm[30] = {'x': 0.44, 'y': 0.94, 'z': 0.0, 'vis': 0.99}
        lm[31] = {'x': 0.58, 'y': 0.94, 'z': 0.0, 'vis': 0.99}
        lm[32] = {'x': 0.42, 'y': 0.94, 'z': 0.0, 'vis': 0.99}

        L_arm = 0.15
        L_leg = 0.19
        if ex in ("Shoulder Abduction", "Shoulder Scaption"):
            ang = math.radians(15 + t * 120)
            lm[14]['x'] = lm[12]['x'] - L_arm * math.sin(ang); lm[14]['y'] = lm[12]['y'] + L_arm * math.cos(ang)
            lm[16]['x'] = lm[14]['x'] - L_arm * math.sin(ang); lm[16]['y'] = lm[14]['y'] + L_arm * math.cos(ang)
            lm[13]['x'] = lm[11]['x'] + L_arm * math.sin(ang); lm[13]['y'] = lm[11]['y'] + L_arm * math.cos(ang)
            lm[15]['x'] = lm[13]['x'] + L_arm * math.sin(ang); lm[15]['y'] = lm[13]['y'] + L_arm * math.cos(ang)
            if ex == "Shoulder Scaption":
                lm[16]['z'] = -0.35 * t; lm[15]['z'] = -0.35 * t
        elif ex == "Shoulder Flexion":
            lm[0]['x'] = 0.54; lm[11]['x'] = 0.50; lm[12]['x'] = 0.50; lm[23]['x'] = 0.50; lm[24]['x'] = 0.50
            ang = math.radians(15 + t * 110)
            lm[14]['x'] = 0.50 + L_arm * math.sin(ang); lm[14]['y'] = 0.25 + L_arm * math.cos(ang)
            lm[16]['x'] = lm[14]['x'] + L_arm * math.sin(ang); lm[16]['y'] = lm[14]['y'] + L_arm * math.cos(ang)
        elif ex == "Shoulder Extension":
            lm[0]['x'] = 0.54; lm[11]['x'] = 0.50; lm[12]['x'] = 0.50; lm[23]['x'] = 0.50; lm[24]['x'] = 0.50
            lm[13]['x'] = 0.50; lm[15]['x'] = 0.50
            ang = math.radians(10 + t * 45)
            lm[14]['x'] = 0.50 - L_arm * math.sin(ang); lm[14]['y'] = 0.25 + L_arm * math.cos(ang)
            lm[16]['x'] = lm[14]['x'] - L_arm * math.sin(ang); lm[16]['y'] = lm[14]['y'] + L_arm * math.cos(ang)
        elif ex == "Shoulder Rotation":
            lm[14] = {'x': 0.42, 'y': 0.40, 'z': 0.0, 'vis': 0.99}
            lm[16] = {'x': 0.42 - (0.01 + 0.11 * t), 'y': 0.40, 'z': -0.14 * (1 - t), 'vis': 0.99}
        elif ex == "Wall Slide":
            ang = math.radians(75 + t * 75)
            lm[14]['x'] = lm[12]['x'] - L_arm * math.sin(ang); lm[14]['y'] = lm[12]['y'] + L_arm * math.cos(ang)
            lm[16]['x'] = lm[14]['x']; lm[16]['y'] = lm[14]['y'] - 0.12
            lm[13]['x'] = lm[11]['x'] + L_arm * math.sin(ang); lm[13]['y'] = lm[11]['y'] + L_arm * math.cos(ang)
            lm[15]['x'] = lm[13]['x']; lm[15]['y'] = lm[13]['y'] - 0.12
        elif ex == "Biceps Curl":
            lm[14] = {'x': 0.42, 'y': 0.40, 'z': 0.0, 'vis': 0.99}
            ang = math.radians(160 - t * 125)
            lm[16] = {'x': 0.42 + L_arm * math.sin(ang), 'y': 0.40 - L_arm * math.cos(ang), 'z': 0.0, 'vis': 0.99}
        elif ex == "Triceps Extension":
            lm[14] = {'x': 0.42, 'y': 0.40, 'z': 0.0, 'vis': 0.99}
            ang = math.radians(85 + t * 85)
            lm[16] = {'x': 0.42 + L_arm * math.sin(ang), 'y': 0.40 - L_arm * math.cos(ang), 'z': 0.0, 'vis': 0.99}
        elif ex in ("Squat", "Sit to Stand"):
            bend = math.radians(170 - t * 80)
            half = (math.pi - bend) / 2.0
            lm[24]['y'] = 0.92 - 2 * L_leg * math.cos(half); lm[23]['y'] = lm[24]['y']
            lm[12]['y'] = lm[24]['y'] - 0.30; lm[11]['y'] = lm[23]['y'] - 0.30
            if ex == "Sit to Stand":
                lm[12]['x'] += 0.08 * t; lm[11]['x'] += 0.08 * t
            lm[26]['x'] = 0.44 - L_leg * math.sin(half); lm[26]['y'] = 0.92 - L_leg * math.cos(half)
            lm[25]['x'] = 0.56 + L_leg * math.sin(half); lm[25]['y'] = 0.92 - L_leg * math.cos(half)
        elif ex == "Forward Lunge":
            lm[11]['x'] = 0.50; lm[12]['x'] = 0.50; lm[23]['x'] = 0.50; lm[24]['x'] = 0.50
            ang_hip = math.radians(15 + t * 55)
            lm[24]['y'] = 0.55 + t * 0.10; lm[23]['y'] = lm[24]['y']
            lm[12]['y'] = lm[24]['y'] - 0.30; lm[11]['y'] = lm[23]['y'] - 0.30
            lm[26]['x'] = lm[24]['x'] + L_leg * math.sin(ang_hip); lm[26]['y'] = lm[24]['y'] + L_leg * math.cos(ang_hip)
            lm[28]['x'] = lm[26]['x'] + L_leg * math.sin(math.radians(15 - t * 40)); lm[28]['y'] = lm[26]['y'] + L_leg * math.cos(math.radians(15 - t * 40))
            lm[25]['x'] = lm[23]['x'] - L_leg * math.sin(math.radians(15)); lm[25]['y'] = lm[23]['y'] + L_leg * math.cos(math.radians(15))
            lm[27]['x'] = lm[25]['x'] - L_leg * math.sin(math.radians(15 + t * 65)); lm[27]['y'] = lm[25]['y'] + L_leg * math.cos(math.radians(15 + t * 65))
        elif ex == "Side Lunge":
            lm[24]['x'] = 0.44 - t * 0.08; lm[23]['x'] = 0.56 - t * 0.08
            lm[24]['y'] = 0.55 + t * 0.10; lm[23]['y'] = lm[24]['y']
            lm[12]['x'] = lm[24]['x']; lm[11]['x'] = lm[23]['x']
            lm[12]['y'] = lm[24]['y'] - 0.30; lm[11]['y'] = lm[23]['y'] - 0.30
            ang_r = math.radians(10 + t * 42)
            lm[26]['x'] = lm[24]['x'] - L_leg * math.sin(ang_r); lm[26]['y'] = lm[24]['y'] + L_leg * math.cos(ang_r)
            lm[28]['x'] = lm[26]['x'] + L_leg * math.sin(math.radians(t * 25)); lm[28]['y'] = lm[26]['y'] + L_leg * math.cos(math.radians(t * 25))
            lm[27]['x'] = 0.72; lm[27]['y'] = 0.92
            lm[25]['x'] = (lm[23]['x'] + lm[27]['x']) / 2; lm[25]['y'] = (lm[23]['y'] + lm[27]['y']) / 2
        elif ex == "Single Leg Balance":
            lm[28]['y'] = 0.92 - t * 0.12; lm[26]['y'] = 0.74 - t * 0.08
        elif ex == "Standing Hip Abduction":
            ang = math.radians(t * 38)
            lm[26]['x'] = lm[24]['x'] - L_leg * math.sin(ang); lm[26]['y'] = lm[24]['y'] + L_leg * math.cos(ang)
            lm[28]['x'] = lm[26]['x'] - L_leg * math.sin(ang); lm[28]['y'] = lm[26]['y'] + L_leg * math.cos(ang)
        elif ex == "Straight Leg Raise":
            lm[11]['x'] = 0.50; lm[12]['x'] = 0.50; lm[23]['x'] = 0.50; lm[24]['x'] = 0.50
            ang = math.radians(t * 75)
            lm[26]['x'] = 0.50 + L_leg * math.sin(ang); lm[26]['y'] = 0.55 + L_leg * math.cos(ang)
            lm[28]['x'] = lm[26]['x'] + L_leg * math.sin(ang); lm[28]['y'] = lm[26]['y'] + L_leg * math.cos(ang)
        elif ex == "Calf Raise":
            lm[30]['y'] = 0.94 - t * 0.055; lm[29]['y'] = 0.94 - t * 0.055

        for k in lm:
            lm[k]['x'] += random.gauss(0, 0.004)
            lm[k]['y'] += random.gauss(0, 0.004)
        seq.append(extract_pose_features(lm, calc))
    return np.array(seq, dtype=np.float32)

def slice_windows(seq, label_idx, win_size=24, step=4):
    ws, ls = [], []
    if len(seq) < win_size:
        pad = np.pad(seq, ((0, win_size - len(seq)), (0, 0)), mode='edge')
        ws.append(pad)
        ls.append(label_idx)
    else:
        for st in range(0, len(seq) - win_size + 1, step):
            ws.append(seq[st:st + win_size])
            ls.append(label_idx)
    return ws, ls

def main():
    set_seed(42)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    vid_dir = os.path.join(base_dir, 'videos')
    class_to_idx = {c: i for i, c in enumerate(LIVE_CLASSES)}

    video_entries = list(VIDEO_LABELS)
    for fname in sorted(os.listdir(vid_dir)):
        if "better_lunges" in fname.lower():
            video_entries.append((fname, "Forward Lunge"))
            break

    est = PoseEstimator()
    calc = AngleCalculator()
    win_size = 24
    train_w, train_l = [], []
    val_w, val_l = [], []

    for fname, ex_name in video_entries:
        fpath = os.path.join(vid_dir, fname)
        if not os.path.exists(fpath):
            continue
        cap = cv2.VideoCapture(fpath)
        seq = []
        n = 0
        while n < 500:
            ret, frame = cap.read()
            if not ret:
                break
            n += 1
            res = est.process(frame)
            lm = est.get_landmarks(res)
            if lm:
                seq.append(extract_pose_features(lm, calc))
        cap.release()
        if len(seq) < 12:
            continue
        arr = np.array(seq, dtype=np.float32)
        if len(arr) < 150:
            arr = np.concatenate([arr, arr], axis=0)
        lbl = class_to_idx[ex_name]
        split = max(win_size, int(len(arr) * 0.8))
        tr_part = arr[:split]
        va_part = arr[max(0, split - win_size // 2):]

        step_tr = 1 if len(tr_part) < 140 else 3
        tw, tl = slice_windows(tr_part, lbl, win_size, step=step_tr)
        train_w.extend(tw); train_l.extend(tl)
        tmw, tml = slice_windows(mirror_pose_features(tr_part), lbl, win_size, step=step_tr)
        train_w.extend(tmw); train_l.extend(tml)

        noise_step = 2 if len(tr_part) < 140 else 5
        for noise_sd in (0.02, 0.04):
            noisy = tr_part + np.random.normal(0.0, noise_sd, tr_part.shape).astype(np.float32)
            nw, nl = slice_windows(noisy, lbl, win_size, step=noise_step)
            train_w.extend(nw); train_l.extend(nl)

        vw, vl = slice_windows(va_part, lbl, win_size, step=3)
        val_w.extend(vw); val_l.extend(vl)
        print(f"Video yuklendi: {ex_name:<24} kare={len(arr):>3} egitim_pencere={len(tw)*2}")

    est.close()

    for ex_name in LIVE_CLASSES[:-1]:
        lbl = class_to_idx[ex_name]
        for _ in range(3):
            syn = make_synthetic_sequence(ex_name, n_frames=66)
            sw, sl = slice_windows(syn, lbl, win_size, step=6)
            train_w.extend(sw); train_l.extend(sl)
            smw, sml = slice_windows(mirror_pose_features(syn), lbl, win_size, step=6)
            train_w.extend(smw); train_l.extend(sml)

    idle_lbl = class_to_idx["Sabit / Beklemede"]
    for _ in range(10):
        iseq = make_idle_sequence(n_frames=60, noise=0.012)
        iw, il = slice_windows(iseq, idle_lbl, win_size, step=6)
        train_w.extend(iw); train_l.extend(il)
    ivw, ivl = slice_windows(make_idle_sequence(n_frames=60, noise=0.015), idle_lbl, win_size, step=6)
    val_w.extend(ivw); val_l.extend(ivl)

    X_tr = np.array(train_w, dtype=np.float32)
    y_tr = np.array(train_l, dtype=np.int64)
    X_va = np.array(val_w, dtype=np.float32)
    y_va = np.array(val_l, dtype=np.int64)

    mean = X_tr.mean(axis=(0, 1), keepdims=True)
    std = X_tr.std(axis=(0, 1), keepdims=True) + 1e-6
    X_tr = (X_tr - mean) / std
    X_va = (X_va - mean) / std

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=32, shuffle=True)
    va_loader = DataLoader(TensorDataset(torch.from_numpy(X_va), torch.from_numpy(y_va)), batch_size=64, shuffle=False)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Rehab1DCNN(input_size=X_tr.shape[2], num_classes=len(LIVE_CLASSES)).to(device)
    counts = np.bincount(y_tr, minlength=len(LIVE_CLASSES)).astype(np.float32)
    weights = np.where(counts > 0, len(y_tr) / (len(LIVE_CLASSES) * np.maximum(counts, 1.0)), 1.0)
    weights = np.clip(weights, 0.5, 4.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device), label_smoothing=0.03)
    optimizer = optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    best_f1 = -1.0
    best_acc = 0.0
    save_path = os.path.join(base_dir, 'best_live_pose_cnn.pt')

    print(f"\nEgitim basliyor: Pencere={len(X_tr)} | Dogrulama={len(X_va)} | Ozellik={X_tr.shape[2]} | Sinif={len(LIVE_CLASSES)}")
    for epoch in range(1, 51):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for xb, yb in va_loader:
                out = model(xb.to(device))
                preds.extend(out.argmax(dim=1).cpu().numpy())
                labels.extend(yb.numpy())
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average='macro', zero_division=0)
        if f1 > best_f1 or (f1 == best_f1 and acc > best_acc):
            best_f1 = f1
            best_acc = acc
            torch.save({
                'model_state_dict': model.state_dict(),
                'mean': mean,
                'std': std,
                'n_features': int(X_tr.shape[2]),
                'window_size': win_size,
                'class_names': list(LIVE_CLASSES),
                'val_acc': float(acc),
                'val_macro_f1': float(f1)
            }, save_path)
        if epoch == 1 or epoch % 10 == 0 or epoch == 45:
            print(f"Epoch {epoch:02d}/45 - Val Acc: {acc:.4f} | Macro F1: {f1:.4f}")

    print(f"\nModel kaydedildi: {save_path} (En iyi Acc={best_acc:.4f}, Macro F1={best_f1:.4f})")

if __name__ == '__main__':
    main()
