import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

OUT_DIR = os.path.join('faz2_outputs', 'figures')
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#334155'
plt.rcParams['axes.linewidth'] = 0.9

def draw_box(ax, x, y, w, h, title, subtitle="", fc="#e0f2fe", ec="#0284c7", title_color="#0f172a", sub_color="#334155", fontsize=9.5, subsize=7.8, lw=1.6):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc, edgecolor=ec, linewidth=lw
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.64, title, ha='center', va='center', fontsize=fontsize, fontweight='bold', color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha='center', va='center', fontsize=subsize, color=sub_color)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha='center', va='center', fontsize=fontsize, fontweight='bold', color=title_color)

def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.8):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", color=color, lw=lw)
    )

def make_pipeline_diagram():
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=300)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6.2)
    ax.axis('off')

    ax.text(7.0, 5.82, "PoseTherapy: Genel Yapay Zeka Is Akisi (Veri Sizintisi Onleme Mimarisi)",
            ha='center', va='center', fontsize=14, fontweight='bold', color='#0f172a')

    draw_box(ax, 0.3, 3.85, 2.35, 1.35, "1. Ham Veri Kaynaklari",
             "UI-PRMD (10 sinif, 132 oz.)\nKaggle (448 video, 5 sinif)\nCanli MediaPipe (16 egz.)",
             fc="#f1f5f9", ec="#475569")
    draw_box(ax, 3.15, 3.85, 2.35, 1.35, "2. Veri Analizi (EDA)",
             "Sinif dagilimi, eksik deger,\nzaman serisi uzunluk ve\naykiri deger incelemesi",
             fc="#e0f2fe", ec="#0284c7")
    draw_box(ax, 6.0, 3.85, 2.65, 1.35, "3. Veri Bolme (Split)",
             "UI-PRMD: %75 Egitim / %25 Test\nKaggle: 5-Katli Video Bazli CV\n+ %15 Ic Dogrulama (Nested)",
             fc="#fef3c7", ec="#d97706", lw=2.2)
    draw_box(ax, 9.15, 3.85, 4.55, 1.35, "4. On Isleme ve Normalizasyon (Sadece Train Fit)",
             "Interpolasyon + Hareketli Ortalama + Pencereleme (T=24/30)\nZ-Skoru (mean, std) / StandardScaler YALNIZCA Train\nsetinde hesaplanir, Val/Test setine transform uygulanir",
             fc="#dcfce7", ec="#16a34a", lw=2.2)

    draw_arrow(ax, 2.65, 4.52, 3.15, 4.52)
    draw_arrow(ax, 5.50, 4.52, 6.00, 4.52)
    draw_arrow(ax, 8.65, 4.52, 9.15, 4.52)

    leak_bar = patches.FancyBboxPatch(
        (4.55, 3.16), 9.15, 0.46,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor="#fee2e2", edgecolor="#dc2626", linewidth=1.6, linestyle="--"
    )
    ax.add_patch(leak_bar)
    ax.text(9.12, 3.39,
            "VERI SIZINTISI ONLEME BARIYERI: Test videolarina / test bolumune egitim, normalizasyon ve erken durdurma asla temas etmez!",
            ha='center', va='center', fontsize=7.8, fontweight='bold', color='#991b1b')

    draw_arrow(ax, 11.4, 3.85, 11.4, 2.62)

    draw_box(ax, 9.15, 0.85, 4.55, 1.75, "5. Model Egitimi ve Dogrulama (5 Mimari)",
             "Derin Ogrenme: 1D-CNN, BiLSTM, BiGRU, CNN-BiLSTM\nTablosal Baz: XGBoost (184 istatistiksel ozellik)\nKayip: CrossEntropyLoss (label_smoothing=0.05)\nOpt: AdamW + ReduceLROnPlateau + Early Stopping",
             fc="#ede9fe", ec="#7c3aed")
    draw_box(ax, 4.75, 0.85, 3.85, 1.75, "6. Dis Test ve Metrik Degerlendirme",
             "Accuracy, Macro Precision, Macro Recall,\nMacro F1-Score, Cohen's Kappa, ROC-AUC (OvR),\nKarmasiklik Matrisi ve Cikarim Suresi (ms)",
             fc="#fce7f3", ec="#db2777")
    draw_box(ax, 0.3, 0.85, 3.9, 1.75, "7. Canli Tahmin ve Web Uygulamasi",
             "MediaPipe Pose (33 eklem) + 1D-CNN (17 sinif)\nTekrar Sayaci + Surekli Anlik Dogruluk (%0-100)\nGorsel Hata Duzeltme Rehberi (web_app.py)",
             fc="#ccfbf1", ec="#0d9488")

    draw_arrow(ax, 9.15, 1.72, 8.60, 1.72)
    draw_arrow(ax, 4.75, 1.72, 4.20, 1.72)

    ax.text(7.0, 0.25, "Not: Tum deneyler sabit seed=42 ile tekrarlanabilir olarak PyTorch 2.14.1 ve scikit-learn 1.6.0 uzerinde gerceklestirilmistir.",
            ha='center', va='center', fontsize=8.2, style='italic', color='#475569')

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig01_pipeline.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def make_arch_diagram(filename, title, subtitle, blocks, footer_note):
    n = len(blocks)
    fig_w = max(12.5, n * 1.95)
    fig, ax = plt.subplots(figsize=(fig_w, 3.9), dpi=300)
    ax.set_xlim(0, n * 2.15 + 0.3)
    ax.set_ylim(0, 3.9)
    ax.axis('off')

    ax.text((n * 2.15 + 0.3) / 2.0, 3.55, title, ha='center', va='center', fontsize=13, fontweight='bold', color='#0f172a')
    ax.text((n * 2.15 + 0.3) / 2.0, 3.18, subtitle, ha='center', va='center', fontsize=9.2, color='#475569')

    for i, (b_title, b_sub, fc, ec) in enumerate(blocks):
        x = 0.25 + i * 2.15
        draw_box(ax, x, 0.95, 1.78, 1.75, b_title, b_sub, fc=fc, ec=ec, fontsize=8.8, subsize=7.4)
        if i < n - 1:
            draw_arrow(ax, x + 1.78, 1.82, x + 2.15, 1.82)

    ax.text((n * 2.15 + 0.3) / 2.0, 0.38, footer_note, ha='center', va='center', fontsize=8.2, style='italic', color='#334155')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, filename), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def make_all_architectures(summary):
    u_m = summary['uiprmd']['metrics']
    k_m = summary['kaggle']['metrics']

    make_arch_diagram(
        'fig02_arch_1dcnn.png',
        "Model 1: 1-Boyutlu Evrisimli Sinir Agi (Rehab1DCNN) Mimarisi",
        f"Toplam Parametre: UI-PRMD (F=132, C=10) = {u_m['1D-CNN']['params']:,} | Kaggle (F=23, C=5) = {k_m['1D-CNN']['params']:,}",
        [
            ("Giris Tensoru", "(B, T, F)\nTranspose -> (B, F, T)\nUI: T=24, F=132\nKag: T=30, F=23", "#f1f5f9", "#475569"),
            ("Conv1D Blok 1", "Conv1d(F -> 32)\nkernel=3, pad=1\nBatchNorm1d(32)\nReLU + MaxPool(2)", "#dbeafe", "#2563eb"),
            ("Conv1D Blok 2", "Conv1d(32 -> 64)\nkernel=3, pad=1\nBatchNorm1d(64)\nReLU + MaxPool(2)", "#bfdbfe", "#1d4ed8"),
            ("Global Avg Pool", "AdaptiveAvgPool1d(1)\nFlatten -> (B, 64)\nZamansal Ozetleme", "#fef3c7", "#d97706"),
            ("Regularizasyon", "Dropout(p=0.30)\nAsiri Ogrenme\nOnleme Katmani", "#fee2e2", "#dc2626"),
            ("Cikis Katmani", "Linear(64 -> C)\nC=10 (UI-PRMD)\nC=5 (Kaggle)\nSoftmax Olasilik", "#dcfce7", "#16a34a")
        ],
        "Hafif filtre yapisi ve Global Average Pooling sayesinde dusuk parametre sayisiyla yuksek genelleme ve <0.05 ms/ornek cikarim hizi sunar."
    )

    make_arch_diagram(
        'fig03_arch_bilstm.png',
        "Model 2: Cift Yonlu LSTM (RehabLSTM) Mimarisi",
        f"Toplam Parametre: UI-PRMD (F=132, C=10) = {u_m['BiLSTM']['params']:,} | Kaggle (F=23, C=5) = {k_m['BiLSTM']['params']:,}",
        [
            ("Giris Tensoru", "(B, T, F)\nZaman Serisi Sekansi\nUI: (B, 24, 132)\nKag: (B, 30, 23)", "#f1f5f9", "#475569"),
            ("BiLSTM Katman 1", "Bidirectional LSTM\nhidden=64 (x2=128)\nIleri + Geri Baglam\nDropout(0.20)", "#ede9fe", "#7c3aed"),
            ("BiLSTM Katman 2", "Bidirectional LSTM\nin=128, hidden=64\nCikti: (B, T, 128)\nUzun Vadeli Bellek", "#ddd6fe", "#6d28d9"),
            ("Son Adim Secimi", "out[:, -1, :]\nBoyut: (B, 128)\nSekans Temsili", "#fef3c7", "#d97706"),
            ("Gizli FC Katmani", "Linear(128 -> 32)\nReLU Aktivasyon\nOzellik Sikistirma", "#e0f2fe", "#0284c7"),
            ("Cikis Katmani", "Linear(32 -> C)\nC=10 (UI-PRMD)\nC=5 (Kaggle)\nLogit / Softmax", "#dcfce7", "#16a34a")
        ],
        "Cift yonlu hucre kapilari (forget, input, output) ile hareketin gidis ve donus fazlari arasindaki uzun menzilli zamansal bagimliliklari modeller."
    )

    make_arch_diagram(
        'fig04_arch_bigru.png',
        "Model 3: Cift Yonlu GRU (RehabGRU) Mimarisi",
        f"Toplam Parametre: UI-PRMD (F=132, C=10) = {u_m['BiGRU']['params']:,} | Kaggle (F=23, C=5) = {k_m['BiGRU']['params']:,}",
        [
            ("Giris Tensoru", "(B, T, F)\nZaman Serisi Sekansi\nUI: (B, 24, 132)\nKag: (B, 30, 23)", "#f1f5f9", "#475569"),
            ("BiGRU Katman 1", "Bidirectional GRU\nhidden=64 (x2=128)\nReset + Update Kapi\nDropout(0.20)", "#fce7f3", "#db2777"),
            ("BiGRU Katman 2", "Bidirectional GRU\nin=128, hidden=64\nCikti: (B, T, 128)\n%24 Daha Az Param.", "#fbcfe8", "#be185d"),
            ("Son Adim Secimi", "out[:, -1, :]\nBoyut: (B, 128)\nSekans Temsili", "#fef3c7", "#d97706"),
            ("Gizli FC Katmani", "Linear(128 -> 32)\nReLU Aktivasyon\nOzellik Sikistirma", "#e0f2fe", "#0284c7"),
            ("Cikis Katmani", "Linear(32 -> C)\nC=10 (UI-PRMD)\nC=5 (Kaggle)\nLogit / Softmax", "#dcfce7", "#16a34a")
        ],
        "LSTM'deki hucre durumunu (cell state) birlestirerek yalnizca reset ve update kapilariyla daha az parametreyle cift yonlu zamansal modelleme yapar."
    )

    make_arch_diagram(
        'fig05_arch_cnnlstm.png',
        "Model 4: Hibrit CNN-BiLSTM (RehabCNNLSTM) Mimarisi",
        f"Toplam Parametre: UI-PRMD (F=132, C=10) = {u_m['CNN-BiLSTM']['params']:,} | Kaggle (F=23, C=5) = {k_m['CNN-BiLSTM']['params']:,}",
        [
            ("Giris Tensoru", "(B, T, F)\nTranspose -> (B, F, T)\nUI: (B, 132, 24)\nKag: (B, 23, 30)", "#f1f5f9", "#475569"),
            ("Conv1D Ozellik 1", "Conv1d(F -> 32, k=3)\nBatchNorm1d + ReLU\nMaxPool1d(2)\n(B, 32, T/2)", "#dbeafe", "#2563eb"),
            ("Conv1D Ozellik 2", "Conv1d(32 -> 64, k=3)\nBatchNorm1d + ReLU\nTranspose -> (B,T/2,64)", "#bfdbfe", "#1d4ed8"),
            ("BiLSTM Katmani", "1-Katman BiLSTM\nin=64, hidden=64\nCikti: (B, T/2, 128)", "#ede9fe", "#7c3aed"),
            ("Ortalama Havuz", "Temporal Mean Pool\nout.mean(dim=1)\nDropout(0.30)", "#fef3c7", "#d97706"),
            ("Siniflandirici", "Linear(128 -> 32)\nReLU\nLinear(32 -> C)", "#dcfce7", "#16a34a")
        ],
        "Evrisim katmanlari yerel eklem kinematigini ve gurultu bastirmayi ustlenirken, BiLSTM + Mean Pooling tum tekrar boyunca kuresel zamansal yapilari yakalar."
    )

def make_loss_acc_plots(summary):
    for key, fname, title in [
        ('uiprmd', 'fig06_loss_acc_uiprmd.png', 'UI-PRMD Veri Seti: Egitim ve Dogrulama Kayip / Dogruluk Egrileri'),
        ('kaggle', 'fig07_loss_acc_kaggle.png', 'Kaggle 448-Video (Kat 1 Ic Dogrulama): Egitim ve Dogrulama Kayip / Dogruluk Egrileri')
    ]:
        hists = summary[key]['histories']
        models = list(hists.keys())
        fig, axes = plt.subplots(2, len(models), figsize=(15.5, 6.8), dpi=300)
        fig.suptitle(title, fontsize=13.5, fontweight='bold', color='#0f172a', y=0.98)

        for idx, m in enumerate(models):
            h = hists[m]
            ep = np.arange(1, len(h['train_loss']) + 1)

            ax_l = axes[0, idx]
            ax_l.plot(ep, h['train_loss'], label='Egitim Kaybi', color='#0284c7', lw=2.0)
            ax_l.plot(ep, h['val_loss'], label='Dogrulama Kaybi', color='#dc2626', lw=2.0, linestyle='--')
            ax_l.set_title(f"{m} - Kayip (Loss)", fontsize=10.5, fontweight='bold')
            ax_l.set_xlabel("Epoch", fontsize=8.5)
            ax_l.set_ylabel("Cross-Entropy Loss", fontsize=8.5)
            ax_l.grid(True, alpha=0.3)
            ax_l.legend(fontsize=8, loc='upper right')

            ax_a = axes[1, idx]
            ax_a.plot(ep, h['train_acc'], label='Egitim Dogrulugu', color='#16a34a', lw=2.0)
            ax_a.plot(ep, h['val_acc'], label='Dogrulama Dogrulugu', color='#d97706', lw=2.0, linestyle='--')
            ax_a.set_title(f"{m} - Dogruluk (%)", fontsize=10.5, fontweight='bold')
            ax_a.set_xlabel("Epoch", fontsize=8.5)
            ax_a.set_ylabel("Dogruluk (%)", fontsize=8.5)
            ax_a.set_ylim(0, 105)
            ax_a.grid(True, alpha=0.3)
            ax_a.legend(fontsize=8, loc='lower right')

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(os.path.join(OUT_DIR, fname), dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

def plot_cm_on_ax(ax, cm, class_names, title, fontsize=8.5):
    cm_arr = np.array(cm)
    im = ax.imshow(cm_arr, interpolation='nearest', cmap=plt.cm.Blues)
    ax.set_title(title, fontsize=10, fontweight='bold', pad=8)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=40, ha='right', fontsize=fontsize - 1)
    ax.set_yticklabels(class_names, fontsize=fontsize - 1)
    thresh = cm_arr.max() / 2.0 if cm_arr.max() > 0 else 0.5
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(j, i, str(cm_arr[i, j]), ha='center', va='center',
                    fontsize=fontsize, fontweight='bold' if i == j else 'normal',
                    color='white' if cm_arr[i, j] > thresh else '#0f172a')
    ax.set_ylabel('Gercek Sinif', fontsize=8.5)
    ax.set_xlabel('Tahmin Edilen Sinif', fontsize=8.5)
    return im

def make_confusion_matrices(summary):
    k_names = summary['kaggle']['class_names']
    k_metrics = summary['kaggle']['metrics']
    models = ['1D-CNN', 'BiLSTM', 'BiGRU', 'CNN-BiLSTM', 'XGBoost']

    fig, axes = plt.subplots(1, 5, figsize=(20.5, 4.3), dpi=300)
    fig.suptitle("Kaggle 448-Video (5-Katli Capraz Dogrulama): Tum Modellerin Karmasiklik Matrisleri",
                 fontsize=13.5, fontweight='bold', color='#0f172a', y=1.02)
    for idx, m in enumerate(models):
        acc = k_metrics[m]['accuracy']
        f1 = k_metrics[m]['macro_f1']
        plot_cm_on_ax(axes[idx], k_metrics[m]['confusion_matrix'], k_names, f"{m}\nAcc: %{acc} | F1: %{f1}", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig08_cm_kaggle_all.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    for m in models:
        fig, ax = plt.subplots(figsize=(5.5, 4.8), dpi=300)
        acc = k_metrics[m]['accuracy']
        f1 = k_metrics[m]['macro_f1']
        im = plot_cm_on_ax(ax, k_metrics[m]['confusion_matrix'], k_names, f"Kaggle Test Karmasiklik Matrisi - {m}\n(Acc: %{acc} | Macro F1: %{f1})", fontsize=9.5)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        plt.tight_layout()
        slug = m.lower().replace('-', '').replace(' ', '_')
        plt.savefig(os.path.join(OUT_DIR, f"cm_kaggle_{slug}.png"), dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()

    u_names = summary['uiprmd']['class_names']
    u_metrics = summary['uiprmd']['metrics']
    fig, axes = plt.subplots(1, 5, figsize=(23.0, 5.2), dpi=300)
    fig.suptitle("UI-PRMD Veri Seti (10 Rehabilitasyon Hareketi): Tum Modellerin Karmasiklik Matrisleri",
                 fontsize=14, fontweight='bold', color='#0f172a', y=1.02)
    for idx, m in enumerate(models):
        acc = u_metrics[m]['accuracy']
        f1 = u_metrics[m]['macro_f1']
        plot_cm_on_ax(axes[idx], u_metrics[m]['confusion_matrix'], u_names, f"{m}\nAcc: %{acc} | F1: %{f1}", fontsize=7.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig09_cm_uiprmd_all.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def make_model_comparison_chart(summary):
    models = ['1D-CNN', 'BiLSTM', 'BiGRU', 'CNN-BiLSTM', 'XGBoost']
    km = summary['kaggle']['metrics']
    um = summary['uiprmd']['metrics']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=300)
    x = np.arange(len(models))
    w = 0.20

    acc_k = [km[m]['accuracy'] for m in models]
    f1_k = [km[m]['macro_f1'] for m in models]
    kap_k = [km[m]['kappa'] * 100.0 for m in models]
    auc_k = [km[m]['roc_auc'] for m in models]

    b1 = ax1.bar(x - 1.5 * w, acc_k, w, label='Accuracy (%)', color='#0284c7')
    b2 = ax1.bar(x - 0.5 * w, f1_k, w, label='Macro F1 (%)', color='#16a34a')
    b3 = ax1.bar(x + 0.5 * w, kap_k, w, label="Cohen's Kappa (x100)", color='#d97706')
    b4 = ax1.bar(x + 1.5 * w, auc_k, w, label='ROC-AUC (%)', color='#7c3aed')
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha='center', va='bottom', fontsize=7.2, fontweight='bold')
    ax1.set_title("Kaggle 448-Video (5-Katli Video Bazli CV)", fontsize=11.5, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.5, fontweight='bold')
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Skor (%)", fontsize=9.5)
    ax1.grid(axis='y', alpha=0.3)
    ax1.legend(fontsize=8.2, loc='lower right')

    acc_u = [um[m]['accuracy'] for m in models]
    f1_u = [um[m]['macro_f1'] for m in models]
    kap_u = [um[m]['kappa'] * 100.0 for m in models]
    w2 = 0.25
    u1 = ax2.bar(x - w2, acc_u, w2, label='Accuracy (%)', color='#0284c7')
    u2 = ax2.bar(x, f1_u, w2, label='Macro F1 (%)', color='#16a34a')
    u3 = ax2.bar(x + w2, kap_u, w2, label="Cohen's Kappa (x100)", color='#d97706')
    for bars in (u1, u2, u3):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}", ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    ax2.set_title("UI-PRMD (10 Fizik Tedavi Hareketi, 132 Ozellik)", fontsize=11.5, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontsize=9.5, fontweight='bold')
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("Skor (%)", fontsize=9.5)
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(fontsize=8.2, loc='lower right')

    fig.suptitle("5 Modelin Iki Veri Seti Uzerindeki Karsilastirmali Test Performansi", fontsize=13.5, fontweight='bold', y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'fig10_model_comparison.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def make_success_failure_figure(summary):
    succ = summary['kaggle']['success_examples']
    fail = summary['kaggle']['failure_examples']
    best_name = summary['kaggle']['best_dl_model']

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 7.6), dpi=300)
    fig.suptitle(f"En Iyi Derin Ogrenme Modeli ({best_name}) - Basarili ve Basarisiz Test Tahmin Ornekleri (Kaggle 5-Katli CV)",
                 fontsize=13, fontweight='bold', color='#0f172a', y=0.98)

    for i in range(3):
        ex = succ[i]
        ax = axes[0, i]
        t = np.arange(len(ex['angle_trace_0']))
        ax.plot(t, ex['angle_trace_0'], color='#16a34a', lw=2.2, label='Omuz/Dirsek Acisi 1')
        ax.plot(t, ex['angle_trace_1'], color='#0284c7', lw=1.8, linestyle='--', label='Eklem Acisi 2')
        ax.set_facecolor('#f0fdf4')
        ax.set_title(
            f"[BASARILI] Video #{ex['vid_id']}\nGercek: {ex['true_class']} | Tahmin: {ex['pred_class']} (%{ex['confidence']})",
            fontsize=9.5, fontweight='bold', color='#166534'
        )
        ax.set_xlabel("Zaman Adimi (Yeniden Orneklenmis Kare)", fontsize=8)
        ax.set_ylabel("Eklem Acisi (Derece)", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc='best')

    for i in range(3):
        ex = fail[i]
        ax = axes[1, i]
        t = np.arange(len(ex['angle_trace_0']))
        ax.plot(t, ex['angle_trace_0'], color='#dc2626', lw=2.2, label='Omuz/Dirsek Acisi 1')
        ax.plot(t, ex['angle_trace_1'], color='#d97706', lw=1.8, linestyle='--', label='Eklem Acisi 2')
        ax.set_facecolor('#fef2f2')
        ax.set_title(
            f"[HATALI] Video #{ex['vid_id']}\nGercek: {ex['true_class']} (%{ex['true_prob']}) -> Tahmin: {ex['pred_class']} (%{ex['confidence']})",
            fontsize=9.2, fontweight='bold', color='#991b1b'
        )
        ax.set_xlabel("Zaman Adimi (Yeniden Orneklenmis Kare)", fontsize=8)
        ax.set_ylabel("Eklem Acisi (Derece)", fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc='best')

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, 'fig11_success_failure_examples.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

def main():
    with open(os.path.join('faz2_outputs', 'results_summary.json'), encoding='utf-8') as f:
        summary = json.load(f)
    make_pipeline_diagram()
    make_all_architectures(summary)
    make_loss_acc_plots(summary)
    make_confusion_matrices(summary)
    make_model_comparison_chart(summary)
    make_success_failure_figure(summary)
    files = sorted(os.listdir(OUT_DIR))
    print(f"Toplam {len(files)} adet 300 DPI gorsel uretildi: {files}")

if __name__ == '__main__':
    main()
