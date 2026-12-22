# PoseTherapy — Faz 2 Sunum İçeriği (PowerPoint Slayt Planı)

> **Ders:** Uygulamalı Yapay Zeka (Faz 2 Teslimi)  
> **Öğrenci:** Yusuf Mutlu — Yapay Zeka ve Makine Öğrenmesi Bölümü, Konya Teknik Üniversitesi  
> **Not:** Kılavuz gereği sunuma Kaynakça slaytı eklenmemiştir. Tüm görseller `faz2_outputs/figures/` klasöründe 300 DPI PNG olarak hazırdır.

---

## Slayt 1: Kapak Slaytı
- **Başlık:** PoseTherapy: İskelet Modeli Tabanlı Derin Öğrenme ile Evde Fizik Tedavi Egzersizlerinin Doğruluk Analizi ve Hata Tespiti
- **Alt Başlık:** Uygulamalı Yapay Zeka — Faz 2 Model Geliştirme, Deneysel Sonuçlar ve Canlı Sistem
- **Hazırlayan:** Yusuf Mutlu | Yapay Zeka ve Makine Öğrenmesi Bölümü, Konya Teknik Üniversitesi
- **Konulacak Görsel:** Web arayüzü canlı ekran görüntüsü veya `fig01_pipeline.png` küçük önizleme.

---

## Slayt 2: 1. Genel İş Akışı (Pipeline) ve Veri Sızıntısı Önleme
- **Uçtan Uca Akış:**
  - Ham Veri (UI-PRMD 10 sınıf, Kaggle 448 video 5 sınıf, Canlı MediaPipe 16 egzersiz) → EDA → **Önce Bölme (Split)** → Ön İşleme & Normalizasyon → 5 Model Eğitimi → Dış Test Değerlendirme → Canlı Web Uygulaması.
- **Veri Sızıntısını Önleme Bariyeri (Kritik Nokta):**
  - **UI-PRMD:** Kronolojik %75/%25 bölme sonrası interpolasyon, hareketli ortalama ve Z-skoru yalnızca eğitim setine fit edildi.
  - **Kaggle (448 Video):** Kare bazlı değil **5-katlı video bazlı Stratified CV** + her katta **%15 iç doğrulama** (early stopping dış test katına asla temas etmez).
- **Konulacak Görsel:** `faz2_outputs/figures/fig01_pipeline.png`

---

## Slayt 3: 2. Kullanılan Yöntemler ve Model Mimarileri — Bölüm A (Evrişimli ve Tekrarlayan Ağlar)
- **Seçilen 5 Mimari (4 Derin Öğrenme + 1 Tablosal Baz):**
  - **1D-CNN (`Rehab1DCNN`):** 2× Conv1d (32→64, kernel=3) + BatchNorm + ReLU + MaxPool(2) + Global Average Pooling + Dropout(0.3) + Linear. *(Yalnızca 8.965–19.754 parametre — en hafif ve en hızlı mimari).*
  - **BiLSTM (`RehabLSTM`):** 2 katmanlı Çift Yönlü LSTM (hidden=64→128, dropout=0.2) + Son adım + FC(128→32→C). *(Uzun menzilli çift yönlü zaman bağımlılıkları).*
  - **BiGRU (`RehabGRU`):** 2 katmanlı Çift Yönlü GRU (hidden=64→128, dropout=0.2) + Son adım + FC(128→32→C). *(LSTM'e göre %24 daha az parametre).*
- **Konulacak Görseller:** `faz2_outputs/figures/fig02_arch_1dcnn.png` ve `faz2_outputs/figures/fig03_arch_bilstm.png` *(isteğe bağlı `fig04_arch_bigru.png` ek slayt olarak bölünebilir)*

---

## Slayt 4: 2. Kullanılan Yöntemler ve Model Mimarileri — Bölüm B (Hibrit Mimari, XGBoost ve Canlı Sistem)
- **Hibrit CNN-BiLSTM (`RehabCNNLSTM`):**
  - Conv1d(32→64) + BN + ReLU + MaxPool(2) → 1-Katman BiLSTM(64→128) → **Zamansal Ortalama Havuzlama (Mean Pool)** → Dropout(0.3) → FC(128→32→C).
  - Yerel kinematik gürültü bastırma + küresel sekans özetleme avantajı.
- **XGBoost (Tablosal Baz):**
  - Her zaman serisi kanalından 8 istatistik (ort., std, min, maks, Q25, Q75, hız ort./std) → 184 özellik, 150 ağaç.
- **Canlı MediaPipe + 1D-CNN Sistemi:**
  - 33 MediaPipe ekleminden 26 kamera/ölçek-bağımsız biyomekanik özellik → 17 sınıflı canlı `Rehab1DCNN` (%96,89 Val Acc) + sürekli anlık doğruluk (%0–100) + tekrar sayacı.
- **Konulacak Görsel:** `faz2_outputs/figures/fig05_arch_cnnlstm.png` *(ve isteğe bağlı `fig04_arch_bigru.png`)*

---

## Slayt 5: 3. Deneysel Düzenek ve Eğitim Parametreleri
- **Konulacak Tablo:**

| Bileşen / Hiperparametre | UI-PRMD (10 Sınıf) | Kaggle 448-Video (5 Sınıf) | Canlı Pose 1D-CNN (17 Sınıf) |
|---|---|---|---|
| **Ortam & Donanım** | Python 3.10, PyTorch 2.14.1 (CPU), AMD64 | Python 3.10, PyTorch 2.14.1, XGBoost 3.0.2 | PyTorch 2.14.1, MediaPipe, OpenCV |
| **Giriş Boyutu (T × F)** | `24 × 132` (66 açı + 66 3B poz.) | `30 × 23` (DL) / `184` (XGB) | `24 × 26` (ölçek-bağımsız) |
| **Optimizer & LR** | AdamW (`lr=0.001`, `wd=1e-3`) | AdamW (`lr=0.002`, `wd=1e-3`) | AdamW (`lr=0.002`, `wd=1e-3`) |
| **Scheduler & Early Stop** | ReduceLROnPlateau, patience=15 | ReduceLROnPlateau, patience=12 (iç val) | CosineAnnealingLR (`T_max=50`) |
| **Batch / Epoch / Seed** | `16` / `55` / `seed=42` | `32` / `45` / `seed=42+fold` | `32` / `50` / `seed=42` |
| **Kayıp Fonksiyonu** | `CrossEntropyLoss (label_smoothing=0.05)` | `CrossEntropyLoss (label_smoothing=0.05)` | Ağırlıklı `CrossEntropyLoss (0.03)` |

- **Kayıp Fonksiyonu Gerekçesi:** Çok sınıflı zaman serilerinde aşırı güveni (overconfidence) ve aşırı öğrenmeyi azaltmak için etiket yumuşatmalı çapraz entropi tercih edildi.

---

## Slayt 6: 4. Performans Değerlendirme Metrikleri
- **Tek bir metriğe bağlı kalmadan 6 ortak metrik kullanıldı:**
  - **Accuracy (%):** Genel doğru tahmin oranı.
  - **Macro Precision & Macro Recall (%):** Her sınıfın eşit ağırlıkla kesinlik ve yakalama başarısı.
  - **Macro F1-Score (%):** Azınlık sınıflarındaki (ör. `squat`: 63 video) performansı gizlemeden ölçen ana karar metriği.
  - **Cohen's Kappa ($\kappa$):** Şansa bağlı uyumdan arındırılmış tutarlılık skoru.
  - **ROC-AUC (OvR Macro):** Olasılık kalibrasyonu ve sınıfları ayırma gücü.
  - **Verimlilik:** Parametre sayısı ve örnek başı çıkarım süresi (ms).
- **Hesaplama Bölümü:** UI-PRMD'de ayrılmış %25 test bölümü; Kaggle'da 5 katlı CV dış test katlarının tamamı (448 video, sıfır veri sızıntısı).

---

## Slayt 7: 5. Deneysel Sonuçlar — Karşılaştırmalı Tablolar ve Grafikler
- **Kaggle 448-Video (5-Katlı Video Bazlı CV, Sıfır Sızıntı):**

| Model | Parametre | Accuracy (%) | Macro F1 (%) | Kappa | ROC-AUC (%) | Süre (ms) |
|---|---|---|---|---|---|---|
| **XGBoost** | 150 ağaç | **80,13** (±2,75) | **78,81** | **0,7492** | **95,92** | 0,0218 |
| **1D-CNN** | **8.965** | **76,56** (±1,94) | **74,77** | **0,7038** | **93,62** | **0,0138** |
| **CNN-BiLSTM** | 79.493 | 74,78 (±2,91) | 73,57 | 0,6823 | 92,25 | 0,0277 |
| **BiLSTM** | 149.189 | 66,29 (±2,34) | 63,36 | 0,5742 | 86,25 | 0,0411 |
| **BiGRU** | 112.965 | 66,07 (±6,75) | 62,84 | 0,5712 | 88,42 | 0,1228 |

- **UI-PRMD (10 Sınıf, 132 Özellik):** `1D-CNN`, `BiLSTM` ve `CNN-BiLSTM` **%100,00 Acc / %100,00 Macro F1**; `BiGRU` ve `XGBoost` **%90,00 Acc / %86,67 Macro F1**.
- **Canlı 17-Sınıflı Sistem:** `Rehab1DCNN` → **%96,89 Val Acc / %97,08 Macro F1** (16/16 gerçek egzersiz videosu otomatik tanındı).
- **Konulacak Görsel:** `faz2_outputs/figures/fig10_model_comparison.png`

---

## Slayt 8: 5. Deneysel Sonuçlar — Eğitim Eğrileri ve Karmaşıklık Matrisleri
- **Eğitim/Doğrulama Eğrileri Gözlemi:**
  - `1D-CNN` ve `CNN-BiLSTM` düzenli yakınsama ve düşük aşırı öğrenme gösterdi.
  - Saf `BiLSTM` / `BiGRU` yüksek parametre nedeniyle Kaggle'da daha erken platoya ulaştı.
- **Karmaşıklık Matrisi Gözlemi:**
  - Üst vücut hareketleri (`jumping_jack`, `pull_up`, `push_up`) yüksek kesinlikle ayrıştı.
  - En çok karışan çift: Benzer kalça-diz fleksiyonu içeren `squat` ↔ `situp`.
- **Konulacak Görseller:** `faz2_outputs/figures/fig07_loss_acc_kaggle.png` ve `faz2_outputs/figures/fig08_cm_kaggle_all.png` *(UI-PRMD için ek slayt: `fig06_loss_acc_uiprmd.png` ve `fig09_cm_uiprmd_all.png`)*

---

## Slayt 9: 5. Deneysel Sonuçlar — Başarılı ve Başarısız Tahmin Örnekleri
- **Başarılı Örnekler (1D-CNN, Kaggle Test):**
  - Video #85 (`jumping_jack` → `%99,86`), Video #237 (`push_up` → `%99,80`), Video #145 (`pull_up` → `%99,28`).
- **Başarısız Örnekler & Biyomekanik Nedenleri:**
  - Video #356 (`situp` → `squat`) ve Video #444 (`squat` → `situp`): Benzer kalça/diz bükülme açıları ve en küçük sınıf (`squat`: 63 video) etkisi.
  - Video #414 (`squat` → `jumping_jack`): Geniş kol salınımı içeren squat kaydı.
- **Konulacak Görsel:** `faz2_outputs/figures/fig11_success_failure_examples.png`

---

## Slayt 10: 6. Sonuçların Literatür ile Karşılaştırılması
- **Konulacak Tablo:**

| Çalışma / Yıl | Veri Seti | Yöntem | Metrik 1 | Metrik 2 |
|---|---|---|---|---|
| Liao vd. (2020) | UI-PRMD (10 denek, Vicon) | Autoencoder + GMM + ST-NN | Kalite Skoru (MAD) | RMSE (Regresyon) |
| Deb vd. (2022) | UI-PRMD & KIMORE | ST-GCN + Attention + LSTM | Ort. MAE (~0,01) | Kalite Regresyonu |
| Zaher vd. (2024) | UI-PRMD (Tam 10 denek) | LSTM / GRU / CNN-LSTM | Acc: %98,50 (LSTM) | Acc: %87,8–92,9 (CNN-LSTM) |
| **Bu Çalışma (UI-PRMD)** | **UI-PRMD (Yerel 10 sınıf)** | **1D-CNN / BiLSTM / CNN-BiLSTM** | **Acc: %100,00** | **Macro F1: %100,00** |
| **Bu Çalışma (Kaggle CV)** | **Exercise Rec. (448 video)** | **XGBoost / 1D-CNN / CNN-BiLSTM** | **Acc: %80,13 / %76,56** | **Macro F1: %78,81 / %74,77** |

- **Bilimsel Şeffaflık Notu:** Literatürdeki çalışmalar farklı veri bölme, denek sayısı ve görev tanımlarına (regresyon vs. sınıflandırma) sahip olduğundan doğrudan birebir üstünlük iddiası yapılmamış; kişi-bağımsız 448 videoluk sıfır sızıntılı CV skoru temel genelleme göstergesi olarak sunulmuştur.

---

## Slayt 11: 7. Tartışma, Sınırlılıklar ve Genel Değerlendirme
- **Neden 1D-CNN ve CNN-BiLSTM Kazandı?**
  - **1D-CNN:** Yalnızca 8.965 parametre + Global Average Pooling → en düşük kat varyansı (`±1,94%`), en hızlı çıkarım (`0,0138 ms`), canlı web kamerasında 30 FPS çalışma.
  - **CNN-BiLSTM:** Saf BiLSTM'e göre **+8,49 puan** artış (`%66,29 → %74,78`), daha az parametre ve ortalama zamansal havuzlama avantajı.
  - **XGBoost:** 184 özet istatistikle tablosal veride en yüksek skor (`%80,13`), ancak ham canlı akış yerine tüm video özetine ihtiyaç duyar.
- **Sınırlılıklar:**
  - Yerel UI-PRMD alt kümesinde 1 denek/hareket bulunması; tek kameralı derinlik ($z$) gürültüsü; `squat` sınıfının azınlıkta kalması.
- **Gelecek Çalışmalar & Canlı Demo:**
  - 10 denekli tam UI-PRMD `GroupKFold` testi, hafif ST-GCN / Transformer entegrasyonu ve klinik fizyoterapist doğrulaması.
  - **Canlı Demo Komutu:** `python web_app.py` → `http://127.0.0.1:8000` (16 egzersiz, otomatik 1D-CNN tanıma, tekrar sayacı, sürekli anlık doğruluk ve görsel hata düzeltme).
