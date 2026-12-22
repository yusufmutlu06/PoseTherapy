# PoseTherapy — İskelet Modeli Tabanlı Derin Öğrenme ile Fizik Tedavi Hareket Analizi

**PoseTherapy**, evde yapılan fizik tedavi ve rehabilitasyon egzersizlerinin iskelet zaman serisi verileri üzerinden sınıflandırılması, biyomekanik doğruluk analizi ve gerçek zamanlı hata tespiti için geliştirilmiş uçtan uca bir yapay zeka sistemidir (**Konya Teknik Üniversitesi — Uygulamalı Yapay Zeka Projesi, Faz 2**).

## Kullanılan Modeller (5 Mimari)
1. **1D-CNN (`src/models/cnn_model.py`):** 2 katmanlı 1B Evrişimli Ağ (`32 -> 64`, `kernel=3`) + BatchNorm + MaxPool + Global Average Pooling + Dropout(0.3).
2. **BiLSTM (`src/models/lstm_model.py`):** 2 katmanlı Çift Yönlü LSTM (`hidden=64`, `dropout=0.2`) + tam bağlı sınıflandırıcı.
3. **BiGRU (`src/models/gru_model.py`):** 2 katmanlı Çift Yönlü GRU (`hidden=64`, `dropout=0.2`) + tam bağlı sınıflandırıcı.
4. **CNN-BiLSTM (`src/models/cnn_lstm_model.py`):** Hibrit 1D-CNN özellik çıkarıcı + 1 katmanlı Çift Yönlü LSTM + Zamansal Ortalama Havuzlama.
5. **XGBoost (`train_kaggle.py`):** 184 zaman serisi özet istatistiği (ortalama, std, min/maks, çeyreklikler, hız) ile eğitilmiş tablosal kıyaslama modeli.

## Faz 2 Final Deneysel Sonuçları (Sıfır Veri Sızıntısı)

### 1. Kaggle Exercise Recognition Time Series (448 Video, 5 Sınıf — 5-Katlı Video Bazlı CV + %15 İç Doğrulama)
| Model | Parametre | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Cohen's Kappa | ROC-AUC (%) | Çıkarım (ms/örnek) |
|---|---|---|---|---|---|---|---|---|
| **XGBoost** | 150 ağaç | **80.13** (±2.75) | **79.03** | **78.69** | **78.81** | **0.7492** | **95.92** | 0.0218 |
| **1D-CNN** | **8,965** | **76.56** (±1.94) | **75.25** | **74.65** | **74.77** | **0.7038** | **93.62** | **0.0138** |
| **CNN-BiLSTM** | 79,493 | 74.78 (±2.91) | 73.88 | 73.48 | 73.57 | 0.6823 | 92.25 | 0.0277 |
| **BiLSTM** | 149,189 | 66.29 (±2.34) | 63.23 | 63.71 | 63.36 | 0.5742 | 86.25 | 0.0411 |
| **BiGRU** | 112,965 | 66.07 (±6.75) | 62.90 | 63.63 | 62.84 | 0.5712 | 88.42 | 0.1228 |

### 2. UI-PRMD Fizik Tedavi Veri Seti (10 Sınıf, 132 Özellik: 66 Açı + 66 3B Pozisyon)
| Model | Parametre | Accuracy (%) | Macro F1 (%) | Cohen's Kappa | ROC-AUC (%) |
|---|---|---|---|---|---|
| **1D-CNN** | 19,754 | **100.00** | **100.00** | **1.0000** | **100.00** |
| **BiLSTM** | 205,162 | **100.00** | **100.00** | **1.0000** | **100.00** |
| **CNN-BiLSTM** | 90,122 | **100.00** | **100.00** | **1.0000** | **100.00** |
| **BiGRU** | 154,986 | 90.00 | 86.67 | 0.8889 | 100.00 |
| **XGBoost** | 150 ağaç | 90.00 | 86.67 | 0.8889 | 100.00 |

### 3. Canlı Kamera & Video Analiz Modeli (16 Fizik Tedavi Egzersizi + Bekleme)
- **Model:** `Rehab1DCNN` (`train_live_pose.py` -> `best_live_pose_cnn.pt`) — 26 kamera/ölçek-bağımsız MediaPipe biyomekanik özelliği, 24 kare kayan pencere.
- **Doğrulama:** **%96.89 Doğruluk | %97.08 Macro F1** (`16/16` egzersiz videosunda otomatik tanıma + tekrar sayımı + sürekli anlık doğruluk `%0-100`).

## Proje Yapısı
- `src/models/`: `cnn_model.py`, `lstm_model.py`, `gru_model.py`, `cnn_lstm_model.py`
- `src/data_preprocessing.py`, `src/dataset.py`: Bölme sonrası filtreleme ve yalnızca eğitim setine fit edilen normalizasyon.
- `src/pose_estimator.py`, `src/angle_calculator.py`, `src/exercise_recognition.py`, `src/exercise_analyzer.py`, `src/scoring_engine.py`, `src/visual_guide.py`, `src/rehab_session.py`: Canlı kamera/video biyomekanik analiz motoru.
- `train.py`, `evaluate.py`, `predict.py`, `visualize.py`: UI-PRMD eğitim, değerlendirme, tahmin ve karmaşıklık matrisi araçları.
- `train_kaggle.py`: 448 videoluk 5-katlı video bazlı çapraz doğrulama (sıfır veri sızıntısı).
- `train_live_pose.py`: 16 canlı egzersiz için 1D-CNN eğitim betiği.
- `faz2_experiment.py`, `faz2_figures.py`: Tüm Faz 2 deneylerini tekrarlanabilir biçimde çalıştırıp `faz2_outputs/` altındaki JSON sonuçları ve 300 DPI görselleri üretir.
- `web_app.py`, `web/index.html`: Canlı kamera, video yükleme/analiz, tam ekran uzaktan görünüm ve model kıyaslama web arayüzü.

## Kurulum ve Çalıştırma
```powershell
pip install -r requirements.txt
```

**1. Web Arayüzünü Başlatma (Canlı Kamera + Video Analiz + Model Kıyaslama):**
```powershell
python web_app.py
```
Tarayıcı otomatik olarak `http://127.0.0.1:8000` adresinde açılır.

**2. UI-PRMD Modellerini Eğitme ve Değerlendirme:**
```powershell
python train.py --model cnn
python train.py --model lstm
python train.py --model gru
python train.py --model cnn_lstm
python evaluate.py --model cnn_lstm
```

**3. Kaggle 5-Katlı Çapraz Doğrulama & Tüm Faz 2 Deney/Görsellerini Yeniden Üretme:**
```powershell
python train_kaggle.py
python faz2_experiment.py
python faz2_figures.py
```
