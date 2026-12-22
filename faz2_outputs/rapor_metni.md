# İskelet Modeli Tabanlı Derin Öğrenme Yöntemleriyle Evde Fizik Tedavi Egzersizlerinin Doğruluk Analizi ve Hata Tespiti

# Skeleton Based Deep Learning Approaches for Accuracy Analysis and Error Detection of Home Physical Therapy Exercises

**Yusuf Mutlu**  
Yapay Zeka ve Makine Öğrenmesi Bölümü  
Konya Teknik Üniversitesi  
Konya, Türkiye  

---

## Özetçe

Evde yürütülen fizik tedavi ve rehabilitasyon programlarında hastaların egzersizleri fizyoterapist gözetimi olmadan hatalı veya eksik gerçekleştirmesi iyileşme sürecini olumsuz etkilemekte ve ikincil sakatlık riskini artırmaktadır. Bu çalışmada, eklem koordinatları ve eklem açılarından oluşan iskelet zaman serisi verilerini kullanarak rehabilitasyon hareketlerini sınıflandıran ve gerçek zamanlı biyomekanik geri bildirim üreten PoseTherapy sistemi geliştirilmiş ve beş farklı makine öğrenmesi ve derin öğrenme mimarisi karşılaştırmalı olarak değerlendirilmiştir. Deneyler iki halka açık kıyaslama veri seti ve canlı kamera ortamından oluşturulan on altı hareketlik iskelet veri seti üzerinde yürütülmüştür. Veri sızıntısını önlemek amacıyla yumuşatma, normalizasyon ve erken durdurma adımları her deneyde yalnızca eğitim bölümü üzerinden uygulanmıştır. On sınıflı UI-PRMD veri setinde açı ve üç boyutlu konum birleşimi ile 1D-CNN, BiLSTM ve CNN-BiLSTM modelleri yüzde 100 doğruluk ve yüzde 100 makro F1 değerine, BiGRU ve XGBoost modelleri ise yüzde 90 doğruluk ve yüzde 86,67 makro F1 değerine ulaşmıştır. Daha gerçekçi ve kişi bağımsız genelleme sunan 448 videoluk Exercise Recognition Time Series veri setinde beş katlı video bazlı çapraz doğrulama ve iç doğrulama düzeni altında XGBoost yüzde 80,13 doğruluk ve yüzde 78,81 makro F1 ile en yüksek tablosal başarıyı elde etmiştir. Uçtan uca derin öğrenme mimarileri arasında 1D-CNN yalnızca 8.965 parametre ile yüzde 76,56 doğruluk, yüzde 74,77 makro F1 ve yüzde 93,62 ROC-AUC elde ederek en başarılı ve en kararlı ağ olmuş, hibrit CNN-BiLSTM mimarisi ise yüzde 74,78 doğruluk ile saf BiLSTM ve BiGRU modellerine göre belirgin bir iyileşme sağlamıştır. Ayrıca MediaPipe tabanlı yirmi altı ölçek bağımsız biyomekanik özellik ile eğitilen canlı 1D-CNN modeli on yedi sınıfta yüzde 96,89 doğrulama doğruluğu ve yüzde 97,08 makro F1 ile gerçek zamanlı web arayüzüne entegre edilmiştir.

**Anahtar Kelimeler:** fizik tedavi, rehabilitasyon hareket analizi, iskelet zaman serisi, derin öğrenme, evrişimli sinir ağı, biyomekanik hata tespiti

---

## Abstract

In home based physical therapy and rehabilitation programs, performing prescribed exercises without direct supervision frequently leads to improper posture, incomplete range of motion, and increased risk of secondary injury. This study presents PoseTherapy, a skeleton based exercise recognition and biomechanical error detection framework, and conducts a rigorous comparative evaluation of five machine learning and deep learning architectures across multiple time series benchmarks. To strictly eliminate data leakage, smoothing, normalization, and early stopping model selection are fitted exclusively on training partitions after chronological or video level splitting. On the ten class UI-PRMD dataset using combined joint angles and three dimensional joint positions, 1D-CNN, BiLSTM, and CNN-BiLSTM achieve 100.00 percent accuracy and 100.00 percent macro F1 score, whereas BiGRU and XGBoost reach 90.00 percent accuracy and 86.67 percent macro F1 score. On the more challenging 448 video Exercise Recognition Time Series dataset evaluated under five fold stratified video level cross validation with nested inner validation, XGBoost achieves the highest overall accuracy at 80.13 percent and 78.81 percent macro F1 score using statistical summary features. Among end to end deep learning models, 1D-CNN delivers the best performance and lowest cross fold variance with 76.56 percent accuracy, 74.77 percent macro F1 score, and 93.62 percent macro ROC-AUC using only 8,965 parameters, while the hybrid CNN-BiLSTM architecture attains 74.78 percent accuracy, outperforming pure BiLSTM and BiGRU baselines by over eight percentage points. Finally, a lightweight 1D-CNN trained on twenty six scale invariant MediaPipe biomechanical features reaches 96.89 percent validation accuracy and 97.08 percent macro F1 score across seventeen live exercise classes, powering real time repetition counting and posture feedback.

**Keywords:** physical therapy, rehabilitation movement analysis, skeleton time series, deep learning, convolutional neural network, biomechanical error detection

---

## I. GİRİŞ

Kas-iskelet sistemi rahatsızlıkları, ortopedik cerrahi sonrası iyileşme süreçleri ve nörolojik rehabilitasyon programları, düzenli ve biyomekanik açıdan doğru uygulanan egzersiz seansları gerektirmektedir. Klinik ortamda fizyoterapist gözetiminde doğru biçimde öğrenilen hareketler, hasta ev ortamına geçtiğinde denetim eksikliği nedeniyle kompansasyon (telafi edici yanlış duruş), yetersiz eklem hareket açıklığı (ROM) ve kontrolsüz tempo gibi hatalarla uygulanabilmektedir. Bu durum tedavi süresini uzatmakta, sağlık harcamalarını artırmakta ve hastanın egzersize olan bağlılığını düşürmektedir.

Geleneksel hareket yakalama (motion capture) sistemleri milimetrik doğruluk sunmakla birlikte yüksek donanım maliyeti, işaretleyici (marker) yerleştirme gereksinimi ve laboratuvar bağımlılığı nedeniyle ev kullanımına uygun değildir. Buna karşın son yıllarda gelişen tek kameralı iskelet tahmin modelleri (ör. MediaPipe BlazePose [6]) ve derin öğrenme tabanlı zaman serisi sınıflandırıcıları, standart bir web kamerası ile düşük maliyetli, temassız ve gerçek zamanlı rehabilitasyon takibini mümkün kılmaktadır.

Çalışmanın birinci fazında (Faz 1) kapsamlı keşifsel veri analizi (EDA) gerçekleştirilmiş; UI-PRMD veri setindeki 10 temel rehabilitasyon egzersizinin açı ve 3B eklem pozisyonu dağılımları, kare uzunlukları, eksik değer örüntüleri ve zaman serisi dinamikleri incelenmiştir. Faz 1 incelemeleri sonucunda yalnızca eklem açılarının değil, 3B uzamsal eklem konumlarının da sınıflar arası ayrışmayı güçlendirdiği, ancak yerel UI-PRMD alt kümesinin denek sayısı bakımından kısıtlı olması nedeniyle çok denekli ikinci bir video zaman serisi veri seti üzerinde video bazlı çapraz doğrulama yapılmasının bilimsel genelleme açısından zorunlu olduğu belirlenmiştir.

Bu çalışmanın (Faz 2) temel amacı ve katkıları şunlardır:
1. İskelet tabanlı zaman serisi verilerinde **1D-CNN**, **BiLSTM**, **BiGRU**, hibrit **CNN-BiLSTM** ve tablosal **XGBoost** olmak üzere beş farklı yapay zeka modelini veri sızıntısından tamamen arındırılmış ortak bir deneysel düzenek üzerinde kıyaslamak.
2. Normalizasyon, hareketli ortalama filtresi ve erken durdurma adımlarının tamamını bölme sonrası yalnızca eğitim setine sınırlayarak bilimsel açıdan güvenilir ve tekrarlanabilir test metrikleri elde etmek.
3. En verimli derin öğrenme mimarisini (1D-CNN) MediaPipe tabanlı 26 ölçek-bağımsız biyomekanik özellik ile eğiterek 16 fizik tedavi egzersizini canlı kameradan ve yüklenen videolardan otomatik tanıyan, tekrar sayan ve sürekli anlık form doğruluğu (%0–%100) üreten uçtan uca bir web uygulaması (**PoseTherapy**) olarak sunmak.

---

## II. LİTERATÜR TARAMASI

İskelet verilerine dayalı fizik tedavi egzersizi tanıma ve hareket kalitesi değerlendirme alanı son yıllarda derin öğrenme yöntemlerinin katkısıyla hızla gelişmiştir. Vakanski vd. [1], 10 farklı fizik tedavi hareketini hem optik hareket yakalama (Vicon) hem de derinlik kamerası (Microsoft Kinect) ile doğru ve kasıtlı hatalı tekrarlar halinde kaydederek **UI-PRMD** kıyaslama veri setini literatüre kazandırmıştır. Benzer biçimde Capecci vd. [5], 44 sağlıklı birey ve 34 motor bozukluğu olan hastadan alınan RGB-D iskelet kayıtlarını klinik puanlarla eşleştiren **KIMORE** veri setini oluşturarak uzaktan rehabilitasyon değerlendirmesi için önemli bir referans sunmuştur.

Derin öğrenme tabanlı değerlendirme çalışmalarında Liao vd. [2], UI-PRMD veri seti üzerinde oto-kodlayıcılar ile boyut indirgeme, Gauss Karışım Modeli (GMM) tabanlı olasılıksal hareket kalitesi ölçümü ve uzamsal-zamansal sinir ağları (CNN, LSTM ve hiyerarşik ağlar) önererek hareket kalitesini sürekli regresyon puanı (MAD/RMSE) olarak tahmin etmiştir. Deb vd. [3] ise eklemler arasındaki anatomik komşuluk ilişkilerini doğrudan çizge yapısında modellemek amacıyla **Uzamsal-Zamansal Çizge Evrişimli Ağlar (ST-GCN)** ve öz-dikkat (self-attention) mekanizmalarını UI-PRMD ve KIMORE veri setlerine uygulamış, değişken uzunluklu tekrarları LSTM bileşeniyle işleyerek düşük ortalama mutlak hata (MAE) değerleri elde etmiştir.

Çoklu veri setlerinde egzersiz sınıflandırmasına odaklanan güncel bir çalışmada Zaher vd. [4], UI-PRMD dahil olmak üzere farklı rehabilitasyon veri setleri üzerinde RNN ve CNN tabanlı mimarileri kıyaslamış; LSTM mimarisinde %98,50, GRU mimarisinde %92,40 ve hibrit CNN-LSTM yapılandırmalarında %87,80–%92,86 aralığında sınıflandırma doğruluğu bildirmiştir. Gerçek zamanlı ve düşük maliyetli ev kullanımı tarafında ise Bazarevsky vd. [6] tarafından geliştirilen **BlazePose** (MediaPipe Pose), 33 vücut eklem noktasını standart CPU/mobil cihazlarda saniyede 30 kare üzerinde çıkararak derinlik sensörüne duyulan bağımlılığı ortadan kaldırmıştır. Tablosal zaman serisi özet özellikleri tarafında ise Chen ve Guestrin [7] tarafından önerilen **XGBoost**, küçük ve orta ölçekli veri setlerinde yüksek genelleme gücü ve düzenlileştirme kapasitesiyle derin öğrenme modelleri için güçlü bir kıyaslama tabanı (baseline) oluşturmaktadır.

Mevcut literatür incelendiğinde çalışmaların önemli bir bölümünün yalnızca çevrimdışı iskelet dosyaları üzerinde yüksek doğruluk raporladığı, ancak veri sızıntısı önleme protokolleri, çoklu mimari verimlilik karşılaştırması ve gerçek zamanlı web kamerası geri bildirimini tek bir bütünleşik sistemde birleştiren çalışmaların sınırlı olduğu görülmektedir. Bu çalışma, hem titiz çoklu-model deneysel kıyaslaması hem de çalışan canlı biyomekanik analiz arayüzüyle bu boşluğa katkı sunmaktadır.

---

## III. MATERYAL VE YÖNTEM

### A. Kullanılan Veri Setleri

Çalışmada modellerin hem kontrollü rehabilitasyon verileri hem de çok denekli gerçek video verileri üzerindeki genelleme başarısını ölçmek amacıyla iki kıyaslama veri seti ve canlı uygulama için oluşturulan bir eklem zaman serisi veri seti kullanılmıştır (Tablo I).

**Tablo I: Çalışmada Kullanılan Veri Setlerinin Özeti**

| Veri Seti | Örnek / Video Sayısı | Sınıf Sayısı | Özellik Boyutu (F) | Sekans Uzunluğu (T) | Veri Bölme Stratejisi |
|---|---|---|---|---|---|
| **UI-PRMD (Yerel Alt Küme)** [1] | 10 kayıt (61 eğitim / 10 test penceresi) | 10 rehabilitasyon hareketi | 132 (66 eklem açısı + 66 3B pozisyon) | 24 kare (adım=4) | Kronolojik %75 Eğitim / %25 Test |
| **Exercise Recognition Time Series (`archive (1)`)** | 448 video (83.922 kare) | 5 sınıf (`jumping_jack`: 107, `pull_up`: 101, `push_up`: 99, `situp`: 78, `squat`: 63) | 23 zamansal (7 açı + 16 3B mesafe) / 184 tablosal özet | 30 kare (yeniden örneklenmiş) | 5-Katlı Katmanlı Video Bazlı CV + %15 İç Doğrulama |
| **PoseTherapy Canlı İskelet Seti** | 16 video + artırım (4.466 eğitim / 257 doğrulama penceresi) | 17 sınıf (16 fizik tedavi hareketi + Bekleme) | 26 ölçek-bağımsız MediaPipe özelliği | 24 kare (adım=1–3) | Video içi %80 Eğitim / %20 Doğrulama + Sağ-Sol Ayna Artırımı |

UI-PRMD veri seti 10 temel fizik tedavi hareketini (Derin Squat, Engel Adımlama, Düz Çizgi Lunge, Yan Lunge, Otur-Kalk, Bacak Kaldırma, Omuz Abduksiyon, Omuz Ekstansiyon, Omuz Rotasyonu ve Omuz Skapsiyon) içermektedir. Her hareket kaydı için `*_angles.txt` (66 açısal özellik) ve `*_positions.txt` (66 3B eklem koordinatı) eşleştirilerek 132 boyutlu çok kipli bir zaman serisi oluşturulmuştur. İkinci veri seti olan 448 videoluk Kaggle Exercise Recognition Time Series veri seti ise `angles.csv` ve `calculated_3d_distances.csv` tablolarının `vid_id` ve `frame_order` anahtarları üzerinden birleştirilmesiyle her video için 23 boyutlu zaman serisine dönüştürülmüş; ayrıca XGBoost modeli için her özellik kanalından ortalama, standart sapma, minimum, maksimum, %25 ve %75 yüzdelik, ortalama mutlak hız ve hız standart sapması çıkarılarak 184 öznitelikli tablosal temsil elde edilmiştir.

### B. Ön İşleme, Pencereleme ve Veri Sızıntısının Önlenmesi

Zaman serisi sınıflandırmasında en sık karşılaşılan metodolojik hatalardan biri, aynı videoya ait karelerin rastgele eğitim ve test kümelerine dağıtılması veya normalizasyon/filtreleme parametrelerinin tüm veri seti üzerinden hesaplanmasıdır. Bu çalışmada genel iş akışı (Şekil 1) veri sızıntısını tamamen engelleyecek şekilde tasarlanmıştır:

1. **Önce Bölme, Sonra Ön İşleme (UI-PRMD):** `src/dataset.py` modülünde ham sekanslar filtrelenmeden önce kronolojik olarak %75 eğitim ve %25 test olarak ikiye ayrılır. Doğrusal eksik değer interpolasyonu ve 5 karelik hareketli ortalama filtresi (`apply_moving_average_filter`) eğitim ve test parçalarına birbirinden bağımsız uygulanır; böylece sınır karelerinden test setine bilgi sızması önlenir.
2. **Video Bazlı 5-Katlı Çapraz Doğrulama ve İç Doğrulama (Kaggle):** `train_kaggle.py` ve `faz2_experiment.py` betiklerinde bölme işlemi kare bazlı değil, tamamen **video bazlı (`StratifiedKFold`, $k=5$)** yapılır; bir videonun hiçbir karesi aynı anda hem eğitim hem test katında bulunmaz. Ayrıca erken durdurma ve en iyi epoch seçiminin dış test katına sızmasını önlemek için her eğitim katının %15'i katmanlı iç doğrulama (`StratifiedShuffleSplit`) olarak ayrılır. Seçilen en iyi model ağırlıkları dış test katı üzerinde yalnızca bir kez değerlendirilir.
3. **Yalnızca Eğitim Setine Fit Edilen Normalizasyon:** Derin öğrenme modellerinde Z-skoru normalizasyonu ($\mu_{\text{train}}, \sigma_{\text{train}}$) yalnızca eğitim tensörü (veya iç eğitim alt kümesi) üzerinden hesaplanır; doğrulama ve test kümeleri bu sabit istatistiklerle dönüştürülür. XGBoost için `StandardScaler` yalnızca ilgili katın eğitim setine `fit_transform`, test setine ise `transform` olarak uygulanır. Eğitilmiş UI-PRMD modellerinde $\mu_{\text{train}}$ ve $\sigma_{\text{train}}$ değerleri `.pt` kontrol noktasına kaydedilerek tekil tahmin (`predict.py`) aşamasında da birebir tutarlılık sağlanır.

*(Bkz. Şekil 1: `faz2_outputs/figures/fig01_pipeline.png` — PoseTherapy Genel İş Akışı ve Veri Sızıntısı Önleme Mimarisi)*

### C. Kullanılan Modeller ve Mimariler

Zaman serisi iskelet sınıflandırmasında farklı temsiliyet yaklaşımlarını kıyaslamak amacıyla dört farklı PyTorch derin öğrenme mimarisi ve bir gradyan artırmalı karar ağacı modeli seçilmiştir:

1. **1D-CNN (`Rehab1DCNN` — `src/models/cnn_model.py`, Şekil 2):** Yerel zamansal eklem örüntülerini hızlı ve düşük parametreyle yakalamak için seçilmiştir. Giriş tensörü $(B, T, F)$ devriği alınarak $(B, F, T)$ biçimine getirilir. İki ardışık evrişim bloğu (`Conv1d(F→32, k=3, pad=1) + BatchNorm1d + ReLU + MaxPool1d(2)` ve `Conv1d(32→64, k=3, pad=1) + BatchNorm1d + ReLU + MaxPool1d(2)`) ardından zamansal uzunluktan bağımsız özetleme yapan `AdaptiveAvgPool1d(1)`, `Dropout(0.30)` ve `Linear(64→C)` çıkış katmanı yer alır. Parametre sayısı UI-PRMD için **19.754**, Kaggle için yalnızca **8.965**'tir.
2. **BiLSTM (`RehabLSTM` — `src/models/lstm_model.py`, Şekil 3):** Egzersizin kalkış ve dönüş fazları arasındaki uzun menzilli zamansal bağımlılıkları çift yönlü olarak öğrenebilmek için seçilmiştir. Giriş $(B, T, F)$, 2 katmanlı çift yönlü LSTM (`hidden_size=64`, yön başına 64 → çıktı boyutu 128, katman arası `dropout=0.20`) katmanından geçirilir. Son zaman adımı temsili `out[:, -1, :]` alınarak `Linear(128→32) + ReLU + Linear(32→C)` tam bağlı bloğuna iletilir. Toplam parametre sayısı UI-PRMD için **205.162**, Kaggle için **149.189**'dur.
3. **BiGRU (`RehabGRU` — `src/models/gru_model.py`, Şekil 4):** LSTM'in hücre ve gizli durum kapılarını birleştirerek reset ve update kapılarıyla yaklaşık %24 daha az parametreyle benzer zamansal modelleme kapasitesi sunması nedeniyle seçilmiştir. 2 katmanlı çift yönlü GRU (`hidden_size=64`, `dropout=0.20`) sonrası `out[:, -1, :]` ve `Linear(128→32) + ReLU + Linear(32→C)` yapısı kullanılır. Toplam parametre sayısı UI-PRMD için **154.986**, Kaggle için **112.965**'tir.
4. **Hibrit CNN-BiLSTM (`RehabCNNLSTM` — `src/models/cnn_lstm_model.py`, Şekil 5):** Evrişim katmanlarının yerel gürültü bastırma ve özellik çıkarım gücünü, BiLSTM'in sekans modelleme yeteneğiyle birleştirmek için tasarlanmıştır. `Conv1d(F→32, k=3, pad=1) + BN + ReLU + MaxPool1d(2)` ve `Conv1d(32→64, k=3, pad=1) + BN + ReLU` katmanları zamansal boyutu yarıya indirip 64 kanallı zengin kinematik temsiller üretir. Bu temsiller 1 katmanlı çift yönlü LSTM (`in=64, hidden=64 → 128`) katmanına verilir. Saf RNN modellerindeki son adım kısıtını aşmak için tüm zaman adımları üzerinden **zamansal ortalama havuzlama (`out.mean(dim=1)`)** uygulanır ve `Dropout(0.30) + Linear(128→32) + ReLU + Linear(32→C)` ile sınıflandırma yapılır. Toplam parametre sayısı UI-PRMD için **90.122**, Kaggle için **79.493**'tür.
5. **XGBoost (`XGBClassifier` [7]):** Derin öğrenme modellerinin küçük ve orta ölçekli veri setlerindeki başarısını güçlü bir tablosal öğrenme yöntemiyle kıyaslamak amacıyla eklenmiştir (`n_estimators=150`, `max_depth=5`, `learning_rate=0.08`, `eval_metric=mlogloss`).

*(Bkz. Şekil 2–5: `fig02_arch_1dcnn.png`, `fig03_arch_bilstm.png`, `fig04_arch_bigru.png`, `fig05_arch_cnnlstm.png`)*

### D. Deneysel Düzenek, Eğitim Parametreleri ve Kayıp Fonksiyonu

Tüm deneyler sabit rastgele tohum (`seed=42`) ile tekrarlanabilir biçimde yürütülmüştür (Tablo II).

**Tablo II: Deneysel Ortam ve Eğitim Hiperparametreleri**

| Parametre / Bileşen | UI-PRMD Deneyleri | Kaggle 448-Video Deneyleri | Canlı Pose 1D-CNN |
|---|---|---|---|
| **İşletim Sistemi & Donanım** | Windows 10/11 (AMD64 CPU) | Windows 10/11 (AMD64 CPU) | Windows 10/11 (AMD64 CPU) |
| **Yazılım Ortamı** | Python 3.10.0, PyTorch 2.14.1+cpu, scikit-learn 1.6.0, XGBoost 3.0.2 | Python 3.10.0, PyTorch 2.14.1+cpu, scikit-learn 1.6.0, XGBoost 3.0.2 | Python 3.10.0, PyTorch 2.14.1+cpu, MediaPipe, OpenCV |
| **Optimizasyon Algoritması** | `AdamW` (`weight_decay=1e-3`) | `AdamW` (`weight_decay=1e-3`) | `AdamW` (`weight_decay=1e-3`) |
| **Öğrenme Oranı (LR)** | `0.001` | `0.002` | `0.002` |
| **LR Planlayıcı (Scheduler)** | `ReduceLROnPlateau` (factor=0.5, patience=6) | `ReduceLROnPlateau` (factor=0.5, patience=5) | `CosineAnnealingLR` (`T_max=50`) |
| **Batch Size / Maks. Epoch** | `16` / `55` | `32` / `45` | `32` / `50` |
| **Erken Durdurma** | `patience=15` (epoch >= 25) | `patience=12` (iç doğrulama kaybı) | En iyi doğrulama Macro F1 kaydı |
| **Gradyan Kırpma & Seed** | `max_norm=1.0`, `seed=42` | `max_norm=1.0`, `seed=42 + fold` | `max_norm=1.0`, `seed=42` |
| **Kayıp Fonksiyonu** | `CrossEntropyLoss` (`label_smoothing=0.05`) | `CrossEntropyLoss` (`label_smoothing=0.05`) | Ağırlıklı `CrossEntropyLoss` (`label_smoothing=0.03`) |

**Kayıp Fonksiyonunun Mantığı ve Seçilme Gerekçesi:** Çok sınıflı rehabilitasyon hareketi sınıflandırmasında etiket yumuşatmalı Çapraz Entropi Kaybı (`CrossEntropyLoss`, $\epsilon = 0.05$) kullanılmıştır. Standart çapraz entropi, modelin tek sıcak (one-hot) hedef dağılımına ulaşmak için logit değerlerini aşırı büyütmesine ve özellikle 448 videoluk sınırlı veri rejiminde aşırı güven (overconfidence) ile aşırı öğrenmeye (overfitting) yol açabilmektedir. Etiket yumuşatma, gerçek sınıf hedef olasılığını $1 - \epsilon$ değerine çekip kalan $\epsilon / (C - 1)$ kütlesini diğer sınıflara dağıtarak düzenli bir olasılık kalibrasyonu sağlar:

$$\mathcal{L}_{\text{LS}} = -\sum_{c=1}^{C} q_c \log(\hat{p}_c), \quad q_c = \begin{cases} 1 - \epsilon, & c = y \\ \frac{\epsilon}{C-1}, & c \neq y \end{cases}$$

Burada $\hat{p}_c$, softmax katmanından çıkan $c$. sınıf olasılığını, $y$ gerçek sınıfı, $C$ toplam sınıf sayısını ifade eder. Canlı 17 sınıflı poz modelinde ise kısa ve uzun videolar arasındaki pencere dengesizliğini gidermek amacıyla ters sınıf frekansına dayalı sınıf ağırlıkları ($w_c \in [0.5, 4.0]$) kayıp fonksiyonuna dahil edilmiştir.

### E. Performans Değerlendirme Metrikleri

Modellerin karşılaştırılması yalnızca doğruluk oranıyla sınırlandırılmamış, sınıf dengesizliği ve olasılık kalibrasyonunu da ölçen altı ortak metrik kullanılmıştır. Tüm metrikler UI-PRMD için ayrılmış %25 test bölümünde, Kaggle veri seti için ise 5 katlı çapraz doğrulamanın tamamen dışarıda bırakılmış dış test katları birleştirilerek (448 video üzerinden) hesaplanmıştır:

- **Doğruluk (Accuracy):** Tüm örnekler içinde doğru sınıflandırılanların oranını ölçer: $\text{Acc} = \frac{TP + TN}{TP + TN + FP + FN}$.
- **Makro Kesinlik (Macro Precision):** Her sınıf için yapılan pozitif tahminlerin ne kadarının doğru olduğunu eşit ağırlıkla ortalar: $\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$.
- **Makro Duyarlılık (Macro Recall):** Her gerçek sınıfın ne kadarının doğru yakalandığını ölçer: $\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$.
- **Makro F1-Skoru (Macro F1):** Kesinlik ve duyarlılığın harmonik ortalamasının sınıflar arası ağırlıksız ortalamasıdır; özellikle `squat` (63 video) gibi azınlık sınıflarındaki hataları gizlemeden yansıtır: $F1_c = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$.
- **Cohen's Kappa ($\kappa$):** Modelin başarısının rastgele şansa bağlı uyumdan ne kadar üstün olduğunu ölçer: $\kappa = \frac{p_o - p_e}{1 - p_e}$.
- **Makro ROC-AUC (One-vs-Rest):** Farklı karar eşiklerinde modelin sınıfları olasılıksal olarak ayırma gücünü ölçer.

---

## IV. DENEYSEL SONUÇLAR VE TARTIŞMA

### A. UI-PRMD ve Kaggle Veri Seti Test Sonuçları

Beş modelin UI-PRMD (10 sınıf, 132 özellik) ve Kaggle Exercise Recognition Time Series (448 video, 5 sınıf, 5 katlı video bazlı CV) üzerindeki gerçek test sonuçları sırasıyla Tablo III ve Tablo IV'te sunulmuştur.

**Tablo III: UI-PRMD Veri Seti (10 Sınıf, 132 Özellik, Sıfır Veri Sızıntısı) Test Sonuçları**

| Model | Parametre | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Cohen's Kappa | ROC-AUC (%) | Çıkarım (ms/örnek) |
|---|---|---|---|---|---|---|---|---|
| **1D-CNN** | 19.754 | **100,00** | **100,00** | **100,00** | **100,00** | **1,0000** | **100,00** | 0,444 |
| **BiLSTM** | 205.162 | **100,00** | **100,00** | **100,00** | **100,00** | **1,0000** | **100,00** | 0,406 |
| **CNN-BiLSTM** | 90.122 | **100,00** | **100,00** | **100,00** | **100,00** | **1,0000** | **100,00** | 0,343 |
| **BiGRU** | 154.986 | 90,00 | 85,00 | 90,00 | 86,67 | 0,8889 | 100,00 | 1,032 |
| **XGBoost** | 150 ağaç | 90,00 | 85,00 | 90,00 | 86,67 | 0,8889 | 100,00 | 0,299 |

**Tablo IV: Kaggle 448-Video Veri Seti (5 Sınıf, 5-Katlı Video Bazlı CV + %15 İç Doğrulama) Test Sonuçları**

| Model | Parametre | Accuracy (%) ($\pm$ Std) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Cohen's Kappa | ROC-AUC (%) | Çıkarım (ms/örnek) |
|---|---|---|---|---|---|---|---|---|
| **XGBoost (Tablosal)** | 150 ağaç | **80,13** ($\pm 2,75$) | **79,03** | **78,69** | **78,81** | **0,7492** | **95,92** | 0,0218 |
| **1D-CNN (En İyi DL)** | **8.965** | **76,56** ($\pm 1,94$) | **75,25** | **74,65** | **74,77** | **0,7038** | **93,62** | **0,0138** |
| **CNN-BiLSTM (Hibrit)** | 79.493 | 74,78 ($\pm 2,91$) | 73,88 | 73,48 | 73,57 | 0,6823 | 92,25 | 0,0277 |
| **BiLSTM** | 149.189 | 66,29 ($\pm 2,34$) | 63,23 | 63,71 | 63,36 | 0,5742 | 86,25 | 0,0411 |
| **BiGRU** | 112.965 | 66,07 ($\pm 6,75$) | 62,90 | 63,63 | 62,84 | 0,5712 | 88,42 | 0,1228 |

Ek olarak canlı kamera ve web video analizi için eğitilen 17 sınıflı **Live Pose 1D-CNN** (`best_live_pose_cnn.pt`, 26 ölçek-bağımsız biyomekanik özellik, 24 kare pencere) doğrulama setinde **%96,89 doğruluk** ve **%97,08 Macro F1** başarısına ulaşmış, 16 farklı egzersiz videosunun tamamında (16/16) otomatik hareket tanıma ve tekrar sayımı doğrulamasını geçmiştir.

### B. Eğitim Eğrileri, Karmaşıklık Matrisleri ve Hata Analizi

Eğitim ve doğrulama kayıp/doğruluk eğrileri (Şekil 6 ve Şekil 7) incelendiğinde, UI-PRMD üzerinde 1D-CNN, BiLSTM ve CNN-BiLSTM modellerinin ilk 20–25 epoch içinde düzgün biçimde yakınsadığı ve doğrulama kaybının kararlı kaldığı görülmektedir. Daha zorlu ve çok denekli Kaggle veri setinde ise (Şekil 7) saf BiLSTM ve BiGRU modellerinin yüksek parametre sayıları nedeniyle 15. epoch sonrasında doğrulama kaybında plato ve hafif yükselme (erken aşırı öğrenme) eğilimi gösterdiği, buna karşın 1D-CNN ve CNN-BiLSTM modellerinin iç doğrulama erken durdurması ile çok daha dengeli genelleme yaptığı gözlemlenmektedir.

Karmaşıklık matrisleri (Şekil 8 ve Şekil 9) ve genel karşılaştırma grafiği (Şekil 10), modeller arasındaki temel ayrışmayı netleştirmektedir. Kaggle veri setinde en fazla karışıklık, alt vücut kalça-diz bükülme örüntüsü paylaşan `squat` (63 video — en küçük sınıf) ve `situp` (78 video) sınıfları arasında meydana gelmektedir.

Şekil 11'de en başarılı derin öğrenme modeli olan **1D-CNN**'in gerçek test videolarından seçilen 3 başarılı ve 3 hatalı tahmini verilmiştir:
- **Başarılı Örnekler:** Video #85 (`jumping_jack`, %99,86 güven), Video #237 (`push_up`, %99,80 güven) ve Video #145 (`pull_up`, %99,28 güven) belirgin ve periyodik üst vücut açı salınımları sayesinde yüksek olasılıkla doğru sınıflandırılmıştır.
- **Başarısız Örnekler:** Video #356 (`situp` → `squat`, %99,77) ve Video #444 (`squat` → `situp`, %96,60) örneklerinde benzer kalça-diz fleksiyon eğrileri ve gövde yönelim gürültüsü karışıklığa yol açmıştır. Video #414 (`squat` → `jumping_jack`, %98,57) örneğinde ise geniş duruş ve kol açılması içeren squat kaydı jumping jack kinematiğine yaklaşmıştır.

*(Bkz. Şekil 6–11: `fig06_loss_acc_uiprmd.png`, `fig07_loss_acc_kaggle.png`, `fig08_cm_kaggle_all.png`, `fig09_cm_uiprmd_all.png`, `fig10_model_comparison.png`, `fig11_success_failure_examples.png`)*

### C. Literatür ile Karşılaştırma

Tablo V, iskelet tabanlı fizik tedavi hareketi analizi literatüründeki güncel referans çalışmalarla bu çalışmanın bulgularını özetlemektedir.

**Tablo V: Literatür Çalışmaları ile Karşılaştırmalı Özet**

| Çalışma / Yıl | Veri Seti | Kullanılan Yöntem | Metrik 1 | Metrik 2 | Değerlendirme Notu |
|---|---|---|---|---|---|
| Liao vd. (2020) [2] | UI-PRMD (10 denek, Vicon) | Oto-kodlayıcı + GMM + Uzamsal-Zamansal NN | Sürekli Kalite Skoru (MAD) | RMSE (Regresyon) | Sınıflandırma değil sürekli kalite puanı regresyonu |
| Deb vd. (2022) [3] | UI-PRMD & KIMORE | ST-GCN + Self-Attention + LSTM | Ortalama MAE (~0,01 UI-PRMD) | Kalite Regresyonu | Çizge tabanlı sürekli hareket değerlendirme |
| Zaher vd. (2024) [4] | UI-PRMD (Çoklu veri seti) | LSTM / GRU / CNN-LSTM | Acc: %98,50 (LSTM) / %92,40 (GRU) | Acc: %87,80–%92,86 (CNN-LSTM) | Tam UI-PRMD 10 denekli bölme |
| **Bu Çalışma (UI-PRMD)** | **UI-PRMD (Yerel 10 sınıf, 132 oz.)** | **1D-CNN / BiLSTM / CNN-BiLSTM** | **Acc: %100,00** | **Macro F1: %100,00** | **1 denekli yerel alt küme, kronolojik bölme** |
| **Bu Çalışma (Kaggle 5-Katlı CV)** | **Exercise Recognition (448 video, 5 sınıf)** | **XGBoost / 1D-CNN / CNN-BiLSTM** | **Acc: %80,13 (XGB) / %76,56 (1D-CNN)** | **Macro F1: %78,81 (XGB) / %74,77 (1D-CNN)** | **Kişi/video bağımsız, sıfır sızıntılı iç doğrulamalı CV** |

**Karşılaştırma Yorumu:** Tablo V'te yer alan çalışmaların problem formülasyonları (Liao vd. [2] ve Deb vd. [3] sürekli kalite puanı regresyonu çözerken bu çalışma çok sınıflı egzersiz sınıflandırması ve canlı form hata tespiti gerçekleştirmektedir), veri seti büyüklükleri (Zaher vd. [4] 10 denekli tam UI-PRMD arşivini kullanırken bu çalışmanın yerel UI-PRMD bölümü 1 deneğin 10 hareket kaydını içermektedir) ve veri bölme protokolleri birbirinden farklıdır. Bu nedenle UI-PRMD üzerindeki %100 doğruluk değeri literatüre karşı kesin bir üstünlük iddiası olarak yorumlanmamalı; çalışmanın asıl kişi-bağımsız genelleme kanıtı olarak 448 videoluk sıfır sızıntılı 5 katlı çapraz doğrulama sonuçları (%80,13 XGBoost, %76,56 1D-CNN, %93,62–%95,92 ROC-AUC) esas alınmalıdır.

### D. Modellerin Başarı/Başarısızlık Nedenleri, Sınırlılıklar ve Geliştirilebilir Yönler

1. **Neden 1D-CNN ve CNN-BiLSTM Saf RNN Modellerini Geride Bıraktı?** Kaggle veri setinde saf BiLSTM (149.189 parametre, %66,29) ve BiGRU (112.965 parametre, %66,07) her katta yalnızca ~304 iç eğitim videosu ile eğitilirken yüksek parametre kapasitesi ve yalnızca son zaman adımını (`out[:, -1, :]`) kullanmaları nedeniyle aşırı öğrenmeye yatkın kalmıştır. Buna karşın **1D-CNN** yalnızca 8.965 parametre, Batch Normalization ve Global Average Pooling ile tüm video boyunca zamansal öteleme değişmezliği sağlayarak **%76,56 doğruluk**, en düşük katlar arası standart sapma (**$\pm 1,94$**) ve **0,0138 ms/örnek** çıkarım hızı elde etmiştir. **CNN-BiLSTM** ise evrişimli öznitelik indirgeme ve zamansal ortalama havuzlama sayesinde saf BiLSTM'e göre **+8,49 puan** doğruluk artışı (%74,78) sağlamıştır.
2. **XGBoost Neden Tablosal Temsilde Öne Çıktı?** 448 video gibi orta ölçekli bir veri setinde tüm sekans boyunca hesaplanan 184 özet istatistik (hız, çeyreklikler, aralıklar) ağaç tabanlı gradyan artırma için son derece bilgilendiricidir (%80,13 Acc, %95,92 ROC-AUC). Ancak XGBoost gerçek zamanlı kayan pencere akışında manuel öznitelik çıkarımı gerektirirken, 1D-CNN ham eklem zaman serisinden uçtan uca ve çok daha düşük gecikmeyle çalışabilmektedir.
3. **Çalışmanın Sınırlılıkları:** (i) Yerel `data/` klasöründeki UI-PRMD alt kümesi her hareketten tek denek kaydı barındırdığından denekler arası (cross-subject) değerlendirme yalnızca 448 videoluk ikinci veri setinde yapılabilmiştir. (ii) Tek kameralı (monoküler) MediaPipe iskelet tahmininde derinlik ($z$) ekseni gürültülüdür ve vücudun kameraya yan döndüğü durumlarda uzak eklemlerde tıkanma (occlusion) oluşabilmektedir. (iii) Kaggle veri setinde `squat` sınıfı en az örneğe (63 video) sahip olduğu için hatalar bu sınıfta yoğunlaşmıştır.
4. **Geliştirilebilir Yönler:** Gelecek çalışmalarda UI-PRMD arşivinin tüm 10 deneği (doğru ve hatalı tekrarlarıyla) dahil edilerek `GroupKFold` denek-bağımsız testi yapılabilir; iskelet eklemlerinin anatomik topolojisini doğrudan işleyen hafif **ST-GCN** veya **Transformer-Encoder** mimarileri entegre edilebilir ve canlı web uygulamasında klinik fizyoterapist değerlendirmeleriyle onaylı tekrar puanlama kalibrasyonu gerçekleştirilebilir.

---

## V. SONUÇ

Bu çalışmada evde fizik tedavi egzersizlerinin otomatik tanınması ve biyomekanik doğruluk analizi için uçtan uca **PoseTherapy** sistemi geliştirilmiş; **1D-CNN**, **BiLSTM**, **BiGRU**, hibrit **CNN-BiLSTM** ve **XGBoost** modelleri sıkı veri sızıntısı önleme protokolleri altında iki farklı zaman serisi kıyaslama veri setinde test edilmiştir. Deneysel bulgular, yerel UI-PRMD veri setinde açı ve 3B konum birleşiminin sınıflandırma başarısını %100 seviyesine taşıdığını, kişi-bağımsız 448 videoluk Kaggle 5 katlı çapraz doğrulama testinde ise tablosal özet özelliklerde **XGBoost (%80,13 Acc, %78,81 Macro F1, %95,92 AUC)**, uçtan uca derin öğrenme mimarilerinde ise hafif ve kararlı **1D-CNN (%76,56 Acc, %74,77 Macro F1, %93,62 AUC, 8.965 parametre)** ve **CNN-BiLSTM (%74,78 Acc)** modellerinin en başarılı yaklaşımlar olduğunu ortaya koymuştur. En yüksek verimliliği sunan 1D-CNN mimarisi, MediaPipe tabanlı 26 ölçek-bağımsız biyomekanik özellik ile 16 fizik tedavi hareketini kapsayan canlı web uygulamasına başarıyla entegre edilerek akademik değerlendirmenin yanında pratikte çalışan, gerçek zamanlı bir rehabilitasyon destek aracı elde edilmiştir.

---

## KAYNAKLAR

[1] A. Vakanski, H.-P. Jun, D. R. Paul, and R. T. Baker, "A Data Set of Human Body Movements for Physical Rehabilitation Exercises," *Data*, vol. 3, no. 1, art. 2, Jan. 2018, doi: 10.3390/data3010002.

[2] Y. Liao, A. Vakanski, and M. Xian, "A Deep Learning Framework for Assessing Physical Rehabilitation Exercises," *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, vol. 28, no. 2, pp. 468–477, Feb. 2020.

[3] S. Deb, M. F. Islam, S. Rahman, and S. Rahman, "Graph Convolutional Networks for Assessment of Physical Rehabilitation Exercises," *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, vol. 30, pp. 410–419, Feb. 2022, doi: 10.1109/TNSRE.2022.3150392.

[4] M. Zaher, A. S. Ghoneim, L. M. Abdelhamid, and A. E. Atia, "Unlocking the potential of RNN and CNN models for accurate rehabilitation exercise classification on multi-datasets," *Multimedia Tools and Applications*, vol. 84, no. 3, pp. 1261–1301, 2024.

[5] M. Capecci, M. G. Ceravolo, F. Ferracuti, S. Iarlori, A. Monteriù, L. Romeo, and F. Verdini, "The KIMORE Dataset: KInematic Assessment of MOvement and Clinical Scores for Remote Monitoring of Physical REhabilitation," *IEEE Transactions on Neural Systems and Rehabilitation Engineering*, vol. 27, no. 7, pp. 1436–1448, Jul. 2019, doi: 10.1109/TNSRE.2019.2923060.

[6] V. Bazarevsky, I. Grishchenko, K. Raveendran, T. Zhu, F. Zhang, and M. Grundmann, "BlazePose: On-device Real-time Body Pose tracking," *arXiv preprint arXiv:2006.10204*, Jun. 2020.

[7] T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," in *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)*, San Francisco, CA, USA, 2016, pp. 785–794.
