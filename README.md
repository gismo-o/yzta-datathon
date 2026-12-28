# YZTA Datathon 2026 — Bilişsel Performans Skoru Tahmini

[![Kaggle](https://img.shields.io/badge/Kaggle-YZTA%202026%20Datathon-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/yzta-2026-datathon/leaderboard)
[![Private LB](https://img.shields.io/badge/Private%20Leaderboard-25.%20S%C4%B1ra-success)](#yarışma-sonucu)
[![Metric](https://img.shields.io/badge/Metrik-RMSE-blue)](#model-sonuçları)
[![Best OOF](https://img.shields.io/badge/Best%20OOF%20RMSE-1.2144-brightgreen)](#model-sonuçları)

**Google Yapay Zeka ve Teknoloji Akademisi (YZTA)** tarafından düzenlenen **YZTA 2026 Datathon** yarışmasında **2 kişilik takım** olarak geliştirdiğimiz ve **Private Leaderboard'da 25. sıraya** yerleştiğimiz regresyon çözümü.

Bu repo, baştan sona çalıştırılabilir, tüm grafik ve çıktıları gömülü [`yzta-datathon-2026.ipynb`](./yzta-datathon-2026.ipynb) notebook'unu içerir.

---

## Yarışma Sonucu

| Bilgi | Detay |
|---|---|
| **Düzenleyen** | Google Yapay Zeka ve Teknoloji Akademisi (YZTA) |
| **Yarışma** | [YZTA 2026 Datathon](https://www.kaggle.com/competitions/yzta-2026-datathon/leaderboard) |
| **Takım** | 2 kişi |
| **Final Sıralaması** | **Private Leaderboard — 25. sıra** |
| **Problem Tipi** | Tabular Regresyon (`bilissel_performans_skoru`, `0–10` aralığı) |
| **Değerlendirme Metriği** | RMSE (*Root Mean Squared Error*) |

---

## Proje Akışı

```mermaid
flowchart LR
    A["Ham Veri\n56K train / 24K test"] --> B["EDA & Dağılım\nKontrolü"]
    B --> C["Veri Temizliği &\nEksik Değer İşleme"]
    C --> D["Feature Engineering\n23 → 58 / 62 özellik"]
    D --> E["5-Fold StratifiedKFold\n(10 quantile bin)"]
    E --> F["CatBoost & LightGBM\n+ Multi-Seed Ensemble"]
    F --> G["Post-Processing\nclip(0, 10)"]
    G --> H["Feature Importance\n& SHAP Analizi"]
```

---

## Veri Seti Özeti

| Özellik | Değer |
|---|---|
| Eğitim seti (`train.csv`) | `56.000` satır, `24` sütun (`id` + 22 özellik + hedef) |
| Test seti (`test_x.csv`) | `24.000` satır, `23` sütun (`id` + 22 özellik) |
| Hedef değişken | `bilissel_performans_skoru` (`min: 0.0`, `max: 10.0`, `mean: 5.91`, `std: 2.23`) |
| Eksik değer bulunan sütunlar | `kronotip` (%3.51), `vucut_kitle_indeksi` (%3.13), `stres_skoru` (%3.06), `uyku_oncesi_kafein_mg` (%2.61), `meslek` (%2.46), `ruh_sagligi_durumu` (%1.96) |

---

## Kullandığımız Yöntemler

### 1. Keşifsel Veri Analizi (EDA)
* Hedef değişkenin (`bilissel_performans_skoru`) ve sayısal/kategorik sütunların dağılımları incelendi.
* Hedef değişken `[0, 2, 4, 6, 8, 10]` aralıklarına bölünerek gruplara göre ortalama değişimler analiz edildi; `stres_skoru`, `rem_yuzdesi`, `derin_uyku_yuzdesi`, `gunluk_calisma_saati`, `gecelik_uyanma_sayisi` ve `gunluk_adim_sayisi` güçlü sinyal veren değişkenler olarak öne çıktı.
* Korelasyon ısı haritası, scatter ve boxplot grafikleri ile ilişkiler doğrulandı.
* Tüm 15 sayısal özellik için **Train vs Test KDE** grafikleri çizilerek dağılım kayması (*covariate shift*) olmadığı kontrol edildi.

### 2. Veri Temizliği ve Eksik Değer Yönetimi
* `ulke` sütununda aynı ülkeyi temsil eden İngilizce–Türkçe duplikasyonlar birleştirildi:
  * `South Korea` → `Guney Kore`
  * `Spain` → `Ispanya`
  * `Sweden` → `Isvec`
* Eksik değer içeren 6 sütunun eksik olma bilgisini modele aktarabilmek için `*_missing` ikili göstergeleri (*missing indicators*) eklendi.
* Sayısal eksikler **eğitim seti medyanı** ile, kategorik eksikler **`"Unknown"`** etiketi ile dolduruldu.

### 3. Özellik Mühendisliği (23 → 58 / 62 Özellik)
Ham uyku, yaşam tarzı, stres ve demografi değişkenlerinden domain bilgisine dayalı yeni özellikler üretildi:

| Grup | Üretilen Özellikler | Amaç |
|---|---|---|
| **Uyku Kalitesi & Fragmentasyon** | `toplam_kaliteli_uyku`, `uyku_kalite_skoru`, `uyku_verimliligi`, `uyku_bozulma_skoru`, `uyku_fragmentasyonu` | REM + derin uyku katkısı ile uyanma/gecikme cezasını birlikte ölçmek |
| **Stres / Toparlanma Dengesi** | `rem_stres_orani`, `derin_stres_orani`, `stres_toparlanma_orani`, `toparlanma_endeksi`, `rem_derin_orani` | Kaliteli uykunun stres ve iş yüküne oranla toparlanma gücünü yakalamak |
| **Dijital & Uyarıcı Yük** | `dijital_yuk`, `uyarici_yuk`, `log_kafein`, `dijital_yorgunluk_skoru`, `yuksek_ekran_suresi` | Uyku öncesi ekran ve kafein etkisini birleşik yük olarak ifade etmek |
| **İş & Yorgunluk Yükü** | `stres_calisma_etkisi`, `calisma_uyku_cezasi`, `yorgunluk_yuku` | Uzun çalışma saatlerinin stres ve uyku sorunlarıyla etkileşimini modellemek |
| **Fiziksel Aktiflik & Kalp** | `fiziksel_aktiflik`, `aktivite_bmi_orani`, `aktivite_stres_dengesi`, `kalp_stres_indeksi`, `nabiz_uyku_orani` | Günlük adım, BMI, dinlenik nabız ve stres dengesini yakalamak |
| **Bileşik Skor & Gruplamalar** | `yasam_kalite_skoru`, `uyku_farki_abs`, `uyku_farki_stres_etkisi`, `bmi_kategori`, `yas_grubu` | Genel yaşam kalitesi yaklaşımı ve kategorik aralık özellikleri |
| **İkili İşaretler & Eksiklikler** | `sekerleme_var_mi`, `kafein_var_mi`, `*_missing` (6 sütun) | Sıfır/sıfırdan büyük ve eksik veri örüntülerini yakalamak |
| **Seçici Log Dönüşümleri** *(multi-seed)* | `log_uyku_oncesi_kafein_mg`, `log_uyku_oncesi_ekran_suresi_dk`, `log_sekerleme_suresi_dk`, `log_uyarici_yuk` | Sağa çarpık (*skewed*) dağılımlar için alternatif ölçek |

### 4. Doğrulama Stratejisi (Validation)
* Sürekli hedef değişken `pd.qcut(y, q=10)` ile 10 quantile grubuna ayrıldı.
* **5-fold `StratifiedKFold`** kullanılarak her fold'da hedef dağılımının dengeli kalması sağlandı.
* Tüm modellerde out-of-fold (`OOF`) tahminleri saklanarak hem ham hem `clip(0, 10)` sonrası RMSE ile karşılaştırma yapıldı.

### 5. Modelleme, Ensemble ve Post-Processing
* **CatBoost Baseline (5-fold, 58 özellik):** Kategorik sütunları doğal olarak (`Pool(..., cat_features=...)`) işleyen `depth=5`, `lr=0.018`, `l2_leaf_reg=8`, `early_stopping_rounds=500` modeli kuruldu.
* **LightGBM (5-fold, 58 özellik):** Model çeşitliliği için `categorical_feature` destekli `num_leaves=31`, `lr=0.015`, `min_child_samples=40`, `subsample=0.85`, `colsample_bytree=0.85` modeli eğitildi.
* **CatBoost + LightGBM Ensemble:** `OOF` tahminleri üzerinde `0.05` adımlı ağırlık araması yapıldı (`0.70` CatBoost + `0.30` LightGBM).
* **CatBoost Multi-Seed Ensemble (5-fold × 3 seed, 62 özellik):** `SEEDS = [42, 2024, 3407]` ile toplam 15 model (`depth=6`, `lr=0.025`, `bootstrap_type="Bayesian"`, `bagging_temperature=0.3`) eğitilip ortalaması alındı.
* **Post-Processing:** Hedef `[0, 10]` aralığında olduğu için final tahminler `np.clip(preds, 0, 10)` ile kırpıldı.

### 6. Açıklanabilirlik (Feature Importance & SHAP)
Model kararlarını yorumlamak için hem **CatBoost Feature Importance** hem de **SHAP (`TreeExplainer`)** analizleri (summary, bar ve `rem_stres_orani` dependence grafikleri) çalıştırıldı. Türettiğimiz özelliklerin üst sıralarda yer alması feature engineering adımının katkısını doğruladı:

| Sıra | Feature Importance (CatBoost) | Önem (%) | SHAP (Mean \|SHAP\|) | Etki |
|---:|---|---:|---|---:|
| 1 | `ruh_sagligi_durumu` | `21.47` | `ruh_sagligi_durumu` | `0.570` |
| 2 | `gun_tipi` | `14.20` | `gun_tipi` | `0.494` |
| 3 | `stres_toparlanma_orani` *(türetilmiş)* | `12.45` | `rem_stres_orani` *(türetilmiş)* | `0.309` |
| 4 | `rem_stres_orani` *(türetilmiş)* | `9.95` | `meslek` | `0.287` |
| 5 | `uyku_kalite_skoru` *(türetilmiş)* | `7.78` | `stres_toparlanma_orani` *(türetilmiş)* | `0.280` |
| 6 | `meslek` | `7.70` | `yasam_kalite_skoru` *(türetilmiş)* | `0.272` |
| 7 | `yasam_kalite_skoru` *(türetilmiş)* | `6.72` | `uyku_kalite_skoru` *(türetilmiş)* | `0.239` |
| 8 | `toparlanma_endeksi` *(türetilmiş)* | `2.23` | `oda_sicakligi_celsius` | `0.094` |

---

## Model Sonuçları

| Model | Özellik Sayısı | OOF RMSE | OOF RMSE (`clip 0–10`) | Çıktı Dosyası |
|---|---:|---:|---:|---|
| **CatBoost Seed Ensemble (5-fold × 3 seed, `depth=6`)** | **62** | **`1.214410`** | **`1.214406`** | `submission_catboost_seed_ensemble.csv` |
| CatBoost + LightGBM Ensemble (`0.70 / 0.30`) | 58 | `1.215045` | `1.215039` | `submission_cat_lgb_ensemble.csv` |
| CatBoost Baseline (5-fold, `depth=5`) | 58 | `1.215780` | `1.215767` | — |
| LightGBM (5-fold, `num_leaves=31`) | 58 | `1.219452` | `1.219452` | — |

---

## Kullanılan Teknolojiler

* **Veri İşleme:** `numpy`, `pandas`
* **Görselleştirme:** `matplotlib`, `seaborn`
* **Modelleme & Validasyon:** `catboost`, `lightgbm`, `scikit-learn`
* **Açıklanabilirlik:** `shap`

---

## Kurulum ve Çalıştırma

> **Veri seti erişimi:** Yarışma veri seti (`train.csv`, `test_x.csv`, `sample_submission.csv`) yalnızca yarışma/akademi katılımcılarının erişimine açık olduğu için repoya eklenmemiştir. Tüm grafikler ve model çıktıları doğrudan [`yzta-datathon-2026.ipynb`](./yzta-datathon-2026.ipynb) içinde görüntülenebilir.

### Kaggle Üzerinde
Veri setine yarışma erişiminiz varsa:
1. [YZTA 2026 Datathon](https://www.kaggle.com/competitions/yzta-2026-datathon) veri setini notebook'a ekleyin.
2. `yzta-datathon-2026.ipynb` dosyasını açıp **Run All** ile baştan sona çalıştırın.

### Yerel Ortamda
```bash
pip install numpy pandas matplotlib seaborn scikit-learn catboost lightgbm shap
```

Veri dosyalarını (`train.csv`, `test_x.csv`, `sample_submission.csv`) edindikten sonra notebook'un ilk kod hücresindeki `DATA_PATH` değişkenini kendi klasör yolunuzla güncelleyin ve tüm hücreleri sırayla çalıştırın.

---

## Gelecek Geliştirme Fikirleri

* **Model çeşitliliği:** XGBoost, Ridge/Spline regresyon ve basit bir MLP ekleyerek ağaç + doğrusal + sinir ağı ensemble'ı kurmak.
* **Out-of-Fold Target Encoding & grup istatistikleri:** `ruh_sagligi_durumu`, `gun_tipi`, `meslek` gruplarına göre z-skor ve ortalama özellikleri eklemek.
* **Model tabanlı imputation:** Özellikle yüksek önem taşıyan `stres_skoru` eksiklerini medyan yerine diğer özelliklerden tahmin ederek doldurmak.
* **Özellik seçimi (ablation):** Önemi çok düşük özellikleri ve `log_kafein` ile aynı olan `log_uyku_oncesi_kafein_mg` tekrarını eleyerek CV karşılaştırması yapmak.
