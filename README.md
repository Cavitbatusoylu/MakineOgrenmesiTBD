# 🤖 Makine Öğrenmesi - TBD Kursu

Bu repository, **Türkiye Bilişim Derneği (TBD)** tarafından verilen Makine Öğrenmesi kursunun pratik uygulamalarını içermektedir.

## 📚 Kurs İçeriği

### 1️⃣ Veri Ön İşleme (Data Preprocessing)
- **Eksik Veri Doldurma (Imputation):** Mean, median ve mod yöntemleri
- **Kategorik Veri Dönüştürme:** Label Encoding & One-Hot Encoding
- **Aykırı Değer Temizleme:** IQR ve Z-Score yöntemleri
- **Ölçeklendirme:** StandardScaler ve MinMaxScaler

### 2️⃣ Regresyon Analizi
Farklı regresyon modellerinin karşılaştırmalı analizi:
| Model | Açıklama |
|-------|----------|
| Linear Regression | Temel doğrusal regresyon |
| Ridge Regression | L2 regularizasyonlu regresyon |
| Lasso Regression | L1 regularizasyonlu regresyon |
| KNN Regression | K-En Yakın Komşu regresyonu |
| Decision Tree | Karar ağacı regresyonu |
| Random Forest | Rastgele orman regresyonu |
| Gradient Boosting | Gradyan artırma regresyonu |
| SVR | Destek vektör regresyonu |

### 3️⃣ Sınıflandırma Analizi
- **Logistic Regression:** Çok sınıflı lojistik regresyon
- **Decision Tree:** Karar ağacı sınıflandırıcı
- **Random Forest:** Rastgele orman sınıflandırıcı
- **KNN:** K-En Yakın Komşu sınıflandırıcı

### 4️⃣ Kümeleme Analizi (Clustering)
- **K-Means Kümeleme:** Müşteri segmentasyonu örneği
- **Elbow Yöntemi:** Optimal küme sayısı belirleme
- **Silhouette Skoru:** Kümeleme kalitesi değerlendirme

## 🛠️ Kullanılan Kütüphaneler

```python
pandas          # Veri manipülasyonu
numpy           # Sayısal hesaplamalar
scikit-learn    # Makine öğrenmesi modelleri
matplotlib      # Görselleştirme
seaborn         # İstatistiksel görselleştirme
```

## 📂 Dosya Yapısı

```
📁 Makine Öğrenmesi TBD/
├── 📓 MakineOgrenmesi.ipynb   # Jupyter Notebook (interaktif)
├── 🐍 MakineOgrenmesi.py      # Python script
└── 📖 README.md               # Bu dosya
```

## 🚀 Nasıl Kullanılır?

### Google Colab ile (Önerilen)
1. `MakineOgrenmesi.ipynb` dosyasını [Google Colab](https://colab.research.google.com/)'a yükleyin
2. Gerekli veri setlerini yükleyin:
   - `synthetic_dataset.csv` (Veri ön işleme)
   - `train.csv` (House Prices - Regresyon & Sınıflandırma)
   - `Mall_Customers.csv` (Kümeleme)
3. Hücreleri sırayla çalıştırın

### Yerel Ortamda
```bash
# Gerekli kütüphaneleri yükle
pip install pandas numpy scikit-learn matplotlib seaborn

# Scripti çalıştır
python MakineOgrenmesi.py
```

## 📊 Değerlendirme Metrikleri

### Regresyon
- **MAE (Mean Absolute Error):** Ortalama mutlak hata
- **MSE (Mean Squared Error):** Ortalama karesel hata
- **RMSE (Root Mean Squared Error):** Kök ortalama karesel hata
- **R² (R-Squared):** Belirleme katsayısı

### Sınıflandırma
- **Accuracy:** Doğruluk oranı
- **Precision, Recall, F1-Score:** Sınıflandırma raporu
- **Confusion Matrix:** Karmaşıklık matrisi

## 👨‍💻 Geliştirici

**Cavit Batu Soylu**  
📧 TBD Makine Öğrenmesi Kursu Katılımcısı

## 📜 Lisans

Bu proje eğitim amaçlı hazırlanmıştır. TBD Makine Öğrenmesi kursu kapsamında oluşturulmuştur.

---

<p align="center">
  <i>🎓 Yaparak öğrenmek, en iyi öğrenme yöntemidir.</i>
</p>
