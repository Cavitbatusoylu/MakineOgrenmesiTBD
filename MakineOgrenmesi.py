# -*- coding: utf-8 -*-
"""
================================================================================
🤖 MAKİNE ÖĞRENMESİ - TBD KURSU
================================================================================
Bu dosya Türkiye Bilişim Derneği (TBD) Makine Öğrenmesi kursu kapsamında
hazırlanmıştır.

📚 İÇİNDEKİLER:
--------------------------------------------------------------------------------
1. DERS 1 - Veri Ön İşleme (Data Preprocessing)
   - Eksik veri doldurma (Imputation)
   - Kategorik veri dönüştürme (Label Encoding, One-Hot Encoding)
   - Aykırı değer temizleme (Outlier Detection)
   - Ölçeklendirme (Standardization, Normalization)

2. DERS 2 - Regresyon Analizi
   - Linear, Ridge, Lasso Regression
   - KNN, Decision Tree, Random Forest Regression
   - Gradient Boosting, SVR

3. Train-Test Uygulaması (House Prices Dataset)

4. Sınıflandırma Analizi (Classification)
   - Logistic Regression, Decision Tree
   - Random Forest, KNN

5. Kümeleme Analizi (Clustering)
   - K-Means Kümeleme
   - Elbow Yöntemi ve Silhouette Skoru

💡 NOT: Bu dosya Google Colab üzerinde çalıştırılmak üzere tasarlanmıştır.
================================================================================

Original file is located at
    https://colab.research.google.com/drive/1yuB38onYnIU1BYr0F4yMkq_J8GJgV_eq

# **Ders_1 - Tanım**

## 1️⃣ Dosya yükleme + okuma
"""

# Google Colab'a dosya yüklemek için kullanılır
from google.colab import files
uploaded = files.upload()

# CSV dosyasını okuma ve DataFrame oluşturma
import pandas as pd
df = pd.read_csv("synthetic_dataset.csv")

"""## 2️⃣ İlk veri inceleme"""

df.head()# DataFrame'in ilk 5 satırını görüntüleme

df.info()# DataFrame'in genel bilgisini(sütunlar,veri tipleri,eksik değerler) görüntüleme

df.isnull()# DataFrame'deki eksik değerleri kontrol etme

"""Bonus: Görselleştirme"""
# Görselleştirme kütüphanelerini içe aktarma
import seaborn as sns
import matplotlib.pyplot as plt

sns.heatmap(df.isnull(), cbar=False)# Eksik değerleri ısı haritası olarak görselleştirme
plt.title("Eksik Veri Isı Haritası")# Grafiğe başlık ekleme
plt.show()# Grafiği gösterme

"""## 3️⃣ Eksik veri doldurma aşaması (imputation)"""

# 'Price' sütunundaki eksik değerleri ortalama değerle doldurma
df['Price'].fillna(df['Price'].mean(), inplace=True)

#"Rating" sütunundaki eksik değerleri (NaN) o sütunun medyan değeriyle doldurur.
df['Rating'].fillna(df['Rating'].median(), inplace=True)

# 'Discount' sütunundaki eksik değerleri ortalama değerle doldurma
df['Discount'].fillna(df['Discount'].mean(), inplace=True)

# 'Category' sütunundaki eksik değerleri (NaN) en sık görülen değerle (mod) doldurma
df['Category'].fillna(df['Category'].mode()[0], inplace=True)

# 'Stock' sütunundaki eksik değerleri (NaN) en sık görülen değerle (mod) doldurma
df['Stock'].fillna(df['Stock'].mode()[0], inplace=True)

"""## 4️⃣ Son kontrol"""

# DataFrame'deki her sütunun eksik değerlerinin sayısını görüntüleme
df.isnull().sum()

"""##Eksik verilerin hepsi tamamlandı. Şimdi sırada **Kategorik verileri sayısallaştırma** var.

### 🛠 Adım 1 — Kategorik veriyi inceleme
"""

# 'Category' sütununun değer dağılımını gösterir
print("Category Dağılımı:")
print(df['Category'].value_counts())

# 'Stock' sütununun değer dağılımını gösterir
print("\nStock Dağılımı:")
print(df['Stock'].value_counts())

"""### 🔄 Adım 2 — Label Encoding (Basit Sınıf Kodlama)"""

from sklearn.preprocessing import LabelEncoder

# LabelEncoder nesnesi oluşturma
le = LabelEncoder()

df['Category_LE'] = le.fit_transform(df['Category'])# 'Category' sütununu sayısal değerlere dönüştürme
df['Stock_LE'] = le.fit_transform(df['Stock'])# 'Stock' sütununu sayısal değerlere dönüştürme

# Dönüştürülmüş sütunları orijinal sütunlarla birlikte gösterme
df[['Category','Category_LE','Stock','Stock_LE']].head()

"""### 🎛 Adım 3 — One-Hot Encoding (Dummy Değişken Üretimi)"""

# One-Hot Encoding ile kategorik sütunları dönüştürme ve DataFrame'in ilk 5 satırını gösterme
df_onehot = pd.get_dummies(df, columns=['Category','Stock'])
df_onehot.head()

"""## **Aykırı Değer (outlier) Temizleme**

### 1️⃣ Aykırı değerleri görselleştirme (boxplot ile)
"""

import seaborn as sns
import matplotlib.pyplot as plt

# Belirtilen sayısal sütunlardaki aykırı değerleri kutu grafiği ile görselleştirme
sns.boxplot(data=df[['Price','Rating','Discount']])
# Grafiğe başlık ekleme
plt.title("Aykırı Değer Görselleştirme (Boxplot)")
# Grafiği gösterme
plt.show()

"""### 2️⃣ IQR yöntemi ile Outlier tespiti"""

# 'Price' sütunu için Q1 (ilk çeyrek) ve Q3 (üçüncü çeyrek) değerlerini hesaplama
Q1 = df['Price'].quantile(0.25)
Q3 = df['Price'].quantile(0.75)
# IQR (Çeyrekler Arası Aralık) hesaplama
IQR = Q3 - Q1

# Alt ve üst aykırı değer sınırlarını hesaplama
alt_sinir = Q1 - 1.5 * IQR
ust_sinir = Q3 + 1.5 * IQR

# Hesaplanan alt ve üst sınırları ekrana yazdırma
print("Alt Sınır: ", alt_sinir)
print("Üst Sınır: ", ust_sinir)

"""### 3️⃣ Aykırı değerleri filtreleme"""

# Belirlenen alt ve üst sınırlara göre 'Price' sütunundaki aykırı değerleri filtreleme
df_out = df[(df['Price'] >= alt_sinir) & (df['Price'] <= ust_sinir)]
# Temizleme öncesi ve sonrası DataFrame satır sayılarını yazdırma
print("Temizlemeden önce: ",len(df))
print("Temizlemeden sonra: ",len(df_out))

"""## Ölçeklendirme

### 1️⃣ Standardization (Z-Score Standardizasyonu)
"""

from sklearn.preprocessing import StandardScaler

# StandardScaler nesnesi oluşturma
scaler = StandardScaler()
# DataFrame'in bir kopyasını oluşturma
df_scaled = df.copy()
# 'Price', 'Rating' ve 'Discount' sütunlarını Z-Score standardizasyonu ile ölçeklendirme
df_scaled[['Price','Rating','Discount']] = scaler.fit_transform(df[['Price','Rating','Discount']])
# Ölçeklendirilmiş DataFrame'in ilk 5 satırını görüntüleme
df_scaled.head()

"""### 2️⃣ Min-Max Normalization (0–1 aralığına ölçekleme)"""

from sklearn.preprocessing import MinMaxScaler

# MinMaxScaler nesnesi oluşturma
mmscaler = MinMaxScaler()
# DataFrame'in bir kopyasını oluşturma
df_minmax = df.copy()
# 'Price', 'Rating' ve 'Discount' sütunlarını Min-Max Normalizasyonu ile ölçeklendirme (0-1 aralığına)
df_minmax[['Price','Rating','Discount']] = mmscaler.fit_transform(df[['Price','Rating','Discount']])
# Ölçeklendirilmiş DataFrame'in ilk 5 satırını görüntüleme
df_minmax.head()

# Orijinal DataFrame'in belirtilen sütunlarının istatistiksel özetini yazdırma
print("Orijinal DF")
print(df[['Price','Rating','Discount']].describe())

# Standardizasyon sonrası DataFrame'in belirtilen sütunlarının istatistiksel özetini yazdırma
print("\nSTANDARD SCALER SONRASI (df_scaled)")
print(df_scaled[['Price','Rating','Discount']].describe())

# Min-Max Normalizasyon sonrası DataFrame'in belirtilen sütunlarının istatistiksel özetini yazdırma
print("\nMIN-MAX SCALER SONRASI (df_minmax)")
print(df_minmax[['Price','Rating','Discount']].describe())

"""## 🔥Tek seferde “Data Cleaning + Encoding + Outlier + Scaling” Pipeline"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore

# 1) Veri yükleme
df = pd.read_csv("synthetic_dataset.csv")

# =============== 2) Eksik değer doldurma ===============
# Sayısal sütunlar doldurma
df['Price'].fillna(df['Price'].mean(), inplace=True)
df['Rating'].fillna(df['Rating'].median(), inplace=True)
df['Discount'].fillna(df['Discount'].mean(), inplace=True)

# Kategorik sütun doldurma
df['Category'].fillna(df['Category'].mode()[0], inplace=True)
df['Stock'].fillna(df['Stock'].mode()[0], inplace=True)


# =============== 3) Kategorik verileri sayısallaştırma ===============
le = LabelEncoder()
df['Category'] = le.fit_transform(df['Category'])
df['Stock'] = le.fit_transform(df['Stock'])


# =============== 4) Outlier (Aykırı Değer) Temizleme - Z-score ===============
# Price, Rating, Discount sütunlarını analiz et
numeric_cols = ['Price','Rating','Discount']
z_scores = np.abs(zscore(df[numeric_cols]))

# threshold = 3 (genelde standart)
threshold = 3
df = df[(z_scores < threshold).all(axis=1)]


# =============== 5) Z-Standartlaştırma (StandardScaler) ===============
scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])


# SON: Temiz ve standartlaştırılmış dataset
print("Final veri boyutu:", df.shape)
df.head()

"""#**Ders_2 - REGREGRON ANALİZİ**

##🔧 1. Hazırlık: X–y ayırma ve train–test bölme
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# df: zaten önceden temizlenmiş ve ölçeklenmiş DataFrame'imiz
# Hedef değişken: Price

X = df.drop('Price', axis=1)
y = df['Price']

# Eğitim-test bölünmesi
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)
print("Eğitim seti boyutu:", X_train.shape)
print("Test seti boyutu:", X_test.shape)

"""##📏 2. Ortak değerlendirme fonksiyonu"""

def evaluate_regression(y_true, y_pred, model_name = "Model"):
  mae = mean_absolute_error(y_true, y_pred)
  mse = mean_squared_error(y_true, y_pred)
  rmse = np.sqrt(mse)
  r2 = r2_score(y_true, y_pred)

  print(f"=== {model_name} ===")
  print("MAE : ", mae)
  print("MSE : ", mse)
  print("RMSE: ", rmse)
  print("R²  : ", r2)
  print("----------------------------")

  return {
        "model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
  }

"""##🧮 3. Farklı regresyon modelleri

#####3.1. Basit Doğrusal Regresyon
"""

from sklearn.linear_model import LinearRegression

lin_reg = LinearRegression()
lin_reg.fit(X_train, y_train)

y_pred_lin = lin_reg.predict(X_test)

results = []
results.append(evaluate_regression(y_test, y_pred_lin, "Linear Regression"))

"""####3.2. Ridge Regresyon"""

from sklearn.linear_model import Ridge

ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)

y_pred_ridge = ridge.predict(X_test)
results.append(evaluate_regression(y_test, y_pred_ridge, "Ridge Regression"))

"""####3.3. Lasso Regresyon"""

from sklearn.linear_model import Lasso

lasso = Lasso(alpha=0.001)
lasso.fit(X_train, y_train)

y_pred_lasso = lasso.predict(X_test)
results.append(evaluate_regression(y_test, y_pred_lasso, "Lasso Regression"))

"""####3.4. KNN Regresyon"""

from sklearn.neighbors import KNeighborsRegressor

knn = KNeighborsRegressor(n_neighbors=5)
knn.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)
results.append(evaluate_regression(y_test, y_pred_knn, "KNN Regression"))

"""####3.5. Decision Tree Regresyon"""

from sklearn.tree import DecisionTreeRegressor

dt = DecisionTreeRegressor(max_depth=5, random_state=42)
dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)
results.append(evaluate_regression(y_test, y_pred_dt, "Decision Tree Regression"))

"""####3.6. Random Forest Regresyon"""

from sklearn.ensemble import RandomForestRegressor

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=8,
    random_state=42
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
results.append(evaluate_regression(y_test, y_pred_rf, "Random Forest Regression"))

"""####3.7. Gradient Boosting Regresyon"""

from sklearn.ensemble import GradientBoostingRegressor

gbr = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)
gbr.fit(X_train, y_train)

y_pred_gbr = gbr.predict(X_test)
results.append(evaluate_regression(y_test, y_pred_gbr, "Gradient Boosting Regression"))

"""####3.8. SVR (Support Vector Regression)"""

from sklearn.svm import SVR

svr = SVR(kernel='rbf', C=1.0, epsilon=0.1)
svr.fit(X_train, y_train)

y_pred_svr = svr.predict(X_test)
results.append(evaluate_regression(y_test, y_pred_svr, "SVR (RBF)"))

"""##📊 4. Sonuçları tablo halinde görmek"""

results_df = pd.DataFrame(results)
results_df

"""# **Train Test**

##1️⃣Dosya yükleme + okuma
"""

from google.colab import files
uploaded = files.upload()

"""##2️⃣Kütüphaneler ve veri setini okuma"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1) Veri setini oku (House Prices train.csv)
df = pd.read_csv("train.csv")

df.head()

df.info()

"""##3️⃣ Hedef değişken ve özellikleri ayır"""

# Hedef değişken
y = df["SalePrice"]

# Id ve hedefi düşelim
X = df.drop(["SalePrice", "Id"], axis=1)

"""##4️⃣Sayısal/Kategorik Sutünları Ayır"""

numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = X.select_dtypes(include=["object"]).columns

print("Sayısal değişken sayısı:", len(numeric_cols))
print("Kategorik değişken sayısı:", len(categorical_cols))

"""5️⃣ Ön işleme pipeline’ları

Sayısal: median ile doldur + StandardScaler

Kategorik: en sık (most_frequent) + OneHotEncoder
"""

from sklearn.preprocessing import StandardScaler

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)

"""##6️⃣Eğitim–test ayrımı"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

X_train.shape, X_test.shape

"""##7️⃣ Performans değerlendirme fonksiyonu"""

def evaluate_regression(y_true, y_pred, model_name="Model"):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)

    print(f"=== {model_name} ===")
    print("MAE : ", mae)
    print("MSE : ", mse)
    print("RMSE: ", rmse)
    print("R²  : ", r2)
    print("-" * 30)

    return {
        "model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2
    }

"""##8️⃣Birden fazla regresyon modeli kur ve değerlendir"""

from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.svm import SVR

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=10.0),
    "Lasso Regression": Lasso(alpha=0.001),
    "Random Forest": RandomForestRegressor(
        n_estimators=300, max_depth=15, random_state=42
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, random_state=42
    ),
    "KNN Regression": KNeighborsRegressor(n_neighbors=5),
    "SVR (RBF)": SVR(kernel="rbf", C=100, epsilon=0.1)
}

results = []

for name, model in models.items():
    # Her model için: Ön işleme + model pipeline’ı
    pipe = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    res = evaluate_regression(y_test, y_pred, name)
    results.append(res)

"""##9️⃣ Sonuçları tablo halinde karşılaştır"""

results_df = pd.DataFrame(results)
results_df.sort_values(by="R2", ascending=False)

"""# **Sınıflandırma Analizi**"""

from google.colab import files
uploaded = files.upload()

"""##1️⃣ Kütüphaneler ve veri setini okuma"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# train.csv dosyasını okuyoruz
df = pd.read_csv("train.csv")

df.head()

"""##2️⃣ Hedef değişken ve özelliklerin ayrılması

Burada kritik seçim:

Hedef (y): OverallQual

Özellikler (X): Diğer sütunlar
"""

# Hedef değişken
y = df["OverallQual"]

# Özelliklerden hedefi ve Id'yi çıkarıyoruz
drop_cols = ["OverallQual", "Id"]

# Eğer SalePrice'ı da özelliklerden çıkarmak istersen:
if "SalePrice" in df.columns:
    drop_cols.append("SalePrice")

X = df.drop(columns=drop_cols)

X.shape, y.shape

"""##3️⃣ Sayısal ve kategorik sütunları ayırma"""

numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()

print("Sayısal sütun sayısı:", len(numeric_features))
print("Kategorik sütun sayısı:", len(categorical_features))

"""##4️⃣ Ön işleme: imputation + scaling + one-hot

Sayısal:

Eksik değer → median

Ölçekleme → StandardScaler

Kategorik:

Eksik değer → en sık değer

OneHotEncoder (dummy)
"""

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

"""##5️⃣ Train–test split (stratify’li)

OverallQual 1–10 arası değer aldığı için, sınıf dengesini korumak adına stratify=y güzel olur.
"""

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y  # her sınıftan orantılı örnek gitsin
)

print("Eğitim seti:", X_train.shape)
print("Test seti:", X_test.shape)

"""##6️⃣ Kullanacağımız sınıflandırma modelleri"""

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=1000,
        multi_class="multinomial"
    ),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "RandomForest": RandomForestClassifier(
        n_estimators=300,
        random_state=42
    ),
    "KNN": KNeighborsClassifier(n_neighbors=7)
}

"""##7️⃣ Her model için: fit + predict + değerlendirme

Burada döngü kurup her classifier için:

pipeline oluşturuyoruz (ön işleme + model)

eğitiyoruz (fit)

test verisinde tahmin (predict)

accuracy + classification_report + confusion_matrix yazdırıyoruz
"""

results = {}

for name, model in models.items():
    print("=" * 70)
    print(f"MODEL: {name}")

    # Pipeline: önce ön işleme, sonra model
    clf = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", model)
    ])

    # Eğitim
    clf.fit(X_train, y_train)

    # Tahmin
    y_pred = clf.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc

    print(f"Accuracy: {acc:.4f}\n")

    print("Sınıflandırma Raporu:")
    print(classification_report(y_test, y_pred))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

"""## 8️⃣ Modelleri accuracy’e göre sıralama"""

print("\nMODEL KARŞILAŞTIRMA (Accuracy'e göre):")
for name, acc in sorted(results.items(), key=lambda x: x[1], reverse=True):
    print(f"{name}: {acc:.4f}")

"""# **Kümeleme Analizi**"""

from google.colab import files
uploaded = files.upload()

"""## 1️⃣ Kütüphaneler ve veri setini okuma"""

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# Dosyayı okuma
df = pd.read_csv("Mall_Customers.csv")

# İlk 5 satıra bakalım
df.head()

"""## 2️⃣ Temel İnceleme"""

df.info()
print(df.describe())

"""## 3️⃣ Hangi değişkenlerle kümeleme yapacağız?

En klasik kullanım: gelir ve harcama skoru üzerinden müşteri segmentasyonu.
"""

features = df[["Annual Income (k$)", "Spending Score (1-100)"]]
features.head()

"""## 4️⃣ Ölçeklendirme (StandardScaler)

K-Means, uzaklık (distance) hesabına dayalı olduğu için değişkenlerin ölçekleri çok önemli. Biri 0–100 arası, diğeri 0–100.000 arası olsa büyük olan baskın çıkar. Bizimkiler çok uçuk değil ama yine de standardizasyon yapmak iyi pratik:
"""

scaler = StandardScaler()

X_scaled = scaler.fit_transform(features)

# İstersen ilk 5 satıra bak
print(X_scaled[:5])

"""## 5️⃣  Elbow yöntemiyle en uygun küme sayısını bulma

Elbow (dirsek) yöntemi:

Farklı k değerleri için (mesela 1’den 10’a kadar) K-Means modeli kuruyoruz.

Her k için WCSS (Within-Cluster Sum of Squares) denen “küme içi kareler toplamı”na bakıyoruz.

Grafikte dirsek gibi kırılan yere bakıp “ideal k” hakkında fikir sahibi oluyoruz.
"""

wcss = []  # her k için WCSS değerlerini tutacağız

K_values = range(1, 11)  # 1'den 10 kümeye kadar dene

for k in K_values:
    kmeans = KMeans(
        n_clusters=k,
        init="k-means++",  # akıllı başlangıç
        random_state=42,
        n_init=10
    )
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)  # inertia = WCSS

# Grafiği çizelim
plt.figure(figsize=(8, 5))
plt.plot(K_values, wcss, marker="o")
plt.title("Elbow Yöntemi - WCSS vs Kümelerin Sayısı (k)")
plt.xlabel("Küme Sayısı (k)")
plt.ylabel("WCSS (Küme İçi Kareler Toplamı)")
plt.grid(True)
plt.show()

"""## 6️⃣Seçtiğimiz k ile K-Means modeli kurma

Diyelim ki grafikten k = 5’i seçtik
"""

k_optimal = 5  # Elbow grafiğinden gözle seçtiğin değer

kmeans_model = KMeans(
    n_clusters=k_optimal,
    init="k-means++",
    random_state=42,
    n_init=10
)

kmeans_model.fit(X_scaled)

# Her gözlemin hangi kümeye düştüğünü alalım
cluster_labels = kmeans_model.labels_

# Bu etiketleri asıl dataframe'e ekleyelim
df["Cluster"] = cluster_labels

df.head()

"""##7️⃣ Kümeleri Görselleştirme"""

plt.figure(figsize=(8, 6))

plt.scatter(
    X_scaled[:, 0],   # Annual Income (k$) - ölçeklenmiş
    X_scaled[:, 1],   # Spending Score (1-100) - ölçeklenmiş
    c=cluster_labels, # kümeye göre renkler
    s=50
)

plt.title("Müşterilerin K-Means ile Kümeleme Sonucu\n(Ölçeklenmiş Gelir vs Harcama Skoru)")
plt.xlabel("Annual Income (k$) - Standardize")
plt.ylabel("Spending Score (1-100) - Standardize")
plt.grid(True)
plt.show()

plt.figure(figsize=(8, 6))

plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    s=50
)

plt.title("Müşterilerin K-Means ile Kümeleme Sonucu\n(Orijinal Ölçekte)")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.grid(True)
plt.show()

"""## 8️⃣ (Opsiyonel ama faydalı) Silhouette Skoru

“Elbow yöntemi görsel, biraz da sayısal bir metrik görelim” dersen silhouette skoru kullanılır:

Değer -1 ile 1 arasında.

1’e yaklaştıkça: kümeler iyi ayrılmış, kendi içinde tutarlı.

0’a yakınsa: kümeler iç içe geçmiş gibi.

Negatifse: ciddi karışıklık var.
"""

sil_score = silhouette_score(X_scaled, cluster_labels)
print(f"Silhouette Skoru (k = {k_optimal} için): {sil_score:.3f}")