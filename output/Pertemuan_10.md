# Pertemuan 10 — Algoritma Klasifikasi (Bagian 2)

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas Random Forest serta penanganan dataset imbalanced melalui studi kasus **Customer Churn Prediction**. Instruksi tugas meminta confusion matrix, accuracy, precision, recall, F1-score, dan interpretasi metrik yang paling relevan ketika data churn cenderung tidak seimbang.

Dataset churn pada modul tidak disertakan dalam berkas tugas yang diberikan, sehingga notebook ini menggunakan dataset sintetis yang dibuat dengan karakteristik churn yang sengaja dibuat imbalanced. Struktur contoh dibuat menyerupai fitur pelanggan seperti tenure, monthly charges, dan support calls.

## Import library dan membuat dataset sintetis

Data sintetis dipakai supaya notebook dapat berjalan mandiri tanpa bergantung pada file eksternal. Variabel numerik dibuat dengan pola yang masuk akal untuk latihan klasifikasi, sedangkan target churn dibuat tidak seimbang agar dampak imbalance dapat diamati.

Pendekatan ini bukan pengganti dataset resmi dari modul. Apabila dataset modul tersedia, bagian pembuatan data dapat diganti dengan proses `pd.read_csv()` dan nama fitur disesuaikan tanpa mengubah alur evaluasi.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)
from sklearn.utils.class_weight import compute_class_weight

rng = np.random.default_rng(42)
n = 1200

tenure = rng.integers(1, 73, size=n)
monthly_charges = np.clip(rng.normal(75, 25, n), 20, 150)
support_calls = rng.poisson(2.5, n)
late_payments = rng.poisson(0.8, n)
contract_months = rng.choice([1, 12, 24], size=n, p=[0.58, 0.27, 0.15])

risk_score = (
    1.8
    - 0.035 * tenure
    + 0.012 * monthly_charges
    + 0.33 * support_calls
    + 0.42 * late_payments
    - 0.018 * contract_months
    + rng.normal(0, 0.75, n)
)
prob = 1 / (1 + np.exp(-risk_score))
churn = (prob > 0.82).astype(int)

df = pd.DataFrame({
    "tenure": tenure,
    "monthly_charges": monthly_charges,
    "support_calls": support_calls,
    "late_payments": late_payments,
    "contract_months": contract_months,
    "churn": churn
})

print(df.shape)
print(df["churn"].value_counts())
display(df.head())
```

    (1200, 6)
    churn
    1    884
    0    316
    Name: count, dtype: int64



<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>tenure</th>
      <th>monthly_charges</th>
      <th>support_calls</th>
      <th>late_payments</th>
      <th>contract_months</th>
      <th>churn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>7</td>
      <td>106.198750</td>
      <td>3</td>
      <td>2</td>
      <td>24</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>56</td>
      <td>68.687067</td>
      <td>4</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>48</td>
      <td>84.086358</td>
      <td>2</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>32</td>
      <td>20.000000</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>32</td>
      <td>46.091308</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>


## Melihat ketidakseimbangan kelas

Langkah berikutnya adalah membandingkan jumlah pelanggan churn dan non-churn. Ketika kelas minoritas jauh lebih sedikit, model dapat memperoleh accuracy tinggi hanya dengan cenderung memprediksi kelas mayoritas.

Karena itu, evaluasi customer churn tidak boleh bergantung pada accuracy saja. Recall kelas churn sering penting karena perusahaan ingin menangkap sebanyak mungkin pelanggan yang berpotensi berhenti, sementara precision membantu menilai seberapa banyak pelanggan yang diprediksi churn benar-benar termasuk churn.


```python
class_counts = df["churn"].value_counts().sort_index()
class_names = ["Tidak Churn", "Churn"]

plt.figure(figsize=(6, 4))
plt.bar(class_names, class_counts.values)
plt.title("Distribusi Kelas Customer Churn")
plt.ylabel("Jumlah pelanggan")
plt.show()

print("Proporsi kelas:")
print((class_counts / len(df)).round(4))
```


    
![png](Pertemuan_10_files/Pertemuan_10_4_0.png)
    


    Proporsi kelas:
    churn
    0    0.2633
    1    0.7367
    Name: count, dtype: float64


## Train-test split dan baseline Random Forest

Data dibagi menggunakan stratifikasi agar distribusi kelas tetap konsisten. Baseline Random Forest kemudian dilatih tanpa penanganan khusus terhadap imbalance. Random Forest merupakan metode ensemble yang menggabungkan banyak decision tree untuk memperoleh prediksi yang lebih stabil.

Baseline penting sebagai pembanding. Setelah itu, kita akan mengubah bobot kelas sehingga kesalahan pada kelas minoritas mendapat perhatian lebih besar, lalu melihat apakah recall dan F1-score churn membaik.


```python
X = df.drop(columns="churn")
y = df["churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

rf_base = RandomForestClassifier(
    n_estimators=300, random_state=42, n_jobs=-1
)
rf_base.fit(X_train, y_train)
pred_base = rf_base.predict(X_test)

print(classification_report(y_test, pred_base, target_names=class_names, zero_division=0))
```

                  precision    recall  f1-score   support
    
     Tidak Churn       0.59      0.56      0.57        79
           Churn       0.84      0.86      0.85       221
    
        accuracy                           0.78       300
       macro avg       0.72      0.71      0.71       300
    weighted avg       0.78      0.78      0.78       300
    


## Random Forest dengan class_weight

`class_weight="balanced"` membuat model mempertimbangkan distribusi kelas saat proses pembelajaran. Prinsipnya, kelas minoritas diberi bobot lebih tinggi sehingga model tidak terlalu nyaman memprediksi kelas mayoritas.

Selain itu, bobot kelas dihitung dan ditampilkan sebagai informasi tambahan. Pada dataset yang sangat imbalanced, pendekatan ini sering menjadi baseline yang sederhana sebelum mencoba oversampling, undersampling, atau teknik lain.


```python
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train),
    y=y_train
)
print("Bobot kelas:", dict(zip(np.unique(y_train), np.round(weights, 3))))

rf_bal = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)
rf_bal.fit(X_train, y_train)
pred_bal = rf_bal.predict(X_test)

print(classification_report(y_test, pred_bal, target_names=class_names, zero_division=0))
```

    Bobot kelas: {np.int64(0): np.float64(1.899), np.int64(1): np.float64(0.679)}


                  precision    recall  f1-score   support
    
     Tidak Churn       0.59      0.53      0.56        79
           Churn       0.84      0.87      0.85       221
    
        accuracy                           0.78       300
       macro avg       0.71      0.70      0.71       300
    weighted avg       0.77      0.78      0.78       300
    


## Perbandingan confusion matrix dan metrik

Confusion matrix digunakan untuk melihat secara langsung jumlah true negative, false positive, false negative, dan true positive. Pada kasus churn, false negative berarti pelanggan yang sebenarnya churn tetapi diprediksi tidak churn; kesalahan seperti ini dapat membuat perusahaan kehilangan kesempatan melakukan retensi.

Perbandingan metrik menunjukkan trade-off antara menangkap churn dan menghindari terlalu banyak alarm palsu. F1-score menjadi metrik yang berguna ketika precision dan recall sama-sama penting.


```python
def metrics_row(name, y_true, pred):
    return {
        "Model": name,
        "Accuracy": accuracy_score(y_true, pred),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred, zero_division=0),
        "F1-Score": f1_score(y_true, pred, zero_division=0)
    }

comparison = pd.DataFrame([
    metrics_row("Random Forest - Baseline", y_test, pred_base),
    metrics_row("Random Forest - Balanced", y_test, pred_bal)
]).set_index("Model")

display(comparison.round(4))

cm1 = confusion_matrix(y_test, pred_base)
cm2 = confusion_matrix(y_test, pred_bal)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, cm, title in [
    (axes[0], cm1, "Baseline Random Forest"),
    (axes[1], cm2, "Balanced Random Forest")
]:
    ax.imshow(cm, cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(cm.shape[1]))
    ax.set_yticks(range(cm.shape[0]))
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center")
plt.tight_layout()
plt.show()
```


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>Accuracy</th>
      <th>Precision</th>
      <th>Recall</th>
      <th>F1-Score</th>
    </tr>
    <tr>
      <th>Model</th>
      <th></th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>Random Forest - Baseline</th>
      <td>0.78</td>
      <td>0.8444</td>
      <td>0.8597</td>
      <td>0.8520</td>
    </tr>
    <tr>
      <th>Random Forest - Balanced</th>
      <td>0.78</td>
      <td>0.8384</td>
      <td>0.8688</td>
      <td>0.8533</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](Pertemuan_10_files/Pertemuan_10_10_1.png)
    


## Interpretasi metrik untuk customer churn

Untuk customer churn yang imbalanced, **recall dan F1-score kelas churn** umumnya lebih informatif dibanding accuracy saja. Recall menjawab pertanyaan “berapa banyak pelanggan yang benar-benar churn berhasil ditemukan?”, sedangkan F1-score menyeimbangkan recall dengan precision.

Namun, tidak ada satu metrik yang selalu paling benar. Jika biaya melakukan program retensi sangat tinggi, precision dapat menjadi lebih penting; bila kehilangan pelanggan jauh lebih mahal, recall bisa diprioritaskan. Pemilihan threshold dan evaluasi berbasis biaya bisnis dapat menjadi langkah lanjutan.

## Kesimpulan

Pertemuan 10 menunjukkan penggunaan Random Forest sebagai metode ensemble dan memperlihatkan mengapa dataset imbalanced memerlukan evaluasi yang lebih hati-hati. Perbandingan baseline dan `class_weight="balanced"` membantu melihat pengaruh penanganan kelas minoritas terhadap accuracy, precision, recall, dan F1-score.

Keterbatasan utama adalah dataset churn pada notebook ini bersifat sintetis karena dataset modul tidak diberikan. Pada penggunaan nyata, model perlu diuji dengan data aktual, cross-validation, tuning parameter, dan pertimbangan biaya bisnis atas false positive dan false negative.
