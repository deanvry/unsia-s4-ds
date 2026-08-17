# Pertemuan 9 — Algoritma Klasifikasi (Bagian 1)

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas klasifikasi menggunakan **Logistic Regression** dan **Decision Tree**. Sesuai instruksi tugas, notebook juga menampilkan confusion matrix serta metrik accuracy, precision, recall, dan F1-score.

Dataset yang digunakan adalah dataset Breast Cancer bawaan scikit-learn agar notebook dapat dijalankan tanpa mengunduh file eksternal. Dataset ini digunakan sebagai contoh pembelajaran klasifikasi biner, bukan untuk membuat keputusan medis.

## Import library

Library utama yang dipakai adalah NumPy, pandas, Matplotlib, Seaborn, dan beberapa komponen dari scikit-learn. Scikit-learn menyediakan dataset, pembagian data train-test, algoritma klasifikasi, serta fungsi evaluasi. Seaborn dan Matplotlib digunakan agar confusion matrix lebih mudah dibaca secara visual.

Semua library berada pada ekosistem Python yang umum digunakan dalam data science. Pemakaian library membuat proses eksperimen lebih konsisten dan mengurangi kebutuhan menulis algoritma dasar dari awal.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, classification_report
)
```

## Memuat dan memahami dataset

Dataset Breast Cancer memiliki sejumlah fitur numerik yang digunakan untuk memprediksi dua kelas. Pada tahap ini data diubah menjadi DataFrame agar lebih mudah diperiksa, kemudian distribusi target dilihat untuk mengetahui apakah jumlah kelas relatif seimbang.

Pemeriksaan awal penting dilakukan sebelum training karena membantu memahami ukuran data, tipe variabel, dan bentuk target. Hasil ini juga menjadi dasar untuk memilih pendekatan preprocessing dan evaluasi.


```python
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print("Ukuran fitur:", X.shape)
print("\nDistribusi target:")
print(y.value_counts().sort_index())
display(X.head())
```

    Ukuran fitur: (569, 30)
    
    Distribusi target:
    target
    0    212
    1    357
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
      <th>mean radius</th>
      <th>mean texture</th>
      <th>mean perimeter</th>
      <th>mean area</th>
      <th>mean smoothness</th>
      <th>mean compactness</th>
      <th>mean concavity</th>
      <th>mean concave points</th>
      <th>mean symmetry</th>
      <th>mean fractal dimension</th>
      <th>...</th>
      <th>worst radius</th>
      <th>worst texture</th>
      <th>worst perimeter</th>
      <th>worst area</th>
      <th>worst smoothness</th>
      <th>worst compactness</th>
      <th>worst concavity</th>
      <th>worst concave points</th>
      <th>worst symmetry</th>
      <th>worst fractal dimension</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>17.99</td>
      <td>10.38</td>
      <td>122.80</td>
      <td>1001.0</td>
      <td>0.11840</td>
      <td>0.27760</td>
      <td>0.3001</td>
      <td>0.14710</td>
      <td>0.2419</td>
      <td>0.07871</td>
      <td>...</td>
      <td>25.38</td>
      <td>17.33</td>
      <td>184.60</td>
      <td>2019.0</td>
      <td>0.1622</td>
      <td>0.6656</td>
      <td>0.7119</td>
      <td>0.2654</td>
      <td>0.4601</td>
      <td>0.11890</td>
    </tr>
    <tr>
      <th>1</th>
      <td>20.57</td>
      <td>17.77</td>
      <td>132.90</td>
      <td>1326.0</td>
      <td>0.08474</td>
      <td>0.07864</td>
      <td>0.0869</td>
      <td>0.07017</td>
      <td>0.1812</td>
      <td>0.05667</td>
      <td>...</td>
      <td>24.99</td>
      <td>23.41</td>
      <td>158.80</td>
      <td>1956.0</td>
      <td>0.1238</td>
      <td>0.1866</td>
      <td>0.2416</td>
      <td>0.1860</td>
      <td>0.2750</td>
      <td>0.08902</td>
    </tr>
    <tr>
      <th>2</th>
      <td>19.69</td>
      <td>21.25</td>
      <td>130.00</td>
      <td>1203.0</td>
      <td>0.10960</td>
      <td>0.15990</td>
      <td>0.1974</td>
      <td>0.12790</td>
      <td>0.2069</td>
      <td>0.05999</td>
      <td>...</td>
      <td>23.57</td>
      <td>25.53</td>
      <td>152.50</td>
      <td>1709.0</td>
      <td>0.1444</td>
      <td>0.4245</td>
      <td>0.4504</td>
      <td>0.2430</td>
      <td>0.3613</td>
      <td>0.08758</td>
    </tr>
    <tr>
      <th>3</th>
      <td>11.42</td>
      <td>20.38</td>
      <td>77.58</td>
      <td>386.1</td>
      <td>0.14250</td>
      <td>0.28390</td>
      <td>0.2414</td>
      <td>0.10520</td>
      <td>0.2597</td>
      <td>0.09744</td>
      <td>...</td>
      <td>14.91</td>
      <td>26.50</td>
      <td>98.87</td>
      <td>567.7</td>
      <td>0.2098</td>
      <td>0.8663</td>
      <td>0.6869</td>
      <td>0.2575</td>
      <td>0.6638</td>
      <td>0.17300</td>
    </tr>
    <tr>
      <th>4</th>
      <td>20.29</td>
      <td>14.34</td>
      <td>135.10</td>
      <td>1297.0</td>
      <td>0.10030</td>
      <td>0.13280</td>
      <td>0.1980</td>
      <td>0.10430</td>
      <td>0.1809</td>
      <td>0.05883</td>
      <td>...</td>
      <td>22.54</td>
      <td>16.67</td>
      <td>152.20</td>
      <td>1575.0</td>
      <td>0.1374</td>
      <td>0.2050</td>
      <td>0.4000</td>
      <td>0.1625</td>
      <td>0.2364</td>
      <td>0.07678</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 30 columns</p>
</div>


## Membagi data menjadi train dan test

Data dibagi menjadi 80% data latih dan 20% data uji. Parameter `stratify=y` digunakan agar proporsi kelas pada data latih dan data uji tetap mendekati proporsi dataset awal.

Pembagian ini penting agar performa model diuji menggunakan data yang tidak dipakai saat pembelajaran. Dengan demikian, nilai metrik lebih mencerminkan kemampuan generalisasi model daripada sekadar kemampuan menghafal data training.


```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print("Train:", X_train.shape)
print("Test :", X_test.shape)
```

    Train: (455, 30)
    Test : (114, 30)


## Logistic Regression

Logistic Regression digunakan sebagai baseline model untuk klasifikasi biner. Karena fitur memiliki skala yang berbeda, model dimasukkan ke dalam pipeline bersama StandardScaler sehingga standardisasi hanya dipelajari dari data training.

Pendekatan pipeline mengurangi risiko data leakage karena transformasi dan model dipasang dalam satu alur. Setelah training, model digunakan untuk memprediksi data test dan hasilnya dievaluasi menggunakan metrik klasifikasi.


```python
logreg = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000, random_state=42))
])

logreg.fit(X_train, y_train)
pred_lr = logreg.predict(X_test)

print(classification_report(y_test, pred_lr, target_names=data.target_names))
```

                  precision    recall  f1-score   support
    
       malignant       0.98      0.98      0.98        42
          benign       0.99      0.99      0.99        72
    
        accuracy                           0.98       114
       macro avg       0.98      0.98      0.98       114
    weighted avg       0.98      0.98      0.98       114
    


## Decision Tree

Decision Tree membentuk aturan keputusan berdasarkan fitur tertentu hingga mencapai prediksi kelas. Kelebihan utamanya adalah struktur model relatif mudah dijelaskan, sedangkan kelemahannya adalah model dapat terlalu menyesuaikan data training apabila pohon dibiarkan terlalu kompleks.

Pada contoh ini kedalaman pohon dibatasi agar model tetap sederhana. Parameter `random_state` ditetapkan supaya eksperimen dapat direproduksi saat notebook dijalankan kembali.


```python
tree = DecisionTreeClassifier(max_depth=4, random_state=42)
tree.fit(X_train, y_train)
pred_tree = tree.predict(X_test)

print(classification_report(y_test, pred_tree, target_names=data.target_names))
```

                  precision    recall  f1-score   support
    
       malignant       0.91      0.93      0.92        42
          benign       0.96      0.94      0.95        72
    
        accuracy                           0.94       114
       macro avg       0.93      0.94      0.93       114
    weighted avg       0.94      0.94      0.94       114
    


## Evaluasi lengkap dan confusion matrix

Confusion matrix menunjukkan jumlah prediksi benar dan salah untuk masing-masing kelas, sedangkan accuracy mengukur proporsi seluruh prediksi yang benar. Precision mengukur ketepatan ketika model memprediksi kelas positif, recall mengukur kemampuan menemukan seluruh contoh positif, dan F1-score merupakan harmonisasi precision dan recall.

Untuk tugas klasifikasi, tidak cukup hanya melihat accuracy. Perbandingan beberapa metrik memberi gambaran yang lebih lengkap tentang jenis kesalahan model dan membantu menentukan model yang lebih sesuai dengan tujuan analisis.


```python
def evaluate_model(name, y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    print(f"=== {name} ===")
    print("Accuracy :", round(accuracy_score(y_true, y_pred), 4))
    print("Precision:", round(precision_score(y_true, y_pred), 4))
    print("Recall   :", round(recall_score(y_true, y_pred), 4))
    print("F1-Score :", round(f1_score(y_true, y_pred), 4))
    print()
    return cm

cm_lr = evaluate_model("Logistic Regression", y_test, pred_lr)
cm_tree = evaluate_model("Decision Tree", y_test, pred_tree)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, cm, title in [
    (axes[0], cm_lr, "Logistic Regression"),
    (axes[1], cm_tree, "Decision Tree")
]:
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {title}")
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

    === Logistic Regression ===
    Accuracy : 0.9825
    Precision: 0.9861
    Recall   : 0.9861
    F1-Score : 0.9861
    
    === Decision Tree ===
    Accuracy : 0.9386
    Precision: 0.9577
    Recall   : 0.9444
    F1-Score : 0.951
    



    
![png](Pertemuan_09_files/Pertemuan_09_12_1.png)
    


## Interpretasi singkat

Accuracy memberikan gambaran umum, sedangkan precision, recall, dan F1-score membantu melihat keseimbangan antara berbagai jenis kesalahan. Dalam praktik, metrik yang paling relevan bergantung pada konsekuensi false positive dan false negative pada kasus yang sedang dianalisis.

Pada eksperimen ini kedua model dapat dibandingkan menggunakan empat metrik wajib. Model dengan F1-score yang lebih baik dapat dipertimbangkan ketika diperlukan keseimbangan antara precision dan recall, bukan sekadar jumlah prediksi yang benar secara keseluruhan.

## Kesimpulan

Pada Pertemuan 9 dipelajari konsep klasifikasi menggunakan Logistic Regression dan Decision Tree, mulai dari pembagian data hingga evaluasi dengan confusion matrix, accuracy, precision, recall, dan F1-score. Hasil menunjukkan bahwa setiap model dapat memiliki profil performa yang berbeda meskipun diuji pada data yang sama.

Keterbatasan notebook ini adalah penggunaan satu dataset contoh dan satu pembagian train-test. Eksperimen lanjutan dapat menggunakan cross-validation, hyperparameter tuning, serta dataset lain agar kesimpulan performa model lebih kuat.
