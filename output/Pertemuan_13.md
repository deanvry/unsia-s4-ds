# Pertemuan 13 — Pengantar Deep Learning & NLP Dasar

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas konsep dasar Artificial Neural Network (ANN) dan pemrosesan teks sederhana menggunakan **TF-IDF** untuk analisis sentimen. Bagian ANN menggunakan dataset numerik bawaan scikit-learn, sedangkan bagian NLP menggunakan kumpulan kalimat contoh berlabel positif atau negatif.

Dataset teks dibuat langsung di notebook karena file dataset modul tidak disertakan. Tujuannya adalah memperlihatkan pipeline NLP sederhana: teks → TF-IDF → model klasifikasi → evaluasi sentimen.

## Import library

Beberapa komponen scikit-learn digunakan untuk preprocessing, pemodelan, dan evaluasi. Untuk ANN dipakai `MLPClassifier`, yaitu multilayer perceptron yang merepresentasikan jaringan saraf feed-forward sederhana.

Untuk NLP, `TfidfVectorizer` mengubah dokumen teks menjadi representasi numerik berdasarkan pentingnya kata dalam dokumen. Dengan representasi tersebut, classifier dapat belajar pola kata yang cenderung berkaitan dengan sentimen tertentu.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
```

## Artificial Neural Network dengan data numerik

Dataset Digits berisi citra angka yang direpresentasikan sebagai nilai piksel. MLP menerima vektor piksel sebagai input dan mempelajari hubungan non-linear untuk memprediksi digit 0 sampai 9.

StandardScaler digunakan sebelum MLP agar skala fitur lebih sesuai untuk optimasi model. Parameter `hidden_layer_sizes` menunjukkan jumlah neuron pada hidden layer, sedangkan `max_iter` memberi batas iterasi training.


```python
digits = load_digits()
X = digits.data
y = digits.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

ann = Pipeline([
    ("scaler", StandardScaler()),
    ("mlp", MLPClassifier(
        hidden_layer_sizes=(64,),
        activation="relu",
        max_iter=400,
        random_state=42
    ))
])

ann.fit(X_train, y_train)
pred_ann = ann.predict(X_test)

print("Accuracy ANN:", round(accuracy_score(y_test, pred_ann), 4))
print(classification_report(y_test, pred_ann))
```

    Accuracy ANN: 0.9806
                  precision    recall  f1-score   support
    
               0       1.00      0.97      0.99        36
               1       0.94      0.94      0.94        36
               2       0.95      1.00      0.97        35
               3       1.00      1.00      1.00        37
               4       0.97      1.00      0.99        36
               5       1.00      0.97      0.99        37
               6       1.00      1.00      1.00        36
               7       1.00      1.00      1.00        36
               8       0.97      0.91      0.94        35
               9       0.97      1.00      0.99        36
    
        accuracy                           0.98       360
       macro avg       0.98      0.98      0.98       360
    weighted avg       0.98      0.98      0.98       360
    


## Konsep dasar neuron dan training

Secara konsep, neuron menerima beberapa input, mengalikan input dengan bobot, menambahkan bias, lalu menerapkan fungsi aktivasi. Hidden layer memungkinkan jaringan mempelajari representasi yang lebih kompleks dibanding model linear sederhana.

Pelatihan dilakukan dengan menyesuaikan bobot berdasarkan kesalahan prediksi. Dalam implementasi praktis, detail seperti backpropagation dan optimasi ditangani oleh library, sehingga pengguna dapat berfokus pada pemilihan arsitektur, preprocessing, dan evaluasi.


```python
mlp = ann.named_steps["mlp"]
print("Jumlah hidden layer:", len(mlp.hidden_layer_sizes))
print("Ukuran hidden layer:", mlp.hidden_layer_sizes)
print("Jumlah iterasi training:", mlp.n_iter_)
```

    Jumlah hidden layer: 1
    Ukuran hidden layer: (64,)
    Jumlah iterasi training: 165


## Menyiapkan data teks dan TF-IDF

TF-IDF memberikan bobot lebih tinggi pada kata yang informatif di sebuah dokumen dan relatif jarang di seluruh kumpulan dokumen. Tahap ini menghasilkan matriks numerik yang dapat digunakan oleh algoritma machine learning.

Contoh kalimat sengaja dibuat sederhana dan seimbang antara dua kelas. Dataset kecil seperti ini cocok untuk demonstrasi konsep, tetapi belum cukup untuk mewakili bahasa dan variasi opini dunia nyata.


```python
texts = [
    "produk ini sangat bagus dan memuaskan",
    "saya suka sekali dengan kualitas produk ini",
    "pengiriman cepat dan pelayanan sangat baik",
    "aplikasinya mudah digunakan dan membantu",
    "hasilnya bagus saya akan membeli lagi",
    "produk buruk dan mengecewakan",
    "saya tidak suka kualitasnya sangat jelek",
    "pengiriman lambat dan pelayanan buruk",
    "aplikasinya sulit digunakan dan membuat kesal",
    "hasilnya mengecewakan saya tidak akan membeli lagi",
    "fiturnya keren dan sangat membantu",
    "harga sesuai dan produknya memuaskan",
    "barang rusak dan tidak sesuai harapan",
    "layanan sangat buruk dan mengecewakan",
    "pengalaman belanja sangat menyenangkan",
    "saya kecewa karena kualitas barang rendah"
]
labels = [1,1,1,1,1,0,0,0,0,0,1,1,0,0,1,0]

text_df = pd.DataFrame({"text": texts, "sentiment": labels})
display(text_df)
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
      <th>text</th>
      <th>sentiment</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>produk ini sangat bagus dan memuaskan</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>saya suka sekali dengan kualitas produk ini</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>pengiriman cepat dan pelayanan sangat baik</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>aplikasinya mudah digunakan dan membantu</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>hasilnya bagus saya akan membeli lagi</td>
      <td>1</td>
    </tr>
    <tr>
      <th>5</th>
      <td>produk buruk dan mengecewakan</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>saya tidak suka kualitasnya sangat jelek</td>
      <td>0</td>
    </tr>
    <tr>
      <th>7</th>
      <td>pengiriman lambat dan pelayanan buruk</td>
      <td>0</td>
    </tr>
    <tr>
      <th>8</th>
      <td>aplikasinya sulit digunakan dan membuat kesal</td>
      <td>0</td>
    </tr>
    <tr>
      <th>9</th>
      <td>hasilnya mengecewakan saya tidak akan membeli ...</td>
      <td>0</td>
    </tr>
    <tr>
      <th>10</th>
      <td>fiturnya keren dan sangat membantu</td>
      <td>1</td>
    </tr>
    <tr>
      <th>11</th>
      <td>harga sesuai dan produknya memuaskan</td>
      <td>1</td>
    </tr>
    <tr>
      <th>12</th>
      <td>barang rusak dan tidak sesuai harapan</td>
      <td>0</td>
    </tr>
    <tr>
      <th>13</th>
      <td>layanan sangat buruk dan mengecewakan</td>
      <td>0</td>
    </tr>
    <tr>
      <th>14</th>
      <td>pengalaman belanja sangat menyenangkan</td>
      <td>1</td>
    </tr>
    <tr>
      <th>15</th>
      <td>saya kecewa karena kualitas barang rendah</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


## TF-IDF + Logistic Regression

Model NLP yang digunakan adalah pipeline TF-IDF dan Logistic Regression. Pipeline memastikan transformasi teks dan proses klasifikasi dijalankan konsisten dari training sampai prediksi data test.

Pembagian data dilakukan secara stratified agar proporsi sentimen tetap terjaga. Karena dataset sangat kecil, hasil evaluasi perlu dibaca dengan hati-hati dan tidak boleh dianggap sebagai ukuran performa pada data dunia nyata.


```python
X_train_t, X_test_t, y_train_t, y_test_t = train_test_split(
    text_df["text"],
    text_df["sentiment"],
    test_size=0.25,
    random_state=42,
    stratify=text_df["sentiment"]
)

tfidf_model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1
    )),
    ("clf", LogisticRegression(max_iter=1000, random_state=42))
])

tfidf_model.fit(X_train_t, y_train_t)
pred_text = tfidf_model.predict(X_test_t)

print(classification_report(
    y_test_t, pred_text,
    target_names=["Negatif", "Positif"],
    zero_division=0
))
print("Accuracy:", round(accuracy_score(y_test_t, pred_text), 4))
print("Precision:", round(precision_score(y_test_t, pred_text), 4))
print("Recall:", round(recall_score(y_test_t, pred_text), 4))
print("F1-Score:", round(f1_score(y_test_t, pred_text), 4))
```

                  precision    recall  f1-score   support
    
         Negatif       0.50      0.50      0.50         2
         Positif       0.50      0.50      0.50         2
    
        accuracy                           0.50         4
       macro avg       0.50      0.50      0.50         4
    weighted avg       0.50      0.50      0.50         4
    
    Accuracy: 0.5
    Precision: 0.5
    Recall: 0.5
    F1-Score: 0.5


## Contoh prediksi sentimen baru

Setelah model dilatih, kalimat baru dapat diberikan langsung ke pipeline. TF-IDF melakukan transformasi yang sama seperti saat training, kemudian classifier memberikan label sentimen.

Contoh ini menunjukkan alur inferensi yang sederhana. Pada sistem produksi, model perlu diuji pada variasi bahasa, typo, slang, negasi, dan konteks yang lebih luas karena TF-IDF berbasis kata memiliki keterbatasan dalam memahami makna semantik.


```python
new_reviews = [
    "produk sangat bagus dan pelayanannya cepat",
    "saya kecewa produk ini buruk sekali",
    "kualitasnya memuaskan dan saya suka"
]

predictions = tfidf_model.predict(new_reviews)
for text, pred in zip(new_reviews, predictions):
    print(f"{pred:>5} | {text}")
```

        1 | produk sangat bagus dan pelayanannya cepat
        0 | saya kecewa produk ini buruk sekali
        0 | kualitasnya memuaskan dan saya suka


## Kesimpulan

Pertemuan 13 memperkenalkan ANN melalui MLPClassifier dan pipeline NLP sederhana menggunakan TF-IDF untuk analisis sentimen. ANN menunjukkan bagaimana jaringan saraf dapat belajar hubungan non-linear, sedangkan TF-IDF mengubah teks menjadi fitur numerik yang dapat dipelajari oleh classifier.

Keterbatasan utama bagian NLP adalah ukuran dataset yang sangat kecil dan kalimat yang dibuat secara manual. Analisis yang lebih realistis membutuhkan dataset teks yang jauh lebih besar, teknik preprocessing yang sesuai, validasi silang, dan pendekatan NLP yang mampu menangkap konteks seperti embedding atau model transformer.
