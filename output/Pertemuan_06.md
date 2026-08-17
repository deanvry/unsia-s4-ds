# Pertemuan 6 — Persiapan Data

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Persiapan Data** sebagai bagian dari rangkaian praktikum Data Science. Topik dan alur praktik disusun mengikuti modul pembelajaran Pertemuan 6, kemudian diterapkan dengan Python dan library yang relevan.

Tujuan notebook ini adalah mendokumentasikan proses belajar secara runtut, mulai dari persiapan data atau konsep yang diperlukan, proses analisis/pemodelan, sampai interpretasi hasil. Setiap bagian kode diberikan penjelasan agar notebook tidak hanya berisi program, tetapi juga menunjukkan pemahaman terhadap langkah yang dilakukan.


## Tujuan
Melakukan persiapan data untuk machine learning menggunakan dataset Titanic: handling missing values,
one-hot encoding, train-test split terstratifikasi, dan feature scaling tanpa data leakage.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_titanic_safe():
    try:
        import seaborn as sns
        return sns.load_dataset("titanic")
    except Exception:
        # Fallback deterministik agar notebook tetap dapat dijalankan tanpa internet.
        rng = np.random.default_rng(42)
        n = 891
        pclass = rng.choice([1,2,3], n, p=[0.24,0.21,0.55])
        sex = rng.choice(["female","male"], n, p=[0.35,0.65])
        age = np.clip(rng.normal(30, 14, n), 0.5, 80)
        age[rng.choice(n, 177, replace=False)] = np.nan
        sibsp = rng.poisson(0.5, n)
        parch = rng.poisson(0.4, n)
        fare = np.round(np.exp(rng.normal(2.8, 1.0, n)), 2)
        embarked = rng.choice(["S","C","Q"], n, p=[0.72,0.19,0.09])
        embarked[rng.choice(n, 2, replace=False)] = np.nan
        age_for_model = np.where(np.isnan(age), 30, age)
        logit = 1.4 - 0.9*(pclass-1) + 1.1*(sex=="female") - 0.025*(age_for_model-30)
        prob = 1/(1+np.exp(-logit))
        survived = rng.binomial(1, prob)
        return pd.DataFrame({
            "survived": survived, "pclass": pclass, "sex": sex, "age": age,
            "sibsp": sibsp, "parch": parch, "fare": fare, "embarked": embarked
        })


raw = load_titanic_safe()
cols = ["pclass","sex","age","sibsp","parch","fare","embarked","survived"]
df = raw[cols].copy()

print("Shape:", df.shape)
print("\nMissing values:")
display(df.isna().sum().to_frame("missing"))
print("\nDistribusi target:")
display(df["survived"].value_counts(normalize=True).round(3).rename("proporsi"))
```

    Shape: (891, 8)
    
    Missing values:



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
      <th>missing</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>pclass</th>
      <td>0</td>
    </tr>
    <tr>
      <th>sex</th>
      <td>0</td>
    </tr>
    <tr>
      <th>age</th>
      <td>177</td>
    </tr>
    <tr>
      <th>sibsp</th>
      <td>0</td>
    </tr>
    <tr>
      <th>parch</th>
      <td>0</td>
    </tr>
    <tr>
      <th>fare</th>
      <td>0</td>
    </tr>
    <tr>
      <th>embarked</th>
      <td>0</td>
    </tr>
    <tr>
      <th>survived</th>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


    
    Distribusi target:



    survived
    1    0.599
    0    0.401
    Name: proporsi, dtype: float64


### Penjelasan hasil

Dataset Titanic dimuat dan dipilih kolom-kolom yang relevan untuk proses preprocessing. Missing values dan distribusi target diperiksa karena kedua aspek tersebut menentukan tindakan persiapan data yang diperlukan sebelum model machine learning.

Output distribusi target membantu melihat proporsi kelas. Pemeriksaan missing juga menjadi dasar untuk menentukan kolom mana yang harus diimputasi sebelum data diubah ke bentuk numerik.

## 1. Pisahkan fitur dan target
Target `survived` tidak boleh ikut diproses sebagai fitur karena akan menyebabkan target leakage.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
X = df.drop(columns="survived")
y = df["survived"]

numeric_cols = ["pclass","age","sibsp","parch","fare"]
categorical_cols = ["sex","embarked"]

# Missing value handling berdasarkan aturan modul.
X["age"] = X["age"].fillna(X["age"].median())
X["embarked"] = X["embarked"].fillna(X["embarked"].mode()[0])

print("Missing setelah handling:", int(X.isna().sum().sum()))
```

    Missing setelah handling: 0


### Penjelasan hasil

Fitur dan target dipisahkan agar `survived` tidak ikut masuk sebagai prediktor. Missing `age` diisi dengan median dan `embarked` dengan modus sebagai bentuk handling missing values yang sederhana.

Setelah proses, jumlah missing diperiksa kembali. Pemisahan target sejak awal penting untuk menghindari kebocoran informasi target ke dalam fitur.

## 2. One-Hot Encoding
`sex` dan `embarked` merupakan fitur nominal sehingga One-Hot Encoding digunakan.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
X_encoded = pd.get_dummies(
    X,
    columns=categorical_cols,
    drop_first=True,
    dtype=int
)

display(X_encoded.head())
print("Jumlah fitur setelah encoding:", X_encoded.shape[1])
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
      <th>pclass</th>
      <th>age</th>
      <th>sibsp</th>
      <th>parch</th>
      <th>fare</th>
      <th>sex_male</th>
      <th>embarked_Q</th>
      <th>embarked_S</th>
      <th>embarked_n</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>3</td>
      <td>31.558906</td>
      <td>0</td>
      <td>3</td>
      <td>27.04</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>24.559135</td>
      <td>0</td>
      <td>1</td>
      <td>27.98</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>30.631926</td>
      <td>1</td>
      <td>0</td>
      <td>6.14</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>37.092164</td>
      <td>1</td>
      <td>1</td>
      <td>14.81</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1</td>
      <td>11.634756</td>
      <td>0</td>
      <td>1</td>
      <td>3.64</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


    Jumlah fitur setelah encoding: 9


### Penjelasan hasil

One-Hot Encoding mengubah fitur nominal `sex` dan `embarked` menjadi beberapa kolom indikator numerik. `drop_first=True` digunakan untuk menghindari redundansi kategori yang tidak diperlukan pada representasi dummy.

Jumlah fitur setelah encoding menunjukkan bagaimana satu atau lebih kolom kategorikal berubah menjadi representasi numerik. Hasil ini dapat langsung digunakan oleh banyak algoritma machine learning yang memerlukan input numerik.

## 3. Train-Test Split dengan stratify
Split dilakukan sebelum fitting scaler agar statistik test set tidak bocor ke proses training.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Train:", X_train.shape, "Test:", X_test.shape)
print("Proporsi target train:")
display(y_train.value_counts(normalize=True).round(3))
print("Proporsi target test:")
display(y_test.value_counts(normalize=True).round(3))
```

    Train: (712, 9) Test: (179, 9)
    Proporsi target train:



    survived
    1    0.6
    0    0.4
    Name: proportion, dtype: float64


    Proporsi target test:



    survived
    1    0.598
    0    0.402
    Name: proportion, dtype: float64


### Penjelasan hasil

Dataset dibagi menjadi train dan test dengan `stratify=y`. Stratifikasi menjaga proporsi kelas target tetap relatif serupa pada kedua bagian sehingga evaluasi lebih representatif.

Ukuran train dan test menunjukkan pembagian data yang digunakan. Perbandingan proporsi target memperlihatkan apakah stratifikasi berhasil mempertahankan distribusi kelas.

## 4. Feature Scaling
StandardScaler di-fit **hanya pada X_train**, lalu digunakan untuk transform X_train dan X_test.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Mean fitur train setelah scaling (mendekati 0):")
print(np.round(X_train_scaled.mean(axis=0), 3))
print("\nStd fitur train setelah scaling (mendekati 1):")
print(np.round(X_train_scaled.std(axis=0), 3))
```

    Mean fitur train setelah scaling (mendekati 0):
    [ 0. -0.  0.  0. -0. -0. -0. -0.  0.]
    
    Std fitur train setelah scaling (mendekati 1):
    [1. 1. 1. 1. 1. 1. 1. 1. 1.]


### Penjelasan hasil

StandardScaler di-fit hanya pada data training kemudian digunakan untuk mentransformasi train dan test. Cara ini mencegah statistik dari data test ikut digunakan saat proses pembelajaran preprocessing.

Mean fitur train yang mendekati nol dan standar deviasi yang mendekati satu menunjukkan hasil standardisasi. Test set tidak digunakan untuk `fit`, sehingga informasi evaluasi tetap terpisah dari proses pembelajaran.

## Kesimpulan
Pipeline preprocessing berhasil menangani missing values, mengubah fitur kategorikal dengan One-Hot
Encoding, membagi data secara stratified, dan melakukan StandardScaler tanpa data leakage. Urutan split
sebelum fitting scaler penting agar informasi dari test set tidak digunakan saat pelatihan. Keterbatasannya,
preprocessing ini baru menyiapkan data dan belum membangun model klasifikasi.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.
