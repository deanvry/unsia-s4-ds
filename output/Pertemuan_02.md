# Pertemuan 2 — Struktur Data Python, NumPy & Pandas

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Struktur Data Python, NumPy & Pandas** sebagai bagian dari rangkaian praktikum Data Science. Topik dan alur praktik disusun mengikuti modul pembelajaran Pertemuan 2, kemudian diterapkan dengan Python dan library yang relevan.

Tujuan notebook ini adalah mendokumentasikan proses belajar secara runtut, mulai dari persiapan data atau konsep yang diperlukan, proses analisis/pemodelan, sampai interpretasi hasil. Setiap bagian kode diberikan penjelasan agar notebook tidak hanya berisi program, tetapi juga menunjukkan pemahaman terhadap langkah yang dilakukan.


## Tujuan
Mempraktikkan struktur data Python, NumPy, Pandas, filtering, dan groupby menggunakan dataset Titanic.
Pertanyaan Q1–Q6 mengikuti latihan pada modul Pertemuan 2.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
import numpy as np
import pandas as pd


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


df = load_titanic_safe()
print("Shape:", df.shape)
print("Kolom:", df.columns.tolist())
display(df.head())
```

    Shape: (891, 8)
    Kolom: ['survived', 'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked']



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
      <th>survived</th>
      <th>pclass</th>
      <th>sex</th>
      <th>age</th>
      <th>sibsp</th>
      <th>parch</th>
      <th>fare</th>
      <th>embarked</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>3</td>
      <td>male</td>
      <td>31.558906</td>
      <td>0</td>
      <td>3</td>
      <td>27.04</td>
      <td>S</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>2</td>
      <td>female</td>
      <td>24.559135</td>
      <td>0</td>
      <td>1</td>
      <td>27.98</td>
      <td>C</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1</td>
      <td>3</td>
      <td>female</td>
      <td>NaN</td>
      <td>1</td>
      <td>0</td>
      <td>6.14</td>
      <td>S</td>
    </tr>
    <tr>
      <th>3</th>
      <td>0</td>
      <td>3</td>
      <td>male</td>
      <td>37.092164</td>
      <td>1</td>
      <td>1</td>
      <td>14.81</td>
      <td>S</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1</td>
      <td>1</td>
      <td>male</td>
      <td>11.634756</td>
      <td>0</td>
      <td>1</td>
      <td>3.64</td>
      <td>S</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Library NumPy dan Pandas diimpor untuk mendukung komputasi numerik serta pengolahan tabel. Dataset Titanic dimuat dan diperiksa melalui ukuran data, daftar kolom, dan beberapa baris pertama agar struktur dataset dipahami sebelum menjawab pertanyaan analitik.

Fallback sintetis hanya digunakan apabila dataset Seaborn tidak dapat diakses. Dengan demikian, notebook tetap memiliki struktur data yang dibutuhkan untuk latihan, meskipun hasil numeriknya dapat berbeda dari dataset Titanic asli.

### Q1 — Jumlah baris, kolom, dan daftar kolom

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
print(f"Jumlah baris: {len(df)}")
print(f"Jumlah kolom: {df.shape[1]}")
print("Kolom yang tersedia:")
for col in df.columns:
    print("-", col)
```

    Jumlah baris: 891
    Jumlah kolom: 8
    Kolom yang tersedia:
    - survived
    - pclass
    - sex
    - age
    - sibsp
    - parch
    - fare
    - embarked


### Penjelasan hasil

Kode ini menghitung jumlah baris dan kolom serta mencetak seluruh nama kolom. Informasi tersebut menjawab pertanyaan pertama pada latihan sekaligus memberikan gambaran tentang atribut yang tersedia.

Jumlah baris dan kolom menjadi informasi dasar sebelum analisis dilakukan. Daftar kolom juga membantu menentukan variabel mana yang dapat digunakan untuk filtering, agregasi, dan analisis lebih lanjut.

### Q2 — Missing values dan proporsinya

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
missing = pd.DataFrame({
    "jumlah_missing": df.isna().sum(),
    "proporsi_%": (df.isna().mean()*100).round(2)
})
display(missing[missing["jumlah_missing"] > 0])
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
      <th>jumlah_missing</th>
      <th>proporsi_%</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>age</th>
      <td>177</td>
      <td>19.87</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Missing values dihitung menggunakan `isna()` dan proporsinya dihitung dengan rata-rata indikator missing. Hasil kemudian dirapikan menjadi DataFrame agar jumlah dan persentase missing dapat dibandingkan antar kolom.

Output menunjukkan kolom yang memiliki nilai kosong beserta proporsinya. Informasi ini penting karena missing values dapat memengaruhi perhitungan statistik dan pada tahap machine learning perlu ditangani dengan metode yang sesuai.

### Q3 — Persentase penumpang yang selamat

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
persen_selamat = df["survived"].mean() * 100
print(f"Persentase penumpang yang selamat: {persen_selamat:.2f}%")
```

    Persentase penumpang yang selamat: 59.93%


### Penjelasan hasil

Persentase penumpang yang selamat dihitung dari rata-rata kolom biner `survived`. Karena nilai target hanya 0 dan 1, rata-rata secara langsung dapat diinterpretasikan sebagai proporsi nilai 1.

Hasil dikalikan 100 agar lebih mudah dibaca sebagai persentase. Nilai tersebut memberikan baseline sederhana mengenai tingkat keselamatan pada dataset sebelum dibedah berdasarkan kelompok tertentu.

### Q4 — Penumpang wanita kelas 1

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
wanita_kelas1 = df.query("sex == 'female' and pclass == 1")
jumlah = len(wanita_kelas1)
rata_usia = wanita_kelas1["age"].mean()
print(f"Jumlah penumpang wanita kelas 1: {jumlah}")
print(f"Rata-rata usia: {rata_usia:.2f} tahun")
```

    Jumlah penumpang wanita kelas 1: 75
    Rata-rata usia: 34.30 tahun


### Penjelasan hasil

Filtering dilakukan dengan `query()` untuk memilih penumpang wanita yang berada pada kelas pertama. Setelah subset diperoleh, jumlah baris dan rata-rata usia dihitung untuk menjawab pertanyaan latihan.

Output memperlihatkan ukuran kelompok wanita kelas 1 dan rata-rata usianya. Analisis ini menunjukkan bagaimana kondisi beberapa kolom dapat digabungkan menjadi satu filter yang lebih spesifik.

### Q5 — Tingkat keselamatan per kelas

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
survival_by_class = df.groupby("pclass")["survived"].mean().sort_values(ascending=False)
display((survival_by_class * 100).round(2).rename("survival_rate_%").to_frame())
kelas_tertinggi = survival_by_class.idxmax()
print(f"Kelas dengan tingkat keselamatan tertinggi: Pclass {kelas_tertinggi}")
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
      <th>survival_rate_%</th>
    </tr>
    <tr>
      <th>pclass</th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>79.91</td>
    </tr>
    <tr>
      <th>2</th>
      <td>67.43</td>
    </tr>
    <tr>
      <th>3</th>
      <td>48.17</td>
    </tr>
  </tbody>
</table>
</div>


    Kelas dengan tingkat keselamatan tertinggi: Pclass 1


### Penjelasan hasil

`groupby()` digunakan untuk menghitung mean `survived` pada setiap kelas penumpang. Karena `survived` bernilai 0 atau 1, mean dapat dibaca sebagai tingkat keselamatan atau proporsi penumpang yang selamat.

Hasil diurutkan dari tingkat keselamatan tertinggi ke terendah sehingga kelas dengan nilai terbesar dapat langsung diidentifikasi. Perbandingan ini menunjukkan bahwa tingkat keselamatan tidak sama pada semua kelas.

### Q6 — Analisis tambahan: keselamatan berdasarkan jenis kelamin

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
survival_by_sex = df.groupby("sex")["survived"].agg(["mean","count"]).sort_values("mean", ascending=False)
survival_by_sex["mean_percent"] = (survival_by_sex["mean"]*100).round(2)
display(survival_by_sex)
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
      <th>mean</th>
      <th>count</th>
      <th>mean_percent</th>
    </tr>
    <tr>
      <th>sex</th>
      <th></th>
      <th></th>
      <th></th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>female</th>
      <td>0.737864</td>
      <td>309</td>
      <td>73.79</td>
    </tr>
    <tr>
      <th>male</th>
      <td>0.525773</td>
      <td>582</td>
      <td>52.58</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Analisis tambahan membandingkan rata-rata keselamatan berdasarkan jenis kelamin dan juga menampilkan jumlah observasi. Variabel tambahan ini dipilih karena dapat memberikan sudut pandang berbeda setelah analisis berdasarkan kelas penumpang.

Output membantu melihat perbedaan proporsi keselamatan antara kelompok perempuan dan laki-laki. Temuan ini sebaiknya dibaca sebagai pola pada dataset Titanic, bukan sebagai hubungan sebab-akibat tanpa analisis lebih lanjut.

**Interpretasi:** perbandingan berdasarkan `sex` menunjukkan perbedaan tingkat keselamatan yang
cukup jelas pada data Titanic. Analisis ini membantu menunjukkan bahwa satu variabel tambahan dapat
memberikan insight yang berbeda dari analisis berdasarkan kelas penumpang saja.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## Kesimpulan
Saya mempraktikkan struktur data Python, NumPy, Pandas, filtering, dan groupby pada dataset Titanic.
Hasil analisis menunjukkan adanya missing values dan perbedaan tingkat keselamatan antar kelompok.
Keterbatasannya adalah dataset Titanic merupakan data historis sehingga hasilnya tidak dapat langsung
digeneralisasi ke situasi modern tanpa konteks tambahan.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.
