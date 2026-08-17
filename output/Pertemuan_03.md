# Pertemuan 3 — Data Cleaning

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Data Cleaning** sebagai bagian dari rangkaian praktikum Data Science. Topik dan alur praktik disusun mengikuti modul pembelajaran Pertemuan 3, kemudian diterapkan dengan Python dan library yang relevan.

Tujuan notebook ini adalah mendokumentasikan proses belajar secara runtut, mulai dari persiapan data atau konsep yang diperlukan, proses analisis/pemodelan, sampai interpretasi hasil. Setiap bagian kode diberikan penjelasan agar notebook tidak hanya berisi program, tetapi juga menunjukkan pemahaman terhadap langkah yang dilakukan.


## Tujuan
Melakukan data cleaning: mendeteksi missing values, duplikat, inkonsistensi string, outlier IQR,
imputasi, serta menguji akses data JSON/API sesuai materi Pertemuan 3.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
import json
import numpy as np
import pandas as pd

# Jika housing_dirty.csv tersedia, gunakan file tersebut.
# Jika belum tersedia, buat dataset latihan dengan masalah yang sama seperti modul.
path = "housing_dirty.csv"

try:
    df = pd.read_csv(path)
    print("Menggunakan housing_dirty.csv")
except FileNotFoundError:
    rng = np.random.default_rng(42)
    n = 130
    df = pd.DataFrame({
        "id": np.arange(1, n+1),
        "luas_m2": rng.normal(90, 25, n).round(1),
        "harga_juta": rng.normal(850, 220, n).round(1),
        "kota": rng.choice(["jakarta","Jakarta"," JAKARTA ","bandung","Bandung","surabaya"], n),
        "kamar": rng.integers(1, 6, n).astype(float),
        "tahun_bangun": rng.integers(1970, 2023, n),
        "kondisi": rng.choice(["Baik","baik","BAIK","cukup"], n)
    })
    # Sengaja membuat masalah kualitas data.
    df.loc[[3, 20, 50], "luas_m2"] = np.nan
    df.loc[[8, 30, 80], "harga_juta"] = np.nan
    df.loc[[12, 45], "kamar"] = np.nan
    df.loc[5, "harga_juta"] = 9000
    df.loc[7, "tahun_bangun"] = 1940
    df = pd.concat([df, df.iloc[[10, 20]]], ignore_index=True)
    print("housing_dirty.csv tidak ditemukan; menggunakan data latihan sintetis.")

print("Shape awal:", df.shape)
display(df.head())
print("\nMissing values:")
display(df.isna().sum().to_frame("jumlah_missing"))
```

    housing_dirty.csv tidak ditemukan; menggunakan data latihan sintetis.
    Shape awal: (132, 7)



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
      <th>id</th>
      <th>luas_m2</th>
      <th>harga_juta</th>
      <th>kota</th>
      <th>kamar</th>
      <th>tahun_bangun</th>
      <th>kondisi</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>97.6</td>
      <td>764.2</td>
      <td>bandung</td>
      <td>5.0</td>
      <td>1986</td>
      <td>baik</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>64.0</td>
      <td>547.1</td>
      <td>jakarta</td>
      <td>1.0</td>
      <td>1993</td>
      <td>BAIK</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>108.8</td>
      <td>989.7</td>
      <td>Bandung</td>
      <td>5.0</td>
      <td>1970</td>
      <td>BAIK</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4</td>
      <td>NaN</td>
      <td>801.1</td>
      <td>jakarta</td>
      <td>4.0</td>
      <td>1986</td>
      <td>BAIK</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5</td>
      <td>41.2</td>
      <td>526.4</td>
      <td>Jakarta</td>
      <td>4.0</td>
      <td>1997</td>
      <td>baik</td>
    </tr>
  </tbody>
</table>
</div>


    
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
      <th>jumlah_missing</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>id</th>
      <td>0</td>
    </tr>
    <tr>
      <th>luas_m2</th>
      <td>4</td>
    </tr>
    <tr>
      <th>harga_juta</th>
      <td>3</td>
    </tr>
    <tr>
      <th>kota</th>
      <td>0</td>
    </tr>
    <tr>
      <th>kamar</th>
      <td>2</td>
    </tr>
    <tr>
      <th>tahun_bangun</th>
      <td>0</td>
    </tr>
    <tr>
      <th>kondisi</th>
      <td>0</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Library JSON, NumPy, dan Pandas disiapkan untuk proses cleaning dan pengolahan data. Dataset `housing_dirty.csv` akan digunakan jika tersedia; jika tidak, notebook membuat data latihan sintetis yang sengaja mengandung missing values, variasi string, duplikat, dan nilai ekstrem.

Pemeriksaan awal menampilkan ukuran dataset, contoh baris, dan jumlah missing values. Tahap ini penting karena data cleaning sebaiknya dimulai dengan diagnosis kualitas data sebelum menentukan tindakan perbaikan.

## 1. Hapus duplikat dan normalisasi string

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
duplikat_awal = df.duplicated().sum()
print("Jumlah duplikat awal:", duplikat_awal)

df = df.drop_duplicates().copy()

df["kota"] = df["kota"].astype("string").str.strip().str.title()
df["kondisi"] = df["kondisi"].astype("string").str.strip().str.lower()

print("Duplikat setelah dibersihkan:", df.duplicated().sum())
```

    Jumlah duplikat awal: 2
    Duplikat setelah dibersihkan: 0


### Penjelasan hasil

Duplikat dihitung lalu dihapus menggunakan `drop_duplicates()`. Kolom kategorikal juga dinormalisasi dengan menghapus spasi dan menyamakan bentuk huruf sehingga variasi seperti `Jakarta`, `jakarta`, dan ` JAKARTA ` diperlakukan sebagai kategori yang sama.

Validasi jumlah duplikat setelah proses menunjukkan apakah pembersihan berhasil. Normalisasi string juga membuat analisis kelompok menjadi lebih konsisten karena satu kategori tidak terpecah hanya akibat perbedaan format penulisan.

## 2. Imputasi missing values
Sesuai modul, median digunakan untuk numerik dan modus untuk kategorik.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
df["luas_m2"] = df["luas_m2"].fillna(df["luas_m2"].median())
df["harga_juta"] = df["harga_juta"].fillna(df["harga_juta"].median())
df["kamar"] = df["kamar"].fillna(df["kamar"].mode()[0])

print("Total missing setelah imputasi:", int(df.isna().sum().sum()))
```

    Total missing setelah imputasi: 0


### Penjelasan hasil

Missing values pada kolom numerik diisi menggunakan median, sedangkan kolom kategorikal `kamar` menggunakan modus. Median dipilih untuk data numerik karena lebih tahan terhadap pengaruh nilai ekstrem dibandingkan mean.

Setelah imputasi, jumlah missing dihitung kembali. Jika nilainya nol, berarti seluruh nilai kosong yang ditargetkan telah ditangani, meskipun kualitas data tetap perlu diperiksa dengan aturan domain lainnya.

## 3. Deteksi dan penanganan outlier dengan IQR

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
def iqr_bounds(series):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - 1.5*iqr, q3 + 1.5*iqr

outlier_summary = {}
for col in ["harga_juta", "luas_m2", "tahun_bangun"]:
    lower, upper = iqr_bounds(df[col])
    mask = (df[col] < lower) | (df[col] > upper)
    outlier_summary[col] = {
        "lower": round(lower, 2),
        "upper": round(upper, 2),
        "jumlah_outlier": int(mask.sum())
    }
    df[col] = df[col].clip(lower=lower, upper=upper)

display(pd.DataFrame(outlier_summary).T)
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
      <th>lower</th>
      <th>upper</th>
      <th>jumlah_outlier</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>harga_juta</th>
      <td>256.52</td>
      <td>1358.53</td>
      <td>4.0</td>
    </tr>
    <tr>
      <th>luas_m2</th>
      <td>32.16</td>
      <td>144.46</td>
      <td>0.0</td>
    </tr>
    <tr>
      <th>tahun_bangun</th>
      <td>1930.62</td>
      <td>2057.62</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Fungsi `iqr_bounds()` menghitung batas bawah dan batas atas berdasarkan Q1, Q3, dan IQR. Nilai di luar batas tersebut dihitung sebagai outlier potensial, lalu dilakukan clipping agar nilai ekstrem tidak menghapus baris data secara langsung.

Ringkasan menampilkan batas IQR dan jumlah outlier pada setiap variabel. Clipping mempertahankan jumlah observasi, tetapi mengubah nilai ekstrem ke batas yang diperbolehkan sehingga keputusan ini perlu disesuaikan dengan konteks data nyata.

## 4. Validasi akhir dan ekspor

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
print("Total missing:", int(df.isna().sum().sum()))
print("Total duplikat:", int(df.duplicated().sum()))
print("Shape akhir:", df.shape)

df.to_csv("housing_clean.csv", index=False)
print("File housing_clean.csv berhasil dibuat.")
```

    Total missing: 0
    Total duplikat: 0
    Shape akhir: (130, 7)
    File housing_clean.csv berhasil dibuat.


### Penjelasan hasil

Validasi akhir memeriksa kembali jumlah missing, duplikat, dan ukuran dataset. Dataset yang telah dibersihkan kemudian diekspor menjadi `housing_clean.csv` sehingga hasil preprocessing dapat digunakan pada tahap berikutnya.

Validasi merupakan langkah penting karena cleaning tidak cukup hanya menjalankan transformasi. Dengan memeriksa kondisi akhir, kita dapat memastikan masalah utama yang ditargetkan sudah ditangani sebelum data digunakan untuk analisis atau pemodelan.

## 5. Contoh ekstraksi JSON
Modul juga membahas JSON dan REST API. Bagian berikut menggunakan data JSON lokal sederhana
agar notebook tetap dapat dijalankan tanpa bergantung pada koneksi internet.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
produk_json = [
    {"id": 1, "nama": "Laptop", "spek": {"ram": 16, "storage": 512}},
    {"id": 2, "nama": "Tablet", "spek": {"ram": 8, "storage": 256}},
    {"id": 3, "nama": "Smartphone", "spek": {"ram": 12, "storage": 256}}
]

with open("produk.json", "w", encoding="utf-8") as f:
    json.dump(produk_json, f, ensure_ascii=False, indent=2)

with open("produk.json", encoding="utf-8") as f:
    data = json.load(f)

produk_df = pd.json_normalize(data, sep="_")
display(produk_df)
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
      <th>id</th>
      <th>nama</th>
      <th>spek_ram</th>
      <th>spek_storage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1</td>
      <td>Laptop</td>
      <td>16</td>
      <td>512</td>
    </tr>
    <tr>
      <th>1</th>
      <td>2</td>
      <td>Tablet</td>
      <td>8</td>
      <td>256</td>
    </tr>
    <tr>
      <th>2</th>
      <td>3</td>
      <td>Smartphone</td>
      <td>12</td>
      <td>256</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Data JSON lokal dibuat, disimpan, lalu dibaca kembali menggunakan `json.load()`. Setelah itu `pd.json_normalize()` digunakan untuk mengubah struktur bersarang pada bagian `spek` menjadi kolom tabel yang lebih mudah dianalisis.

Output menunjukkan bentuk tabel hasil normalisasi JSON. Contoh ini memperlihatkan bahwa data dari sumber non-tabular tetap dapat diubah menjadi struktur DataFrame yang sesuai untuk analisis Python.

## Kesimpulan
Data cleaning berhasil mengurangi masalah kualitas data melalui penghapusan duplikat, normalisasi string,
imputasi missing values, dan pembatasan outlier menggunakan IQR Fence. Setelah proses, data tidak memiliki
missing values maupun duplikat. Keterbatasannya adalah penanganan outlier dengan clipping dapat mengubah
nilai ekstrem, sehingga pada kasus nyata keputusan tersebut perlu mempertimbangkan konteks domain.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.
