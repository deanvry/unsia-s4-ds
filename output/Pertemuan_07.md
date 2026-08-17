# Pertemuan 7 — Pengantar ML: Regresi Linier

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Pengantar ML: Regresi Linier** sebagai bagian dari rangkaian praktikum Data Science. Topik dan alur praktik disusun mengikuti modul pembelajaran Pertemuan 7, kemudian diterapkan dengan Python dan library yang relevan.

Tujuan notebook ini adalah mendokumentasikan proses belajar secara runtut, mulai dari persiapan data atau konsep yang diperlukan, proses analisis/pemodelan, sampai interpretasi hasil. Setiap bagian kode diberikan penjelasan agar notebook tidak hanya berisi program, tetapi juga menunjukkan pemahaman terhadap langkah yang dilakukan.


## Tujuan
Membangun pipeline prediksi gaji end-to-end sesuai hands-on Pertemuan 7: membuat dataset sintetis,
EDA, preprocessing, train-test split, StandardScaler, Linear Regression, evaluasi MAE/RMSE/R²,
serta visualisasi Actual vs Predicted dan Residual Plot.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

np.random.seed(42)
n = 250

pengalaman = np.random.uniform(0, 20, n)
edu = np.random.choice([0,1,2], n, p=[0.25,0.35,0.40])
kota = np.random.choice(["Jakarta","Surabaya","Bandung"], n, p=[0.45,0.3,0.25])

bonus_kota = np.select(
    [kota=="Jakarta", kota=="Surabaya", kota=="Bandung"],
    [3.0, 1.5, 0.5],
    default=0
)
noise = np.random.normal(0, 1.8, n)

gaji = (
    4.0
    + 1.8 * pengalaman
    + 2.5 * edu
    + bonus_kota
    + noise
)

df = pd.DataFrame({
    "pengalaman": pengalaman.round(2),
    "edu": edu,
    "kota": kota,
    "gaji": gaji.round(2)
})

print("Shape:", df.shape)
display(df.head())
display(df.describe().round(2))
```

    Shape: (250, 4)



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
      <th>pengalaman</th>
      <th>edu</th>
      <th>kota</th>
      <th>gaji</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>7.49</td>
      <td>1</td>
      <td>Surabaya</td>
      <td>18.82</td>
    </tr>
    <tr>
      <th>1</th>
      <td>19.01</td>
      <td>1</td>
      <td>Surabaya</td>
      <td>44.28</td>
    </tr>
    <tr>
      <th>2</th>
      <td>14.64</td>
      <td>2</td>
      <td>Jakarta</td>
      <td>38.96</td>
    </tr>
    <tr>
      <th>3</th>
      <td>11.97</td>
      <td>1</td>
      <td>Bandung</td>
      <td>27.80</td>
    </tr>
    <tr>
      <th>4</th>
      <td>3.12</td>
      <td>0</td>
      <td>Surabaya</td>
      <td>12.26</td>
    </tr>
  </tbody>
</table>
</div>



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
      <th>pengalaman</th>
      <th>edu</th>
      <th>gaji</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>250.00</td>
      <td>250.00</td>
      <td>250.00</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>9.81</td>
      <td>1.18</td>
      <td>26.65</td>
    </tr>
    <tr>
      <th>std</th>
      <td>5.95</td>
      <td>0.79</td>
      <td>10.97</td>
    </tr>
    <tr>
      <th>min</th>
      <td>0.10</td>
      <td>0.00</td>
      <td>2.33</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>4.62</td>
      <td>1.00</td>
      <td>17.72</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>10.05</td>
      <td>1.00</td>
      <td>26.42</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>15.06</td>
      <td>2.00</td>
      <td>35.84</td>
    </tr>
    <tr>
      <th>max</th>
      <td>19.74</td>
      <td>2.00</td>
      <td>48.26</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Dataset sintetis dibuat dengan fitur pengalaman, pendidikan, kota, dan target gaji. Rumus pembangkitan target sengaja memberikan kontribusi dari beberapa fitur ditambah noise agar kasusnya menyerupai masalah regresi yang sederhana namun tetap realistis untuk latihan.

Statistik deskriptif dan beberapa baris awal digunakan untuk memahami skala data. Scatter plot pengalaman dan gaji memberikan pemeriksaan visual awal terhadap hubungan yang akan dipelajari model.

## 1. EDA singkat

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
print("Rata-rata gaji:", round(df["gaji"].mean(),2), "juta rupiah")
print("Korelasi pengalaman-gaji:", round(df["pengalaman"].corr(df["gaji"]),3))

fig, ax = plt.subplots(figsize=(8,4))
ax.scatter(df["pengalaman"], df["gaji"], alpha=0.6)
ax.set_title("Pengalaman Kerja vs Gaji")
ax.set_xlabel("Pengalaman (tahun)")
ax.set_ylabel("Gaji (juta rupiah)")
plt.tight_layout()
plt.show()
```

    Rata-rata gaji: 26.65 juta rupiah
    Korelasi pengalaman-gaji: 0.965



    
![png](Pertemuan_07_files/Pertemuan_07_5_1.png)
    


### Penjelasan hasil

Scatter plot digunakan untuk melihat hubungan pengalaman kerja dengan gaji, sedangkan korelasi Pearson memberikan ukuran numerik hubungan linear. EDA singkat dilakukan sebelum preprocessing agar karakteristik data dipahami terlebih dahulu.

Hubungan positif antara pengalaman dan gaji diharapkan terlihat karena pengalaman merupakan salah satu komponen pembentuk target sintetis. Korelasi tetap hanya menggambarkan hubungan statistik dan bukan bukti sebab-akibat.

## 2. Encoding dan pemisahan target

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
X = pd.get_dummies(
    df.drop(columns="gaji"),
    columns=["kota"],
    drop_first=True,
    dtype=int
)
y = df["gaji"]

print("Fitur setelah encoding:")
print(X.columns.tolist())
```

    Fitur setelah encoding:
    ['pengalaman', 'edu', 'kota_Jakarta', 'kota_Surabaya']


### Penjelasan hasil

One-Hot Encoding digunakan untuk variabel `kota`, sedangkan `gaji` dipisahkan sebagai target. Dengan mengubah kategori menjadi kolom numerik, seluruh fitur dapat diterima oleh model regresi linear.

Daftar nama fitur setelah encoding memperlihatkan bentuk akhir matriks prediktor. `drop_first=True` membuat satu kategori menjadi referensi sehingga tidak terjadi redundansi penuh antar dummy.

## 3. Train-Test Split lalu StandardScaler

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

print("Ukuran train:", X_train.shape)
print("Ukuran test :", X_test.shape)
```

    Ukuran train: (200, 4)
    Ukuran test : (50, 4)


### Penjelasan hasil

Data dibagi menjadi train dan test sebelum scaling. StandardScaler kemudian di-fit hanya pada train dan diterapkan pada train serta test.

Urutan ini merupakan bagian penting dari pipeline yang benar. Jika scaler di-fit menggunakan seluruh dataset sebelum split, informasi dari test set dapat bocor ke proses training dan membuat evaluasi terlalu optimistis.

## 4. Linear Regression

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
model = LinearRegression()
model.fit(X_train_s, y_train)

coef_df = pd.DataFrame({
    "Fitur": X.columns,
    "Koefisien": model.coef_
}).sort_values("Koefisien", ascending=False)

print(f"Intercept (β0): {model.intercept_:.3f}")
display(coef_df.round(3))
```

    Intercept (β0): 26.456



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
      <th>Fitur</th>
      <th>Koefisien</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>pengalaman</td>
      <td>10.721</td>
    </tr>
    <tr>
      <th>1</th>
      <td>edu</td>
      <td>1.958</td>
    </tr>
    <tr>
      <th>2</th>
      <td>kota_Jakarta</td>
      <td>1.203</td>
    </tr>
    <tr>
      <th>3</th>
      <td>kota_Surabaya</td>
      <td>0.270</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Linear Regression dilatih menggunakan data training yang sudah distandarisasi. Koefisien model ditampilkan untuk melihat arah dan besarnya kontribusi relatif setiap fitur pada skala hasil standardisasi.

Intercept merupakan nilai dasar model ketika fitur berada pada titik pusat skala, sedangkan koefisien menunjukkan perubahan prediksi ketika fitur berubah satu satuan standar dengan fitur lain dianggap tetap. Interpretasi koefisien tetap perlu mempertimbangkan proses encoding dan scaling.

Koefisien positif menunjukkan bahwa kenaikan fitur tersebut berkaitan dengan kenaikan prediksi gaji
ketika fitur lain dianggap tetap. Karena fitur numerik telah distandarisasi, besar koefisien dibaca pada
skala fitur yang sudah distandarkan.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## 5. Evaluasi MAE, RMSE, dan R²

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
y_pred = model.predict(X_test_s)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("=== Metrik Evaluasi ===")
print(f"MAE  = {mae:.3f} juta rupiah")
print(f"RMSE = {rmse:.3f} juta rupiah")
print(f"R²   = {r2:.4f} ({r2*100:.1f}% variasi dijelaskan)")
print(f"Selisih RMSE-MAE = {rmse-mae:.3f}")
```

    === Metrik Evaluasi ===
    MAE  = 1.451 juta rupiah
    RMSE = 1.866 juta rupiah
    R²   = 0.9690 (96.9% variasi dijelaskan)
    Selisih RMSE-MAE = 0.415


### Penjelasan hasil

Prediksi test dibandingkan dengan nilai aktual menggunakan MAE, RMSE, dan R². MAE menunjukkan rata-rata kesalahan absolut, RMSE memberikan penalti lebih besar pada kesalahan besar, sedangkan R² menunjukkan proporsi variasi target yang dapat dijelaskan model.

Ketiga metrik sebaiknya dibaca bersama karena masing-masing memberikan informasi berbeda. Selisih RMSE dan MAE juga dapat menjadi indikasi bahwa terdapat beberapa kesalahan yang relatif besar dibanding kesalahan tipikal.

**Interpretasi:** MAE menyatakan rata-rata besar kesalahan prediksi dalam satuan juta rupiah.
RMSE memberikan penalti lebih besar pada kesalahan ekstrem. R² menunjukkan proporsi variasi target yang
dapat dijelaskan model; semakin dekat ke 1, semakin baik kemampuan model menjelaskan variasi data.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## 6. Actual vs Predicted dan Residual Plot

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
residuals = y_test - y_pred

fig, axes = plt.subplots(1,2, figsize=(14,5))

axes[0].scatter(y_test, y_pred, alpha=0.6)
lims = [
    min(y_test.min(), y_pred.min()),
    max(y_test.max(), y_pred.max())
]
axes[0].plot(lims, lims, linestyle="--")
axes[0].set_xlabel("Gaji Aktual (juta Rp)")
axes[0].set_ylabel("Gaji Prediksi (juta Rp)")
axes[0].set_title(f"Actual vs Predicted — R²={r2:.3f}")

axes[1].scatter(y_pred, residuals, alpha=0.6)
axes[1].axhline(0, linestyle="--")
axes[1].set_xlabel("Gaji Prediksi (juta Rp)")
axes[1].set_ylabel("Residual = y - ŷ (juta Rp)")
axes[1].set_title("Residual Plot")

plt.suptitle("Evaluasi Model Regresi Linear — Prediksi Gaji")
plt.tight_layout()
plt.savefig("evaluasi_regresi.png", dpi=150, bbox_inches="tight")
plt.show()
```


    
![png](Pertemuan_07_files/Pertemuan_07_22_0.png)
    


### Penjelasan hasil

Actual vs Predicted dan Residual Plot digunakan untuk memeriksa performa model secara visual. Plot pertama membandingkan prediksi dengan nilai aktual, sedangkan plot residual memeriksa apakah kesalahan tersebar di sekitar nol tanpa pola yang jelas.

Prediksi yang baik cenderung berada dekat garis diagonal pada Actual vs Predicted. Residual yang tersebar acak di sekitar nol lebih mendukung kecocokan model linear, sedangkan pola sistematis dapat menjadi sinyal bahwa bentuk model atau fitur perlu diperbaiki.

**What?** Titik Actual vs Predicted idealnya mendekati garis diagonal, sedangkan residual idealnya
tersebar acak di sekitar nol. **So what?** Jika residual membentuk pola tertentu, asumsi hubungan linear
dapat bermasalah. **Now what?** Jika diperlukan akurasi lebih tinggi, analisis dapat dilanjutkan dengan
fitur tambahan atau model regresi lain seperti Ridge/Lasso.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## Kesimpulan
Pipeline berhasil membangun model Multiple Linear Regression untuk memprediksi gaji berdasarkan
pengalaman, pendidikan, dan kota. Evaluasi menggunakan MAE, RMSE, dan R² memberikan tiga sudut pandang
berbeda terhadap performa model. Visualisasi Actual vs Predicted dan Residual Plot digunakan untuk
memeriksa kualitas prediksi. Keterbatasannya adalah dataset bersifat sintetis sehingga performa belum
mewakili data gaji dunia nyata.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.
