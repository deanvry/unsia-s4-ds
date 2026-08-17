# Pertemuan 4 — Statistika Dasar & Analisis Data

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Statistika Dasar & Analisis Data** sebagai bagian dari rangkaian praktikum Data Science. Topik dan alur praktik disusun mengikuti modul pembelajaran Pertemuan 4, kemudian diterapkan dengan Python dan library yang relevan.

Tujuan notebook ini adalah mendokumentasikan proses belajar secara runtut, mulai dari persiapan data atau konsep yang diperlukan, proses analisis/pemodelan, sampai interpretasi hasil. Setiap bagian kode diberikan penjelasan agar notebook tidak hanya berisi program, tetapi juga menunjukkan pemahaman terhadap langkah yang dilakukan.


## Tujuan
Melakukan eksplorasi statistik pada dataset Iris: statistik deskriptif, distribusi, boxplot/violin plot,
korelasi Pearson dan Spearman, scatter plot, serta heatmap.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.datasets import load_iris
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame.rename(columns={
    "sepal length (cm)": "sepal_length",
    "sepal width (cm)": "sepal_width",
    "petal length (cm)": "petal_length",
    "petal width (cm)": "petal_width",
    "target": "species_id"
})
df["species"] = df["species_id"].map(dict(enumerate(iris.target_names)))
print("Shape:", df.shape)
display(df.head())
display(df.describe().round(3))
```

    Shape: (150, 6)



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
      <th>sepal_length</th>
      <th>sepal_width</th>
      <th>petal_length</th>
      <th>petal_width</th>
      <th>species_id</th>
      <th>species</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>5.1</td>
      <td>3.5</td>
      <td>1.4</td>
      <td>0.2</td>
      <td>0</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>1</th>
      <td>4.9</td>
      <td>3.0</td>
      <td>1.4</td>
      <td>0.2</td>
      <td>0</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>2</th>
      <td>4.7</td>
      <td>3.2</td>
      <td>1.3</td>
      <td>0.2</td>
      <td>0</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>3</th>
      <td>4.6</td>
      <td>3.1</td>
      <td>1.5</td>
      <td>0.2</td>
      <td>0</td>
      <td>setosa</td>
    </tr>
    <tr>
      <th>4</th>
      <td>5.0</td>
      <td>3.6</td>
      <td>1.4</td>
      <td>0.2</td>
      <td>0</td>
      <td>setosa</td>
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
      <th>sepal_length</th>
      <th>sepal_width</th>
      <th>petal_length</th>
      <th>petal_width</th>
      <th>species_id</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>150.000</td>
      <td>150.000</td>
      <td>150.000</td>
      <td>150.000</td>
      <td>150.000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>5.843</td>
      <td>3.057</td>
      <td>3.758</td>
      <td>1.199</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>std</th>
      <td>0.828</td>
      <td>0.436</td>
      <td>1.765</td>
      <td>0.762</td>
      <td>0.819</td>
    </tr>
    <tr>
      <th>min</th>
      <td>4.300</td>
      <td>2.000</td>
      <td>1.000</td>
      <td>0.100</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>5.100</td>
      <td>2.800</td>
      <td>1.600</td>
      <td>0.300</td>
      <td>0.000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>5.800</td>
      <td>3.000</td>
      <td>4.350</td>
      <td>1.300</td>
      <td>1.000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>6.400</td>
      <td>3.300</td>
      <td>5.100</td>
      <td>1.800</td>
      <td>2.000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>7.900</td>
      <td>4.400</td>
      <td>6.900</td>
      <td>2.500</td>
      <td>2.000</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Library numerik, visualisasi, SciPy, dan scikit-learn disiapkan untuk analisis statistik dataset Iris. Dataset Iris diambil dari scikit-learn agar notebook tidak bergantung pada akses internet, kemudian nama kolom dibuat lebih ringkas dan target angka dipetakan ke nama spesies.

Output awal memperlihatkan ukuran dataset, contoh observasi, dan statistik deskriptif. Tahap ini memberikan gambaran umum sebelum analisis distribusi dan hubungan antarvariabel dilakukan.

## Statistik deskriptif lengkap

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
numeric_cols = ["sepal_length","sepal_width","petal_length","petal_width"]
summary = []
for col in numeric_cols:
    s = df[col]
    summary.append({
        "variabel": col,
        "mean": s.mean(),
        "median": s.median(),
        "std": s.std(),
        "variance": s.var(),
        "skewness": s.skew(),
        "kurtosis": s.kurt()
    })
summary_df = pd.DataFrame(summary).round(3)
display(summary_df)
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
      <th>variabel</th>
      <th>mean</th>
      <th>median</th>
      <th>std</th>
      <th>variance</th>
      <th>skewness</th>
      <th>kurtosis</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>sepal_length</td>
      <td>5.843</td>
      <td>5.80</td>
      <td>0.828</td>
      <td>0.686</td>
      <td>0.315</td>
      <td>-0.552</td>
    </tr>
    <tr>
      <th>1</th>
      <td>sepal_width</td>
      <td>3.057</td>
      <td>3.00</td>
      <td>0.436</td>
      <td>0.190</td>
      <td>0.319</td>
      <td>0.228</td>
    </tr>
    <tr>
      <th>2</th>
      <td>petal_length</td>
      <td>3.758</td>
      <td>4.35</td>
      <td>1.765</td>
      <td>3.116</td>
      <td>-0.275</td>
      <td>-1.402</td>
    </tr>
    <tr>
      <th>3</th>
      <td>petal_width</td>
      <td>1.199</td>
      <td>1.30</td>
      <td>0.762</td>
      <td>0.581</td>
      <td>-0.103</td>
      <td>-1.341</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Perulangan menghitung mean, median, standar deviasi, varians, skewness, dan kurtosis untuk setiap fitur numerik. Dengan menyatukan hasil ke dalam satu DataFrame, karakteristik setiap variabel dapat dibandingkan secara sistematis.

Statistik pusat menunjukkan nilai tipikal, sedangkan standar deviasi dan varians menunjukkan penyebaran. Skewness dan kurtosis menambahkan informasi tentang bentuk distribusi sehingga analisis tidak hanya bergantung pada mean dan median.

## Histogram + KDE

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df["sepal_length"], bins=20, density=True, alpha=0.65, edgecolor="white")
x_grid = np.linspace(df["sepal_length"].min(), df["sepal_length"].max(), 200)
kde = stats.gaussian_kde(df["sepal_length"])
ax.plot(x_grid, kde(x_grid), linewidth=2, label="KDE")
ax.axvline(df["sepal_length"].mean(), linestyle="--", label=f"Mean={df['sepal_length'].mean():.2f}")
ax.axvline(df["sepal_length"].median(), linestyle="--", label=f"Median={df['sepal_length'].median():.2f}")
ax.set_title("Distribusi Sepal Length")
ax.set_xlabel("Sepal Length (cm)")
ax.set_ylabel("Frekuensi")
ax.legend()
plt.tight_layout()
plt.show()
```


    
![png](Pertemuan_04_files/Pertemuan_04_8_0.png)
    


### Penjelasan hasil

Histogram dan KDE digunakan untuk melihat bentuk distribusi `sepal_length`. Garis vertikal mean dan median ditambahkan sebagai bantuan visual untuk membandingkan ukuran pemusatan.

Jika mean dan median berdekatan, distribusi cenderung tidak terlalu miring. Histogram memberikan frekuensi per interval, sedangkan KDE memberikan gambaran distribusi yang lebih halus.

**Interpretasi:** mean dan median `sepal_length` relatif berdekatan, sehingga distribusinya tidak
menunjukkan kemiringan yang ekstrem. Histogram dan KDE membantu melihat bentuk distribusi secara visual.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## Boxplot dan Violin Plot per Spesies

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fig, axes = plt.subplots(1,2, figsize=(12,5))
sns.boxplot(data=df, x="species", y="petal_length", ax=axes[0])
axes[0].set_title("Boxplot Petal Length per Spesies")
sns.violinplot(data=df, x="species", y="petal_length", inner="box", ax=axes[1])
axes[1].set_title("Violin Plot Petal Length per Spesies")
plt.tight_layout()
plt.show()

print(df.groupby("species")["petal_length"].agg(["min","median","max"]).round(2))
```


    
![png](Pertemuan_04_files/Pertemuan_04_12_0.png)
    


                min  median  max
    species                     
    setosa      1.0    1.50  1.9
    versicolor  3.0    4.35  5.1
    virginica   4.5    5.55  6.9


### Penjelasan hasil

Boxplot dan violin plot membandingkan `petal_length` antarspesies. Boxplot menekankan ringkasan kuartil dan outlier, sedangkan violin plot juga menunjukkan bentuk densitas distribusi.

Tabel ringkasan per spesies membantu melengkapi pembacaan grafik dengan angka. Perbedaan median dan rentang antarspesies dapat menjadi indikasi bahwa fitur petal memiliki kemampuan membedakan kelompok yang cukup baik.

## Korelasi Pearson dan Spearman

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
pearson = df[numeric_cols].corr(method="pearson")
spearman = df[numeric_cols].corr(method="spearman")
print("Korelasi Pearson:")
display(pearson.round(3))
print("Korelasi Spearman:")
display(spearman.round(3))
```

    Korelasi Pearson:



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
      <th>sepal_length</th>
      <th>sepal_width</th>
      <th>petal_length</th>
      <th>petal_width</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sepal_length</th>
      <td>1.000</td>
      <td>-0.118</td>
      <td>0.872</td>
      <td>0.818</td>
    </tr>
    <tr>
      <th>sepal_width</th>
      <td>-0.118</td>
      <td>1.000</td>
      <td>-0.428</td>
      <td>-0.366</td>
    </tr>
    <tr>
      <th>petal_length</th>
      <td>0.872</td>
      <td>-0.428</td>
      <td>1.000</td>
      <td>0.963</td>
    </tr>
    <tr>
      <th>petal_width</th>
      <td>0.818</td>
      <td>-0.366</td>
      <td>0.963</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>
</div>


    Korelasi Spearman:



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
      <th>sepal_length</th>
      <th>sepal_width</th>
      <th>petal_length</th>
      <th>petal_width</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>sepal_length</th>
      <td>1.000</td>
      <td>-0.167</td>
      <td>0.882</td>
      <td>0.834</td>
    </tr>
    <tr>
      <th>sepal_width</th>
      <td>-0.167</td>
      <td>1.000</td>
      <td>-0.310</td>
      <td>-0.289</td>
    </tr>
    <tr>
      <th>petal_length</th>
      <td>0.882</td>
      <td>-0.310</td>
      <td>1.000</td>
      <td>0.938</td>
    </tr>
    <tr>
      <th>petal_width</th>
      <td>0.834</td>
      <td>-0.289</td>
      <td>0.938</td>
      <td>1.000</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Matriks korelasi Pearson dan Spearman dihitung untuk seluruh fitur numerik. Pearson digunakan untuk hubungan linear berdasarkan nilai asli, sedangkan Spearman menggunakan peringkat sehingga lebih cocok sebagai pembanding ketika distribusi atau outlier menjadi perhatian.

Perbandingan kedua matriks membantu melihat apakah pola hubungan konsisten pada dua metode. Nilai korelasi yang tinggi menunjukkan hubungan yang kuat, tetapi tidak dapat digunakan sendiri untuk menyimpulkan sebab-akibat.

## Scatter Plot dan Heatmap

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fig, axes = plt.subplots(1,2, figsize=(13,5))
sns.scatterplot(data=df, x="sepal_length", y="petal_length", hue="species", ax=axes[0])
axes[0].set_title("Sepal Length vs Petal Length")

sns.heatmap(pearson, annot=True, fmt=".2f", cmap="vlag", center=0, ax=axes[1])
axes[1].set_title("Heatmap Korelasi Pearson")
plt.tight_layout()
plt.show()
```


    
![png](Pertemuan_04_files/Pertemuan_04_18_0.png)
    


### Penjelasan hasil

Scatter plot memperlihatkan hubungan `sepal_length` dan `petal_length`, sedangkan heatmap merangkum korelasi antarfitur. Warna dan anotasi pada heatmap membantu mengenali pasangan variabel yang memiliki hubungan relatif kuat.

Visualisasi memperlihatkan hubungan antarfitur secara lebih intuitif daripada tabel korelasi saja. Scatter plot juga memungkinkan pemeriksaan pola, pengelompokan berdasarkan spesies, dan kemungkinan titik yang menyimpang.

## Kesimpulan
Eksplorasi statistik menunjukkan bahwa fitur petal memiliki hubungan yang kuat dengan beberapa fitur
sepal, terutama `petal_length` dan `petal_width`. Boxplot dan violin plot juga memperlihatkan bahwa
distribusi fitur berbeda antarspesies. Keterbatasannya, korelasi menunjukkan hubungan statistik dan
tidak otomatis membuktikan hubungan sebab-akibat.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.
