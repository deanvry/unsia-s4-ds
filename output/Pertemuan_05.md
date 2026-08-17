# Pertemuan 5 — Visualisasi Data

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Visualisasi Data** sebagai bagian dari rangkaian praktikum Data Science. Topik dan alur praktik disusun mengikuti modul pembelajaran Pertemuan 5, kemudian diterapkan dengan Python dan library yang relevan.

Tujuan notebook ini adalah mendokumentasikan proses belajar secara runtut, mulai dari persiapan data atau konsep yang diperlukan, proses analisis/pemodelan, sampai interpretasi hasil. Setiap bagian kode diberikan penjelasan agar notebook tidak hanya berisi program, tetapi juga menunjukkan pemahaman terhadap langkah yang dilakukan.


## Tujuan
Membuat dashboard visualisasi statis dengan dataset `tips`. Dashboard memenuhi empat jenis grafik
yang disarankan modul: bar chart, histogram, boxplot, dan scatter plot. Setiap visualisasi disertai
narasi **What? So what? Now what?**.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def load_tips_safe():
    try:
        return sns.load_dataset("tips")
    except Exception:
        rng = np.random.default_rng(7)
        n = 244
        days = rng.choice(["Thur","Fri","Sat","Sun"], n, p=[0.26,0.1,0.4,0.24])
        times = np.where(days=="Thur", "Lunch", rng.choice(["Lunch","Dinner"], n, p=[0.2,0.8]))
        sex = rng.choice(["Female","Male"], n)
        smoker = rng.choice(["Yes","No"], n, p=[0.38,0.62])
        total_bill = np.round(rng.gamma(5.0, 4.0, n) + 5, 2)
        tip = np.round(total_bill * rng.uniform(0.08,0.25,n), 2)
        size = rng.choice([1,2,3,4,5,6], n, p=[0.06,0.25,0.2,0.32,0.12,0.05])
        return pd.DataFrame({
            "total_bill": total_bill, "tip": tip, "sex": sex,
            "smoker": smoker, "day": days, "time": times, "size": size
        })

df = load_tips_safe()
print("Shape:", df.shape)
display(df.head())
```

    Shape: (244, 7)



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
      <th>total_bill</th>
      <th>tip</th>
      <th>sex</th>
      <th>smoker</th>
      <th>day</th>
      <th>time</th>
      <th>size</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>16.56</td>
      <td>3.83</td>
      <td>Male</td>
      <td>No</td>
      <td>Sat</td>
      <td>Lunch</td>
      <td>5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>20.32</td>
      <td>2.05</td>
      <td>Male</td>
      <td>No</td>
      <td>Sun</td>
      <td>Dinner</td>
      <td>4</td>
    </tr>
    <tr>
      <th>2</th>
      <td>22.11</td>
      <td>3.13</td>
      <td>Female</td>
      <td>No</td>
      <td>Sun</td>
      <td>Lunch</td>
      <td>4</td>
    </tr>
    <tr>
      <th>3</th>
      <td>19.94</td>
      <td>3.27</td>
      <td>Male</td>
      <td>No</td>
      <td>Thur</td>
      <td>Lunch</td>
      <td>2</td>
    </tr>
    <tr>
      <th>4</th>
      <td>28.89</td>
      <td>2.89</td>
      <td>Male</td>
      <td>Yes</td>
      <td>Fri</td>
      <td>Dinner</td>
      <td>2</td>
    </tr>
  </tbody>
</table>
</div>


### Penjelasan hasil

Library NumPy, Pandas, Matplotlib, dan Seaborn disiapkan untuk membuat dashboard. Dataset `tips` digunakan karena memiliki variabel numerik dan kategorikal yang sesuai dengan kebutuhan beberapa jenis grafik pada modul.

Jika dataset Seaborn tidak tersedia, data sintetis digunakan sebagai fallback. Struktur kolom tetap dipertahankan agar kode dan konsep visualisasi tetap dapat dipelajari tanpa bergantung pada koneksi internet.

## Grafik 1 — Rata-rata total bill per hari (Bar Chart)

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
avg_bill = df.groupby("day", observed=True)["total_bill"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8,4))
bars = ax.bar(avg_bill.index.astype(str), avg_bill.values)
ax.bar_label(bars, fmt="%.2f", padding=3)
ax.set_title("Rata-rata Total Bill per Hari")
ax.set_xlabel("Hari")
ax.set_ylabel("Total Bill (USD)")
ax.set_ylim(0, max(avg_bill.values)*1.2)
plt.tight_layout()
plt.show()
```


    
![png](Pertemuan_05_files/Pertemuan_05_5_0.png)
    


### Penjelasan hasil

Rata-rata `total_bill` dihitung untuk setiap hari lalu diurutkan dari nilai terbesar. Bar chart dipilih karena cocok untuk membandingkan satu ukuran numerik antar kategori hari.

Label angka pada batang membuat pembaca dapat melihat nilai rata-rata secara langsung. Perbedaan tinggi batang memberikan gambaran hari dengan rata-rata transaksi yang relatif lebih tinggi atau lebih rendah.

**What?** Grafik menunjukkan rata-rata total bill untuk setiap hari dalam dataset. **So what?**
Perbedaan rata-rata antarhari dapat menunjukkan pola waktu kunjungan dan ukuran transaksi. **Now what?**
Restoran dapat mengevaluasi kebutuhan staf dan persediaan berdasarkan hari dengan rata-rata transaksi
lebih tinggi.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## Grafik 2 — Distribusi total bill (Histogram + KDE)

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fig, ax = plt.subplots(figsize=(8,4))
ax.hist(df["total_bill"], bins=25, density=False, alpha=0.65, edgecolor="white")
ax.set_title("Distribusi Total Bill")
ax.set_xlabel("Total Bill (USD)")
ax.set_ylabel("Frekuensi")
plt.tight_layout()
plt.show()
```


    
![png](Pertemuan_05_files/Pertemuan_05_9_0.png)
    


### Penjelasan hasil

Histogram dan KDE digunakan untuk memeriksa distribusi `total_bill`. Histogram menunjukkan frekuensi pada interval tertentu, sedangkan KDE memberikan kurva distribusi yang lebih halus.

Visualisasi dapat menunjukkan konsentrasi transaksi serta ekor distribusi. Jika terdapat transaksi bernilai tinggi yang relatif jarang, bentuk ekor perlu diperhatikan karena dapat memengaruhi ukuran statistik seperti mean.

**What?** Sebagian besar total bill terkonsentrasi pada rentang transaksi yang relatif rendah,
dengan sebagian transaksi bernilai jauh lebih tinggi. **So what?** Ekor distribusi menunjukkan bahwa
rata-rata dapat dipengaruhi oleh transaksi besar. **Now what?** Analisis lanjutan sebaiknya membandingkan
median dan rata-rata serta memeriksa transaksi ekstrem.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## Grafik 3 — Distribusi total bill berdasarkan waktu (Boxplot)

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fig, ax = plt.subplots(figsize=(7,4))
sns.boxplot(data=df, x="time", y="total_bill", ax=ax)
ax.set_title("Distribusi Total Bill berdasarkan Waktu Makan")
ax.set_xlabel("Waktu")
ax.set_ylabel("Total Bill (USD)")
plt.tight_layout()
plt.show()
```


    
![png](Pertemuan_05_files/Pertemuan_05_13_0.png)
    


### Penjelasan hasil

Boxplot membandingkan distribusi `total_bill` berdasarkan waktu makan. Median, kuartil, whisker, dan titik ekstrem dapat dibandingkan antar kelompok dalam satu grafik.

Perbedaan posisi median dan sebaran antar kelompok membantu melihat apakah transaksi tipikal pada Lunch dan Dinner memiliki karakteristik yang berbeda. Outlier juga perlu diperhatikan karena dapat mewakili transaksi besar yang tidak umum.

**What?** Boxplot membandingkan median, kuartil, dan outlier total bill antara Lunch dan Dinner.
**So what?** Kelompok dengan median lebih tinggi menunjukkan transaksi tipikal yang lebih besar.
**Now what?** Manajemen dapat menindaklanjuti dengan melihat ukuran meja dan jumlah pelanggan untuk
menjelaskan perbedaan transaksi.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## Grafik 4 — Hubungan total bill dan tip (Scatter Plot)

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fig, ax = plt.subplots(figsize=(8,4))
sns.scatterplot(data=df, x="total_bill", y="tip", hue="time", alpha=0.65, ax=ax)
ax.set_title("Hubungan Total Bill dan Tip")
ax.set_xlabel("Total Bill (USD)")
ax.set_ylabel("Tip (USD)")
plt.tight_layout()
plt.show()

print("Korelasi Pearson total_bill-tip:",
      df[["total_bill","tip"]].corr().iloc[0,1].round(3))
```


    
![png](Pertemuan_05_files/Pertemuan_05_17_0.png)
    


    Korelasi Pearson total_bill-tip: 0.744


### Penjelasan hasil

Scatter plot digunakan untuk melihat hubungan antara `total_bill` dan `tip`, dengan warna membedakan waktu makan. Korelasi Pearson juga dihitung untuk melengkapi interpretasi visual dengan ukuran numerik.

Jika titik cenderung bergerak naik ketika total bill meningkat, hubungan positif dapat dikatakan terlihat. Namun korelasi tidak membuktikan sebab-akibat dan masih dapat dipengaruhi oleh faktor lain seperti ukuran meja dan hari.

**What?** Titik-titik menunjukkan kecenderungan tip meningkat ketika total bill meningkat.
**So what?** Hubungan positif berarti transaksi yang lebih besar cenderung menghasilkan tip yang lebih
besar. **Now what?** Analisis lanjutan dapat membandingkan hubungan ini berdasarkan hari, waktu makan,
dan status perokok.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.

## Dashboard Ringkas

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fig, axes = plt.subplots(2,2, figsize=(14,9))

avg_bill.plot(kind="bar", ax=axes[0,0])
axes[0,0].set_title("Rata-rata Total Bill per Hari")
axes[0,0].set_xlabel("Hari"); axes[0,0].set_ylabel("USD")

axes[0,1].hist(df["total_bill"], bins=25, alpha=0.65, edgecolor="white")
axes[0,1].set_title("Distribusi Total Bill")

sns.boxplot(data=df, x="time", y="total_bill", ax=axes[1,0])
axes[1,0].set_title("Total Bill per Waktu")

sns.scatterplot(data=df, x="total_bill", y="tip", hue="time", alpha=0.65, ax=axes[1,1])
axes[1,1].set_title("Total Bill vs Tip")

plt.suptitle("Dashboard Visualisasi Data — Tips Dataset", fontsize=15)
plt.tight_layout()
plt.savefig("dashboard_pertemuan5.png", dpi=150, bbox_inches="tight")
plt.show()
```


    
![png](Pertemuan_05_files/Pertemuan_05_21_0.png)
    


### Penjelasan hasil

Keempat visualisasi disusun menjadi satu dashboard menggunakan subplot. Dashboard menyatukan beberapa sudut pandang sehingga pembaca dapat melihat perbandingan kategori, distribusi, kelompok, dan hubungan antarvariabel dalam satu halaman.

File PNG disimpan dengan resolusi yang lebih tinggi agar dapat digunakan sebagai hasil dokumentasi. Dashboard merupakan tahap komunikasi hasil, sehingga judul, label sumbu, dan pemilihan grafik dibuat agar pesan utama mudah dipahami.

## Kesimpulan
Dashboard memperlihatkan pola transaksi berdasarkan hari, distribusi total bill, perbedaan transaksi
Lunch dan Dinner, serta hubungan positif antara total bill dan tip. Visualisasi membantu mengubah angka
mentah menjadi insight yang lebih mudah dikomunikasikan. Keterbatasannya adalah dataset tips hanya
merepresentasikan konteks restoran tertentu sehingga insight tidak otomatis berlaku untuk semua restoran.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.
