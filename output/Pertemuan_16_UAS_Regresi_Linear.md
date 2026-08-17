# UAS Data Science

Pengantar Machine Learning: Regresi Linear

- **Nama Mahasiswa:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas penerapan **Linear Regression** untuk memprediksi nilai ujian berdasarkan jumlah jam belajar. Regresi linear dipilih karena merupakan metode supervised learning yang sederhana, mudah divisualisasikan, dan sesuai untuk target numerik.

Pada notebook ini, proses dilakukan secara bertahap mulai dari menyiapkan data, mengeksplorasi hubungan antarvariabel, membagi data menjadi training dan testing, melatih model, melakukan prediksi, memvisualisasikan garis regresi, hingga mengevaluasi performa model.

## Tujuan dan Skenario

Tujuan praktikum ini adalah membangun model **Linear Regression** untuk memperkirakan nilai ujian seorang mahasiswa berdasarkan jumlah jam belajar. Dalam skenario ini, jumlah jam belajar berperan sebagai variabel independen atau fitur (`X`), sedangkan nilai ujian menjadi variabel target (`y`).

Skenario tersebut menggambarkan kasus regresi karena output yang ingin diprediksi berupa angka kontinu. Model akan mempelajari pola dari data yang tersedia, kemudian menggunakan pola tersebut untuk menghasilkan estimasi nilai pada data baru.

## Import Library

Pada tahap ini digunakan beberapa library Python. `NumPy` digunakan untuk mengelola data numerik, `Matplotlib` digunakan untuk membuat visualisasi, sedangkan `scikit-learn` menyediakan implementasi Linear Regression, pembagian data training/testing, serta metrik evaluasi.

Penggunaan library tersebut membuat proses machine learning menjadi lebih terstruktur. Setiap library memiliki peran tertentu sehingga kode dapat dipisahkan antara pengolahan data, visualisasi, pemodelan, dan evaluasi.


```python
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
```

## Membuat Dataset

Dataset contoh berisi hubungan antara **jam belajar** dan **nilai ujian**. Data dibuat sederhana agar pola hubungan dapat diamati dengan jelas dan proses Linear Regression mudah dijelaskan saat presentasi.

Variabel `jam_belajar` digunakan sebagai input, sedangkan `nilai_ujian` digunakan sebagai target. Bentuk data input diubah menjadi dua dimensi menggunakan `reshape(-1, 1)` karena scikit-learn mengharapkan fitur dalam bentuk matriks dengan format baris sebagai observasi dan kolom sebagai fitur.


```python
jam_belajar = np.array([
    1, 2, 3, 4, 5,
    6, 7, 8, 9, 10
]).reshape(-1, 1)

nilai_ujian = np.array([
    50, 55, 60, 65, 70,
    75, 80, 85, 90, 95
])

print("Jumlah data:", len(jam_belajar))
print("Jam belajar:", jam_belajar.ravel())
print("Nilai ujian:", nilai_ujian)
```

    Jumlah data: 10
    Jam belajar: [ 1  2  3  4  5  6  7  8  9 10]
    Nilai ujian: [50 55 60 65 70 75 80 85 90 95]


## Eksplorasi Awal Data

Sebelum membangun model, data perlu dilihat terlebih dahulu. Scatter plot digunakan untuk mengamati hubungan antara dua variabel numerik secara visual.

Jika titik-titik data menunjukkan kecenderungan membentuk garis yang naik atau turun, maka terdapat indikasi hubungan linear. Pada dataset ini, kita mengharapkan adanya hubungan positif: semakin banyak jam belajar, semakin tinggi nilai ujian.


```python
plt.figure(figsize=(8, 5))
plt.scatter(jam_belajar, nilai_ujian)
plt.xlabel("Jam Belajar")
plt.ylabel("Nilai Ujian")
plt.title("Hubungan Jam Belajar dengan Nilai Ujian")
plt.grid(alpha=0.3)
plt.show()
```


    
![png](Pertemuan_16_UAS_Regresi_Linear_files/Pertemuan_16_UAS_Regresi_Linear_7_0.png)
    


## Membagi Data Training dan Testing

Data kemudian dibagi menjadi data **training** dan **testing**. Data training digunakan oleh model untuk mempelajari hubungan antara fitur dan target, sedangkan data testing digunakan untuk mengukur performa model pada data yang tidak digunakan ketika proses pembelajaran.

Pada contoh ini digunakan `test_size=0.2`, sehingga sekitar 20% data digunakan sebagai data testing. `random_state=42` dipakai agar pembagian data dapat direproduksi ketika notebook dijalankan kembali.


```python
X_train, X_test, y_train, y_test = train_test_split(
    jam_belajar,
    nilai_ujian,
    test_size=0.2,
    random_state=42
)

print("Jumlah data training:", len(X_train))
print("Jumlah data testing :", len(X_test))
print("\nX_train:", X_train.ravel())
print("X_test :", X_test.ravel())
```

    Jumlah data training: 8
    Jumlah data testing : 2
    
    X_train: [ 6  1  8  3 10  5  4  7]
    X_test : [9 2]


## Membuat dan Melatih Model Linear Regression

Linear Regression mencari hubungan linear antara variabel input dan target. Secara umum, hubungan tersebut dapat dituliskan sebagai **y = ax + b**, dengan `a` sebagai koefisien atau kemiringan garis dan `b` sebagai intercept.

Fungsi `fit()` digunakan untuk melatih model menggunakan data training. Setelah proses ini selesai, model memiliki parameter yang dapat digunakan untuk menghasilkan prediksi berdasarkan jumlah jam belajar.


```python
model = LinearRegression()
model.fit(X_train, y_train)

print("Koefisien:", model.coef_[0])
print("Intercept:", model.intercept_)
```

    Koefisien: 5.0
    Intercept: 45.0


## Persamaan Model

Setelah model dilatih, koefisien dan intercept dapat digunakan untuk melihat persamaan garis regresi yang ditemukan oleh model.

Koefisien menunjukkan perubahan rata-rata nilai prediksi ketika jumlah jam belajar bertambah satu jam. Intercept merupakan nilai prediksi ketika nilai input berada pada titik nol. Persamaan ini membantu menjelaskan model secara matematis dan membuat hasil machine learning lebih mudah diinterpretasikan.


```python
a = model.coef_[0]
b = model.intercept_

print(f"Persamaan regresi: y = {a:.2f}x + {b:.2f}")
print(f"Setiap tambahan 1 jam belajar diperkirakan mengubah nilai sebesar {a:.2f} poin.")
```

    Persamaan regresi: y = 5.00x + 45.00
    Setiap tambahan 1 jam belajar diperkirakan mengubah nilai sebesar 5.00 poin.


## Melakukan Prediksi pada Data Testing

Setelah model selesai dilatih, fungsi `predict()` digunakan untuk menghasilkan nilai prediksi. Pada tahap ini model diuji menggunakan `X_test`, yaitu data yang sebelumnya tidak digunakan untuk melatih model.

Membandingkan nilai aktual dengan nilai prediksi membantu kita melihat apakah model mampu mengikuti pola data. Perbedaan antara keduanya merupakan error prediksi yang nantinya dirangkum menggunakan metrik evaluasi.


```python
y_pred = model.predict(X_test)

hasil_prediksi = np.column_stack((X_test.ravel(), y_test, y_pred))
print("Jam Belajar | Nilai Aktual | Nilai Prediksi")
for jam, aktual, prediksi in hasil_prediksi:
    print(f"{jam:11.1f} | {aktual:12.2f} | {prediksi:13.2f}")
```

    Jam Belajar | Nilai Aktual | Nilai Prediksi
            9.0 |        90.00 |         90.00
            2.0 |        55.00 |         55.00


## Contoh Prediksi Data Baru

Selain memprediksi data testing, model dapat digunakan untuk memprediksi observasi baru. Sebagai contoh, kita ingin mengetahui estimasi nilai mahasiswa yang belajar selama **7,5 jam**.

Nilai yang dihasilkan bukan jaminan nilai sebenarnya, melainkan estimasi berdasarkan pola yang dipelajari model dari dataset. Dalam kasus nyata, kualitas prediksi juga bergantung pada jumlah, kualitas, dan relevansi data training.


```python
jam_baru = np.array([[7.5]])
prediksi_baru = model.predict(jam_baru)

print(f"Prediksi nilai untuk 7,5 jam belajar: {prediksi_baru[0]:.2f}")
```

    Prediksi nilai untuk 7,5 jam belajar: 82.50


## Visualisasi Garis Regresi

Visualisasi berikut memperlihatkan data aktual dan garis regresi yang dihasilkan model. Titik-titik menunjukkan observasi asli, sedangkan garis menunjukkan nilai yang diprediksi oleh Linear Regression.

Garis regresi memberikan gambaran visual tentang arah hubungan antarvariabel. Karena data contoh memiliki pola yang hampir sempurna linear, garis regresi diharapkan berada sangat dekat dengan titik-titik observasi.


```python
x_garis = np.linspace(
    jam_belajar.min(),
    jam_belajar.max(),
    100
).reshape(-1, 1)

y_garis = model.predict(x_garis)

plt.figure(figsize=(8, 5))
plt.scatter(jam_belajar, nilai_ujian, label="Data Aktual")
plt.plot(x_garis, y_garis, label="Garis Regresi")
plt.xlabel("Jam Belajar")
plt.ylabel("Nilai Ujian")
plt.title("Linear Regression: Jam Belajar vs Nilai Ujian")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
```


    
![png](Pertemuan_16_UAS_Regresi_Linear_files/Pertemuan_16_UAS_Regresi_Linear_19_0.png)
    


## Evaluasi dengan Mean Squared Error (MSE)

MSE atau **Mean Squared Error** menghitung rata-rata kuadrat selisih antara nilai aktual dan nilai prediksi. Kuadrat membuat error positif dan negatif tidak saling menghilangkan serta memberikan penalti lebih besar terhadap kesalahan yang besar.

Semakin kecil nilai MSE, semakin kecil rata-rata kesalahan prediksi model. Namun, interpretasi MSE tetap perlu memperhatikan skala target karena satuannya merupakan kuadrat dari satuan nilai yang diprediksi.


```python
mse = mean_squared_error(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.4f}")
```

    Mean Squared Error (MSE): 0.0000


## Evaluasi dengan R-squared

R-squared atau `R²` menunjukkan seberapa besar variasi pada target yang dapat dijelaskan oleh model. Nilai yang mendekati 1 menunjukkan bahwa model menjelaskan pola data dengan sangat baik, sedangkan nilai yang lebih rendah menunjukkan bahwa masih banyak variasi yang belum dijelaskan.

Pada dataset contoh yang memiliki pola linear sangat kuat, nilai R² diharapkan tinggi. Meskipun demikian, R² yang tinggi pada dataset sederhana tidak otomatis berarti model akan memiliki performa sama baiknya pada data dunia nyata.


```python
r2 = r2_score(y_test, y_pred)

print(f"R-squared (R²): {r2:.4f}")
```

    R-squared (R²): 1.0000


## Ringkasan Evaluasi Model

Bagian ini merangkum metrik evaluasi agar hasil model dapat dilihat secara bersamaan. MSE digunakan untuk melihat besarnya error prediksi, sedangkan R² digunakan untuk melihat kemampuan model dalam menjelaskan variasi target.

Kedua metrik sebaiknya dibaca bersama dengan konteks dataset. Evaluasi yang baik tidak hanya melihat satu angka, tetapi juga mempertimbangkan visualisasi, karakteristik data, tujuan prediksi, dan apakah data testing benar-benar merepresentasikan kondisi penggunaan model.


```python
print("=== Ringkasan Evaluasi Model ===")
print(f"MSE : {mse:.4f}")
print(f"R²  : {r2:.4f}")

if r2 >= 0.8:
    print("Interpretasi: model memiliki kemampuan menjelaskan pola data yang sangat baik.")
elif r2 >= 0.5:
    print("Interpretasi: model memiliki kemampuan menjelaskan pola data yang cukup baik.")
else:
    print("Interpretasi: model masih memiliki kemampuan penjelasan yang rendah.")
```

    === Ringkasan Evaluasi Model ===
    MSE : 0.0000
    R²  : 1.0000
    Interpretasi: model memiliki kemampuan menjelaskan pola data yang sangat baik.


## Kesimpulan

Berdasarkan praktikum ini, Linear Regression dapat digunakan untuk memodelkan hubungan antara satu variabel input dan target numerik. Pada contoh ini, jumlah jam belajar digunakan untuk memprediksi nilai ujian.

Tahapan utama yang dilakukan adalah menyiapkan data, mengeksplorasi hubungan melalui scatter plot, membagi data menjadi training dan testing, melatih model dengan `fit()`, menghasilkan prediksi menggunakan `predict()`, kemudian mengevaluasi model menggunakan MSE dan R². Hasil visualisasi garis regresi juga membantu menjelaskan bagaimana model mengikuti pola data.
