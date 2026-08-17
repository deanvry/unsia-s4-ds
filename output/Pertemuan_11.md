# Pertemuan 11 — Unsupervised Learning: Clustering

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas K-Means, metode Elbow, dan Hierarchical Clustering. Berbeda dari klasifikasi, clustering merupakan pembelajaran tanpa label sehingga model berusaha menemukan kelompok berdasarkan kemiripan karakteristik data.

Dataset yang digunakan adalah data sintetis berbentuk beberapa kelompok agar proses pencarian jumlah cluster dan perbandingan metode dapat terlihat secara jelas. Data distandardisasi sebelum clustering supaya perbedaan skala fitur tidak mendominasi jarak.

## Import library dan membuat data

`make_blobs` dari scikit-learn menghasilkan data numerik dengan pola cluster yang dapat dikontrol. Dalam praktik, data clustering bisa berasal dari data pelanggan, sensor, dokumen, atau objek lainnya selama fitur dapat direpresentasikan secara numerik.

Karena clustering memakai jarak, tahap preprocessing menjadi penting. Jika satu fitur memiliki skala jauh lebih besar daripada fitur lain, fitur tersebut dapat mendominasi perhitungan jarak dan menghasilkan cluster yang kurang representatif.


```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

X, _ = make_blobs(
    n_samples=600,
    centers=4,
    cluster_std=[0.8, 1.0, 0.75, 0.9],
    random_state=42
)

df = pd.DataFrame(X, columns=["feature_1", "feature_2"])
display(df.head())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)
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
      <th>feature_1</th>
      <th>feature_2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>-7.459969</td>
      <td>-7.813601</td>
    </tr>
    <tr>
      <th>1</th>
      <td>-6.665228</td>
      <td>-6.629267</td>
    </tr>
    <tr>
      <th>2</th>
      <td>-5.630521</td>
      <td>-6.119332</td>
    </tr>
    <tr>
      <th>3</th>
      <td>-5.155454</td>
      <td>-7.152239</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4.737555</td>
      <td>1.200160</td>
    </tr>
  </tbody>
</table>
</div>


## Visualisasi data awal

Visualisasi dua fitur membantu melihat apakah terdapat pemisahan kelompok secara kasar sebelum algoritma dijalankan. Walaupun visualisasi tidak selalu tersedia untuk data berdimensi tinggi, reduksi dimensi atau pemilihan dua fitur dapat digunakan untuk eksplorasi.

Pada data sintetis ini, bentuk kelompok diharapkan terlihat relatif jelas. Tahap berikutnya tetap diperlukan karena tujuan clustering adalah menentukan pembagian kelompok secara sistematis, bukan hanya berdasarkan pengamatan visual.


```python
plt.figure(figsize=(7, 5))
plt.scatter(X_scaled[:, 0], X_scaled[:, 1], s=20)
plt.title("Data setelah Standardisasi")
plt.xlabel("Feature 1 (scaled)")
plt.ylabel("Feature 2 (scaled)")
plt.show()
```


    
![png](Pertemuan_11_files/Pertemuan_11_4_0.png)
    


## Metode Elbow untuk memilih jumlah cluster

Metode Elbow menghitung inertia atau within-cluster sum of squares untuk beberapa nilai `k`. Ketika jumlah cluster bertambah, inertia selalu menurun, tetapi penurunan biasanya mulai melambat pada titik tertentu. Titik perubahan tersebut digunakan sebagai kandidat jumlah cluster optimal.

Elbow bukan aturan mutlak. Bila bentuk kurva tidak memiliki siku yang jelas, beberapa nilai `k` dapat dibandingkan menggunakan informasi tambahan seperti silhouette score dan interpretasi domain.


```python
k_values = range(2, 9)
inertias = []
silhouettes = []

for k in k_values:
    model = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = model.fit_predict(X_scaled)
    inertias.append(model.inertia_)
    silhouettes.append(silhouette_score(X_scaled, labels))

fig, ax = plt.subplots(1, 1, figsize=(7, 4))
ax.plot(list(k_values), inertias, marker="o")
ax.set_title("Elbow Method")
ax.set_xlabel("Jumlah cluster (k)")
ax.set_ylabel("Inertia")
plt.show()

scores = pd.DataFrame({
    "k": list(k_values),
    "inertia": inertias,
    "silhouette": silhouettes
})
display(scores.round(4))
```


    
![png](Pertemuan_11_files/Pertemuan_11_6_0.png)
    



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
      <th>k</th>
      <th>inertia</th>
      <th>silhouette</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>2</td>
      <td>627.2708</td>
      <td>0.5678</td>
    </tr>
    <tr>
      <th>1</th>
      <td>3</td>
      <td>136.9428</td>
      <td>0.7567</td>
    </tr>
    <tr>
      <th>2</th>
      <td>4</td>
      <td>27.2068</td>
      <td>0.8231</td>
    </tr>
    <tr>
      <th>3</th>
      <td>5</td>
      <td>23.7098</td>
      <td>0.7052</td>
    </tr>
    <tr>
      <th>4</th>
      <td>6</td>
      <td>21.2423</td>
      <td>0.5875</td>
    </tr>
    <tr>
      <th>5</th>
      <td>7</td>
      <td>19.1531</td>
      <td>0.4713</td>
    </tr>
    <tr>
      <th>6</th>
      <td>8</td>
      <td>17.3105</td>
      <td>0.3263</td>
    </tr>
  </tbody>
</table>
</div>


## K-Means dengan jumlah cluster yang dipilih

Berdasarkan bentuk elbow dan nilai silhouette, jumlah cluster kandidat dipilih untuk percobaan berikutnya. Pada data sintetis ini, `k=4` sesuai dengan struktur pembangkitan data, tetapi pada data nyata pilihan harus didasarkan pada kombinasi metrik dan interpretasi domain.

K-Means bekerja dengan memperbarui centroid hingga pembagian cluster stabil. Parameter `n_init=10` membuat algoritma mencoba beberapa inisialisasi sehingga hasil lebih stabil dibanding hanya menggunakan satu titik awal.


```python
k_opt = 4
kmeans = KMeans(n_clusters=k_opt, random_state=42, n_init=10)
labels_kmeans = kmeans.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(
    X_scaled[:, 0], X_scaled[:, 1],
    c=labels_kmeans, s=22, cmap="viridis"
)
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=180, marker="X", edgecolor="black"
)
plt.title("K-Means Clustering (k=4)")
plt.xlabel("Feature 1 (scaled)")
plt.ylabel("Feature 2 (scaled)")
plt.show()

print("Silhouette score:", round(silhouette_score(X_scaled, labels_kmeans), 4))
```


    
![png](Pertemuan_11_files/Pertemuan_11_8_0.png)
    


    Silhouette score: 0.8231


## Hierarchical Clustering

Hierarchical clustering membangun struktur pengelompokan bertingkat. Pada contoh ini digunakan Agglomerative Clustering, yang mulai dari titik individual lalu menggabungkan kelompok secara bertahap sampai diperoleh jumlah cluster yang diinginkan.

Metode ini memberikan sudut pandang yang berbeda dari K-Means. K-Means berfokus pada centroid, sedangkan hierarchical clustering membentuk kelompok berdasarkan hubungan jarak antar data dan linkage yang dipilih.


```python
hier = AgglomerativeClustering(n_clusters=4, linkage="ward")
labels_hier = hier.fit_predict(X_scaled)

plt.figure(figsize=(7, 5))
plt.scatter(
    X_scaled[:, 0], X_scaled[:, 1],
    c=labels_hier, s=22, cmap="plasma"
)
plt.title("Hierarchical Clustering (Agglomerative)")
plt.xlabel("Feature 1 (scaled)")
plt.ylabel("Feature 2 (scaled)")
plt.show()

print("Silhouette score:", round(silhouette_score(X_scaled, labels_hier), 4))
```


    
![png](Pertemuan_11_files/Pertemuan_11_10_0.png)
    


    Silhouette score: 0.8231


## Kesimpulan

Pada Pertemuan 11 dipelajari clustering menggunakan K-Means dan Hierarchical Clustering serta penggunaan Elbow Method untuk memperkirakan jumlah cluster. Hasil eksperimen menunjukkan bahwa penentuan jumlah cluster sebaiknya tidak hanya mengandalkan satu metode, tetapi juga mempertimbangkan silhouette score dan konteks data.

Keterbatasannya adalah data yang digunakan sintetis dan berdimensi rendah. Pada data nyata dengan banyak fitur, interpretasi cluster dapat menjadi lebih sulit dan sering membutuhkan preprocessing, reduksi dimensi, serta validasi berdasarkan pengetahuan domain.
