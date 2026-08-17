# Pertemuan 12 — Apriori & Sistem Rekomendasi Dasar

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Apriori untuk Market Basket Analysis** serta konsep dasar collaborative filtering dan content-based filtering. Apriori digunakan untuk menemukan itemset yang sering muncul bersama lalu menghasilkan association rules berdasarkan support, confidence, dan lift.

Karena tidak ada file transaksi dari modul yang disertakan, contoh menggunakan data transaksi kecil yang dibuat langsung di notebook. Contoh tersebut cukup untuk menunjukkan alur: transaksi → frequent itemset → association rule → interpretasi, kemudian dilanjutkan dengan dua pendekatan rekomendasi sederhana.

## Menyiapkan data transaksi

Market Basket Analysis memandang setiap transaksi sebagai sekumpulan item yang dibeli bersama. Data perlu diubah ke bentuk one-hot/binary agar algoritma dapat menghitung kemunculan setiap itemset.

Contoh transaksi di bawah sengaja dibuat sederhana sehingga hasil aturan asosiasi mudah dipahami. Pada proyek nyata, transaksi biasanya berasal dari database penjualan dan jumlah transaksinya jauh lebih besar.


```python
import itertools
import pandas as pd
import numpy as np

transactions = [
    ["bread", "milk", "eggs"],
    ["bread", "milk"],
    ["bread", "diapers", "beer"],
    ["milk", "diapers", "beer"],
    ["bread", "milk", "diapers", "beer"],
    ["bread", "eggs"],
    ["milk", "eggs"],
    ["bread", "milk", "eggs", "diapers"],
    ["bread", "diapers"],
    ["milk", "diapers"]
]

items = sorted(set(item for t in transactions for item in t))
basket = pd.DataFrame(
    [{item: int(item in t) for item in items} for t in transactions]
)

print("Item:", items)
display(basket)
```

    Item: ['beer', 'bread', 'diapers', 'eggs', 'milk']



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
      <th>beer</th>
      <th>bread</th>
      <th>diapers</th>
      <th>eggs</th>
      <th>milk</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>2</th>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>3</th>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>4</th>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
    </tr>
    <tr>
      <th>5</th>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
    </tr>
    <tr>
      <th>6</th>
      <td>0</td>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>7</th>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
      <td>1</td>
    </tr>
    <tr>
      <th>8</th>
      <td>0</td>
      <td>1</td>
      <td>1</td>
      <td>0</td>
      <td>0</td>
    </tr>
    <tr>
      <th>9</th>
      <td>0</td>
      <td>0</td>
      <td>1</td>
      <td>0</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>


## Menghitung frequent itemset dengan Apriori sederhana

Algoritma Apriori memanfaatkan prinsip bahwa subset dari frequent itemset juga harus frequent. Implementasi di bawah dibuat sederhana agar logika algoritmanya terlihat dan notebook tidak bergantung pada package tambahan.

Nilai minimum support digunakan untuk menyaring kombinasi yang terlalu jarang. Semakin tinggi threshold, semakin sedikit kombinasi yang lolos. Pemilihan threshold pada data nyata perlu disesuaikan dengan jumlah transaksi dan kebutuhan bisnis.


```python
def support(itemset):
    return basket[list(itemset)].all(axis=1).mean()

min_support = 0.30
frequent = {}

all_items = [frozenset([i]) for i in items]
for itemset in all_items:
    s = support(itemset)
    if s >= min_support:
        frequent[itemset] = s

k = 2
prev = list(frequent.keys())

while prev and k <= len(items):
    candidates = set()
    for a, b in itertools.combinations(prev, 2):
        union = a | b
        if len(union) == k:
            candidates.add(union)
    new_prev = []
    for c in candidates:
        s = support(c)
        if s >= min_support:
            frequent[c] = s
            new_prev.append(c)
    prev = new_prev
    k += 1

freq_table = pd.DataFrame([
    {"itemset": ", ".join(sorted(x)), "support": s}
    for x, s in frequent.items()
]).sort_values("support", ascending=False)

display(freq_table.round(4))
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
      <th>itemset</th>
      <th>support</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>1</th>
      <td>bread</td>
      <td>0.7</td>
    </tr>
    <tr>
      <th>4</th>
      <td>milk</td>
      <td>0.7</td>
    </tr>
    <tr>
      <th>2</th>
      <td>diapers</td>
      <td>0.6</td>
    </tr>
    <tr>
      <th>9</th>
      <td>bread, diapers</td>
      <td>0.4</td>
    </tr>
    <tr>
      <th>3</th>
      <td>eggs</td>
      <td>0.4</td>
    </tr>
    <tr>
      <th>5</th>
      <td>bread, milk</td>
      <td>0.4</td>
    </tr>
    <tr>
      <th>8</th>
      <td>diapers, milk</td>
      <td>0.4</td>
    </tr>
    <tr>
      <th>0</th>
      <td>beer</td>
      <td>0.3</td>
    </tr>
    <tr>
      <th>6</th>
      <td>beer, diapers</td>
      <td>0.3</td>
    </tr>
    <tr>
      <th>7</th>
      <td>eggs, milk</td>
      <td>0.3</td>
    </tr>
    <tr>
      <th>10</th>
      <td>bread, eggs</td>
      <td>0.3</td>
    </tr>
  </tbody>
</table>
</div>


## Membentuk association rules

Dari frequent itemset, association rule dapat dibentuk menjadi aturan seperti `bread → milk`. Support menunjukkan seberapa sering kombinasi terjadi di seluruh transaksi, confidence menunjukkan peluang consequent ketika antecedent terjadi, sedangkan lift membandingkan confidence dengan frekuensi consequent secara umum.

Lift yang lebih besar dari 1 menunjukkan hubungan positif dibanding asumsi independensi sederhana. Walaupun demikian, association rule menunjukkan hubungan kemunculan, bukan bukti bahwa satu item menyebabkan pembelian item lainnya.


```python
rules = []

for itemset, itemset_support in frequent.items():
    if len(itemset) < 2:
        continue
    items_list = list(itemset)
    for r in range(1, len(items_list)):
        for antecedent_tuple in itertools.combinations(items_list, r):
            antecedent = frozenset(antecedent_tuple)
            consequent = itemset - antecedent
            ant_support = support(antecedent)
            con_support = support(consequent)
            confidence = itemset_support / ant_support
            lift = confidence / con_support
            rules.append({
                "antecedent": ", ".join(sorted(antecedent)),
                "consequent": ", ".join(sorted(consequent)),
                "support": itemset_support,
                "confidence": confidence,
                "lift": lift
            })

rules_df = pd.DataFrame(rules).sort_values(
    ["lift", "confidence"], ascending=False
)

display(rules_df.head(10).round(4))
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
      <th>antecedent</th>
      <th>consequent</th>
      <th>support</th>
      <th>confidence</th>
      <th>lift</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>2</th>
      <td>beer</td>
      <td>diapers</td>
      <td>0.3</td>
      <td>1.0000</td>
      <td>1.6667</td>
    </tr>
    <tr>
      <th>3</th>
      <td>diapers</td>
      <td>beer</td>
      <td>0.3</td>
      <td>0.5000</td>
      <td>1.6667</td>
    </tr>
    <tr>
      <th>4</th>
      <td>eggs</td>
      <td>milk</td>
      <td>0.3</td>
      <td>0.7500</td>
      <td>1.0714</td>
    </tr>
    <tr>
      <th>10</th>
      <td>eggs</td>
      <td>bread</td>
      <td>0.3</td>
      <td>0.7500</td>
      <td>1.0714</td>
    </tr>
    <tr>
      <th>5</th>
      <td>milk</td>
      <td>eggs</td>
      <td>0.3</td>
      <td>0.4286</td>
      <td>1.0714</td>
    </tr>
    <tr>
      <th>11</th>
      <td>bread</td>
      <td>eggs</td>
      <td>0.3</td>
      <td>0.4286</td>
      <td>1.0714</td>
    </tr>
    <tr>
      <th>6</th>
      <td>diapers</td>
      <td>milk</td>
      <td>0.4</td>
      <td>0.6667</td>
      <td>0.9524</td>
    </tr>
    <tr>
      <th>8</th>
      <td>diapers</td>
      <td>bread</td>
      <td>0.4</td>
      <td>0.6667</td>
      <td>0.9524</td>
    </tr>
    <tr>
      <th>7</th>
      <td>milk</td>
      <td>diapers</td>
      <td>0.4</td>
      <td>0.5714</td>
      <td>0.9524</td>
    </tr>
    <tr>
      <th>9</th>
      <td>bread</td>
      <td>diapers</td>
      <td>0.4</td>
      <td>0.5714</td>
      <td>0.9524</td>
    </tr>
  </tbody>
</table>
</div>


## Content-Based Filtering sederhana

Content-based filtering merekomendasikan item berdasarkan kemiripan karakteristik item dengan item yang disukai pengguna. Untuk contoh ini, setiap produk diberi representasi sederhana berupa kategori dan atribut, lalu rekomendasi didasarkan pada kemiripan Jaccard antar himpunan atribut.

Pendekatan ini tidak membutuhkan data pengguna lain. Kekurangannya adalah rekomendasi cenderung terbatas pada karakteristik yang sudah dimiliki item yang pernah disukai pengguna.


```python
products = {
    "Laptop A": {"gaming", "high-performance", "16gb"},
    "Laptop B": {"office", "lightweight", "8gb"},
    "Laptop C": {"gaming", "high-performance", "32gb"},
    "Laptop D": {"office", "lightweight", "16gb"},
    "Laptop E": {"creative", "high-performance", "16gb"},
}

liked = "Laptop A"

def jaccard(a, b):
    return len(a & b) / len(a | b)

content_scores = [
    (name, jaccard(products[liked], attrs))
    for name, attrs in products.items()
    if name != liked
]

display(pd.DataFrame(
    sorted(content_scores, key=lambda x: x[1], reverse=True),
    columns=["Product", "Similarity"]
).round(4))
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
      <th>Product</th>
      <th>Similarity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>Laptop C</td>
      <td>0.5</td>
    </tr>
    <tr>
      <th>1</th>
      <td>Laptop E</td>
      <td>0.5</td>
    </tr>
    <tr>
      <th>2</th>
      <td>Laptop D</td>
      <td>0.2</td>
    </tr>
    <tr>
      <th>3</th>
      <td>Laptop B</td>
      <td>0.0</td>
    </tr>
  </tbody>
</table>
</div>


## Collaborative Filtering sederhana

Collaborative filtering menggunakan pola interaksi banyak pengguna untuk menemukan item yang disukai oleh pengguna yang perilakunya mirip. Contoh berikut menggunakan rating kecil dan menghitung kemiripan sederhana antar pengguna.

Pendekatan ini dapat menemukan rekomendasi yang tidak memiliki atribut yang sama dengan item yang pernah disukai pengguna. Kelemahan utamanya adalah cold-start, yaitu ketika pengguna atau item baru belum memiliki cukup interaksi.


```python
ratings = pd.DataFrame({
    "Laptop A": [5, 4, 1],
    "Laptop B": [4, 5, 2],
    "Laptop C": [5, 4, 1],
    "Laptop D": [1, 2, 5],
    "Laptop E": [2, 1, 5]
}, index=["User 1", "User 2", "User 3"])

target = "User 1"
similarities = ratings.T.corr(method="pearson")[target].drop(target)

display(similarities.to_frame("Similarity").sort_values("Similarity", ascending=False))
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
      <th>Similarity</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>User 2</th>
      <td>0.804030</td>
    </tr>
    <tr>
      <th>User 3</th>
      <td>-0.980418</td>
    </tr>
  </tbody>
</table>
</div>


## Kesimpulan

Pertemuan 12 memperkenalkan Apriori untuk menemukan item yang sering dibeli bersama serta metrik support, confidence, dan lift untuk menilai aturan asosiasi. Notebook juga menunjukkan perbedaan ide antara content-based filtering yang menggunakan atribut item dan collaborative filtering yang memanfaatkan pola interaksi pengguna.

Keterbatasannya adalah dataset transaksi dan rating berukuran sangat kecil, sehingga hasil hanya bersifat demonstrasi. Dalam sistem nyata diperlukan data yang lebih besar, threshold yang ditentukan secara empiris, serta evaluasi rekomendasi menggunakan metrik seperti precision@k, recall@k, atau MAP@k.
