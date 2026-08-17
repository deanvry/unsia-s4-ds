# Pertemuan 1 — Pengenalan Data Science

- **Nama Lengkap:** Dean Vitola Rayhan
- **NIM:** 240401010139
- **Kelas:** IF403

Notebook ini membahas **Pengenalan Data Science** sebagai bagian dari rangkaian praktikum Data Science. Topik dan alur praktik disusun mengikuti modul pembelajaran Pertemuan 1, kemudian diterapkan dengan Python dan library yang relevan.

Tujuan notebook ini adalah mendokumentasikan proses belajar secara runtut, mulai dari persiapan data atau konsep yang diperlukan, proses analisis/pemodelan, sampai interpretasi hasil. Setiap bagian kode diberikan penjelasan agar notebook tidak hanya berisi program, tetapi juga menunjukkan pemahaman terhadap langkah yang dilakukan.


## Tujuan
Memahami pengertian Data Science, tiga pilar Data Science, peran profesi terkait, dan
kerangka kerja CRISP-DM. Praktik menggunakan Python dasar sesuai modul Pertemuan 1.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
# Python dasar: variabel, tipe data, list, perulangan, dan fungsi
nama = "Mahasiswa Informatika"
angkatan = 2026
ipk = 3.75
aktif = True

print("Nama:", nama)
print("Angkatan:", angkatan)
print("IPK:", ipk)
print("Status aktif:", aktif)

tools = ["Python", "Google Colab", "Jupyter Notebook", "GitHub"]
print("\nTools Data Science:")
for i, tool in enumerate(tools, 1):
    print(f"{i}. {tool}")

def perkenalan(nama, prodi, angkatan):
    return f"Hai! Saya {nama} dari {prodi}, angkatan {angkatan}."

print("\n" + perkenalan(nama, "Informatika", angkatan))
```

    Nama: Mahasiswa Informatika
    Angkatan: 2026
    IPK: 3.75
    Status aktif: True
    
    Tools Data Science:
    1. Python
    2. Google Colab
    3. Jupyter Notebook
    4. GitHub
    
    Hai! Saya Mahasiswa Informatika dari Informatika, angkatan 2026.


### Penjelasan hasil

Kode ini mendemonstrasikan variabel dengan empat tipe data dasar, yaitu string, integer, float, dan boolean. List `tools` kemudian diproses dengan `enumerate()` untuk menghasilkan nomor urut, sedangkan fungsi `perkenalan()` menunjukkan cara membuat fungsi sederhana yang menerima beberapa parameter.

Output memperlihatkan bahwa Python dapat menggabungkan data, perulangan, dan fungsi dalam sintaks yang relatif ringkas. Konsep ini menjadi dasar ketika data yang lebih kompleks mulai diolah pada pertemuan berikutnya.

## Tiga Pilar Data Science
Menurut modul, Data Science merupakan bidang multidisiplin yang menggabungkan **Statistika & Matematika,
Ilmu Komputer, dan Domain Knowledge**. Ketiganya saling melengkapi: statistika membantu memahami data,
ilmu komputer membantu memproses dan mengotomasi analisis, sedangkan domain knowledge membantu
menentukan konteks serta makna hasil analisis.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
# Representasi sederhana tiga pilar Data Science
pilar = {
    "Statistika & Matematika": ["probabilitas", "statistika", "regresi", "aljabar linear"],
    "Ilmu Komputer": ["Python", "database", "software engineering", "machine learning"],
    "Domain Knowledge": ["bisnis", "kesehatan", "ekonomi", "teknik"]
}

for nama_pilar, kemampuan in pilar.items():
    print(f"{nama_pilar}:")
    print(" - " + ", ".join(kemampuan))
```

    Statistika & Matematika:
     - probabilitas, statistika, regresi, aljabar linear
    Ilmu Komputer:
     - Python, database, software engineering, machine learning
    Domain Knowledge:
     - bisnis, kesehatan, ekonomi, teknik


### Penjelasan hasil

Dictionary `pilar` digunakan untuk merepresentasikan tiga pilar Data Science beserta contoh kemampuan yang berkaitan dengan masing-masing pilar. Struktur key-value seperti ini berguna ketika informasi perlu dikelompokkan berdasarkan kategori tertentu.

Output menampilkan isi ketiga pilar secara terpisah sehingga hubungan antara pilar dan kemampuan yang dipelajari menjadi lebih mudah dipahami. Representasi ini merupakan contoh sederhana penerapan struktur data Python untuk dokumentasi informasi.

## CRISP-DM
CRISP-DM terdiri dari enam fase: **Business Understanding, Data Understanding, Data Preparation,
Modeling, Evaluation, dan Deployment**. Prosesnya bersifat iteratif, sehingga hasil dari fase berikutnya
dapat membuat tim kembali ke fase sebelumnya.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.


```python
fases_crisp_dm = [
    "Business Understanding",
    "Data Understanding",
    "Data Preparation",
    "Modeling",
    "Evaluation",
    "Deployment"
]

for i, fase in enumerate(fases_crisp_dm, 1):
    print(f"Fase {i}: {fase}")
```

    Fase 1: Business Understanding
    Fase 2: Data Understanding
    Fase 3: Data Preparation
    Fase 4: Modeling
    Fase 5: Evaluation
    Fase 6: Deployment


### Penjelasan hasil

List `fases_crisp_dm` menyimpan enam fase CRISP-DM secara berurutan, kemudian `enumerate()` digunakan untuk memberikan nomor fase. Contoh ini menunjukkan bagaimana konsep perulangan dapat digunakan untuk menyajikan proses yang memiliki urutan.

Output memperlihatkan enam fase mulai dari Business Understanding sampai Deployment. Dalam praktiknya CRISP-DM bersifat iteratif, sehingga urutan tersebut merupakan kerangka kerja dan bukan aturan bahwa proyek harus selalu berjalan satu arah tanpa kembali ke fase sebelumnya.

## Kesimpulan
Saya memahami bahwa Data Science bukan hanya pemrograman, tetapi gabungan statistika, ilmu komputer,
dan pemahaman domain. Saya juga memahami enam fase CRISP-DM sebagai kerangka kerja proyek data.
Latihan ini masih bersifat dasar karena belum membahas pengolahan dataset dan machine learning secara
mendalam; tahap tersebut dipelajari pada pertemuan berikutnya.

Bagian ini merupakan bagian dari alur praktikum dan digunakan untuk memperjelas hubungan antara langkah yang dilakukan dengan tujuan analisis. Dengan demikian, hasil dari bagian ini dapat dibaca kembali sebagai dokumentasi proses, bukan hanya sebagai output kode.
