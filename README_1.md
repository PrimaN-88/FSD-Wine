# Dimensionality Reduction dengan PCA & t-SNE — Studi Kasus Kualitas Red Wine

Tugas Praktik Pertemuan 25 — *Fundamentals of Data Science*
Menerapkan **PCA** dan **t-SNE** untuk memvisualisasikan dan mengeksplorasi data kualitas red wine berdimensi tinggi.

> **Kelompok:** _(isi nama & NIM anggota di sini)_

---

## Daftar Isi
- [1. Deskripsi Kasus](#1-deskripsi-kasus)
- [2. Dataset](#2-dataset)
- [3. Ringkasan Metode](#3-ringkasan-metode)
- [4. Hasil & Analisis](#4-hasil--analisis)
- [5. Kesimpulan](#5-kesimpulan)
- [6. Cara Menjalankan](#6-cara-menjalankan)
- [7. Struktur Repository](#7-struktur-repository)

---

## 1. Deskripsi Kasus

### Masalah
Kita punya hasil uji laboratorium **1.599 sampel red wine** (varian *Vinho Verde*, Portugal). Tiap sampel diukur pada **11 properti fisikokimia** (alkohol, keasaman, sulfur dioksida, densitas, pH, dan lain-lain), lalu diberi **skor kualitas 0–10** oleh panelis ahli.

Pertanyaan intinya: **apakah kualitas wine bisa dipisahkan berdasarkan profil kimianya?** Dengan 11 fitur sekaligus, struktur data tidak bisa "dilihat" langsung — mata manusia hanya mampu mencerna 2–3 dimensi.

### Mengapa dimensionality reduction dibutuhkan
- **Visualisasi** — 11 dimensi mustahil digambar; kita mampatkan ke 2D/3D agar pola & cluster terlihat.
- **Redundansi fitur** — beberapa properti kimia saling berkorelasi (`fixed acidity`, `citric acid`, `pH`, `density` bergerak bersama); reduksi dimensi merangkumnya.
- **Eksplorasi pra-modeling** — sebelum membangun klasifikator, kita ingin tahu apakah kelas kualitas membentuk wilayah terpisah atau saling tumpang tindih.

---

## 2. Dataset

| | |
|---|---|
| **Nama** | Wine Quality (Red) |
| **Sumber** | Cortez et al., 2009 — UCI Machine Learning Repository |
| **Jumlah sampel** | 1.599 |
| **Jumlah fitur** | 11 (fisikokimia) + 1 target (`quality`) |
| **Target** | Skor kualitas 0–10 (aktual 3–8) |

**11 fitur:** fixed acidity, volatile acidity, citric acid, residual sugar, chlorides, free sulfur dioxide, total sulfur dioxide, density, pH, sulphates, alcohol.

Distribusi kualitas sangat timpang — mayoritas wine berskor 5–6:

![Distribusi kualitas](images/quality_distribution.png)

Untuk visualisasi, skor dibin menjadi 3 kategori: **Low (3–4)**, **Medium (5–6)**, **High (7–8)**.

Fitur yang paling berkorelasi dengan kualitas adalah **alcohol** (+0.48) dan **volatile acidity** (−0.39) — tak ada satu fitur pun yang dominan mutlak, pertanda kualitas ditentukan **kombinasi** faktor:

![Korelasi fitur dengan kualitas](images/feature_correlation.png)

---

## 3. Ringkasan Metode

Seluruh fitur **distandardisasi** (mean 0, std 1) terlebih dahulu — wajib, karena PCA/t-SNE berbasis variansi/jarak sehingga sensitif terhadap skala fitur.

### PCA (Principal Component Analysis)
Teknik **linier** yang mencari arah (komponen utama) dengan **variansi terbesar**, lalu memproyeksikan data ke sana. Sumbunya **bermakna** (bisa ditafsirkan lewat *loadings*), deterministik, dan dapat memproyeksikan data baru dengan `transform`.

### t-SNE (t-Distributed Stochastic Neighbor Embedding)
Teknik **non-linier** yang menjaga **struktur tetangga lokal** — titik berdekatan di ruang 11D diusahakan tetap berdekatan di 2D. Unggul mengungkap cluster, tetapi sumbunya **tak bermakna kuantitatif**, stokastik, dan hanya untuk visualisasi (bukan fitur modeling). Parameter: `perplexity=30`, `init="pca"`, `random_state=42`.

---

## 4. Hasil & Analisis

### 4.1 Berapa banyak informasi yang bisa dimampatkan? (Scree Plot)

![Scree plot](images/scree_plot.png)

PC1+PC2 hanya menangkap **±46%** variansi, dan butuh **7 komponen** untuk mencapai 90%. Informasi tersebar cukup merata di banyak arah — konsekuensinya, proyeksi 2D pasti kehilangan sebagian besar detail. Ini realistis untuk data kimia yang kompleks.

### 4.2 PCA 2D

![PCA 2D](images/pca_2d.png)

Kategori kualitas **saling tumpang tindih** — tidak ada cluster yang terpisah bersih. Untuk memahami penyebabnya, kita lihat *loadings*:

![PCA loadings](images/pca_loadings.png)

- **PC1** dibentuk oleh `fixed acidity`, `citric acid`, `pH`, `density` → sumbu **"struktur keasaman"**.
- **PC2** dibentuk oleh `free/total sulfur dioxide` & `alcohol` → sumbu **"pengawetan & alkohol"**.

**Poin kunci:** dua fitur yang paling menentukan kualitas (`alcohol`, `volatile acidity`) *bukan* penyusun utama PC1. Jadi arah variansi terbesar (yang ditangkap PCA) **tidak sejajar** dengan arah yang memisahkan kualitas — inilah alasan kelas tumpang tindih di proyeksi PCA.

### 4.3 t-SNE 2D

![t-SNE 2D](images/tsne_2d.png)

t-SNE memunculkan **gumpalan lokal** yang lebih terstruktur daripada PCA — struktur non-linier yang tak tertangkap proyeksi linier. Namun ketika diwarnai kualitas, gumpalan itu **tetap didominasi kelas Medium** dan tidak terpisah per kualitas. Wine High cenderung menempati tepi tertentu, bukan cluster eksklusif.

Saat titik yang sama diwarnai **kadar alkohol**, muncul gradien yang jelas:

![t-SNE alcohol](images/tsne_alcohol.png)

Wilayah t-SNE tertentu konsisten beralkohol lebih tinggi — sejalan dengan alcohol sebagai penanda kualitas terkuat. Ini menegaskan kualitas berkaitan dengan kimia, tetapi sebagai **gradien kontinu**, bukan kelompok diskret.

### 4.4 Perbandingan PCA vs t-SNE

| Aspek | PCA | t-SNE |
|---|---|---|
| Jenis | Linier | Non-linier |
| Yang dijaga | Variansi **global** | Struktur **tetangga lokal** |
| Makna sumbu | Bermakna (variansi %, loadings) | Tidak bermakna kuantitatif |
| Determinisme | Deterministik | Stokastik (bergantung seed/perplexity) |
| Data baru | Bisa (`transform`) | Tidak (harus fit ulang) |
| Kecepatan | Cepat | Lambat pada data besar |
| Kegunaan utama | Preprocessing / kompresi fitur | Eksplorasi & visualisasi cluster |

**Perbedaan hasil pada kasus ini:** PCA memberi sumbu yang bisa ditafsirkan tetapi kelas kualitasnya tumpang tindih; t-SNE menampilkan gumpalan lokal & gradien alkohol yang lebih informatif secara visual, tetapi sumbunya tak bisa ditafsirkan dan tak reprodusibel untuk data baru.

**Mana yang lebih sesuai?**
- **Eksplorasi & visualisasi cluster (fokus tugas ini) → t-SNE** — menampilkan struktur lokal & gradien yang tak terlihat pada PCA.
- **Preprocessing sebelum modeling → PCA** — deterministik, cepat, sumbunya bermakna, dan bisa memproyeksikan data uji baru.

---

## 5. Kesimpulan

Baik PCA maupun t-SNE menunjukkan hal konsisten: **kualitas red wine tidak membentuk kelas yang terpisah bersih di ruang fitur kimianya.** Kualitas adalah **kontinum** yang dipengaruhi kombinasi fitur (terutama alcohol dan volatile acidity), bukan sekumpulan cluster diskret.

Implikasi untuk modeling: klasifikator kualitas kemungkinan kesulitan pada batas antar-kelas, sehingga pendekatan **regresi** (memprediksi skor kontinu) bisa lebih tepat daripada klasifikasi keras.

---

## 6. Cara Menjalankan

```bash
# 1. Clone repo
git clone <URL-REPO-ANDA>
cd <nama-repo>

# 2. Install dependensi
pip install numpy pandas matplotlib seaborn scikit-learn

# 3. Jalankan notebook
jupyter notebook Dimensionality_Reduction_Wine.ipynb
```

Atau buka langsung di **Google Colab** dan unggah `winequality-red.csv` ke sesi (atau biarkan sel `pd.read_csv` menunjuk ke file di repo).

---

## 7. Struktur Repository

```
.
├── Dimensionality_Reduction_Wine.ipynb   # Notebook utama (kode + output tertanam)
├── winequality-red.csv                   # Dataset
├── README.md                             # Berkas ini
└── images/                               # Figur hasil PCA & t-SNE
    ├── quality_distribution.png
    ├── feature_correlation.png
    ├── scree_plot.png
    ├── pca_2d.png
    ├── pca_loadings.png
    ├── pca_3d.png
    ├── tsne_2d.png
    └── tsne_alcohol.png
```

---

## Referensi
- P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis. *Modeling wine preferences by data mining from physicochemical properties.* Decision Support Systems, 47(4):547–553, 2009.
- Dataset: UCI Machine Learning Repository — Wine Quality.
- scikit-learn: `sklearn.decomposition.PCA`, `sklearn.manifold.TSNE`.
