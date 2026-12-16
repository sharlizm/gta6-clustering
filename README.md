# Topic Modelling Komentar YouTube tentang GTA VI Setelah Perilisan

Final Project mata kuliah **Text Mining**, S1 Sains Data, Institut Teknologi Sepuluh Nopember.
Kategori: **Text Clustering / Topic Modelling**.

Project ini mengelompokkan komentar YouTube tentang *Grand Theft Auto VI* yang ditulis setelah game dirilis (19 November 2026) untuk menemukan topik yang dibicarakan penonton, lalu membandingkan respons likes relatif pada setiap topik. 
Komentar berbahasa Inggris dan Indonesia dianalisis secara terpisah.

## Anggota dan pembagian tugas

| Nama | NRP | Tahapan | Skenario pengujian |
| --- | --- | --- | --- |
| Athaya Salsabila Alhen | 5052241004 | Pengumpulan data (scraping) dan preprocessing | S1: variasi preprocessing (lengkap vs tanpa stemming vs filter >= 5 kata vs tanpa normalisasi slang) |
| Nabila Chesaria Octavia Putri | 5052241006 | Representasi teks / ekstraksi fitur | S2: BoW vs TF-IDF vs sentence embeddings |
| Sharliz Mayalpen Zafirah | 5052241003 | Pemodelan clustering dan topic modelling | S3: K-Means (TF-IDF), K-Means (embeddings), LDA, BERTopic |
| Amelia Widiastuti | 5052241007 | Evaluasi, analisis hasil, dan prototipe Streamlit | S4: variasi jumlah cluster k = 3 sampai 15 |

## Struktur folder

```
├── app/streamlit_app.py           # prototipe Streamlit (UI tema GTA VI)
├── app/interpretasi.py            # teks interpretasi tab Evaluasi
├── data/
│   ├── resources/                 # kamus slang + stopword Indonesia
│   ├── video_list.csv             # daftar video sumber (dibuat di notebook 01)
│   ├── raw/                       # hasil scraping mentah + log scraping
│   └── processed/                 # hasil preprocessing per bahasa
├── models/<en|id>/                # model final + word cloud (notebook 04)
│                                  # + doc_embeddings.npy & knn_eval.json (scripts/build_knn_index.py)
├── notebooks/
│   ├── 01_scraping.ipynb
│   ├── 02_preprocessing_eda.ipynb
│   ├── 03_skenario_pengujian_<en|id>.ipynb    # hasil skenario (ber-output)
│   └── 04_model_final_analisis_<en|id>.ipynb  # model final (ber-output)
├── results/                       # tabel dan grafik skenario untuk laporan
├── scripts/                       # script scraping dan preprocessing (CLI)
└── src/                           # preprocessing.py, modeling.py, scenarios.py
```

## Panduan penggunaan aplikasi

Aplikasi **GTA VI Topic Explorer** dapat digunakan secara langsung melalui browser pada tautan berikut:

**https://gta6-clustering.streamlit.app/**

Tidak diperlukan instalasi atau pengaturan lingkungan pemrograman untuk menggunakan aplikasi. Pilih halaman melalui menu navigasi di sidebar.

### 1. Dashboard

Halaman **Dashboard** menampilkan ringkasan hasil analisis dari kedua model bahasa, yaitu Inggris dan Indonesia. Informasi yang disajikan meliputi:

- Total komentar yang dianalisis.
- Jumlah komentar berbahasa Inggris dan Indonesia.
- Total topik dari kedua model.
- Insight utama untuk setiap bahasa, berupa topik dengan jumlah komentar terbanyak dan karakteristik komentar.

Klik **Lihat rincian topik** pada kartu bahasa untuk membuka pop-up berisi rincian topik dari model tersebut. Insight pada dashboard berasal dari dokumen dan metadata model yang telah disimpan.

### 2. Input & Prediksi

Halaman **Input & Prediksi** digunakan untuk memperkirakan topik dari komentar baru. Sistem mendeteksi bahasa komentar secara otomatis, sehingga pengguna tidak perlu memilih model bahasa secara manual. Tersedia dua cara untuk memasukkan komentar.

#### A. Input satu komentar

1. Buka halaman **Input & Prediksi**.
2. Pada bagian **Input teks**, masukkan komentar YouTube tentang GTA VI dalam bahasa Inggris atau Indonesia.
3. Klik **Prediksi topik**.
4. Periksa bahasa yang terdeteksi dan topik hasil prediksi.

Hasil prediksi dapat mencakup:
- Teks setelah preprocessing.
- Topik hasil prediksi dan tingkat keyakinan (tinggi, sedang, atau rendah).
- Kata kunci dari topik terkait.
- Indeks respons likes relatif untuk topik tersebut, jika tersedia.
- Tiga topik terdekat beserta skor atau proporsi komentar mirip.
- Word cloud topik.
- Komentar dari data penelitian yang paling mirip dengan input. Jika komentar serupa tidak ditemukan, aplikasi menampilkan contoh komentar representatif dari topik tersebut.

**Catatan:** komentar yang terlalu pendek atau tidak menyisakan kata bermakna setelah preprocessing dapat menghasilkan prediksi yang kurang andal. Jika bahasa tidak dapat dideteksi, coba masukkan komentar yang lebih jelas atau lebih panjang. Tingkat keyakinan prediksi dihitung berdasarkan kedekatan dengan komentar pada data latih; nilai tersebut bukan probabilitas terkalibrasi maupun ukuran akurasi model.

#### B. Upload komentar melalui CSV

1. Siapkan file berformat `.csv` yang berisi komentar.
2. Pada bagian **Upload file CSV**, pilih file yang akan diproses.
3. Pastikan file memiliki kolom komentar. Aplikasi membantu mengenali nama kolom yang mengandung istilah seperti `comment`, `komentar`, `text`, `teks`, `review`, `content`, `body`, `message`, atau `pesan`.
4. Pilih kolom yang benar melalui menu **Pilih kolom yang berisi komentar**.
5. Atur **Jumlah baris yang diproses**. Secara default, seluruh baris dalam file akan diproses. Jumlah ini dapat dikurangi untuk uji coba.
6. Klik **Proses file** dan tunggu hingga pemrosesan selesai.
7. Periksa ringkasan hasil, distribusi bahasa, status pemrosesan, dan tabel hasil prediksi.
8. Klik **Download hasil prediksi (CSV)** untuk menyimpan hasil.

**Ketentuan file CSV:**
- Format file yang diterima adalah `.csv`.
- Maksimal **2.000 baris data** per file, tidak termasuk header.
- File dengan lebih dari 2.000 baris akan ditolak. Jika dataset lebih besar, bagi data menjadi beberapa file.
- File harus dapat dibaca dan memiliki kolom komentar.
- Baris kosong, bahasa yang tidak terdeteksi, teks yang tidak menyisakan kata bermakna setelah preprocessing, atau kegagalan pemrosesan akan ditampilkan pada rincian status. Baris tersebut tidak dihitung sebagai prediksi yang berhasil.

Hasil pemrosesan CSV memuat bahasa terdeteksi, ID topik, nama topik, dan status pemrosesan untuk setiap baris yang dipilih.

### 3. Eksplorasi Topik

Halaman **Eksplorasi Topik** menampilkan hasil eksplorasi dari model bahasa Inggris dan Indonesia. Bagian ini membantu pengguna memahami sebaran komentar dan karakteristik setiap topik.

Informasi yang tersedia meliputi:

- **Distribusi topik:** jumlah komentar pada setiap topik.
- **Indeks respons likes relatif per topik:** membandingkan proporsi likes suatu topik dengan proporsi jumlah komentarnya.
- **Peta topik 2D:** memperlihatkan sebaran komentar berdasarkan representasi dua dimensi. Setiap titik mewakili komentar dan warna menunjukkan topiknya.
- **Komposisi topik berdasarkan jenis video:** ditampilkan apabila informasi jenis video tersedia pada data.
- **Kata kunci dan word cloud:** membantu menggambarkan istilah yang menonjol pada setiap topik.
- **Contoh komentar representatif:** memberikan konteks untuk memahami isi topik.

Indeks respons likes relatif dihitung dengan rumus:

\[
\text{Indeks respons likes} =
\frac{\text{Proporsi likes pada topik}}
{\text{Proporsi komentar pada topik}}
\]

Interpretasinya:
- Nilai **lebih dari 1** berarti proporsi likes pada topik lebih besar daripada proporsi jumlah komentarnya.
- Nilai **kurang dari 1** berarti proporsi likes pada topik lebih kecil daripada proporsi jumlah komentarnya.
- Nilai **mendekati 1** berarti proporsi likes dan proporsi komentarnya relatif sebanding.

Indeks tersebut merupakan indikator respons likes relatif, bukan ukuran persetujuan, kepuasan, atau sentimen penonton. Nomor cluster pada model bahasa Inggris dan Indonesia juga tidak menunjukkan topik yang sama; interpretasikan masing-masing model berdasarkan nama topik, kata kunci, dan contoh komentarnya.

### 4. Evaluasi Model

Halaman **Evaluasi Model** menampilkan hasil evaluasi untuk model bahasa Inggris dan Indonesia secara bersamaan. Setiap bahasa memiliki bagian tersendiri yang memuat:

- **Evaluasi model final:** kartu metrik yang berasal dari model final pada notebook 04.
- **Penjelasan metrik evaluasi:** klik tombol **Penjelasan metrik evaluasi** untuk melihat nilai, arah penilaian, dan arti setiap metrik.
- **Hasil Pengujian:** tabel dan visualisasi dari skenario eksperimen pada notebook 03, disertai ringkasan temuan.
- **Evaluasi manual (kualitatif):** ditampilkan apabila hasil penilaian manual telah tersedia. Bagian ini merangkum jumlah komentar yang dinilai dan persentase komentar yang dinilai sesuai dengan topiknya.

Kartu metrik model final dan tabel hasil pengujian berasal dari proses pelatihan yang berbeda. Karena itu, nilai untuk konfigurasi yang sama dapat sedikit berbeda. Evaluasi manual merupakan penilaian kualitatif pada sampel komentar, bukan metrik otomatis dari model.

### 5. Tentang

Halaman **Tentang** menjelaskan konteks dan informasi penelitian, meliputi:

- Deskripsi proyek serta tujuan dan manfaat aplikasi.
- Sumber data dan ringkasan dataset.
- Daftar video sumber, apabila log scraping tersedia.
- Metodologi dan tahapan penelitian.
- Batasan analisis.
- Anggota kelompok.

Gunakan halaman ini untuk memahami ruang lingkup data dan konteks hasil analisis sebelum menarik kesimpulan.

### Catatan penggunaan dan interpretasi

- Komentar berbahasa Inggris dan Indonesia dianalisis menggunakan model final masing-masing.
- Fitur prediksi komentar baru menggunakan pendekatan k-nearest neighbors (kNN) terhadap embedding komentar data latih apabila indeks kNN tersedia dan memenuhi hasil evaluasi konsistensi. Nilai k mengikuti konfigurasi indeks model.
- Prediksi topik bukan klasifikasi sentimen positif atau negatif.
- Indeks respons likes relatif tidak menunjukkan persetujuan atau kepuasan penonton.
- Hasil analisis merepresentasikan komentar dalam dataset penelitian, bukan seluruh pemain atau komunitas GTA VI.
- Hasil clustering bersifat eksploratif dan interpretasi nama topik tetap memerlukan pemeriksaan kata kunci serta contoh komentar.

## Alur pengembangan dan reproduksi penelitian

Bagian ini merupakan dokumentasi untuk anggota kelompok atau pengguna yang ingin menelusuri proses pengolahan data dan pemodelan dari repository. Bagian ini **tidak diperlukan** untuk menggunakan aplikasi publik melalui tautan di atas.

### API key YouTube

Untuk menjalankan kembali proses pengumpulan data:
1. Buka Google Cloud Console, buat project, dan aktifkan **YouTube Data API v3**.
2. Buat API key melalui APIs & Services > Credentials > Create credentials > API key.
3. Salin `.env.example` menjadi `.env`, lalu isi `YT_API_KEY=...`.

### Urutan pengerjaan penelitian

| Langkah | Notebook / perintah | Hasil |
| --- | --- | --- |
| 1. Cari video | `python scripts/find_videos.py` | `data/video_candidates.csv` |
| 2. Pilih video (manual) | edit lalu simpan sebagai `data/video_list.csv` | daftar video final |
| 3. Scraping | `python scripts/scrape_comments.py` | `data/raw/comments_raw.csv` |
| 4. Preprocessing + EDA | `notebooks/02_preprocessing_eda.ipynb` | `data/processed/comments_en.csv`, `comments_id.csv` |
| 5. Skenario pengujian | `notebooks/03_skenario_pengujian.ipynb` (jalankan untuk `en` dan `id`) | `results/` |
| 6. Model final | `notebooks/04_model_final_analisis.ipynb` (untuk `en` dan `id`) | `models/en`, `models/id` |
| 7. Indeks prediksi kNN | `python scripts/build_knn_index.py` | `models/<lang>/doc_embeddings.npy`, `knn_eval.json` |
| 8. Evaluasi manual | isi `results/evaluasi_manual_<lang>.csv`, lalu `python scripts/hitung_evaluasi_manual.py` | `results/hasil_evaluasi_manual_<lang>.csv` |

Langkah 1-3 juga dapat dijalankan dari `notebooks/01_scraping.ipynb`. Untuk menjalankan ulang notebook atau script dari repository, siapkan dependensi sesuai `requirements.txt` dan lingkungan pengembangan yang sesuai.

## Dataset

- **Sumber:** komentar utama (top-level) video YouTube tentang GTA VI, diambil dengan YouTube Data API v3.
- **Kriteria:** video diunggah dan komentar ditulis pada/setelah 19 November 2026.
- **Sumber video:** 109 video (review, gameplay, dan YouTuber Indonesia), maksimal 500 komentar per video.
- **Periode scraping:** 5 Desember 2026; rentang komentar 19 November - 5 Desember 2026.
- **Jumlah data:** 41.738 komentar mentah, lalu **30.134 komentar final** setelah cleaning dan hapus duplikat
  (Inggris 25.404, Indonesia 4.730).

## Hasil utama

| | Bahasa Inggris | Bahasa Indonesia |
| --- | --- | --- |
| Model final | BERTopic, k = 9 | BERTopic, k = 11 |
| Embedding | `paraphrase-multilingual-MiniLM-L12-v2` | sama |
| Coherence c_v / diversity | 0,653 / 0,867 | 0,402 / 0,918 |
| Ciri topik | isi game (review, performa, karakter, misi, ending, combat) | interaksi dengan streamer + konteks lokal (uang/gaji, Indonesia) |

- **Nama topik** diberi secara manual dari kata kunci, kata khas, dan contoh komentar tiap cluster, lalu
  direvisi setelah uji prototipe (misalnya "Karakter Jason & Lucia" menjadi "Karakter & tokoh cerita",
  karena cluster itu juga berisi Mandy, Boobie, Cal, dan tokoh lain). Nama awal tersimpan di
  `meta.json` (`cluster_names_awal`).
- **Prediksi komentar baru di aplikasi** memakai k-nearest neighbors (k = 15) terhadap embedding data latih,
  karena BERTopic yang disimpan (safetensors) tidak menyimpan UMAP dan K-Means. Tanpa kNN, BERTopic menebak
  dengan cosine ke rata-rata topik, yang tidak konsisten dengan cara cluster dibentuk. Tingkat konsistensi
  kedua cara tercatat di `models/<lang>/knn_eval.json`.
- **Etika:** nama/username komentator tidak disimpan; hanya teks, tanggal, dan jumlah like.

## Atribusi

- Kamus slang Indonesia: N. A. Salsabila, Y. A. Winatmoko, A. A. Septiandri, A. Jamal (2018),
  *Colloquial Indonesian Lexicon*, https://github.com/nasalsabila/kamus-alay
- Stopword Indonesia: https://github.com/stopwords-iso/stopwords-id dan daftar stopword Sastrawi
- Stemming Indonesia: Sastrawi (https://github.com/har07/PySastrawi)
- Lemmatization Inggris: simplemma (https://github.com/adbar/simplemma)
- Topic modelling: BERTopic (M. Grootendorst, 2022), https://github.com/MaartenGr/BERTopic
- Sentence embeddings: `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers)


