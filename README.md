# Topic Modelling Komentar YouTube tentang GTA VI Setelah Perilisan

Final Project mata kuliah **Text Mining**, S1 Sains Data, Institut Teknologi Sepuluh Nopember.
Kategori: **Text Clustering / Topic Modelling**.

Project ini mengelompokkan komentar YouTube tentang *Grand Theft Auto VI* yang ditulis setelah game dirilis (19 November 2026) untuk menemukan topik yang dibicarakan penonton, lalu melihat topik mana yang paling disetujui penonton berdasarkan jumlah like. 
Komentar berbahasa Inggris dan Indonesia dianalisis secara terpisah.

## Anggota dan pembagian tugas

| Nama | NRP | Tahapan | Skenario pengujian |
| --- | --- | --- | --- |
|  |  | Pengumpulan data (scraping) dan preprocessing | S1: variasi preprocessing (lengkap vs tanpa stemming vs filter >= 5 kata vs tanpa normalisasi slang) |
|  |  | Representasi teks / ekstraksi fitur | S2: BoW vs TF-IDF vs sentence embeddings |
|  |  | Pemodelan clustering dan topic modelling | S3: K-Means (TF-IDF), K-Means (embeddings), LDA, BERTopic |
|  |  | Evaluasi, analisis hasil, dan prototipe Streamlit | S4: variasi jumlah cluster k = 3 sampai 15 |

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

Aplikasi **GTA VI Topic Explorer** dapat diakses secara umum melalui browser:

**https://gta6-clustering.streamlit.app/**

Pengguna tidak perlu mengunduh repository, memasang Python, atau menjalankan aplikasi secara lokal.

### 1. Dashboard

Halaman **Dashboard** berisi ringkasan hasil analisis komentar YouTube GTA VI, termasuk jumlah komentar, distribusi bahasa, jumlah topik, serta ringkasan topik yang ditemukan. Gunakan tombol **Lihat rincian topik** pada bagian yang tersedia untuk melihat informasi topik secara lebih lanjut.

### 2. Input & Prediksi

Halaman ini digunakan untuk memprediksi topik komentar baru menggunakan model yang telah disiapkan. Bahasa komentar akan dideteksi secara otomatis.

**Prediksi satu komentar**
1. Buka halaman **Input & Prediksi** melalui navigasi sidebar.
2. Masukkan komentar YouTube tentang GTA VI pada kolom teks.
3. Klik **Prediksi topik**.
4. Baca hasil prediksi topik yang ditampilkan.

Komentar yang sangat pendek setelah preprocessing dapat menghasilkan prediksi yang kurang tepat. Prediksi pertama mungkin membutuhkan waktu lebih lama karena model embedding perlu dimuat terlebih dahulu.

**Prediksi menggunakan file CSV**
1. Siapkan file `.csv` yang memuat kolom berisi komentar.
2. Pada bagian upload CSV, unggah file yang akan diproses.
3. Pilih kolom yang berisi teks komentar.
4. Tentukan jumlah baris yang ingin diproses, lalu jalankan pemrosesan.
5. Periksa ringkasan distribusi hasil prediksi dan tabel hasil yang ditampilkan.
6. Jika diperlukan, gunakan fitur unduh untuk menyimpan hasil prediksi dalam format CSV.

Ketentuan upload:
- Maksimal **2.000 baris data** per file, tidak termasuk header.
- File yang melebihi batas akan ditolak secara utuh dan tidak dipotong otomatis.
- File tidak boleh kosong dan harus memiliki kolom komentar. Nama kolom yang dikenali antara lain mengandung `comment`, `komentar`, `text`, `teks`, `review`, `content`, `body`, `message`, atau `pesan`.

### 3. Eksplorasi Topik

Halaman **Eksplorasi Topik** digunakan untuk memahami karakteristik topik hasil clustering. Perhatikan distribusi komentar, indeks respons likes, visualisasi peta topik, kata kunci, word cloud, serta contoh komentar representatif yang tersedia.

Gunakan kata kunci dan contoh komentar secara bersamaan untuk menginterpretasikan tema setiap cluster. Nomor cluster pada model bahasa Inggris dan Indonesia tidak menunjukkan topik yang sama, sehingga hasil kedua bahasa perlu dibaca secara terpisah.

### 4. Evaluasi Model

Halaman **Evaluasi Model** menyajikan hasil evaluasi model final dan skenario pengujian untuk bahasa Inggris maupun Indonesia. Bagian ini dapat digunakan untuk melihat dan membandingkan hasil pemodelan berdasarkan variasi preprocessing, representasi teks, algoritma, dan jumlah cluster. Gunakan tombol **Penjelasan metrik evaluasi** untuk membaca penjelasan metrik yang ditampilkan.

### 5. Tentang

Halaman **Tentang** berisi informasi mengenai tujuan aplikasi, sumber data, metodologi, tahapan penelitian, serta informasi terkait project.

### Catatan penggunaan dan interpretasi

- Aplikasi menganalisis komentar berbahasa Inggris dan Indonesia secara terpisah.
- Fitur prediksi komentar baru menggunakan pendekatan k-nearest neighbors (k = 15) terhadap embedding data latih yang telah disiapkan.
- Topic modelling mengelompokkan tema pembicaraan; hasilnya bukan klasifikasi sentimen positif atau negatif.
- Jumlah likes merupakan indikator respons terhadap komentar, bukan ukuran langsung kepuasan atau persetujuan seluruh penonton.
- Hasil analisis merepresentasikan komentar dalam dataset penelitian, bukan keseluruhan komunitas pemain GTA VI.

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


