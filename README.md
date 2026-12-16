# GTA VI Topic Explorer

Proyek akhir mata kuliah **Text Mining** pada Program Studi Sains Data, Institut Teknologi Sepuluh Nopember. Proyek ini menerapkan *text clustering* dan *topic modelling* pada komentar YouTube tentang *Grand Theft Auto VI* setelah perilisan pada 19 November 2026.

Analisis dilakukan secara terpisah untuk komentar berbahasa Inggris dan Indonesia. Tujuannya adalah mengidentifikasi topik yang dibicarakan penonton, menggambarkan distribusi setiap topik, serta membandingkan respons penonton melalui jumlah *likes*.

## Anggota Kelompok

1. Sharliz Mayalpen Zafirah - 5052241003
2. Athaya Salsabila Alhen - 5052241004
3. Nabila Chesaria Octavia Putri - 5052241006
4. Amelia Widiastuti - 5052241007

## Dataset

Data berasal dari komentar utama (*top-level comments*) pada video YouTube bertema GTA VI. Balasan komentar tidak disertakan. Video dan komentar dibatasi pada periode setelah tanggal perilisan GTA VI, yaitu 19 November 2026. Pengumpulan data dilakukan pada 5 Desember 2026 menggunakan YouTube Data API v3.

| Keterangan | Jumlah |
|---|---:|
| Video sumber | 109 |
| Komentar hasil pengumpulan | 41.738 |
| Komentar final bahasa Inggris | 25.398 |
| Komentar final bahasa Indonesia | 4.730 |
| **Total komentar yang digunakan model** | **30.128** |

Komentar dipisahkan berdasarkan bahasa setelah pembersihan dan deteksi bahasa. Preprocessing mencakup penghapusan komentar kosong dan duplikat, penyaringan tautan, pembersihan teks, normalisasi slang bahasa Indonesia, penghapusan stopword, serta stemming bahasa Indonesia atau lemmatization bahasa Inggris. Komentar dengan kurang dari tiga kata setelah pembersihan tidak digunakan.

Informasi nama atau username komentator tidak disimpan. Data komentar digunakan dalam bentuk teks beserta informasi tanggal dan jumlah *likes* yang diperlukan untuk analisis.

> **Ketersediaan data:** arsip repositori ini menyertakan log pengumpulan (`data/raw/scrape_log.csv`), kamus dan stopword, hasil pemodelan, serta artefak aplikasi. File daftar video terpilih (`data/video_list.csv`), komentar mentah (`data/raw/comments_raw.csv`), dan keluaran preprocessing (`data/processed/`) tidak disertakan. Karena itu, aplikasi dapat dijalankan menggunakan model yang tersedia, tetapi pengulangan pipeline pengumpulan hingga pemodelan memerlukan data sumber tersebut atau pengumpulan ulang.

## Metodologi

Alur analisis terdiri atas pengumpulan data, preprocessing, representasi teks, pemodelan, evaluasi, dan interpretasi topik.

### Preprocessing

Dua representasi teks disiapkan untuk kebutuhan pemodelan:

- `text_light`: pembersihan ringan untuk sentence embeddings dan BERTopic.
- `text_clean`: pembersihan lanjutan, termasuk normalisasi slang, stopword removal, dan stemming atau lemmatization, untuk BoW, TF-IDF, dan LDA.

### Skenario pengujian

| Skenario | Fokus pengujian | Metode atau variasi |
|---|---|---|
| S1 | Preprocessing | Preprocessing lengkap, tanpa stemming/lemmatization, filter minimal lima kata, dan tanpa normalisasi slang untuk bahasa Indonesia |
| S2 | Ekstraksi fitur | Bag of Words, TF-IDF, dan sentence embeddings |
| S3 | Algoritma | K-Means dengan TF-IDF, K-Means dengan embeddings, LDA, dan BERTopic |
| S4 | Jumlah cluster | Pengujian nilai k = 3 sampai 15 pada K-Means dan LDA |

Evaluasi kuantitatif menggunakan Silhouette Score, Davies–Bouldin Index, Calinski–Harabasz Index, coherence c_v, dan topic diversity. Interpretasi topik dilakukan dengan meninjau kata kunci dan komentar representatif pada setiap cluster. Nama topik ditetapkan secara manual berdasarkan hasil peninjauan tersebut.

Analisis *likes* membandingkan jumlah dan proporsi likes pada setiap topik, termasuk rasio bagian likes terhadap bagian komentar. Jumlah likes diperlakukan sebagai indikator respons atau keterlibatan penonton, bukan bukti langsung bahwa seluruh pemberi likes menyetujui isi komentar atau topik tersebut.

## Hasil Model Final

Model final menggunakan BERTopic dengan sentence embeddings dari `paraphrase-multilingual-MiniLM-L12-v2`. Pemodelan untuk kedua bahasa dilakukan secara terpisah.

| Metrik | Bahasa Inggris | Bahasa Indonesia |
|---|---:|---:|
| Jumlah komentar | 25.398 | 4.730 |
| Jumlah topik (k) | 9 | 11 |
| Coherence c_v | 0,6533 | 0,4024 |
| Topic diversity | 0,8667 | 0,9182 |

Topik pada komentar bahasa Inggris terutama berkaitan dengan isi permainan, seperti ulasan, performa grafis, dunia permainan, karakter, misi, alur cerita, ending, dan combat. Pada komentar bahasa Indonesia, topik yang terbentuk juga mencakup interaksi dengan streamer, siaran langsung, kreator, antusiasme terhadap seri GTA, serta konteks lokal seperti uang, gaji, dan Indonesia.

Distribusi cluster, kata kunci, komentar representatif, visualisasi, serta ringkasan likes tersedia pada folder `models/` dan `results/`.

## Aplikasi Streamlit

Aplikasi **GTA VI Topic Explorer** menggunakan model dan artefak yang sudah disertakan di repositori. Aplikasi tidak memerlukan YouTube API key untuk dijalankan.

Fitur utama:

- **Dashboard:** ringkasan dataset dan temuan utama dari model bahasa Inggris dan Indonesia.
- **Input & Prediksi:** prediksi topik untuk teks baru atau file CSV dengan deteksi bahasa otomatis.
- **Eksplorasi Topik:** distribusi topik, kata kunci, word cloud, komentar representatif, dan analisis likes.
- **Evaluasi Model:** hasil skenario pengujian dan metrik evaluasi untuk kedua bahasa.
- **Tentang:** informasi dataset, metodologi, dan batasan analisis.

Prediksi komentar baru menggunakan embedding dan indeks *k-nearest neighbors* dengan 15 tetangga terdekat. Indeks ini disimpan bersama artefak setiap bahasa di `models/en/` dan `models/id/`. Pada validasi silang lima-fold, konsistensi kNN tercatat sebesar 0,9133 untuk bahasa Inggris dan 0,8835 untuk bahasa Indonesia; keduanya lebih tinggi daripada pendekatan cosine ke centroid topik pada artefak model yang sama.

Untuk unggahan CSV, aplikasi menerima file dengan maksimal **2.000 baris data** per file. File harus memiliki kolom yang berisi teks komentar; kolom tersebut dipilih sebelum prediksi dijalankan.

## Menjalankan Aplikasi

Persyaratan aplikasi tercantum di `app/requirements.txt`. Jalankan perintah dari direktori utama repositori.

```bash
python -m venv .venv
```

Aktifkan virtual environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Instal dependensi aplikasi dan jalankan Streamlit:

```bash
python -m pip install --upgrade pip
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

Pada pemuatan pertama, `sentence-transformers` dapat mengunduh model embedding dari Hugging Face apabila model belum tersedia di cache lokal. Koneksi internet diperlukan untuk proses tersebut.

## Menjalankan Pipeline Penelitian

Dependensi untuk pengumpulan data, preprocessing, notebook eksperimen, dan pemodelan tercantum pada `requirements.txt` di direktori utama. Lingkungan Python 3.13 tercantum sebagai versi yang diuji pada konfigurasi dependensi proyek.

```bash
pip install -r requirements.txt
```

### Pengumpulan data

Pengumpulan data baru memerlukan API key **YouTube Data API v3**. Simpan API key sebagai variabel lingkungan `YT_API_KEY` atau pada file `.env` di direktori utama dengan format berikut:

```dotenv
YT_API_KEY=API_KEY_ANDA
```

File `.env` bersifat lokal dan tidak boleh dimasukkan ke repositori.

Jalankan pencarian kandidat video:

```bash
python scripts/find_videos.py
```

Hasil pencarian disimpan sebagai `data/video_candidates.csv`. Setelah daftar video ditinjau, simpan video yang dipilih sebagai `data/video_list.csv`. File tersebut harus memiliki kolom `video_id`, `title`, `channel`, dan `video_type`.

Ambil komentar dari video terpilih. Parameter 500 komentar per video digunakan untuk menyesuaikan batas pengambilan pada dataset penelitian yang disertakan:

```bash
python scripts/scrape_comments.py --max-per-video 500
```

Komentar disimpan ke `data/raw/comments_raw.csv`, sedangkan ringkasan proses scraping disimpan ke `data/raw/scrape_log.csv`. Proses dapat dilanjutkan dengan menjalankan ulang script apabila kuota API harian habis.

### Preprocessing dan eksperimen

Jalankan preprocessing pada data mentah:

```bash
python scripts/preprocess.py
```

Hasilnya disimpan ke `data/processed/comments_en.csv`, `data/processed/comments_id.csv`, dan `data/processed/preprocessing_stats.csv`.

Eksperimen dilakukan menggunakan notebook berikut:

| Tahap | Notebook |
|---|---|
| Scraping | `notebooks/01_scraping.ipynb` |
| Preprocessing dan EDA | `notebooks/02_preprocessing_eda.ipynb` |
| Skenario pengujian bahasa Inggris | `notebooks/03_skenario_pengujian_en.ipynb` |
| Skenario pengujian bahasa Indonesia | `notebooks/03_skenario_pengujian_id.ipynb` |
| Model final bahasa Inggris | `notebooks/04_model_final_analisis_en.ipynb` |
| Model final bahasa Indonesia | `notebooks/04_model_final_analisis_id.ipynb` |

Notebook umum `03_skenario_pengujian.ipynb` dan `04_model_final_analisis.ipynb` menyediakan versi yang parameternya dapat disesuaikan melalui variabel bahasa. Notebook skenario dan model final per bahasa telah menyimpan output eksperimen pada repositori.

Setelah model final dibuat ulang, indeks prediksi kNN dapat dibangun menggunakan embedding hasil eksperimen:

```bash
python scripts/build_knn_index.py
```

Script tersebut menghasilkan `doc_embeddings.npy` dan `knn_eval.json` pada masing-masing folder model. Untuk evaluasi manual, isi kolom `sesuai` pada `results/evaluasi_manual_en.csv` dan `results/evaluasi_manual_id.csv`, kemudian jalankan:

```bash
python scripts/hitung_evaluasi_manual.py
```

### Menjalankan di Google Colab

Notebook dapat dijalankan di Google Colab dengan repositori tersedia pada direktori kerja Colab. Sesuaikan sel pemilihan direktori proyek apabila lokasi penyimpanan berbeda. GPU dapat digunakan untuk mempercepat pembuatan sentence embeddings, tetapi tidak diwajibkan untuk seluruh tahap.

## Struktur Repositori

```text
.
├── app/
│   ├── assets/                   # aset tampilan aplikasi
│   ├── interpretasi.py           # interpretasi hasil evaluasi
│   ├── requirements.txt          # dependensi aplikasi
│   └── streamlit_app.py          # aplikasi Streamlit
├── assets/                       # visualisasi dan word cloud pendukung
├── data/
│   ├── raw/                      # log pengumpulan data
│   └── resources/                # kamus slang dan stopword Indonesia
├── models/
│   ├── en/                       # model dan artefak bahasa Inggris
│   └── id/                       # model dan artefak bahasa Indonesia
├── notebooks/                    # notebook scraping, preprocessing, eksperimen, dan model final
├── results/                      # tabel, grafik, dan berkas evaluasi
├── scripts/                      # script pengumpulan, preprocessing, dan indeks kNN
├── src/                          # modul preprocessing, pemodelan, dan skenario
├── .streamlit/                   # konfigurasi tema Streamlit
└── requirements.txt              # dependensi pipeline penelitian
```

`data/video_candidates.csv`, `data/video_list.csv`, `data/raw/comments_raw.csv`, dan `data/processed/` terbentuk selama pipeline dijalankan dan tidak termasuk dalam arsip ini.

## Batasan Analisis

- Hasil hanya mewakili komentar dari video yang termasuk dalam dataset penelitian, bukan seluruh pengguna YouTube atau seluruh pemain GTA VI.
- Analisis mencakup komentar utama dan tidak mencakup balasan komentar.
- Model bahasa Inggris dan Indonesia dilatih secara terpisah. Nomor cluster ant bahasa tidak menunjukkan topik yang setara.
- Topic modelling bersifat eksploratif. Penamaan dan interpretasi cluster tetap memerlukan peninjauan manusia.
- Jumlah likes dipengaruhi oleh waktu publikasi, jangkauan video, dan karakteristik channel; metrik tersebut tidak dapat diperlakukan sebagai ukuran langsung persetujuan atau kepuasan penonton.
- Distribusi topik dapat dipengaruhi oleh pemilihan video dan kreator sebagai sumber data.
- Fitur prediksi mengklasifikasikan komentar baru ke topik yang tersedia pada model; fitur ini bukan proses pelatihan ulang model.

## Referensi dan Atribusi

- Salsabila, N. A., Winatmoko, Y. A., Septiandri, A. A., & Jamal, A. (2018). *Colloquial Indonesian Lexicon*. [GitHub](https://github.com/nasalsabila/kamus-alay).
- [Stopwords Indonesia – stopwords-iso](https://github.com/stopwords-iso/stopwords-id) dan daftar stopword Sastrawi.
- [PySastrawi](https://github.com/har07/PySastrawi) untuk stemming bahasa Indonesia.
- [simplemma](https://github.com/adbar/simplemma) untuk lemmatization bahasa Inggris.
- Grootendorst, M. (2022). BERTopic: Neural topic modeling with a class-based TF-IDF procedure. [Repositori BERTopic](https://github.com/MaartenGr/BERTopic).
- [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) dari Sentence Transformers.
- [YouTube Data API v3](https://developers.google.com/youtube/v3) untuk pengumpulan komentar dan metadata video.
