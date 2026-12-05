"""
Teks interpretasi hasil skenario pengujian untuk tab Evaluasi di Streamlit.
Angka-angka diambil dari hasil notebook 03 dan 04 (results/ dan models/*/meta.json).
Kalau notebook dijalankan ulang dan angkanya berubah, sesuaikan teks di sini.
"""

INTERPRETASI = {
    "en": {
        "s4": (
            "Silhouette naik dan Davies-Bouldin Index (DBI) turun terus seiring bertambahnya k (3-15), "
            "sehingga kedua metrik ini tidak bisa dipakai sendirian untuk memilih k. Ini pola umum pada TF-IDF "
            "yang berdimensi tinggi dan jarang. Nilai silhouette sangat kecil (0,006-0,019), dan K-Means + TF-IDF "
            "membentuk satu cluster dominan (80% data pada k = 3, 59% pada k = 9). Karena itu k dipilih dari "
            "coherence dan kemudahan interpretasi: k < 6 terlalu umum, dan pada k ≥ 13 coherence LDA turun tajam. "
            "Pada rentang 6-12, **k = 9** memberi coherence K-Means tertinggi lokal (0,694) dan DBI terendah lokal (8,33)."
        ),
        "s1": (
            "Preprocessing lengkap (baseline) memberi coherence tertinggi (0,694) dan DBI terendah (8,33). "
            "Tanpa lemmatization, coherence turun menjadi 0,646 karena bentuk kata berbeda (mis. *missions* dan "
            "*mission*) dihitung sebagai fitur terpisah (fitur bertambah dari 8.778 menjadi 9.760). Filter ≥ 5 kata "
            "memberi coherence hampir sama (0,691) tetapi membuang 27% dokumen, sehingga **preprocessing lengkap dipilih**."
        ),
        "s2": (
            "BoW dan TF-IDF membentuk satu cluster dominan berisi 66% dan 59% dokumen dengan kata umum "
            "(*good, people, love*). **Sentence embeddings** menghasilkan cluster paling merata (terbesar 19%) karena "
            "menangkap makna kalimat, bukan hanya kesamaan kata. Coherence TF-IDF sedikit lebih tinggi (0,694 vs 0,632), "
            "tetapi nilai itu terdorong oleh cluster dominan yang berisi kata-kata yang sering muncul bersama."
        ),
        "s3": (
            "BERTopic otomatis punya silhouette (0,098) dan diversity (0,890) tertinggi, tetapi 46,8% komentar menjadi "
            "outlier. K-Means + TF-IDF punya coherence tertinggi (0,694) tetapi 58,8% dokumen menumpuk di satu cluster. "
            "LDA merata tetapi silhouette hampir nol (0,006) dan paling lambat. **BERTopic (k = 9) dipilih**: diversity "
            "0,878, coherence 0,653, cluster merata (terbesar 15,7%), tanpa outlier, dan topiknya paling mudah ditafsirkan."
        ),
        "final": (
            "Model final: **BERTopic (k = 9)** dengan sentence embeddings `paraphrase-multilingual-MiniLM-L12-v2`. "
            "Topik bahasa Inggris didominasi **isi game**: review dan skor, performa konsol, karakter Jason & Lucia, "
            "misi, ending, dan sistem combat. Topik teknis (performa konsol 0,32; combat 0,33) paling sedikit disetujui, "
            "sedangkan opini umum dan reaksi momen gameplay paling banyak disetujui."
        ),
    },
    "id": {
        "s4": (
            "Polanya sama dengan data bahasa Inggris: silhouette naik dan DBI cenderung turun seiring bertambahnya k. "
            "Pada k ≤ 8 cluster terbesar masih berisi 62-81% dokumen. **k = 11** dipilih karena memberi coherence "
            "K-Means tertinggi di seluruh rentang (0,520), coherence LDA relatif tinggi (0,423), dan DBI rendah (5,53). "
            "k = 13 punya DBI terendah (5,17) tetapi hanya sekitar 360 dokumen per topik pada data berukuran 4.730 komentar."
        ),
        "s1": (
            "Preprocessing lengkap memberi coherence tertinggi (0,520). **Normalisasi slang paling berpengaruh**: "
            "tanpa normalisasi slang, coherence turun menjadi 0,491 dan cluster terbesar naik dari 59,9% menjadi 62,3%. "
            "Tanpa stemming, topic diversity turun dari 0,836 menjadi 0,755. Filter ≥ 5 kata membuang 33% dokumen tanpa "
            "coherence yang lebih baik."
        ),
        "s2": (
            "Polanya sama dengan data bahasa Inggris. BoW punya coherence tertinggi (0,628) tetapi membentuk cluster dominan "
            "berisi 68,8% dokumen dengan silhouette negatif. **Sentence embeddings** menghasilkan cluster paling merata "
            "(terbesar 16,3%) dan silhouette tertinggi (0,079), meskipun coherence-nya lebih rendah (0,439)."
        ),
        "s3": (
            "BERTopic otomatis menghasilkan 33 topik dengan 43,4% outlier. K-Means + TF-IDF dan LDA punya silhouette "
            "negatif, dan K-Means + embeddings menghasilkan cluster yang tumpang tindih (diversity 0,709). "
            "**BERTopic (k = 11) dipilih**: diversity tertinggi di antara model k = 11 (0,918), cluster merata "
            "(terbesar 18,4%), tanpa outlier. Coherence-nya (0,402) sedikit lebih rendah, tetapi selisihnya kecil, dan "
            "memakai metode yang sama dengan data Inggris membuat perbandingan antarbahasa lebih adil."
        ),
        "final": (
            "Model final: **BERTopic (k = 11)**. Berbeda dengan bahasa Inggris, **51% komentar berbahasa Indonesia berisi "
            "interaksi dengan streamer/kreator** (sapaan, jadwal live, replay, momen siaran), ditambah topik khas lokal "
            "seperti uang/gaji dan nilai rupiah serta Indonesia di mata dunia. **Keterbatasan:** data lebih kecil "
            "(4.730 komentar), bahasa sangat informal dan bercampur, sehingga topik kurang tegas (coherence 0,402) dan "
            "prediksi untuk komentar pendek bisa meleset."
        ),
    },
}

PERBANDINGAN = (
    "**Perbandingan Inggris vs Indonesia.** Penonton berbahasa Inggris lebih banyak membahas **isi game** "
    "(cerita, ending, performa, review), sedangkan penonton Indonesia lebih banyak berinteraksi dengan **streamer** "
    "dan membahas konteks lokal (harga dibanding pendapatan, kebanggaan nasional). Topik yang muncul di kedua bahasa: "
    "platform PC/PS5 (12% vs 11%) dan karakter Jason & Lucia (10% vs 2%). Pola likes konsisten: topik teknis/platform "
    "paling sedikit disetujui di kedua bahasa (rasio 0,32 dan 0,62)."
)
