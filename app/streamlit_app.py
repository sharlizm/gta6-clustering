"""
Prototipe Streamlit - Topic Modelling Komentar YouTube GTA VI Setelah Rilis

Jalankan dari folder utama project:
    streamlit run app/streamlit_app.py
"""
import glob
import os
import sys

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.modeling import load_meta  # noqa: E402
from src.preprocessing import detect_language, preprocess_new_text  # noqa: E402

LANG_NAMES = {"en": "Inggris", "id": "Indonesia"}

st.set_page_config(page_title="Topik Komentar GTA VI", layout="wide")


# ---------------------------------------------------------------------------
# Memuat model dan data (di-cache agar tidak dimuat ulang setiap klik)
# ---------------------------------------------------------------------------
def available_langs():
    return [l for l in ("en", "id") if os.path.exists(os.path.join(ROOT, "models", l, "meta.json"))]


@st.cache_resource(show_spinner="Memuat model...")
def load_bundle(lang):
    d = os.path.join(ROOT, "models", lang)
    meta = load_meta(d)
    docs = pd.read_csv(os.path.join(d, "docs_clusters.csv"))
    docs["text_clean"] = docs["text_clean"].fillna("")
    bundle = {"meta": meta, "docs": docs, "dir": d, "model": None, "vectorizer": None}
    if meta["method"] == "bertopic":
        from bertopic import BERTopic

        bundle["model"] = BERTopic.load(os.path.join(d, "bertopic"),
                                        embedding_model=load_encoder(meta["embedding_model"]))
    else:
        bundle["model"] = joblib.load(os.path.join(d, "model.joblib"))
    if os.path.exists(os.path.join(d, "vectorizer.joblib")):
        bundle["vectorizer"] = joblib.load(os.path.join(d, "vectorizer.joblib"))
    # indeks TF-IDF untuk mencari komentar yang mirip
    search_vec = TfidfVectorizer(min_df=2, ngram_range=(1, 2))
    bundle["search_vec"] = search_vec
    bundle["search_X"] = search_vec.fit_transform(docs["text_clean"])
    return bundle


@st.cache_resource(show_spinner="Memuat model embedding (sekali saja)...")
def load_encoder(name):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def predict(bundle, texts_light, texts_clean):
    """Mengembalikan label cluster untuk daftar teks baru, sesuai metode model final."""
    meta, model, vec = bundle["meta"], bundle["model"], bundle["vectorizer"]
    method, rep = meta["method"], meta["representation"]
    if method == "bertopic":
        emb = load_encoder(meta["embedding_model"]).encode(texts_light, normalize_embeddings=True)
        topics, _ = model.transform(texts_clean, emb)
        return np.asarray(topics)
    if rep == "embedding":
        emb = load_encoder(meta["embedding_model"]).encode(texts_light, normalize_embeddings=True)
        return model.predict(emb)
    X = vec.transform(texts_clean)
    if method == "lda":
        return model.transform(X).argmax(axis=1)
    return model.predict(X)


def cluster_name(meta, c):
    if int(c) == -1:
        return "Outlier / tidak masuk topik mana pun"
    return meta["cluster_names"].get(str(int(c)), f"Cluster {c}")


def similar_comments(bundle, text_clean, cluster, n=3):
    docs = bundle["docs"]
    q = bundle["search_vec"].transform([text_clean])
    sims = cosine_similarity(q, bundle["search_X"]).ravel()
    mask = (docs["cluster"].values == cluster)
    if mask.sum() == 0:
        mask = np.ones(len(docs), dtype=bool)
    idx = np.where(mask)[0][np.argsort(-sims[mask])[:n]]
    return docs.iloc[idx][["text", "like_count"]]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
langs = available_langs()
st.sidebar.title("GTA VI Topic Explorer")
if not langs:
    st.error("Belum ada model di folder models/. Jalankan notebook 04 terlebih dahulu.")
    st.stop()
lang = st.sidebar.radio("Bahasa komentar", langs, format_func=lambda l: LANG_NAMES[l])
bundle = load_bundle(lang)
meta, docs = bundle["meta"], bundle["docs"]
st.sidebar.markdown(
    f"**Model:** {meta.get('config', meta['method'])}  \n"
    f"**Jumlah topik:** {len(meta['top_words'])}  \n"
    f"**Jumlah komentar:** {meta['n_docs']:,}"
)
st.sidebar.caption("Data: komentar YouTube tentang GTA VI yang ditulis setelah rilis (19 Nov 2026).")

st.title("Topik Pembicaraan Penonton YouTube tentang GTA VI Setelah Rilis")
tab_pred, tab_upload, tab_dash, tab_eval, tab_about = st.tabs(
    ["Prediksi teks", "Upload file", "Dashboard topik", "Evaluasi", "Tentang"]
)

# ---------------------------------------------------------------------------
# Tab 1 - prediksi satu teks
# ---------------------------------------------------------------------------
with tab_pred:
    example = ("The story is great but the game keeps crashing on my PS5" if lang == "en"
               else "grafisnya keren banget tapi harganya mahal, nunggu versi pc aja")
    text = st.text_area("Tulis komentar tentang GTA VI", value=example, height=110)
    if st.button("Tentukan topik", type="primary"):
        light, clean = preprocess_new_text(text, lang)
        detected = detect_language(text)
        if detected in ("en", "id") and detected != lang:
            st.warning(f"Teks ini terdeteksi berbahasa {LANG_NAMES[detected]}, sedangkan model yang dipilih "
                       f"{LANG_NAMES[lang]}. Ganti bahasa di sidebar untuk hasil yang lebih tepat.")
        if not clean.strip():
            st.error("Setelah preprocessing, tidak ada kata bermakna yang tersisa. Coba komentar yang lebih panjang.")
        else:
            try:
                c = int(predict(bundle, [light], [clean])[0])
            except Exception as e:  # mis. model embedding gagal diunduh
                st.error(f"Gagal memprediksi: {e}")
                st.stop()
            st.subheader(f"Topik: {cluster_name(meta, c)}")
            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown("**Teks setelah preprocessing**")
                st.code(clean)
                if c != -1:
                    st.markdown("**Kata kunci topik**")
                    st.write(", ".join(meta["top_words"].get(str(c), [])))
                    row = next((r for r in meta["likes"] if r["cluster"] == c), None)
                    if row and "rasio_likes_vs_komentar" in row:
                        st.metric("Rasio likes topik ini (> 1 = lebih disetujui)",
                                  f"{row['rasio_likes_vs_komentar']:.2f}")
            with col2:
                wc = os.path.join(bundle["dir"], "wordclouds", f"{c}.png")
                if os.path.exists(wc):
                    st.image(wc, caption="Word cloud topik")
            st.markdown("**Komentar yang paling mirip di topik ini**")
            st.dataframe(similar_comments(bundle, clean, c), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Tab 2 - upload file
# ---------------------------------------------------------------------------
with tab_upload:
    st.write("Upload file CSV yang punya satu kolom berisi teks komentar.")
    up = st.file_uploader("File CSV", type=["csv"])
    if up is not None:
        data = pd.read_csv(up)
        col = st.selectbox("Kolom teks", data.columns)
        if st.button("Proses file", type="primary"):
            texts = data[col].fillna("").astype(str).tolist()
            pre = [preprocess_new_text(t, lang) for t in texts]
            ok = [i for i, (_, c) in enumerate(pre) if c.strip()]
            labels = np.full(len(texts), -2)
            if ok:
                labels[ok] = predict(bundle, [pre[i][0] for i in ok], [pre[i][1] for i in ok])
            out = data.copy()
            out["topik_id"] = labels
            out["topik"] = [("(teks terlalu pendek)" if l == -2 else cluster_name(meta, l)) for l in labels]
            st.dataframe(out[[col, "topik"]], width="stretch", hide_index=True)
            dist = out["topik"].value_counts().rename_axis("topik").reset_index(name="jumlah")
            st.altair_chart(alt.Chart(dist).mark_bar().encode(
                x="jumlah:Q", y=alt.Y("topik:N", sort="-x")), width="stretch")
            st.download_button("Download hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                               "hasil_topik.csv", "text/csv")

# ---------------------------------------------------------------------------
# Tab 3 - dashboard
# ---------------------------------------------------------------------------
with tab_dash:
    d = docs.copy()
    d["topik"] = d["cluster"].apply(lambda c: cluster_name(meta, c))
    valid = d[d["cluster"] != -1]

    c1, c2, c3 = st.columns(3)
    c1.metric("Komentar", f"{len(d):,}")
    c2.metric("Topik", len(meta["top_words"]))
    c3.metric("Outlier", f"{(d['cluster'] == -1).mean() * 100:.1f}%")

    st.subheader("Ukuran tiap topik")
    sizes = valid["topik"].value_counts().rename_axis("topik").reset_index(name="jumlah")
    st.altair_chart(alt.Chart(sizes).mark_bar().encode(
        x="jumlah:Q", y=alt.Y("topik:N", sort="-x"), tooltip=["topik", "jumlah"]), width="stretch")

    st.subheader("Topik mana yang paling disetujui penonton?")
    likes = pd.DataFrame(meta["likes"])
    likes["topik"] = likes["cluster"].apply(lambda c: cluster_name(meta, c))
    st.caption("Rasio = bagian likes / bagian jumlah komentar. Rasio > 1 berarti topik mendapat bagian likes "
               "lebih besar daripada bagian komentarnya (lebih disetujui penonton).")
    rule = alt.Chart(pd.DataFrame({"x": [1]})).mark_rule(strokeDash=[4, 4], color="gray").encode(x="x:Q")
    bars = alt.Chart(likes).mark_bar(color="#e07b39").encode(
        x=alt.X("rasio_likes_vs_komentar:Q", title="rasio likes vs komentar"), y=alt.Y("topik:N", sort="-x"),
        tooltip=["topik", "jumlah_komentar", alt.Tooltip("rasio_likes_vs_komentar:Q", format=".2f")])
    st.altair_chart(bars + rule, width="stretch")
    cols = [c for c in ["topik", "jumlah_komentar", "pct_komentar", "pct_likes", "rasio_likes_vs_komentar",
                        "pct_disukai", "pct_likes_10plus", "mean_likes"] if c in likes.columns]
    st.dataframe(likes[cols].round(2), width="stretch", hide_index=True)

    st.subheader("Peta topik 2D")
    sample = d.sample(min(len(d), 5000), random_state=1)
    sample["teks"] = sample["text"].str.slice(0, 120)
    st.altair_chart(alt.Chart(sample).mark_circle(size=12, opacity=0.6).encode(
        x=alt.X("x:Q", axis=None), y=alt.Y("y:Q", axis=None), color=alt.Color("topik:N"),
        tooltip=["topik", "teks", "like_count"]).interactive(), width="stretch")

    if "video_type" in d and d["video_type"].notna().any():
        st.subheader("Komposisi topik per jenis video (%)")
        ct = pd.crosstab(valid["topik"], valid["video_type"], normalize="columns") * 100
        st.dataframe(ct.round(1), width="stretch")

    st.subheader("Kata kunci dan word cloud tiap topik")
    for c in sorted(meta["top_words"], key=int):
        with st.expander(f"{cluster_name(meta, c)}  ({(d['cluster'] == int(c)).sum():,} komentar)"):
            left, right = st.columns([1, 1])
            with left:
                st.markdown("**Kata kunci:** " + ", ".join(meta["top_words"][c]))
                st.markdown("**Contoh komentar:**")
                for t in meta["representative_docs"].get(c, [])[:5]:
                    st.markdown(f"- {t[:200]}")
            with right:
                wc = os.path.join(bundle["dir"], "wordclouds", f"{c}.png")
                if os.path.exists(wc):
                    st.image(wc)

# ---------------------------------------------------------------------------
# Tab 4 - evaluasi
# ---------------------------------------------------------------------------
with tab_eval:
    ev = meta.get("evaluation")
    if ev:
        st.subheader("Evaluasi model final")
        cols = st.columns(4)
        for col, (key, label) in zip(cols, [("silhouette", "Silhouette"), ("davies_bouldin", "Davies-Bouldin"),
                                             ("coherence_cv", "Coherence c_v"), ("topic_diversity", "Topic diversity")]):
            if ev.get(key) is not None:
                col.metric(label, f"{ev[key]:.3f}")
    st.subheader("Hasil skenario pengujian")
    titles = {"s1": "Skenario 1 - Variasi preprocessing", "s2": "Skenario 2 - Ekstraksi fitur",
              "s3": "Skenario 3 - Algoritma", "s4": "Skenario 4 - Jumlah cluster"}
    found = False
    for key, title in titles.items():
        files = sorted(glob.glob(os.path.join(ROOT, "results", f"{key}_*_{lang}.csv")))
        figs = sorted(glob.glob(os.path.join(ROOT, "results", "figures", f"{key}_*_{lang}.png")))
        if files or figs:
            found = True
            st.markdown(f"#### {title}")
            for f in files:
                st.dataframe(pd.read_csv(f).round(3), width="stretch", hide_index=True)
            for f in figs:
                st.image(f)
    if not found:
        st.info("Belum ada hasil skenario. Jalankan notebook 03 untuk bahasa ini.")

# ---------------------------------------------------------------------------
# Tab 5 - tentang
# ---------------------------------------------------------------------------
with tab_about:
    st.markdown(
        "Prototipe Final Project mata kuliah **Text Mining**, Sains Data ITS.  \n"
        "Kategori: **Text Clustering / Topic Modelling**.\n\n"
        "**Alur:** scraping komentar YouTube (YouTube Data API v3) -> preprocessing (case folding, cleaning, "
        "normalisasi slang, stopword removal, stemming/lemmatization) -> representasi teks (BoW, TF-IDF, "
        "sentence embeddings) -> clustering (K-Means, LDA, BERTopic) -> evaluasi (silhouette, DBI, coherence)."
    )
    log_path = os.path.join(ROOT, "data", "raw", "scrape_log.csv")
    if os.path.exists(log_path):
        log = pd.read_csv(log_path)
        st.markdown(f"**Periode scraping:** {log['scraped_at'].min()[:10]} s/d {log['scraped_at'].max()[:10]}")
        st.markdown("**Sumber video:**")
        st.dataframe(log[["title", "channel", "video_type", "kept_after_release"]].rename(
            columns={"kept_after_release": "komentar"}), width="stretch", hide_index=True)
    st.markdown("**Anggota kelompok:** (isi nama dan NRP)")
