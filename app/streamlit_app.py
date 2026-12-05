"""
Prototipe Streamlit - Topic Modelling Komentar YouTube GTA VI Setelah Rilis

Jalankan dari folder utama project:
    streamlit run app/streamlit_app.py
"""
import glob
import os
import re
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
from src.preprocessing import (EN_STOPWORDS, ID_STOPWORDS, SLANG_ID,  # noqa: E402
                               detect_language, preprocess_new_text)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from interpretasi import INTERPRETASI, PERBANDINGAN  # noqa: E402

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


def embed(bundle, texts_light):
    meta = bundle["meta"]
    if meta["method"] != "bertopic" and meta["representation"] != "embedding":
        return None
    return np.asarray(load_encoder(meta["embedding_model"]).encode(
        list(texts_light), normalize_embeddings=True, batch_size=64))


def predict(bundle, texts_light, texts_clean, emb=None):
    """Mengembalikan label cluster untuk daftar teks baru, sesuai metode model final."""
    meta, model, vec = bundle["meta"], bundle["model"], bundle["vectorizer"]
    method, rep = meta["method"], meta["representation"]
    if method == "bertopic":
        emb = embed(bundle, texts_light) if emb is None else emb
        topics, _ = model.transform(list(texts_clean), emb)
        return np.asarray(topics)
    if rep == "embedding":
        emb = embed(bundle, texts_light) if emb is None else emb
        return model.predict(emb)
    X = vec.transform(texts_clean)
    if method == "lda":
        return model.transform(X).argmax(axis=1)
    return model.predict(X)


def cluster_name(meta, c):
    if int(c) == -1:
        return "Outlier / tidak masuk topik mana pun"
    return meta["cluster_names"].get(str(int(c)), f"Cluster {c}")


def guess_language(text):
    """Bahasa teks: langdetect untuk teks >= 3 kata, lalu cadangan berdasarkan kata khas tiap bahasa."""
    lang = detect_language(text)
    if lang in ("en", "id"):
        return lang
    words = re.findall(r"[a-z]+", str(text).lower())
    id_hits = sum((w in ID_STOPWORDS or w in SLANG_ID) and w not in EN_STOPWORDS for w in words)
    en_hits = sum(w in EN_STOPWORDS and w not in ID_STOPWORDS for w in words)
    if id_hits > en_hits:
        return "id"
    if en_hits > id_hits:
        return "en"
    return None


def topic_scores(bundle, emb):
    """Kemiripan (cosine) embedding teks dengan embedding tiap topik BERTopic. None jika tidak tersedia."""
    model = bundle["model"]
    te = getattr(model, "topic_embeddings_", None)
    if emb is None or te is None:
        return None
    te = np.asarray(te)
    te = te / np.linalg.norm(te, axis=1, keepdims=True)
    sims = te @ (emb / np.linalg.norm(emb))
    offset = getattr(model, "_outliers", 0)
    return {i - offset: float(sv) for i, sv in enumerate(sims) if i - offset != -1}


def confidence_label(pred, scores):
    if not scores:
        return None, None
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    top, second = ranked[0], ranked[1] if len(ranked) > 1 else (None, 0.0)
    if pred == top[0] and top[1] - second[1] >= 0.05 and top[1] >= 0.3:
        return "tinggi", ranked
    if pred == top[0] or (pred in scores and top[1] - scores[pred] < 0.03):
        return "sedang", ranked
    return "rendah", ranked


def similar_comments(bundle, text_clean, cluster, n=3, min_sim=0.08):
    """Komentar paling mirip (TF-IDF) di topik yang sama. Hanya yang benar-benar mirip (>= min_sim)."""
    docs = bundle["docs"]
    q = bundle["search_vec"].transform([text_clean])
    sims = cosine_similarity(q, bundle["search_X"]).ravel()
    mask = (docs["cluster"].values == cluster) & (sims >= min_sim)
    idx = np.where(mask)[0]
    idx = idx[np.argsort(-sims[idx])][:n]
    out = docs.iloc[idx][["text", "like_count"]].copy()
    out.insert(1, "kemiripan", np.round(sims[idx], 2))
    return out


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
if lang == "id":
    st.sidebar.info("Data bahasa Indonesia lebih kecil (4.730 komentar) dan sangat informal, sehingga topiknya "
                    "kurang tegas dibanding bahasa Inggris. Lihat tab Evaluasi.")

st.title("Topik Pembicaraan Penonton YouTube tentang GTA VI Setelah Rilis")
tab_pred, tab_upload, tab_dash, tab_eval, tab_about = st.tabs(
    ["Prediksi teks", "Upload file", "Dashboard topik", "Evaluasi", "Tentang"]
)

# ---------------------------------------------------------------------------
# Tab 1 - prediksi satu teks
# ---------------------------------------------------------------------------
with tab_pred:
    mode = st.radio("Model yang dipakai", ["Otomatis sesuai bahasa komentar", "Ikuti bahasa di sidebar"],
                    horizontal=True)
    example = ("The story is great but the game keeps crashing on my PS5" if lang == "en"
               else "grafisnya keren banget tapi harganya mahal, nunggu versi pc aja")
    text = st.text_area("Tulis komentar tentang GTA VI", value=example, height=110)
    if st.button("Tentukan topik", type="primary"):
        use_lang = lang
        detected = guess_language(text)
        if mode.startswith("Otomatis"):
            if detected in langs:
                use_lang = detected
                st.info(f"Komentar terdeteksi berbahasa **{LANG_NAMES[detected]}**, jadi dipakai model "
                        f"bahasa {LANG_NAMES[detected]}.")
            else:
                st.info(f"Bahasa komentar tidak bisa dipastikan, jadi dipakai model bahasa {LANG_NAMES[lang]} "
                        "(sesuai sidebar).")
        elif detected in ("en", "id") and detected != lang:
            st.warning(f"Komentar terdeteksi berbahasa {LANG_NAMES[detected]}, tetapi model yang dipakai "
                       f"{LANG_NAMES[lang]}. Hasil bisa meleset; pilih mode Otomatis.")
        b = load_bundle(use_lang)
        m = b["meta"]
        light, clean = preprocess_new_text(text, use_lang)
        if not clean.strip():
            st.error("Setelah preprocessing, tidak ada kata bermakna yang tersisa. Coba komentar yang lebih panjang.")
        else:
            try:
                emb = embed(b, [light])
                c = int(predict(b, [light], [clean], emb=emb)[0])
            except Exception as e:  # mis. model embedding gagal diunduh
                st.error(f"Gagal memprediksi: {e}")
                st.stop()
            scores = topic_scores(b, emb[0] if emb is not None else None)
            level, ranked = confidence_label(c, scores)
            st.subheader(f"Topik: {cluster_name(m, c)}")
            if level:
                msg = {"tinggi": "Keyakinan **tinggi**: komentar jelas paling dekat dengan topik ini.",
                       "sedang": "Keyakinan **sedang**: komentar juga cukup dekat dengan topik lain (lihat di bawah).",
                       "rendah": "Keyakinan **rendah**: komentar ini tidak jelas masuk topik mana. Biasanya karena "
                                 "terlalu pendek atau membahas hal di luar topik-topik yang ada."}[level]
                (st.success if level == "tinggi" else st.warning)(msg)
            if len(clean.split()) <= 2:
                st.caption("Komentar sangat pendek setelah preprocessing, jadi prediksinya kurang andal.")
            col1, col2 = st.columns([1, 1])
            with col1:
                st.markdown("**Teks setelah preprocessing**")
                st.code(clean)
                if c != -1:
                    st.markdown("**Kata kunci topik**")
                    st.write(", ".join(m["top_words"].get(str(c), [])))
                    row = next((r for r in m["likes"] if r["cluster"] == c), None)
                    if row and "rasio_likes_vs_komentar" in row:
                        st.metric("Rasio likes topik ini (> 1 = lebih disetujui)",
                                  f"{row['rasio_likes_vs_komentar']:.2f}")
                if ranked:
                    st.markdown("**Kemiripan dengan 3 topik terdekat**")
                    top3 = pd.DataFrame([{"topik": cluster_name(m, t), "kemiripan": round(v, 3)} for t, v in ranked[:3]])
                    st.dataframe(top3, width="stretch", hide_index=True)
            with col2:
                wc = os.path.join(b["dir"], "wordclouds", f"{c}.png")
                if os.path.exists(wc):
                    st.image(wc, caption="Word cloud topik")
            sim = similar_comments(b, clean, c)
            if len(sim):
                st.markdown("**Komentar yang paling mirip di topik ini**")
                st.dataframe(sim, width="stretch", hide_index=True)
            else:
                st.markdown("**Contoh komentar di topik ini**")
                st.caption("Tidak ada komentar yang kata-katanya cukup mirip, jadi ditampilkan contoh komentar "
                           "yang paling mewakili topik.")
                for t in m["representative_docs"].get(str(c), [])[:3]:
                    st.markdown(f"- {t[:200]}")

# ---------------------------------------------------------------------------
# Tab 2 - upload file
# ---------------------------------------------------------------------------
with tab_upload:
    st.write("Upload file CSV yang punya satu kolom berisi teks komentar.")
    up = st.file_uploader("File CSV", type=["csv"])
    if up is not None:
        data = pd.read_csv(up)
        col = st.selectbox("Kolom teks", data.columns)
        c1, c2 = st.columns(2)
        max_rows = c1.number_input("Jumlah baris yang diproses", min_value=10, max_value=2000,
                                   value=min(300, len(data)), step=50,
                                   help="Dibatasi agar aplikasi tidak kehabisan memori di server gratis.")
        auto = c2.checkbox("Deteksi bahasa per baris (otomatis)", value=True)
        if len(data) > max_rows:
            st.caption(f"File berisi {len(data):,} baris; yang diproses {int(max_rows):,} baris pertama.")
        if st.button("Proses file", type="primary"):
            data = data.head(int(max_rows)).copy()
            texts = data[col].fillna("").astype(str).tolist()
            langs_row = [(guess_language(t) if auto else None) or lang for t in texts]
            langs_row = [l if l in langs else lang for l in langs_row]
            labels = np.full(len(texts), -2)
            names = ["(teks terlalu pendek)"] * len(texts)
            bar = st.progress(0.0, text="Memproses...")
            done, step = 0, 64
            for l in sorted(set(langs_row)):
                b = load_bundle(l)
                idx = [i for i, x in enumerate(langs_row) if x == l]
                pre = {i: preprocess_new_text(texts[i], l) for i in idx}
                ok = [i for i in idx if pre[i][1].strip()]
                for k in range(0, len(ok), step):
                    chunk = ok[k:k + step]
                    pred = predict(b, [pre[i][0] for i in chunk], [pre[i][1] for i in chunk])
                    for i, p in zip(chunk, pred):
                        labels[i] = int(p)
                        names[i] = cluster_name(b["meta"], p)
                    done += len(chunk)
                    bar.progress(min(done / max(len(texts), 1), 1.0), text=f"Memproses {done}/{len(texts)}...")
            bar.empty()
            data["bahasa"] = [LANG_NAMES[l] for l in langs_row]
            data["topik_id"] = labels
            data["topik"] = names
            st.dataframe(data[[col, "bahasa", "topik"]], width="stretch", hide_index=True)
            dist = data.groupby(["bahasa", "topik"]).size().reset_index(name="jumlah")
            st.altair_chart(alt.Chart(dist).mark_bar().encode(
                x="jumlah:Q", y=alt.Y("topik:N", sort="-x"), color="bahasa:N",
                tooltip=["bahasa", "topik", "jumlah"]), width="stretch")
            st.download_button("Download hasil (CSV)", data.to_csv(index=False).encode("utf-8"),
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
    titles = {"s4": "Skenario 4 - Jumlah cluster (menentukan k)", "s1": "Skenario 1 - Variasi preprocessing",
              "s2": "Skenario 2 - Ekstraksi fitur", "s3": "Skenario 3 - Algoritma"}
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
            teks = INTERPRETASI.get(lang, {}).get(key)
            if teks:
                st.markdown("**Interpretasi:** " + teks)
    if not found:
        st.info("Belum ada hasil skenario. Jalankan notebook 03 untuk bahasa ini.")
    if INTERPRETASI.get(lang, {}).get("final"):
        st.subheader("Kesimpulan model final")
        st.markdown(INTERPRETASI[lang]["final"])
    st.subheader("Perbandingan dua bahasa")
    st.markdown(PERBANDINGAN)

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
