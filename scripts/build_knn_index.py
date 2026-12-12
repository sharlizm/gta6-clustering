"""
Langkah tambahan setelah notebook 04: siapkan prediksi k-nearest neighbors (kNN) untuk Streamlit.

Kenapa perlu?
  Model BERTopic disimpan dengan format safetensors. Format ini TIDAK menyimpan UMAP dan K-Means yang
  dipakai saat membentuk cluster, sehingga saat dimuat ulang BERTopic menebak topik komentar baru dengan
  cosine ke rata-rata (centroid) tiap topik di ruang embedding asli. Cara itu tidak sama dengan cara
  cluster dibentuk, sehingga prediksi sering meleset.
  Solusinya: topik komentar baru ditentukan dari mayoritas topik k komentar data latih yang paling
  mirip maknanya (kNN). Untuk itu Streamlit butuh embedding seluruh komentar data latih.

Yang dilakukan script ini, untuk tiap bahasa:
  1. Memuat embedding data latih (data/processed/embeddings_<lang>.npy, dibuat notebook 03/04).
  2. Mengecek urutannya sama dengan models/<lang>/docs_clusters.csv.
  3. Mengukur KONSISTENSI prediksi terhadap label hasil clustering:
       - cara lama (cosine ke centroid topik), dan
       - cara baru (kNN, validasi silang 5-fold, komentar yang diuji tidak ikut menjadi tetangganya).
  4. Menyimpan models/<lang>/doc_embeddings.npy (float16, dipakai Streamlit) dan models/<lang>/knn_eval.json.

Jalankan di Colab (folder project di Google Drive):
    !python scripts/build_knn_index.py
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
K = 15


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-12, None)


def knn_vote(query, base, base_labels, n_topics, k=K, exclude_self_idx=None):
    """Voting berbobot cosine dari k tetangga terdekat. Diproses per batch agar hemat memori."""
    preds, shares = [], []
    for start in range(0, len(query), 1024):
        sims = query[start:start + 1024] @ base.T
        if exclude_self_idx is not None:
            rows = np.arange(sims.shape[0])
            sims[rows, exclude_self_idx[start:start + 1024]] = -np.inf
        idx = np.argpartition(-sims, k, axis=1)[:, :k]
        w = np.take_along_axis(sims, idx, axis=1).clip(min=0)
        lab = base_labels[idx]
        votes = np.zeros((sims.shape[0], n_topics), dtype=np.float32)
        for j in range(k):
            np.add.at(votes, (np.arange(sims.shape[0]), lab[:, j]), w[:, j])
        preds.append(votes.argmax(axis=1))
        shares.append(votes.max(axis=1) / np.clip(votes.sum(axis=1), 1e-12, None))
    return np.concatenate(preds), np.concatenate(shares)


def topic_centroids(lang):
    path = os.path.join(ROOT, "models", lang, "bertopic", "topic_embeddings.safetensors")
    from safetensors.numpy import load_file

    tensors = load_file(path)
    return normalize(next(iter(tensors.values())))


def run(lang):
    docs = pd.read_csv(os.path.join(ROOT, "models", lang, "docs_clusters.csv"))
    emb_path = os.path.join(ROOT, "data", "processed", f"embeddings_{lang}.npy")
    if not os.path.exists(emb_path):
        print(f"[{lang}] {emb_path} tidak ditemukan. Jalankan dulu notebook 03/04 untuk bahasa ini.")
        return None
    emb = normalize(np.load(emb_path))
    if len(emb) != len(docs):
        raise SystemExit(f"[{lang}] Jumlah embedding ({len(emb)}) beda dengan dokumen ({len(docs)}).")

    processed = pd.read_csv(os.path.join(ROOT, "data", "processed", f"comments_{lang}.csv"))
    same = (processed["text_light"].fillna("").values == docs["text"].fillna("").values).mean()
    if same < 0.99:
        raise SystemExit(f"[{lang}] Urutan embedding tidak cocok dengan docs_clusters.csv ({same:.1%} sama).")

    labels = docs["cluster"].values.astype(int)
    if (labels < 0).any():
        raise SystemExit(f"[{lang}] Ada label outlier (-1); script ini untuk model tanpa outlier (bertopic_k).")
    n_topics = labels.max() + 1

    # cara lama: cosine ke centroid topik (yang dilakukan BERTopic setelah dimuat ulang)
    cent = topic_centroids(lang)
    centroid_pred = (emb @ cent.T).argmax(axis=1)
    centroid_acc = float((centroid_pred == labels).mean())

    # cara baru: kNN, validasi silang 5-fold
    rng = np.random.RandomState(42)
    fold = rng.randint(0, 5, len(labels))
    knn_pred = np.zeros_like(labels)
    knn_share = np.zeros(len(labels), dtype=np.float32)
    for f in range(5):
        test, train = np.where(fold == f)[0], np.where(fold != f)[0]
        p, s = knn_vote(emb[test], emb[train], labels[train], n_topics)
        knn_pred[test], knn_share[test] = p, s
    knn_acc = float((knn_pred == labels).mean())

    per_topic = []
    names = json.load(open(os.path.join(ROOT, "models", lang, "meta.json"), encoding="utf-8"))["cluster_names"]
    for c in range(n_topics):
        m = labels == c
        per_topic.append({"cluster": c, "nama": names.get(str(c), str(c)), "jumlah": int(m.sum()),
                          "konsistensi_centroid": round(float((centroid_pred[m] == c).mean()), 3),
                          "konsistensi_knn": round(float((knn_pred[m] == c).mean()), 3)})

    out_dir = os.path.join(ROOT, "models", lang)
    np.save(os.path.join(out_dir, "doc_embeddings.npy"), emb.astype(np.float16))
    report = {"k": K, "n_docs": int(len(labels)), "konsistensi_centroid": round(centroid_acc, 4),
              "konsistensi_knn_5fold": round(knn_acc, 4),
              "rata_rata_proporsi_suara_knn": round(float(knn_share.mean()), 4), "per_topik": per_topic}
    with open(os.path.join(out_dir, "knn_eval.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)

    print(f"\n===== {lang} ({len(labels):,} komentar) =====")
    print(f"Konsistensi cara lama (centroid) : {centroid_acc:.1%}")
    print(f"Konsistensi cara baru (kNN, k={K}): {knn_acc:.1%}  (validasi silang 5-fold)")
    print(pd.DataFrame(per_topic).to_string(index=False))
    size = os.path.getsize(os.path.join(out_dir, "doc_embeddings.npy")) / 1e6
    print(f"-> models/{lang}/doc_embeddings.npy ({size:.1f} MB) dan models/{lang}/knn_eval.json tersimpan")
    return report


if __name__ == "__main__":
    for lang in ("en", "id"):
        run(lang)
