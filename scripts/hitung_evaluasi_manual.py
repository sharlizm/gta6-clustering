"""
Menghitung hasil evaluasi manual (validasi oleh manusia) dari results/evaluasi_manual_<lang>.csv.

Cara mengisi file CSV (Excel/Google Sheets):
  - kolom `sesuai`: isi 1 jika komentar memang membahas topik di kolom `topik_model`, 0 jika tidak.
  - kolom `topik_yang_lebih_tepat` (opsional): nama topik lain yang lebih cocok, atau "tidak ada".
  - Sebaiknya dinilai oleh minimal 2 anggota secara terpisah, lalu perbedaannya didiskusikan.

Jalankan:
    python scripts/hitung_evaluasi_manual.py
"""
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

for lang in ("en", "id"):
    path = os.path.join(ROOT, "results", f"evaluasi_manual_{lang}.csv")
    if not os.path.exists(path):
        continue
    df = pd.read_csv(path)
    df = df[pd.to_numeric(df["sesuai"], errors="coerce").notna()]
    if df.empty:
        print(f"[{lang}] kolom 'sesuai' belum diisi.")
        continue
    df["sesuai"] = df["sesuai"].astype(int)
    per_topic = df.groupby("topik_model")["sesuai"].agg(dinilai="count", sesuai="sum")
    per_topic["persen_sesuai"] = (per_topic["sesuai"] / per_topic["dinilai"] * 100).round(1)
    print(f"\n===== {lang}: {df['sesuai'].mean():.1%} komentar dinilai sesuai topiknya ({len(df)} komentar) =====")
    print(per_topic.sort_values("persen_sesuai").to_string())
    per_topic.to_csv(os.path.join(ROOT, "results", f"hasil_evaluasi_manual_{lang}.csv"))
