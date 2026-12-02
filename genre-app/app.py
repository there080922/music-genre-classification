"""
Antarmuka Web Klasifikasi Genre Musik (MFCC + Chroma + SVM)
Jalankan dengan: streamlit run app.py
"""
import os
import sqlite3
import tempfile
from datetime import datetime

import joblib
import librosa
import numpy as np
import pandas as pd
import streamlit as st

# ----------------------------- Konfigurasi -----------------------------
SR = 22050                      # sampling rate (sesuai Bab 3.2)
SEG_SEC = 3                     # durasi segmen (detik)
SEG_LEN = SR * SEG_SEC          # 66.150 sampel
N_MFCC = 20
MAX_MB = 10                     # ukuran maksimum berkas (NFR-07)
ALLOWED_EXT = ["wav", "mp3", "ogg", "flac"]
MODEL_PATH = "models/genre_model.joblib"
DB_PATH = "riwayat_prediksi.db"

st.set_page_config(page_title="Klasifikasi Genre Musik", page_icon="🎵", layout="centered")


# ----------------------------- Basis data (SQLite) -----------------------------
def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS riwayat_prediksi (
                id_prediksi    INTEGER PRIMARY KEY AUTOINCREMENT,
                nama_file      TEXT NOT NULL,
                genre_prediksi TEXT NOT NULL,
                probabilitas   REAL NOT NULL,
                waktu_prediksi TEXT NOT NULL
            )
            """
        )


def simpan_riwayat(nama_file, genre, prob):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO riwayat_prediksi (nama_file, genre_prediksi, probabilitas, waktu_prediksi) "
            "VALUES (?, ?, ?, ?)",
            (nama_file, genre, float(prob), datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        )


def baca_riwayat():
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(
            "SELECT id_prediksi, nama_file, genre_prediksi, probabilitas, waktu_prediksi "
            "FROM riwayat_prediksi ORDER BY id_prediksi DESC",
            conn,
        )


def hapus_riwayat():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM riwayat_prediksi")


# ----------------------------- Model -----------------------------
@st.cache_resource
def muat_artefak():
    """
    Artefak yang disimpan dengan joblib (dict). Dua format yang didukung:

    Early fusion / fitur tunggal:
        {"type": "early", "feature": "fusion" | "mfcc" | "chroma",
         "scaler": StandardScaler, "model": SVC(probability=True),
         "classes": [nama genre sesuai urutan label 0-9]}

    Late fusion:
        {"type": "late",
         "scaler_mfcc": ..., "model_mfcc": ...,
         "scaler_chroma": ..., "model_chroma": ...,
         "classes": [...]}
    """
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


# ----------------------------- Pemrosesan audio -----------------------------
def segmentasi(y):
    n = len(y) // SEG_LEN
    return [y[i * SEG_LEN:(i + 1) * SEG_LEN] for i in range(n)]


def ekstrak_fitur(seg):
    """Mengembalikan (mfcc_40, chroma_24) untuk satu segmen 3 detik."""
    mfcc = librosa.feature.mfcc(y=seg, sr=SR, n_mfcc=N_MFCC)
    chroma = librosa.feature.chroma_stft(y=seg, sr=SR)
    f_mfcc = np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])        # 40 dimensi
    f_chroma = np.concatenate([chroma.mean(axis=1), chroma.std(axis=1)])  # 24 dimensi
    return f_mfcc, f_chroma


def prediksi_segmen(art, f_mfcc, f_chroma):
    """Probabilitas 10 genre untuk satu segmen, urutan mengikuti label 0-9."""
    if art["type"] == "late":
        p1 = art["model_mfcc"].predict_proba(art["scaler_mfcc"].transform([f_mfcc]))[0]
        p2 = art["model_chroma"].predict_proba(art["scaler_chroma"].transform([f_chroma]))[0]
        return (p1 + p2) / 2.0  # soft voting, Persamaan 3.1
    feat = art.get("feature", "fusion")
    x = {"mfcc": f_mfcc, "chroma": f_chroma}.get(feat, np.concatenate([f_mfcc, f_chroma]))
    return art["model"].predict_proba(art["scaler"].transform([x]))[0]


def klasifikasi(path, art):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) < SEG_LEN:
        raise ValueError(f"Audio terlalu pendek. Minimal {SEG_SEC} detik.")
    segs = segmentasi(y)
    probs = np.array([prediksi_segmen(art, *ekstrak_fitur(s)) for s in segs])
    rata = probs.mean(axis=0)  # agregasi seluruh segmen menjadi satu hasil per berkas
    return rata, probs, len(y) / SR


# ----------------------------- Antarmuka -----------------------------
init_db()
art = muat_artefak()

st.title("🎵 Klasifikasi Genre Musik")
st.caption("MFCC + Chroma dengan Support Vector Machine (dataset GTZAN, 10 genre)")

if art is None:
    st.error(
        f"Model tidak ditemukan di `{MODEL_PATH}`. Latih model terlebih dahulu "
        "lalu simpan dengan joblib (lihat petunjuk penyimpanan artefak)."
    )
    st.stop()

classes = list(art["classes"])
tab_prediksi, tab_riwayat = st.tabs(["Prediksi", "Riwayat"])

with tab_prediksi:
    st.subheader("1. Unggah audio")
    file = st.file_uploader("Pilih berkas audio (WAV direkomendasikan)", type=ALLOWED_EXT)

    if file is not None:
        ukuran_mb = file.size / (1024 * 1024)
        if ukuran_mb > MAX_MB:
            st.error(f"Ukuran berkas {ukuran_mb:.1f} MB melebihi batas {MAX_MB} MB.")
        else:
            st.audio(file)
            st.subheader("2. Prediksi")
            if st.button("Prediksi Genre", type="primary"):
                suffix = os.path.splitext(file.name)[1]
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(file.getbuffer())
                    tmp_path = tmp.name
                try:
                    with st.spinner("Memproses audio dan mengekstraksi fitur..."):
                        rata, per_seg, durasi = klasifikasi(tmp_path, art)
                except Exception as e:
                    st.error(f"Berkas tidak dapat diproses: {e}")
                else:
                    idx = int(np.argmax(rata))
                    genre, conf = classes[idx], float(rata[idx])
                    simpan_riwayat(file.name, genre, conf)

                    st.subheader("3. Hasil")
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Genre prediksi", genre.capitalize())
                    c2.metric("Tingkat keyakinan", f"{conf * 100:.1f}%")
                    c3.metric("Jumlah segmen", per_seg.shape[0])

                    df = pd.DataFrame({"Genre": classes, "Probabilitas": rata}).sort_values(
                        "Probabilitas", ascending=False
                    )
                    st.bar_chart(df.set_index("Genre"))
                    with st.expander("Detail probabilitas per genre"):
                        st.dataframe(
                            df.assign(Probabilitas=(df["Probabilitas"] * 100).round(2).astype(str) + " %"),
                            hide_index=True,
                            use_container_width=True,
                        )
                    with st.expander("Prediksi per segmen (3 detik)"):
                        st.dataframe(
                            pd.DataFrame(
                                {
                                    "Segmen": range(1, per_seg.shape[0] + 1),
                                    "Genre": [classes[i] for i in per_seg.argmax(axis=1)],
                                    "Keyakinan": (per_seg.max(axis=1) * 100).round(1),
                                }
                            ),
                            hide_index=True,
                            use_container_width=True,
                        )
                    st.success("Hasil prediksi disimpan ke riwayat.")
                finally:
                    os.remove(tmp_path)

with tab_riwayat:
    st.subheader("Riwayat prediksi")
    df_r = baca_riwayat()
    if df_r.empty:
        st.info("Belum ada riwayat prediksi.")
    else:
        df_r["probabilitas"] = (df_r["probabilitas"] * 100).round(1).astype(str) + " %"
        st.dataframe(df_r, hide_index=True, use_container_width=True)
        if st.button("Hapus semua riwayat"):
            hapus_riwayat()
            st.rerun()
