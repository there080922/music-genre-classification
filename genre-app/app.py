import html
import os
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from database import HistoryDatabase
from prediction import predict_audio


MODEL_PATH = APP_DIR / "models" / "genre_model.joblib"
DB_PATH = APP_DIR / "riwayat_prediksi.db"
DATASET_ROOT = ROOT_DIR / "dataset"
DATASET_PATH = (
    DATASET_ROOT / "genres_original"
    if (DATASET_ROOT / "genres_original").exists()
    else DATASET_ROOT
)
RESULTS_PATH = ROOT_DIR / "results" / "evaluation" / "model_comparison.csv"
CONFUSION_MATRIX_PATH = ROOT_DIR / "results" / "evaluation" / "best_confusion_matrix.csv"
ALLOWED_EXT = ["wav", "mp3", "ogg", "flac"]
MAX_MB = 10

st.set_page_config(
    page_title="Klasifikasi Genre Musik",
    page_icon="🎼",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #142238;
        --muted: #65748b;
        --teal: #0e9488;
        --line: #e4eaf1;
    }

    .stApp {
        background: #f4f7fb;
        color: var(--ink);
    }

    [data-testid="stHeader"] {
        background: rgba(244, 247, 251, 0.88);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1280px;
        padding: 2rem 2.4rem 3.5rem;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101c30 0%, #14253d 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.07);
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] label p {
        color: #eaf1fa !important;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #91a4bc !important;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.35rem;
    }

    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid var(--line);
        border-radius: 16px;
        padding: 1.05rem 1.15rem;
        box-shadow: 0 5px 18px rgba(20, 34, 56, 0.045);
        min-height: 112px;
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted);
        font-size: 0.82rem;
        font-weight: 600;
    }

    [data-testid="stMetricValue"] {
        color: var(--ink);
        font-size: 1.55rem;
        font-weight: 700;
    }

    .brand {
        padding: 1rem 0 1.4rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid rgba(255, 255, 255, 0.12);
    }

    .brand-mark {
        display: inline-flex;
        width: 42px;
        height: 42px;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.8rem;
        border: 1px solid rgba(94, 234, 212, 0.28);
        border-radius: 13px;
        background: rgba(20, 184, 166, 0.14);
        color: #5eead4;
        font-size: 1.25rem;
    }

    .brand-name {
        margin: 0;
        color: #f7fbff;
        font-size: 1.12rem;
        font-weight: 750;
        letter-spacing: -0.02em;
    }

    .brand-caption {
        margin: 0.38rem 0 0;
        color: #9fb0c5;
        font-size: 0.78rem;
        line-height: 1.5;
    }

    .page-hero {
        margin: 0 0 1.5rem;
        padding: 1.8rem 2rem;
        border: 1px solid rgba(124, 189, 199, 0.16);
        border-radius: 20px;
        background:
            radial-gradient(circle at 90% 15%, rgba(20, 184, 166, 0.20), transparent 30%),
            linear-gradient(115deg, #101c30 0%, #1a3551 100%);
        box-shadow: 0 12px 30px rgba(20, 34, 56, 0.10);
    }

    .hero-eyebrow {
        margin-bottom: 0.55rem;
        color: #68ded0;
        font-size: 0.72rem;
        font-weight: 750;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }

    div.page-hero h1.hero-title {
        margin: 0;
        color: #f8fbff !important;
        font-size: clamp(1.65rem, 3vw, 2.3rem);
        font-weight: 760;
        letter-spacing: -0.04em;
        line-height: 1.18;
    }

    .hero-description {
        max-width: 720px;
        margin: 0.65rem 0 0;
        color: #c1d0df;
        font-size: 0.98rem;
        line-height: 1.65;
    }

    .section-heading {
        margin: 1.5rem 0 0.8rem;
        color: var(--ink);
        font-size: 1.1rem;
        font-weight: 720;
        letter-spacing: -0.02em;
    }

    .section-caption {
        margin: -0.4rem 0 1rem;
        color: var(--muted);
        font-size: 0.88rem;
    }

    .surface-card {
        height: 100%;
        padding: 1.15rem 1.25rem;
        border: 1px solid var(--line);
        border-radius: 16px;
        background: #ffffff;
        box-shadow: 0 5px 18px rgba(20, 34, 56, 0.04);
    }

    .surface-card h3 {
        margin: 0 0 0.45rem;
        color: var(--ink);
        font-size: 0.98rem;
        font-weight: 700;
    }

    .surface-card p {
        margin: 0;
        color: var(--muted);
        font-size: 0.88rem;
        line-height: 1.6;
    }

    .result-card {
        margin: 0.8rem 0 1.15rem;
        padding: 1.3rem 1.5rem;
        border: 1px solid #bce7df;
        border-radius: 16px;
        background: linear-gradient(110deg, #effcf8, #ffffff);
    }

    .result-label {
        color: #55736f;
        font-size: 0.8rem;
        font-weight: 650;
    }

    .result-value {
        margin-top: 0.25rem;
        color: #0b625d;
        font-size: 1.8rem;
        font-weight: 780;
        letter-spacing: -0.035em;
    }

    .stButton > button,
    .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 650;
        transition: transform 120ms ease, box-shadow 120ms ease;
    }

    .stButton > button[kind="primary"] {
        border: 1px solid #0e8178;
        background: #0e9488;
        color: #ffffff;
    }

    .stButton > button:hover,
    .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 5px 14px rgba(14, 148, 136, 0.16);
    }

    [data-testid="stFileUploaderDropzone"] {
        border: 1px dashed #9ab8c5;
        border-radius: 14px;
        background: #fbfdff;
    }

    [data-testid="stDataFrame"] {
        overflow: hidden;
        border: 1px solid var(--line);
        border-radius: 12px;
    }

    div[data-testid="stTabs"] button {
        font-weight: 650;
    }

    @media (max-width: 720px) {
        [data-testid="stMainBlockContainer"] {
            padding: 1.2rem 1rem 2.5rem;
        }

        .page-hero {
            padding: 1.35rem 1.25rem;
            border-radius: 16px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_saved_artifact(path, modified_ns):
    return joblib.load(path)


def load_artifact():
    if not MODEL_PATH.exists():
        return None
    return load_saved_artifact(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)


def render_header(title, description, eyebrow="MUSIC GENRE INTELLIGENCE"):
    st.markdown(
        f"""
        <div class="page-hero">
            <div class="hero-eyebrow">{html.escape(eyebrow)}</div>
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-description">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section(title, caption=None):
    st.markdown(
        f'<div class="section-heading">{html.escape(title)}</div>',
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(
            f'<div class="section-caption">{html.escape(caption)}</div>',
            unsafe_allow_html=True,
        )


def audio_files_in(folder):
    return [
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".wav"
    ]


def display_model_name(value):
    return str(value).replace("_", " ").title()


def format_probabilities(classes, probabilities):
    return pd.DataFrame({
        "Genre": [str(value).capitalize() for value in classes],
        "Probabilitas": (probabilities * 100).round(2),
    }).sort_values("Probabilitas", ascending=False)


history = HistoryDatabase(DB_PATH)
artifact = load_artifact()

with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <div class="brand-mark">♫</div>
            <p class="brand-name">Genre Studio</p>
            <p class="brand-caption">Analitik audio dan klasifikasi genre musik</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigasi",
        ["Dashboard", "Klasifikasi Musik", "Evaluasi Model", "Riwayat"],
    )
    st.markdown(
        '<div style="margin-top:2rem;color:#91a4bc;font-size:.76rem;">'
        "MFCC · CHROMA · SVM"
        "</div>",
        unsafe_allow_html=True,
    )


if page == "Dashboard":
    render_header(
        "Klasifikasi Genre Musik",
        "Temukan karakter musik melalui analisis MFCC, Chroma, dan Support Vector Machine.",
        "MUSIC GENRE INTELLIGENCE",
    )

    genre_folders = (
        sorted(folder for folder in DATASET_PATH.iterdir() if folder.is_dir())
        if DATASET_PATH.exists()
        else []
    )
    file_count = sum(len(audio_files_in(folder)) for folder in genre_folders)

    if artifact:
        best_name = (
            "Late Fusion"
            if artifact.get("type") == "late"
            else display_model_name(artifact.get("experiment", "Model terlatih"))
        )
        evaluation = artifact.get("evaluation", {})
        best_f1 = float(evaluation.get("f1", 0.0)) if evaluation else 0.0
    else:
        best_name = "Belum tersedia"
        best_f1 = 0.0

    metric_columns = st.columns(4)
    metric_columns[0].metric("File Audio", f"{file_count:,}")
    metric_columns[1].metric("Genre Musik", len(genre_folders))
    metric_columns[2].metric("Model Terbaik", best_name)
    metric_columns[3].metric(
        "F1-Score Macro",
        f"{best_f1:.1%}" if artifact else "Belum tersedia",
    )

    render_section("Ikhtisar dataset", "Distribusi audio yang tersedia untuk proses pembelajaran.")
    with st.container(border=True):
        st.markdown("**Jumlah file per genre**")
        if genre_folders:
            distribution = pd.DataFrame({
                "Genre": [folder.name.capitalize() for folder in genre_folders],
                "Jumlah audio": [len(audio_files_in(folder)) for folder in genre_folders],
            }).set_index("Genre")
            st.bar_chart(distribution, color="#15998d", height=310)
        else:
            st.info("Dataset belum ditemukan di folder dataset.")

    if artifact is None:
        st.warning("Model belum tersedia. Jalankan ekstraksi fitur dan training terlebih dahulu.")


elif page == "Klasifikasi Musik":
    render_header(
        "Klasifikasi Musik",
        "Unggah audio untuk memperoleh prediksi genre dan melihat kontribusi masing-masing fitur.",
        "ANALISIS AUDIO",
    )

    if artifact is None:
        st.error("Model belum tersedia. Training perlu dijalankan sebelum klasifikasi.")
        st.code(
            "cd D:\\music-genre-classification\n"
            ".\\genre-app\\.venv\\Scripts\\python.exe genre-app\\train.py",
            language="powershell",
        )
    else:
        uploaded = st.file_uploader(
            "Pilih file audio",
            type=ALLOWED_EXT,
            help="Format yang didukung: WAV, MP3, OGG, FLAC. Maksimal 10 MB.",
        )
        if uploaded:
            size_mb = uploaded.size / (1024 * 1024)
            if size_mb > MAX_MB:
                st.error(f"Ukuran file {size_mb:.1f} MB melebihi batas {MAX_MB} MB.")
            else:
                st.audio(uploaded)

        if uploaded and uploaded.size <= MAX_MB * 1024 * 1024:
            if st.button("Analisis Genre", type="primary", use_container_width=True):
                suffix = Path(uploaded.name).suffix or ".wav"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                    temp.write(uploaded.getvalue())
                    temp_path = temp.name
                try:
                    with st.spinner("Menganalisis karakteristik audio..."):
                        classes, probabilities, detail, duration = predict_audio(
                            temp_path, artifact
                        )
                    idx = int(probabilities.argmax())
                    genre = str(classes[idx])
                    confidence = float(probabilities[idx])
                    model_name = str(artifact.get("experiment", "Model terlatih"))
                    history.insert(uploaded.name, genre, confidence, model_name)

                    render_section("Hasil analisis")
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div class="result-label">GENRE PALING MUNGKIN</div>
                            <div class="result-value">{html.escape(genre.capitalize())}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    result_columns = st.columns(3)
                    result_columns[0].metric("Keyakinan model", f"{confidence:.1%}")
                    result_columns[1].metric("Durasi audio", f"{duration:.1f} detik")
                    result_columns[2].metric(
                        "Model digunakan",
                        display_model_name(model_name),
                    )

                    render_section(
                        "Probabilitas per fitur",
                        "Bandingkan distribusi prediksi dari setiap jalur klasifikasi.",
                    )
                    detail_tabs = st.tabs([name.upper() for name in detail])
                    for tab, (feature_name, values) in zip(detail_tabs, detail.items()):
                        with tab:
                            table = format_probabilities(classes, values)
                            st.bar_chart(
                                table.set_index("Genre"),
                                color="#15998d",
                                height=300,
                            )
                            st.dataframe(
                                table,
                                hide_index=True,
                                use_container_width=True,
                            )
                    st.success("Prediksi tersimpan di riwayat klasifikasi.")
                except Exception as error:
                    st.error(f"Audio tidak dapat diproses: {error}")
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)


elif page == "Evaluasi Model":
    render_header(
        "Evaluasi Model",
        "Bandingkan kinerja model menggunakan validasi silang berbasis grup file audio.",
        "HASIL EKSPERIMEN",
    )
    if not RESULTS_PATH.exists():
        st.warning("Hasil evaluasi belum tersedia. Jalankan proses training terlebih dahulu.")
    else:
        comparison = pd.read_csv(RESULTS_PATH)
        valid = comparison.dropna(subset=["f1"])
        if valid.empty:
            st.info("Belum ada hasil evaluasi yang dapat ditampilkan.")
        else:
            best = valid.loc[valid["f1"].idxmax()]
            metric_columns = st.columns(4)
            metric_columns[0].metric("Eksperimen", len(valid))
            metric_columns[1].metric("Model Terbaik", display_model_name(best["experiment"]))
            metric_columns[2].metric("Accuracy", f"{float(best['accuracy']):.1%}")
            metric_columns[3].metric("F1-Score Macro", f"{float(best['f1']):.1%}")

            ranked = valid.sort_values("f1", ascending=False)
            runner_up = ranked.iloc[1] if len(ranked) > 1 else None
            rationale = (
                f"Model **{display_model_name(best['experiment'])}** dipilih dan digunakan "
                f"untuk klasifikasi karena memperoleh F1-Score Macro tertinggi "
                f"({float(best['f1']):.2%}) dari 10 eksperimen. "
                "Late Fusion merata-ratakan probabilitas dua SVM RBF terpisah: "
                "satu memakai MFCC dan satu memakai Chroma."
            )
            if runner_up is not None:
                difference = (float(best["f1"]) - float(runner_up["f1"])) * 100
                rationale += (
                    f" Skornya unggul {difference:.2f} poin persentase dibanding "
                    f"peringkat kedua, {display_model_name(runner_up['experiment'])} "
                    f"({float(runner_up['f1']):.2%})."
                )
            st.info(rationale)

            render_section(
                "Perbandingan eksperimen",
                "Nilai merupakan rata-rata hasil lima fold; pembagian dilakukan berdasarkan identitas audio.",
            )
            metric_labels = {
                "f1": "F1-Score Macro",
                "accuracy": "Accuracy",
                "precision": "Precision Macro",
                "recall": "Recall Macro",
            }
            chosen_metric = st.selectbox(
                "Metrik untuk grafik",
                list(metric_labels),
                format_func=lambda value: metric_labels[value],
            )
            chart_data = valid.sort_values(chosen_metric).set_index("experiment")
            st.bar_chart(
                chart_data[[chosen_metric]],
                color="#15998d",
                height=360,
            )

            display_data = valid[
                ["experiment", "feature", "kernel", "accuracy", "precision", "recall", "f1"]
            ].copy()
            display_data.columns = [
                "Eksperimen",
                "Fitur",
                "Kernel",
                "Accuracy",
                "Precision Macro",
                "Recall Macro",
                "F1-Score Macro",
            ]
            for column in display_data.columns[3:]:
                display_data[column] = display_data[column].map(
                    lambda value: f"{value:.1%}"
                )
            st.dataframe(
                display_data.sort_values("F1-Score Macro", ascending=False),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Angka evaluasi berasal dari hasil training dataset lokal; tidak ada nilai sintetis."
            )

            render_section(
                "Confusion matrix",
                "Ringkasan prediksi out-of-fold model terbaik pada seluruh lima fold.",
            )
            if CONFUSION_MATRIX_PATH.exists():
                matrix = pd.read_csv(CONFUSION_MATRIX_PATH, index_col=0)
                matrix.index = matrix.index.map(str.capitalize)
                matrix.columns = [str(column).capitalize() for column in matrix.columns]
                st.caption(
                    "Baris menunjukkan genre aktual, kolom menunjukkan genre prediksi. "
                    "Nilai diagonal adalah prediksi yang tepat; setiap baris berisi segmen "
                    "audio yang file sumbernya tidak dipakai untuk melatih fold tersebut."
                )
                max_count = max(int(matrix.to_numpy().max()), 1)

                def shade_matrix_cell(value):
                    intensity = 0.08 + 0.72 * float(value) / max_count
                    text_color = "#ffffff" if intensity > 0.42 else "#142238"
                    return (
                        f"background-color: rgba(14, 148, 136, {intensity:.2f}); "
                        f"color: {text_color};"
                    )

                st.dataframe(
                    matrix.style.map(shade_matrix_cell).format("{:,.0f}"),
                    use_container_width=True,
                )
            else:
                st.warning(
                    "Confusion matrix belum dibuat. Jalankan "
                    "`python genre-app\\train.py --confusion-only` dari folder proyek."
                )

            download_columns = st.columns(2)
            download_columns[0].download_button(
                "Unduh hasil evaluasi (CSV)",
                data=valid.to_csv(index=False).encode("utf-8-sig"),
                file_name="evaluasi_model.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if CONFUSION_MATRIX_PATH.exists():
                download_columns[1].download_button(
                    "Unduh confusion matrix (CSV)",
                    data=CONFUSION_MATRIX_PATH.read_bytes(),
                    file_name="confusion_matrix_model_terbaik.csv",
                    mime="text/csv",
                    use_container_width=True,
                )


elif page == "Riwayat":
    render_header(
        "Riwayat Klasifikasi",
        "Cari, tinjau, dan unduh rekam jejak analisis audio.",
        "AKTIVITAS PREDIKSI",
    )
    search = st.text_input(
        "Cari riwayat",
        placeholder="Ketik nama file, genre, atau model...",
    )
    rows = history.fetch_all(search)
    if not rows:
        st.info("Belum ada riwayat yang cocok dengan pencarian.")
    else:
        dataframe = pd.DataFrame(rows)
        metric_columns = st.columns(3)
        metric_columns[0].metric("Jumlah prediksi", len(rows))
        metric_columns[1].metric(
            "Genre berbeda",
            dataframe["genre_prediksi"].nunique(),
        )
        metric_columns[2].metric(
            "Probabilitas rata-rata",
            f"{dataframe['probabilitas'].mean():.1%}",
        )
        dataframe["probabilitas"] = (
            dataframe["probabilitas"] * 100
        ).round(2).astype(str) + "%"
        dataframe.columns = [
            "ID",
            "Nama file",
            "Genre",
            "Keyakinan",
            "Model",
            "Waktu",
        ]
        st.dataframe(dataframe, hide_index=True, use_container_width=True)
        action_columns = st.columns([1, 1, 3])
        action_columns[0].download_button(
            "Unduh CSV",
            data=pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig"),
            file_name="riwayat_klasifikasi.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if action_columns[1].button("Hapus riwayat", use_container_width=True):
            history.clear()
            st.rerun()
