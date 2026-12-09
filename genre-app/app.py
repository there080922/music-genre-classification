import hashlib
import html
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
from collections import deque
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
from auth import AuthDatabase
from browser_session import browser_session_storage
from dataset_validation import validate_dataset
from prediction import predict_audio
from model_registry import ModelRegistry


MODEL_PATH = APP_DIR / "models" / "genre_model.joblib"
MODEL_CANDIDATE_DIR = APP_DIR / "models" / "candidates"
MODEL_BACKUP_DIR = APP_DIR / "models" / "backups"
MODEL_REGISTRY_PATH = APP_DIR / "models" / "experiment_registry.sqlite3"
MODEL_REGISTRY = ModelRegistry(MODEL_REGISTRY_PATH)
DB_PATH = APP_DIR / "riwayat_prediksi.db"
DATASET_ROOT = ROOT_DIR / "dataset"
DATASET_PATH = (
    DATASET_ROOT / "genres_original"
    if (DATASET_ROOT / "genres_original").exists()
    else DATASET_ROOT
)
DEFAULT_RESULTS_DIR = ROOT_DIR / "results" / "evaluation"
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
    try:
        return load_saved_artifact(
            str(MODEL_PATH),
            MODEL_PATH.stat().st_mtime_ns,
        )
    except Exception as error:
        st.error(f"Model aktif tidak dapat dimuat: {error}")
        backup_failures = []
        for backup in MODEL_REGISTRY.list_backups():
            backup_path = Path(backup["backup_path"])
            try:
                backup_artifact = load_saved_artifact(
                    str(backup_path),
                    backup_path.stat().st_mtime_ns,
                )
            except Exception as backup_error:
                backup_failures.append(
                    f"{backup_path.name}: {backup_error}"
                )
            else:
                st.warning(
                    "Model cadangan digunakan karena model aktif gagal dimuat. "
                    f"Cadangan: {backup_path.name}"
                )
                return backup_artifact
        if backup_failures:
            st.error("Cadangan gagal dimuat: " + "; ".join(backup_failures))
        else:
            st.error("Belum ada cadangan model yang dapat digunakan.")
        return None


def dataset_output_paths(dataset_path):
    resolved_path = Path(dataset_path).expanduser().resolve()
    if resolved_path == DATASET_PATH.resolve():
        output_dir = ROOT_DIR / "outputs"
        results_dir = DEFAULT_RESULTS_DIR
    else:
        dataset_id = hashlib.sha256(
            str(resolved_path).casefold().encode("utf-8")
        ).hexdigest()[:12]
        output_dir = ROOT_DIR / "outputs" / "datasets" / dataset_id
        results_dir = DEFAULT_RESULTS_DIR / "datasets" / dataset_id
    return {
        "features": output_dir / "features.csv",
        "errors": output_dir / "skipped_files.csv",
        "preprocessing_report": output_dir / "preprocessing_report.json",
        "results_dir": results_dir,
        "comparison": results_dir / "model_comparison.csv",
    }


def current_dataset_path():
    return Path(
        st.session_state.get("operator_dataset_path", str(DATASET_PATH))
    ).expanduser()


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


def run_project_command(label, command):
    try:
        process = subprocess.Popen(
            command,
            cwd=ROOT_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as error:
        st.error(f"{label} tidak dapat dijalankan: {error}")
        return False

    output_lines = deque(maxlen=40)
    with st.status(f"{label} sedang berjalan...", expanded=True) as status:
        log_display = st.empty()
        line_count = 0
        if process.stdout is not None:
            for line in process.stdout:
                output_lines.append(line.rstrip())
                line_count += 1
                if line_count == 1 or line_count % 5 == 0:
                    log_display.code("\n".join(output_lines), language="text")
        return_code = process.wait()
        if output_lines:
            log_display.code("\n".join(output_lines), language="text")
        if return_code:
            status.update(
                label=f"{label} gagal dengan kode keluar {return_code}.",
                state="error",
            )
        else:
            status.update(label=f"{label} selesai.", state="complete")
    if return_code:
        st.error(f"{label} gagal dengan kode keluar {return_code}.")
        return False
    st.success(f"{label} selesai.")
    return True


def build_extraction_command(dataset_path, output_paths, force=False):
    command = [
        sys.executable,
        "-u",
        str(SRC_DIR / "extract_dataset.py"),
        "--dataset",
        str(dataset_path),
        "--output",
        str(output_paths["features"]),
        "--errors",
        str(output_paths["errors"]),
    ]
    if force:
        command.append("--force")
    return command


def build_training_command(
    dataset_path,
    output_paths,
    feature_sets,
    kernels,
    parameters,
):
    command = [
        sys.executable,
        "-u",
        str(APP_DIR / "train.py"),
        "--features",
        str(output_paths["features"]),
        "--model",
        str(MODEL_CANDIDATE_DIR / "latest_best_candidate.joblib"),
        "--candidate-dir",
        str(MODEL_CANDIDATE_DIR),
        "--registry",
        str(MODEL_REGISTRY_PATH),
        "--dataset",
        str(dataset_path),
        "--results",
        str(output_paths["results_dir"]),
    ]
    if feature_sets:
        command.extend(["--feature-sets", *feature_sets])
    if kernels:
        command.extend(["--kernels", *kernels])
    for key, option in (
        ("C", "--C"),
        ("gamma", "--gamma"),
        ("degree", "--degree"),
        ("coef0", "--coef0"),
    ):
        if key in parameters:
            command.extend([option, str(parameters[key])])
    return command


def validate_dataset_for_pipeline(dataset_path):
    try:
        report = validate_dataset(dataset_path)
    except (OSError, ValueError) as error:
        st.error(f"Validasi dataset gagal: {error}")
        return None
    st.session_state["dataset_validation_report"] = report
    if report["invalid_count"]:
        st.warning(
            f"{report['invalid_count']} file bermasalah akan dilewati. "
            "Periksa detailnya pada halaman Manajemen Dataset."
        )
    if not report["trainable"]:
        for issue in report["issues"]:
            st.error(issue)
        return None
    return report


def import_legacy_experiments(registry):
    if registry.has_runs() or not DEFAULT_RESULTS_DIR.joinpath(
        "model_comparison.csv"
    ).is_file():
        return
    legacy_path = DEFAULT_RESULTS_DIR / "model_comparison.csv"
    try:
        results = pd.read_csv(legacy_path)
    except (OSError, ValueError) as error:
        st.error(f"Hasil evaluasi lama tidak dapat dibaca: {error}")
        return
    if "experiment" not in results.columns:
        st.error("CSV evaluasi lama tidak memiliki kolom experiment.")
        return
    legacy_id = f"legacy_{legacy_path.stat().st_mtime_ns}"
    registry.record_legacy_results(
        run_id=legacy_id,
        dataset_path=DATASET_PATH,
        features_path=ROOT_DIR / "outputs" / "features.csv",
        results_path=legacy_path,
        results=results.to_dict(orient="records"),
    )


auth = AuthDatabase(DB_PATH)
developer_username = (
    os.environ.get("GENRE_APP_DEVELOPER_USERNAME", "admin").strip() or "admin"
)
developer_password = os.environ.get("GENRE_APP_DEVELOPER_PASSWORD")
if not developer_password:
    st.error(
        "Password akun pengembang belum dikonfigurasi. Atur environment variable "
        "GENRE_APP_DEVELOPER_PASSWORD "
        "lalu jalankan ulang aplikasi."
    )
    st.stop()

@st.cache_resource
def configure_developer_account(db_path, username, password):
    return AuthDatabase(db_path).configure_developer(username, password)


try:
    configure_developer_account(
        str(DB_PATH), developer_username, developer_password
    )
except (ValueError, sqlite3.IntegrityError) as error:
    st.error(f"Kredensial pengembang tidak dapat dikonfigurasi: {error}")
    st.stop()

session_action = st.session_state.get("browser_session_action", "read")
pending_session_token = st.session_state.get("pending_auth_session_token")
session_state = browser_session_storage(
    session_action,
    token=pending_session_token,
)
if not isinstance(session_state, dict) or not session_state.get("ready"):
    st.stop()
if session_state.get("error"):
    st.error(session_state["error"])
    st.stop()

browser_session_token = session_state.get("token")
if session_action == "set":
    if browser_session_token != pending_session_token:
        st.stop()
    session_user = auth.get_session_user(pending_session_token)
    if session_user is None:
        auth.revoke_session(pending_session_token)
        st.session_state.pop("pending_auth_session_token", None)
        st.session_state["browser_session_action"] = "remove"
        st.rerun()
    st.session_state["authenticated_user"] = session_user
    st.session_state["auth_session_token"] = pending_session_token
    st.session_state.pop("pending_auth_session_token", None)
    st.session_state.pop("browser_session_action", None)
elif session_action == "remove":
    if browser_session_token is not None:
        st.stop()
    st.session_state.pop("authenticated_user", None)
    st.session_state.pop("auth_session_token", None)
    st.session_state.pop("browser_session_action", None)
else:
    if browser_session_token is None:
        st.session_state.pop("authenticated_user", None)
        st.session_state.pop("auth_session_token", None)
    else:
        session_user = auth.get_session_user(browser_session_token)
        if session_user is None:
            auth.revoke_session(browser_session_token)
            st.session_state["browser_session_action"] = "remove"
            st.rerun()
        st.session_state["authenticated_user"] = session_user
        st.session_state["auth_session_token"] = browser_session_token

if "authenticated_user" not in st.session_state:
    st.title("Genre Studio")
    if st.session_state.pop("switch_to_login", False):
        st.session_state["auth_tabs"] = "Login"
    login_tab, signup_tab = st.tabs(
        ["Login", "Daftar akun"],
        key="auth_tabs",
        on_change="rerun",
    )
    with login_tab:
        with st.form("login"):
            login_username = st.text_input("Username")
            login_password = st.text_input("Password", type="password")
            login_submitted = st.form_submit_button("Masuk", type="primary")
        if login_submitted:
            user = auth.authenticate(login_username, login_password)
            if user is None:
                st.error("Username atau password salah.")
            else:
                st.session_state["pending_auth_session_token"] = auth.create_session(
                    user["username"]
                )
                st.session_state["browser_session_action"] = "set"
                st.rerun()
    with signup_tab:
        with st.form("signup"):
            signup_username = st.text_input("Username baru")
            signup_password = st.text_input("Password baru", type="password")
            signup_confirmation = st.text_input(
                "Ulangi password", type="password"
            )
            signup_submitted = st.form_submit_button(
                "Daftar", type="primary"
            )
        if signup_submitted:
            if signup_password != signup_confirmation:
                st.error("Password dan konfirmasi password tidak sama.")
            else:
                try:
                    auth.register_user(signup_username, signup_password)
                except ValueError as error:
                    st.error(str(error))
                except sqlite3.IntegrityError:
                    st.error("Username tersebut sudah digunakan.")
                else:
                    st.success("Akun berhasil dibuat. Silakan login.")
                    st.session_state["switch_to_login"] = True
                    st.rerun()
    st.stop()

authenticated_user = st.session_state.authenticated_user
history = HistoryDatabase(DB_PATH)
operator_dataset_path = current_dataset_path()
operator_paths = dataset_output_paths(operator_dataset_path)
RESULTS_PATH = operator_paths["comparison"]
import_legacy_experiments(MODEL_REGISTRY)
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
    st.caption(
        f"Masuk sebagai {authenticated_user['username']} "
        f"({authenticated_user['role']})"
    )
    pages = ["Dashboard", "Klasifikasi Musik", "Riwayat"]
    if authenticated_user["role"] == "developer":
        pages.extend([
            "Dashboard Peneliti",
            "Manajemen Dataset",
            "Pipeline Penelitian",
            "Evaluasi Model",
            "Riwayat Eksperimen",
            "Manajemen Model",
            "Kelola Pengguna",
            "Ganti Password",
        ])
    page = st.radio("Navigasi", pages)
    st.markdown(
        '<div style="margin-top:2rem;color:#91a4bc;font-size:.76rem;">'
        "MFCC · CHROMA · SVM"
        "</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    if st.button(
        "Logout",
        type="primary",
        use_container_width=True,
        key="logout",
    ):
        auth.revoke_session(st.session_state.get("auth_session_token"))
        st.session_state["browser_session_action"] = "remove"
        st.rerun()


if page == "Dashboard":
    render_header(
        "Klasifikasi Genre Musik",
        "Temukan karakter musik melalui analisis MFCC, Chroma, dan Support Vector Machine.",
        "MUSIC GENRE INTELLIGENCE",
    )

    genre_folders = (
        sorted(
            folder
            for folder in operator_dataset_path.iterdir()
            if folder.is_dir()
        )
        if operator_dataset_path.is_dir()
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
        best_f1 = (
            float(evaluation.get("macro_f1", evaluation.get("f1", 0.0)))
            if evaluation
            else 0.0
        )
    else:
        best_name = "Belum tersedia"
        best_f1 = 0.0

    metric_columns = st.columns(4)
    metric_columns[0].metric("File Audio", f"{file_count:,}")
    metric_columns[1].metric("Genre Musik", len(genre_folders))
    metric_columns[2].metric("Model Aktif", best_name)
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


elif page == "Dashboard Peneliti" and authenticated_user["role"] == "developer":
    render_header(
        "Dashboard Peneliti",
        "Pantau dataset, preprocessing, eksperimen, dan model yang sedang digunakan.",
        "RINGKASAN OPERATOR",
    )
    genre_folders = (
        sorted(
            folder
            for folder in operator_dataset_path.iterdir()
            if folder.is_dir()
        )
        if operator_dataset_path.is_dir()
        else []
    )
    audio_count = sum(len(audio_files_in(folder)) for folder in genre_folders)
    feature_rows = 0
    if operator_paths["features"].is_file():
        feature_rows = len(pd.read_csv(operator_paths["features"]))
    last_runs = MODEL_REGISTRY.list_runs()
    latest_run_count = last_runs[0]["experiment_count"] if last_runs else 0
    active_evaluation = artifact.get("evaluation", {}) if artifact else {}
    active_macro_f1 = active_evaluation.get(
        "macro_f1",
        active_evaluation.get("f1"),
    )
    metric_columns = st.columns(5)
    metric_columns[0].metric("File audio", f"{audio_count:,}")
    metric_columns[1].metric("Genre", len(genre_folders))
    metric_columns[2].metric("Segmen fitur", f"{feature_rows:,}")
    metric_columns[3].metric("Eksperimen terakhir", latest_run_count)
    metric_columns[4].metric(
        "Macro F1 model aktif",
        f"{float(active_macro_f1):.1%}"
        if active_macro_f1 is not None
        else "Belum tersedia",
    )

    render_section("Status pipeline")
    status_items = [
        ("Dataset", "Siap" if operator_dataset_path.is_dir() else "Tidak ditemukan"),
        (
            "Preprocessing",
            "Selesai"
            if operator_paths["preprocessing_report"].is_file()
            else "Belum dijalankan",
        ),
        (
            "Ekstraksi fitur",
            "Tersedia"
            if operator_paths["features"].is_file()
            else "Belum tersedia",
        ),
        (
            "Model aktif",
            "Tersedia" if MODEL_PATH.is_file() else "Belum tersedia",
        ),
    ]
    st.dataframe(
        pd.DataFrame(status_items, columns=["Tahap", "Status"]),
        hide_index=True,
        use_container_width=True,
    )
    if last_runs:
        render_section("Eksperimen terbaru")
        st.write(
            f"Run `{last_runs[0]['run_id']}` — {last_runs[0]['status']} — "
            f"{last_runs[0]['experiment_count']} konfigurasi."
        )
        st.caption(f"Dataset: {last_runs[0]['dataset_path']}")
    if genre_folders:
        distribution = pd.DataFrame({
            "Genre": [folder.name.capitalize() for folder in genre_folders],
            "File audio": [len(audio_files_in(folder)) for folder in genre_folders],
        }).set_index("Genre")
        st.bar_chart(distribution, color="#15998d", height=300)


elif page == "Manajemen Dataset" and authenticated_user["role"] == "developer":
    render_header(
        "Manajemen Dataset",
        "Periksa struktur folder, keterbacaan audio, durasi, dan kesiapan dataset untuk 5-fold.",
        "DATASET PENELITIAN",
    )
    with st.form("select_operator_dataset"):
        dataset_input = st.text_input(
            "Lokasi folder dataset",
            value=str(operator_dataset_path),
            help="Pilih folder yang berisi satu subfolder untuk setiap genre.",
        )
        dataset_submitted = st.form_submit_button(
            "Gunakan lokasi dataset",
            type="primary",
        )
    if dataset_submitted:
        selected_path = Path(dataset_input).expanduser().resolve()
        if not selected_path.is_dir():
            st.error(f"Folder dataset tidak ditemukan: {selected_path}")
        else:
            st.session_state["operator_dataset_path"] = str(selected_path)
            st.session_state.pop("dataset_validation_report", None)
            st.rerun()

    st.markdown(f"**Lokasi dataset aktif:** `{operator_dataset_path}`")
    st.caption(
        "Struktur yang digunakan: satu subfolder per genre dengan file audio WAV."
    )

    genre_folders = (
        sorted(
            folder
            for folder in operator_dataset_path.iterdir()
            if folder.is_dir()
        )
        if operator_dataset_path.is_dir()
        else []
    )
    overview = pd.DataFrame([
        {
            "Genre": folder.name,
            "File WAV": len(audio_files_in(folder)),
        }
        for folder in genre_folders
    ])
    if overview.empty:
        st.warning("Folder dataset atau subfolder genre belum ditemukan.")
    else:
        st.dataframe(overview, hide_index=True, use_container_width=True)

    if st.button("Validasi dataset", type="primary", key="validate_dataset"):
        try:
            st.session_state["dataset_validation_report"] = validate_dataset(
                operator_dataset_path
            )
        except (OSError, ValueError) as error:
            st.session_state.pop("dataset_validation_report", None)
            st.error(f"Validasi dataset gagal: {error}")

    report = st.session_state.get("dataset_validation_report")
    if report:
        metric_columns = st.columns(5)
        metric_columns[0].metric("Genre", report["genre_count"])
        metric_columns[1].metric("File diperiksa", report["checked_files"])
        metric_columns[2].metric("Audio valid", report["valid_files"])
        metric_columns[3].metric("Segmen siap", report["segment_count"])
        metric_columns[4].metric("File bermasalah", report["invalid_count"])

        genre_validation = pd.DataFrame([
            {"Genre": genre, "File valid": count}
            for genre, count in report["valid_by_genre"].items()
        ])
        st.dataframe(
            genre_validation,
            hide_index=True,
            use_container_width=True,
        )
        if report["issues"]:
            for issue in report["issues"]:
                st.error(issue)
        elif report["trainable"]:
            st.success("Dataset memenuhi syarat untuk pelatihan 5-fold.")
        if report.get("files"):
            render_section("Detail seluruh file audio")
            st.dataframe(
                pd.DataFrame(report["files"]),
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                "Unduh laporan validasi lengkap (CSV)",
                data=pd.DataFrame(report["files"]).to_csv(
                    index=False
                ).encode("utf-8-sig"),
                file_name="laporan_validasi_dataset.csv",
                mime="text/csv",
            )
        if report["invalid_files"]:
            render_section("Ringkasan file bermasalah")
            st.dataframe(
                pd.DataFrame(report["invalid_files"]),
                hide_index=True,
                use_container_width=True,
            )


elif page == "Pipeline Penelitian" and authenticated_user["role"] == "developer":
    render_header(
        "Pipeline Penelitian",
        "Jalankan preprocessing, ekstraksi fitur, pelatihan SVM, dan evaluasi dari antarmuka pengembang.",
        "EKSPERIMEN MODEL",
    )
    st.markdown(f"**Dataset aktif:** `{operator_dataset_path}`")
    st.info(
        "Setiap file diproses mono pada 22.050 Hz, amplitudonya dinormalisasi, "
        "lalu dibagi menjadi segmen utuh 3 detik. Fitur MFCC (40 dimensi) dan "
        "Chroma (24 dimensi) diekstrak; hasil segmen dan laporan preprocessing "
        "disimpan terpisah untuk setiap folder dataset."
    )
    features_path = operator_paths["features"]
    results_path = operator_paths["comparison"]
    latest_runs = MODEL_REGISTRY.list_runs()
    status_columns = st.columns(4)
    status_columns[0].write(
        f"**Fitur:** {'Tersedia' if features_path.exists() else 'Belum tersedia'}"
    )
    status_columns[1].write(
        f"**Model aktif:** {'Tersedia' if MODEL_PATH.exists() else 'Belum tersedia'}"
    )
    status_columns[2].write(
        f"**Evaluasi:** {'Tersedia' if results_path.exists() else 'Belum tersedia'}"
    )
    status_columns[3].write(
        f"**Run tersimpan:** {len(latest_runs)}"
    )
    st.caption(f"File fitur: `{features_path}`")
    if operator_paths["preprocessing_report"].is_file():
        try:
            preprocessing_report = json.loads(
                operator_paths["preprocessing_report"].read_text(
                    encoding="utf-8"
                )
            )
        except (OSError, ValueError) as error:
            st.error(f"Laporan preprocessing tidak dapat dibaca: {error}")
        else:
            st.caption(
                "Status preprocessing: "
                f"{preprocessing_report['status']} — "
                f"{preprocessing_report['processed_files']} file baru, "
                f"{preprocessing_report['segments_generated']} segmen."
            )

    render_section("1. Preprocessing dan ekstraksi fitur")
    force_rebuild = st.checkbox(
        "Bangun ulang fitur dari awal",
        value=False,
        help=(
            "Hapus CSV fitur dan log kegagalan untuk dataset terpilih, "
            "lalu proses ulang semua file."
        ),
    )
    if st.button(
        "Jalankan preprocessing & ekstraksi",
        use_container_width=True,
        key="run_feature_extraction",
    ):
        report = validate_dataset_for_pipeline(operator_dataset_path)
        if report is not None:
            run_project_command(
                "Preprocessing dan ekstraksi fitur",
                build_extraction_command(
                    operator_dataset_path,
                    operator_paths,
                    force=force_rebuild,
                ),
            )

    render_section("2. Konfigurasi eksperimen")
    run_all_configurations = st.checkbox(
        "Evaluasi seluruh 12 kombinasi fitur dan kernel",
        value=True,
    )
    feature_sets = []
    kernels = []
    if not run_all_configurations:
        feature_options = {
            "MFCC": "mfcc",
            "Chroma": "chroma",
            "Early Fusion": "fusion",
            "Late Fusion": "late_fusion",
        }
        selected_feature = st.selectbox(
            "Metode fitur/fusi",
            list(feature_options),
        )
        kernel_options = {
            "Linear": "linear",
            "Polynomial": "poly",
            "RBF": "rbf",
        }
        selected_kernel = st.selectbox("Kernel SVM", list(kernel_options))
        feature_sets = [feature_options[selected_feature]]
        kernels = [kernel_options[selected_kernel]]

    custom_c = st.checkbox("Atur nilai C secara manual", value=False)
    parameter_columns = st.columns(4)
    parameters = {}
    if custom_c:
        parameters["C"] = parameter_columns[0].number_input(
            "C",
            min_value=0.001,
            value=1.0,
            step=0.5,
        )
    gamma_mode = parameter_columns[1].selectbox(
        "Gamma",
        ["scale", "auto", "manual"],
    )
    if gamma_mode == "manual":
        parameters["gamma"] = parameter_columns[1].number_input(
            "Nilai gamma",
            min_value=0.000001,
            value=0.01,
            format="%.6f",
        )
    else:
        parameters["gamma"] = gamma_mode
    parameters["degree"] = parameter_columns[2].number_input(
        "Degree Polynomial",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
    )
    parameters["coef0"] = parameter_columns[3].number_input(
        "Coef0 Polynomial",
        min_value=-100.0,
        max_value=100.0,
        value=0.0,
        step=0.1,
    )

    render_section("3. Training dan evaluasi")
    st.caption(
        "Evaluasi memakai Stratified Group K-Fold 5 fold. Segmen dari file audio "
        "yang sama selalu berada pada fold yang sama. Training menyimpan setiap "
        "hasil sebagai kandidat; model aktif tidak berubah otomatis."
    )
    training_command = build_training_command(
        operator_dataset_path,
        operator_paths,
        feature_sets,
        kernels,
        parameters,
    )
    training_column, full_pipeline_column = st.columns(2)
    with training_column:
        if st.button(
            "Latih & evaluasi konfigurasi",
            type="primary",
            use_container_width=True,
            key="run_model_training",
        ):
            if not features_path.is_file():
                st.error(
                    "File fitur belum tersedia. Jalankan preprocessing dan "
                    "ekstraksi fitur terlebih dahulu."
                )
            else:
                run_project_command("Pelatihan dan evaluasi model", training_command)
    with full_pipeline_column:
        if st.button(
            "Jalankan pipeline lengkap",
            use_container_width=True,
            key="run_complete_pipeline",
        ):
            report = validate_dataset_for_pipeline(operator_dataset_path)
            if report is not None:
                extracted = run_project_command(
                    "Preprocessing dan ekstraksi fitur",
                    build_extraction_command(
                        operator_dataset_path,
                        operator_paths,
                        force=force_rebuild,
                    ),
                )
                if extracted:
                    run_project_command(
                        "Pelatihan dan evaluasi model",
                        training_command,
                    )
    st.caption(
        "Perbandingan, hasil per-fold, confusion matrix, dan ekspor CSV tersedia "
        "di halaman Evaluasi Model. Kandidat dan status model tersedia di "
        "Riwayat Eksperimen dan Manajemen Model."
    )


elif page == "Klasifikasi Musik":
    render_header(
        "Klasifikasi Musik",
        "Unggah audio untuk memperoleh prediksi genre dan melihat kontribusi masing-masing fitur.",
        "ANALISIS AUDIO",
    )

    if artifact is None:
        if authenticated_user["role"] == "developer":
            st.error(
                "Model aktif belum tersedia. Jalankan pipeline penelitian, "
                "lalu aktifkan kandidat melalui Manajemen Model."
            )
        else:
            st.error(
                "Model klasifikasi belum tersedia. Silakan hubungi pengembang."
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
                    history.insert(
                        uploaded.name,
                        genre,
                        confidence,
                        model_name,
                        authenticated_user["username"],
                    )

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


elif page == "Evaluasi Model" and authenticated_user["role"] == "developer":
    render_header(
        "Evaluasi Model",
        "Bandingkan kinerja model menggunakan validasi silang berbasis grup file audio.",
        "HASIL EKSPERIMEN",
    )
    if not RESULTS_PATH.exists():
        st.warning("Hasil evaluasi belum tersedia. Jalankan proses training terlebih dahulu.")
    else:
        comparison = pd.read_csv(RESULTS_PATH)
        score_column = "macro_f1" if "macro_f1" in comparison else "f1"
        valid = comparison.dropna(subset=[score_column])
        if valid.empty:
            st.info("Belum ada hasil evaluasi yang dapat ditampilkan.")
        else:
            best = valid.loc[valid[score_column].idxmax()]
            best_score = float(best[score_column])
            metric_columns = st.columns(4)
            metric_columns[0].metric("Eksperimen", len(valid))
            metric_columns[1].metric("Model Terbaik", display_model_name(best["experiment"]))
            metric_columns[2].metric("Accuracy", f"{float(best['accuracy']):.1%}")
            metric_columns[3].metric("F1-Score Macro", f"{best_score:.1%}")

            ranked = valid.sort_values(score_column, ascending=False)
            runner_up = ranked.iloc[1] if len(ranked) > 1 else None
            rationale = (
                f"Model **{display_model_name(best['experiment'])}** menjadi kandidat "
                f"dengan F1-Score Macro tertinggi "
                f"({best_score:.2%}) dari {len(valid)} eksperimen. "
            )
            if best["feature"] == "late_fusion":
                rationale += (
                    "Late Fusion merata-ratakan probabilitas dua SVM "
                    f"{display_model_name(best['kernel'])} terpisah: satu memakai "
                    "MFCC dan satu memakai Chroma."
                )
            elif best["feature"] == "fusion":
                rationale += "Eksperimen ini memakai Early Fusion MFCC dan Chroma."
            else:
                rationale += f"Fitur utama yang dipakai adalah {best['feature']}."
            if runner_up is not None:
                difference = (best_score - float(runner_up[score_column])) * 100
                rationale += (
                    f" Skornya unggul {difference:.2f} poin persentase dibanding "
                    f"peringkat kedua, {display_model_name(runner_up['experiment'])} "
                    f"({float(runner_up[score_column]):.2%})."
                )
            st.info(rationale)

            render_section(
                "Perbandingan eksperimen",
                "Nilai rata-rata dan deviasi standar berasal dari lima fold. "
                "Semua segmen dari satu file audio berada pada fold yang sama.",
            )
            metric_labels = {
                "accuracy": "Accuracy",
                "precision": "Precision Macro",
                "recall": "Recall Macro",
            }
            if score_column in valid:
                metric_labels[score_column] = "F1-Score Macro"
            if "f1_weighted" in valid:
                metric_labels["f1_weighted"] = "F1-Score Weighted"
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

            display_columns = [
                column
                for column in (
                    "experiment",
                    "feature",
                    "fusion_method",
                    "kernel",
                    "parameters_json",
                    "accuracy",
                    "accuracy_std",
                    "precision",
                    "precision_std",
                    "recall",
                    "recall_std",
                    score_column,
                    "macro_f1_std",
                    "f1_weighted",
                    "training_seconds",
                )
                if column in valid.columns
            ]
            display_data = valid[display_columns].copy()
            display_data = display_data.rename(
                columns={
                    "experiment": "Eksperimen",
                    "feature": "Fitur",
                    "fusion_method": "Metode fusi",
                    "kernel": "Kernel",
                    "parameters_json": "Parameter",
                    "accuracy": "Accuracy",
                    "accuracy_std": "Accuracy SD",
                    "precision": "Precision Macro",
                    "precision_std": "Precision SD",
                    "recall": "Recall Macro",
                    "recall_std": "Recall SD",
                    score_column: "F1-Score Macro",
                    "macro_f1_std": "Macro F1 SD",
                    "f1_weighted": "F1-Score Weighted",
                    "training_seconds": "Waktu (detik)",
                }
            )
            percentage_columns = {
                "Accuracy",
                "Accuracy SD",
                "Precision Macro",
                "Precision SD",
                "Recall Macro",
                "Recall SD",
                "F1-Score Macro",
                "Macro F1 SD",
                "F1-Score Weighted",
            }
            for column in percentage_columns.intersection(display_data.columns):
                display_data[column] = display_data[column].map(
                    lambda value: f"{float(value):.2%}"
                )
            st.dataframe(
                display_data.sort_values(
                    "F1-Score Macro",
                    ascending=False,
                ),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Angka evaluasi berasal dari hasil training dataset lokal; tidak ada nilai sintetis."
            )

            render_section(
                "Confusion matrix",
                "Pilih eksperimen untuk melihat ringkasan prediksi out-of-fold pada lima fold.",
            )
            matrix_experiment = st.selectbox(
                "Eksperimen",
                ranked["experiment"].tolist(),
                format_func=display_model_name,
                key="confusion_matrix_experiment",
            )
            matrix_path = (
                RESULTS_PATH.parent
                / f"confusion_matrix_{matrix_experiment}.csv"
            )
            if matrix_path.exists():
                matrix = pd.read_csv(matrix_path, index_col=0)
                matrix.index = matrix.index.map(str.capitalize)
                matrix.columns = [str(column).capitalize() for column in matrix.columns]
                st.caption(
                    f"Eksperimen: {display_model_name(matrix_experiment)}. "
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
                    "Confusion matrix untuk eksperimen ini belum dibuat. Jalankan "
                    "`python genre-app\\train.py --confusion-all` dari folder proyek."
                )

            download_columns = st.columns(2)
            download_columns[0].download_button(
                "Unduh perbandingan eksperimen (CSV)",
                data=valid.to_csv(index=False).encode("utf-8-sig"),
                file_name="perbandingan_eksperimen.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if matrix_path.exists():
                download_columns[1].download_button(
                    "Unduh confusion matrix eksperimen (CSV)",
                    data=matrix_path.read_bytes(),
                    file_name=matrix_path.name,
                    mime="text/csv",
                    use_container_width=True,
                )
            fold_scores_path = RESULTS_PATH.parent / "fold_scores.csv"
            if fold_scores_path.is_file():
                render_section(
                    "Hasil setiap fold",
                    "Rincian metrik yang menjadi dasar rata-rata dan deviasi standar.",
                )
                fold_scores = pd.read_csv(fold_scores_path)
                st.dataframe(
                    fold_scores,
                    hide_index=True,
                    use_container_width=True,
                )
                st.download_button(
                    "Unduh metrik per-fold (CSV)",
                    data=fold_scores.to_csv(index=False).encode("utf-8-sig"),
                    file_name="metrik_per_fold.csv",
                    mime="text/csv",
                )


elif page == "Riwayat Eksperimen" and authenticated_user["role"] == "developer":
    render_header(
        "Riwayat Eksperimen",
        "Tinjau konfigurasi, metrik, waktu, dan artefak dari setiap run penelitian.",
        "ARSIP PENELITIAN",
    )
    experiment_runs = MODEL_REGISTRY.list_runs()
    if not experiment_runs:
        st.info("Belum ada eksperimen yang tercatat.")
    else:
        run_table = pd.DataFrame(experiment_runs)
        st.dataframe(
            run_table[
                [
                    "run_id",
                    "status",
                    "started_at",
                    "completed_at",
                    "experiment_count",
                    "dataset_path",
                ]
            ],
            hide_index=True,
            use_container_width=True,
        )
        selected_run_id = st.selectbox(
            "Pilih run untuk melihat hasil",
            [run["run_id"] for run in experiment_runs],
        )
        selected_run = next(
            run for run in experiment_runs if run["run_id"] == selected_run_id
        )
        results_path = Path(selected_run["results_path"])
        if results_path.is_file():
            run_comparison = pd.read_csv(results_path)
            st.dataframe(
                run_comparison,
                hide_index=True,
                use_container_width=True,
            )
            st.download_button(
                "Unduh hasil run terpilih (CSV)",
                data=run_comparison.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"{selected_run_id}_evaluasi.csv",
                mime="text/csv",
            )
            fold_scores_path = results_path.parent / "fold_scores.csv"
            if fold_scores_path.is_file():
                with st.expander("Lihat hasil setiap fold"):
                    fold_scores = pd.read_csv(fold_scores_path)
                    st.dataframe(
                        fold_scores,
                        hide_index=True,
                        use_container_width=True,
                    )
        else:
            st.warning(
                "CSV run ini tidak tersedia pada lokasi yang tercatat: "
                f"{results_path}"
            )

        run_candidates = MODEL_REGISTRY.list_candidates(selected_run_id)
        if run_candidates:
            render_section("Kandidat yang dibuat oleh run ini")
            candidate_rows = []
            for candidate in run_candidates:
                metrics = json.loads(candidate["metrics_json"])
                candidate_rows.append({
                    "Eksperimen": candidate["experiment"],
                    "Fitur": candidate["feature"],
                    "Fusi": candidate["fusion_method"],
                    "Kernel": candidate["kernel"],
                    "Macro F1": metrics.get(
                        "macro_f1",
                        metrics.get("f1"),
                    ),
                    "Model": candidate["model_path"],
                })
            st.dataframe(
                pd.DataFrame(candidate_rows),
                hide_index=True,
                use_container_width=True,
            )


elif page == "Manajemen Model" and authenticated_user["role"] == "developer":
    render_header(
        "Manajemen Model",
        "Tinjau kandidat hasil evaluasi, aktifkan model terpilih, dan pulihkan versi sebelumnya.",
        "SIKLUS HIDUP MODEL",
    )
    active_evaluation = artifact.get("evaluation", {}) if artifact else {}
    active_macro_f1 = active_evaluation.get(
        "macro_f1",
        active_evaluation.get("f1"),
    )
    active_columns = st.columns(3)
    active_columns[0].metric(
        "Model aktif",
        display_model_name(
            artifact.get("experiment", "Model tidak tersedia")
            if artifact
            else "Tidak tersedia"
        ),
    )
    active_columns[1].metric(
        "Macro F1 aktif",
        f"{float(active_macro_f1):.2%}"
        if active_macro_f1 is not None
        else "Belum tersedia",
    )
    active_columns[2].metric(
        "Kandidat tersimpan",
        len(MODEL_REGISTRY.list_candidates()),
    )
    st.caption(
        f"Artefak aktif: `{MODEL_PATH}`. Training hanya membuat kandidat; "
        "model ini berubah setelah operator mengonfirmasi aktivasi."
    )

    candidates = MODEL_REGISTRY.list_candidates()
    if not candidates:
        st.info(
            "Belum ada kandidat model yang dapat diaktifkan. Jalankan training "
            "dari halaman Pipeline Penelitian."
        )
    else:
        candidate_labels = {}
        for candidate in candidates:
            metrics = json.loads(candidate["metrics_json"])
            macro_f1 = metrics.get("macro_f1", metrics.get("f1", 0.0))
            candidate_labels[candidate["candidate_id"]] = (
                f"{candidate['experiment']} | Macro F1 {float(macro_f1):.2%} "
                f"| {candidate['created_at']}"
            )
        selected_candidate_id = st.selectbox(
            "Pilih kandidat model",
            list(candidate_labels),
            format_func=lambda value: candidate_labels[value],
        )
        candidate = MODEL_REGISTRY.get_candidate(selected_candidate_id)
        candidate_metrics = json.loads(candidate["metrics_json"])
        candidate_parameters = json.loads(candidate["parameters_json"])
        detail_columns = st.columns(2)
        with detail_columns[0]:
            st.write("**Metrik evaluasi**")
            st.json(candidate_metrics)
        with detail_columns[1]:
            st.write("**Konfigurasi training**")
            st.json(candidate_parameters)
            st.caption(f"Artefak kandidat: `{candidate['model_path']}`")

        default_threshold = (
            float(active_macro_f1)
            if active_macro_f1 is not None
            else 0.0
        )
        minimum_macro_f1 = st.number_input(
            "Ambang minimum Macro F1 untuk aktivasi",
            min_value=0.0,
            max_value=1.0,
            value=default_threshold,
            step=0.01,
            format="%.4f",
        )
        activation_confirmed = st.checkbox(
            "Saya sudah memeriksa hasil evaluasi dan ingin mengganti model aktif."
        )
        if st.button(
            "Aktifkan kandidat terpilih",
            type="primary",
            disabled=not activation_confirmed,
        ):
            try:
                backup_path = MODEL_REGISTRY.activate_candidate(
                    selected_candidate_id,
                    MODEL_PATH,
                    MODEL_BACKUP_DIR,
                    minimum_macro_f1=float(minimum_macro_f1),
                )
            except Exception as error:
                st.error(f"Kandidat tidak diaktifkan: {error}")
            else:
                load_saved_artifact.clear()
                st.success(
                    "Model aktif berhasil diperbarui. "
                    + (
                        f"Model sebelumnya dicadangkan di `{backup_path}`."
                        if backup_path
                        else "Belum ada model sebelumnya untuk dicadangkan."
                    )
                )
                st.rerun()

    render_section("Pemulihan model")
    backups = MODEL_REGISTRY.list_backups()
    if not backups:
        st.info("Belum ada cadangan model pada registry.")
    else:
        backup_labels = {
            entry["backup_path"]: (
                f"{Path(entry['backup_path']).name} | "
                f"{entry['created_at']} | {entry['action']}"
            )
            for entry in backups
        }
        selected_backup = st.selectbox(
            "Pilih cadangan untuk rollback",
            list(backup_labels),
            format_func=lambda value: backup_labels[value],
        )
        rollback_confirmed = st.checkbox(
            "Saya mengonfirmasi pemulihan cadangan ini sebagai model aktif."
        )
        if st.button(
            "Rollback ke cadangan terpilih",
            disabled=not rollback_confirmed,
        ):
            try:
                MODEL_REGISTRY.rollback_model(
                    selected_backup,
                    MODEL_PATH,
                    MODEL_BACKUP_DIR,
                )
            except Exception as error:
                st.error(f"Rollback gagal: {error}")
            else:
                load_saved_artifact.clear()
                st.success("Model berhasil dipulihkan dari cadangan.")
                st.rerun()

    with st.expander("Riwayat aktivasi dan rollback"):
        events = MODEL_REGISTRY.list_model_events()
        if events:
            st.dataframe(
                pd.DataFrame(events),
                hide_index=True,
                use_container_width=True,
            )
        else:
            st.info("Belum ada perubahan pada model aktif.")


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
    history_username = (
        None
        if authenticated_user["role"] == "developer"
        else authenticated_user["username"]
    )
    rows = history.fetch_all(search, username=history_username)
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
        if (
            authenticated_user["role"] == "developer"
            and action_columns[1].button("Hapus riwayat", use_container_width=True)
        ):
            history.clear()
            st.rerun()


elif page == "Kelola Pengguna" and authenticated_user["role"] == "developer":
    render_header(
        "Kelola Pengguna",
        "Buat akun user agar mereka dapat login dan menggunakan klasifikasi musik.",
        "AKSES PENGGUNA",
    )
    with st.form("create_user"):
        new_username = st.text_input("Username user")
        new_password = st.text_input("Password awal", type="password")
        new_password_confirmation = st.text_input(
            "Ulangi password awal", type="password"
        )
        create_submitted = st.form_submit_button(
            "Buat akun user", type="primary"
        )
    if create_submitted:
        if new_password != new_password_confirmation:
            st.error("Password dan konfirmasi password tidak sama.")
        else:
            try:
                auth.create_user(
                    new_username,
                    new_password,
                    authenticated_user["username"],
                )
            except ValueError as error:
                st.error(str(error))
            except PermissionError as error:
                st.error(str(error))
            except sqlite3.IntegrityError:
                st.error("Username tersebut sudah digunakan.")
            else:
                st.success(f"Akun user '{new_username}' berhasil dibuat.")

    render_section("Daftar akun")
    users = pd.DataFrame(auth.list_users())
    if not users.empty:
        users.columns = ["Username", "Peran", "Dibuat oleh", "Waktu dibuat"]
        st.dataframe(users, hide_index=True, use_container_width=True)


elif page == "Ganti Password" and authenticated_user["role"] == "developer":
    render_header(
        "Ganti Password",
        "Ubah password akun pengembang. Password baru minimal 12 karakter.",
        "KEAMANAN AKUN",
    )
    password_field_keys = (
        "developer_current_password",
        "developer_new_password",
        "developer_password_confirmation",
    )
    if st.session_state.pop("clear_developer_password_form", False):
        for field_key in password_field_keys:
            st.session_state[field_key] = ""
    if st.session_state.pop("developer_password_changed", False):
        st.success("Password pengembang berhasil diubah.")

    with st.form("change_developer_password"):
        current_password = st.text_input(
            "Password saat ini",
            type="password",
            key="developer_current_password",
        )
        new_password = st.text_input(
            "Password baru",
            type="password",
            key="developer_new_password",
        )
        password_confirmation = st.text_input(
            "Ulangi password baru",
            type="password",
            key="developer_password_confirmation",
        )
        change_submitted = st.form_submit_button(
            "Simpan password baru", type="primary"
        )
    if change_submitted:
        if new_password != password_confirmation:
            st.error("Password baru dan konfirmasi password tidak sama.")
        else:
            try:
                auth.change_developer_password(
                    authenticated_user["username"],
                    current_password,
                    new_password,
                    keep_session_token=st.session_state.get("auth_session_token"),
                )
            except (PermissionError, ValueError) as error:
                st.error(str(error))
            else:
                st.session_state["clear_developer_password_form"] = True
                st.session_state["developer_password_changed"] = True
                st.rerun()
