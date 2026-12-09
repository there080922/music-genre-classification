import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from database import HistoryDatabase


def test_history_insert_search_and_clear():
    db_path = Path(tempfile.mkdtemp()) / "history.db"
    db = HistoryDatabase(db_path)
    db.insert("lagu.wav", "rock", 0.75, "early_fusion_rbf", "alice")
    db.insert("lagu-lain.wav", "jazz", 0.81, "early_fusion_rbf", "bob")

    rows = db.fetch_all("rock")
    assert len(rows) == 1
    assert rows[0]["genre_prediksi"] == "rock"
    assert rows[0]["model_digunakan"] == "early_fusion_rbf"
    assert db.fetch_all("rock", username="bob") == []
    assert len(db.fetch_all(username="alice")) == 1
    assert len(db.fetch_all()) == 2

    db.clear()
    assert db.fetch_all() == []


def test_history_migrates_existing_database():
    db_path = Path(tempfile.mkdtemp()) / "history.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    import sqlite3

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE riwayat_prediksi (
                id_prediksi INTEGER PRIMARY KEY AUTOINCREMENT,
                nama_file TEXT NOT NULL,
                genre_prediksi TEXT NOT NULL,
                probabilitas REAL NOT NULL,
                model_digunakan TEXT NOT NULL,
                waktu_prediksi TEXT NOT NULL
            )
            """
        )
    db = HistoryDatabase(db_path)
    db.insert("lagu.wav", "rock", 0.75, "model", "alice")
    assert db.fetch_all(username="alice")[0]["nama_file"] == "lagu.wav"
