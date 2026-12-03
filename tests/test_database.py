import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from database import HistoryDatabase


def test_history_insert_search_and_clear():
    db_path = Path(tempfile.mkdtemp()) / "history.db"
    db = HistoryDatabase(db_path)
    db.insert("lagu.wav", "rock", 0.75, "early_fusion_rbf")

    rows = db.fetch_all("rock")
    assert len(rows) == 1
    assert rows[0]["genre_prediksi"] == "rock"
    assert rows[0]["model_digunakan"] == "early_fusion_rbf"

    db.clear()
    assert db.fetch_all() == []
