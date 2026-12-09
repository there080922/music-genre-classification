import csv
import sqlite3
from datetime import datetime
from pathlib import Path


class HistoryDatabase:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def init_db(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS riwayat_prediksi (
                    id_prediksi INTEGER PRIMARY KEY AUTOINCREMENT,
                    nama_file TEXT NOT NULL,
                    genre_prediksi TEXT NOT NULL,
                    probabilitas REAL NOT NULL,
                    model_digunakan TEXT NOT NULL,
                    waktu_prediksi TEXT NOT NULL,
                    username TEXT
                )
                """
            )
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(riwayat_prediksi)")
            }
            if "model_digunakan" not in columns:
                conn.execute(
                    "ALTER TABLE riwayat_prediksi "
                    "ADD COLUMN model_digunakan TEXT NOT NULL DEFAULT 'Tidak diketahui'"
                )
            if "username" not in columns:
                conn.execute("ALTER TABLE riwayat_prediksi ADD COLUMN username TEXT")

    def insert(self, nama_file, genre, probabilitas, model_name, username=None):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO riwayat_prediksi
                (nama_file, genre_prediksi, probabilitas, model_digunakan,
                 waktu_prediksi, username)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    nama_file,
                    genre,
                    float(probabilitas),
                    model_name,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    username,
                ),
            )

    def fetch_all(self, search="", username=None):
        query = """
            SELECT id_prediksi, nama_file, genre_prediksi, probabilitas,
                   model_digunakan, waktu_prediksi
            FROM riwayat_prediksi
        """
        query += (
            " WHERE (nama_file LIKE ? OR genre_prediksi LIKE ? "
            "OR model_digunakan LIKE ?)"
        )
        parameters = [f"%{search}%" for _ in range(3)]
        if username is not None:
            query += " AND username = ? COLLATE NOCASE"
            parameters.append(username)
        query += " ORDER BY id_prediksi DESC"
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, parameters).fetchall()
        return [dict(row) for row in rows]

    def clear(self):
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM riwayat_prediksi")

    def export_csv(self, output_path):
        rows = self.fetch_all()
        fieldnames = [
            "id_prediksi",
            "nama_file",
            "genre_prediksi",
            "probabilitas",
            "model_digunakan",
            "waktu_prediksi",
        ]
        with open(output_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
