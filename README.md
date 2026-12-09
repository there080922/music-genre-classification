# Music Genre Classification

Proyek klasifikasi genre musik menggunakan ekstraksi fitur audio MFCC dan Chroma serta algoritma Support Vector Machine (SVM).

## Genre Musik

Dataset terdiri dari 10 genre:

- Blues
- Classical
- Country
- Disco
- Hip-hop
- Jazz
- Metal
- Pop
- Reggae
- Rock

## Ekstraksi Fitur

Tahapan pengolahan audio:

1. Pembacaan audio
2. Normalisasi audio
3. Segmentasi audio menjadi 3 detik
4. Framing
5. Windowing
6. Fast Fourier Transform (FFT)
7. Ekstraksi MFCC
8. Ekstraksi Chroma
9. Penggabungan fitur MFCC dan Chroma
10. Standardisasi fitur
11. 5-Fold Cross Validation

Setiap segmen direpresentasikan oleh 64 fitur:

- 40 fitur statistik MFCC
- 24 fitur statistik Chroma

## Struktur Dataset

Dataset audio disimpan secara lokal di salah satu susunan berikut:

`dataset/genres_original/<genre>/*.wav` atau `dataset/<genre>/*.wav`

Dataset tidak disertakan dalam repository.

## Menjalankan Ekstraksi Fitur

Dari folder utama proyek, jalankan:

```bash
python src/extract_dataset.py --dataset dataset/genres_original
```

Script menulis fitur per segmen ke `outputs/features.csv`, log kegagalan ke
`outputs/skipped_files.csv`, dan ringkasan preprocessing ke
`outputs/preprocessing_report.json`. File yang telah diekstrak dilewati pada
run berikutnya. Gunakan `--force` untuk membangun ulang hasil turunan.

## Melatih dan Menjalankan Aplikasi

Pastikan dataset GTZAN tersedia di `dataset/genres_original/`, lalu jalankan dari
folder utama proyek:

```bash
python genre-app/train.py
cd genre-app
python -m streamlit run app.py
```

Pelatihan utama menjalankan 5-fold Stratified Group K-Fold, membandingkan
MFCC, Chroma, Early Fusion, dan Late Fusion dengan kernel Linear, Polynomial,
dan RBF, lalu menyimpan metrik rata-rata, deviasi standar, metrik per-fold,
confusion matrix, serta konfigurasi parameter.

Training menyimpan semua artefak eksperimen sebagai kandidat di
`genre-app/models/candidates/runs/` dan mencatat riwayat di
`genre-app/models/experiment_registry.sqlite3`. Hasil evaluasi dan confusion
matrix disimpan di `results/evaluation/`. Training **tidak mengganti model
aktif**. Pengembang memilih kandidat pada menu **Manajemen Model**; sebelum
aktivasi, hasil harus memenuhi ambang Macro F1 yang dipilih. Model sebelumnya
dicadangkan ke `genre-app/models/backups/` dan dapat dipulihkan melalui menu
yang sama. Model aktif tetap berada di `genre-app/models/genre_model.joblib`.

`src/dataset_split.py` dan `src/cross_validation.py` merupakan utilitas lama;
aplikasi dan `genre-app/train.py` menjalankan pembagian fold berbasis grup
secara langsung agar segmen dari satu file audio tidak tersebar ke fold
pelatihan dan pengujian.

## Login dan Peran Pengguna

Username pengembang default adalah `admin`; dapat diubah lewat
`GENRE_APP_DEVELOPER_USERNAME`. Password dibaca dari environment variable
`GENRE_APP_DEVELOPER_PASSWORD`. Atur password sebelum menjalankan Streamlit.
Contoh PowerShell:

```powershell
$env:GENRE_APP_DEVELOPER_USERNAME = "<username-pengembang>"
$env:GENRE_APP_DEVELOPER_PASSWORD = "<password-kuat-minimal-12-karakter>"
python -m streamlit run app.py
```

Baris username opsional jika ingin menggunakan default `admin`. Ganti placeholder
password dengan rahasia milik sendiri dan jangan simpan password di kode atau
repository. Kredensial environment hanya digunakan untuk membuat akun pengembang
pertama kali; perubahan password berikutnya disimpan secara aman di database dan
tidak ditimpa saat aplikasi dimulai ulang. Jika password belum diatur, aplikasi
tidak membuka halaman login.

User dapat mendaftar sendiri dari tab **Daftar akun**. Pengembang dapat melihat
evaluasi model, menghapus riwayat, membuat akun user, dan mengganti password
melalui menu **Ganti Password**; user hanya dapat melihat riwayat prediksi
miliknya. Login bertahan saat halaman di-refresh dan berakhir saat sesi browser
ditutup atau pengguna logout. Browser hanya menyimpan token sesi acak; server
menyimpan hash token dan password PBKDF2 di database. Aplikasi menggunakan
database SQLite `genre-app/riwayat_prediksi.db`.

## Confusion Matrix Setiap Eksperimen

Confusion matrix out-of-fold untuk masing-masing konfigurasi dapat dihitung
ulang tanpa membuat atau mengaktifkan model:

```bash
python genre-app/train.py --confusion-all
```

File CSV disimpan di `results/evaluation/` dan dapat dipilih maupun diunduh pada
halaman Evaluasi Model.

## Fitur Peneliti/Pengembang

Setelah login sebagai pengembang, **Dashboard Peneliti** menampilkan status
dataset, preprocessing, fitur, riwayat eksperimen, dan Macro F1 model aktif.
Menu **Manajemen Dataset** menerima lokasi folder lokal dan menampilkan laporan
setiap file, format, durasi, sample rate sumber, jumlah segmen, serta alasan
validasi. Dataset harus memiliki minimal dua genre dan lima file audio valid
per genre untuk evaluasi 5-fold. Genre tetap menggunakan nama folder sumber.

Menu **Pipeline Penelitian** menyediakan tahap preprocessing/ekstraksi, pilihan
seluruh kombinasi atau konfigurasi tertentu, serta parameter `C`, `gamma`,
`degree`, dan `coef0`. Data fitur dan laporan preprocessing dipisahkan per
folder dataset agar hasil antar-dataset tidak tercampur. **Evaluasi Model**
menampilkan perbandingan, hasil per-fold, confusion matrix, dan ekspor CSV.
**Riwayat Eksperimen** menyimpan hasil run; **Manajemen Model** mengatur kandidat,
aktivasi, backup, dan rollback. Semua menu penelitian ini hanya ditampilkan
kepada pengembang.

## Catatan

Implementasi menggunakan Python, librosa untuk pemrosesan audio, dan
scikit-learn untuk standardisasi, validasi silang, metrik, serta SVM.
