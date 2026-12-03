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
python src/extract_dataset.py
```

## Membagi Dataset

```bash
python src/dataset_split.py
```

## Menjalankan Cross Validation dan Standardisasi

```bash
python src/cross_validation.py
```

## Melatih dan Menjalankan Aplikasi

Pastikan dataset GTZAN tersedia di `dataset/genres_original/`, lalu jalankan dari
folder utama proyek:

```bash
python src/extract_dataset.py
python src/dataset_split.py
python src/cross_validation.py
python genre-app/train.py
cd genre-app
python -m streamlit run app.py
```

Model akan disimpan ke `genre-app/models/genre_model.joblib`.

## Catatan

Implementasi dibuat menggunakan Python tanpa library machine learning siap pakai.
