from pathlib import Path

import librosa
import numpy as np


SAMPLE_RATE = 22050
SEGMENT_DURATION = 3
SEGMENT_SAMPLES = SAMPLE_RATE * SEGMENT_DURATION


def load_audio(audio_path):
    path = Path(audio_path)
    if not path.exists():
        raise FileNotFoundError(f"File audio tidak ditemukan: {path}")
    if path.suffix.lower() not in {".wav", ".mp3", ".ogg", ".flac"}:
        raise ValueError("Format audio tidak didukung.")
    audio, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
    if audio.size == 0:
        raise ValueError("File audio kosong.")
    return audio


def normalize_audio(audio):
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio.copy() if peak == 0 else audio / peak


def split_segments(audio):
    segments = []
    for start in range(0, len(audio) - SEGMENT_SAMPLES + 1, SEGMENT_SAMPLES):
        segments.append(audio[start:start + SEGMENT_SAMPLES])
    return segments


def extract_features(segment):
    if len(segment) != SEGMENT_SAMPLES:
        raise ValueError("Segmen audio harus berdurasi 3 detik.")

    mfcc = librosa.feature.mfcc(y=segment, sr=SAMPLE_RATE, n_mfcc=20)
    chroma = librosa.feature.chroma_stft(y=segment, sr=SAMPLE_RATE)

    mfcc_vector = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
    ]).astype(float)
    chroma_vector = np.concatenate([
        chroma.mean(axis=1),
        chroma.std(axis=1),
    ]).astype(float)

    if mfcc_vector.shape[0] != 40:
        raise ValueError("Ekstraksi MFCC tidak menghasilkan 40 fitur.")
    if chroma_vector.shape[0] != 24:
        raise ValueError("Ekstraksi Chroma tidak menghasilkan 24 fitur.")

    return mfcc_vector, chroma_vector, np.concatenate([mfcc_vector, chroma_vector])


def extract_file_features(audio_path):
    audio = normalize_audio(load_audio(audio_path))
    segments = split_segments(audio)
    if not segments:
        raise ValueError("Audio terlalu pendek. Minimal 3 detik.")

    mfcc_rows = []
    chroma_rows = []
    fusion_rows = []
    for segment in segments:
        mfcc, chroma, fusion = extract_features(segment)
        mfcc_rows.append(mfcc)
        chroma_rows.append(chroma)
        fusion_rows.append(fusion)

    return (
        np.asarray(mfcc_rows),
        np.asarray(chroma_rows),
        np.asarray(fusion_rows),
        len(audio) / SAMPLE_RATE,
    )
