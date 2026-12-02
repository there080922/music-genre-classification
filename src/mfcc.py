
from pathlib import Path

from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio, framing
from windowing import hann_window, apply_window
from fft import fft, calculate_magnitude
from mel_filterbank import build_mel_filterbank, apply_mel_filterbank
from dct import calculate_dct, extract_mfcc


# KONFIGURASI
SAMPLE_RATE = 22050
FRAME_LENGTH = 2048
N_MEL_FILTERS = 40
N_MFCC = 20


# Menghitung MFCC untuk satu frame
def calculate_mfcc_frame(frame, window, filters):

    # 1. Windowing
    windowed_frame = apply_window(frame, window)

    # 2. FFT
    fft_result = fft(windowed_frame)

    # 3. Menghitung magnitudo
    magnitudes = calculate_magnitude(fft_result)

    # 4. Power Spectrum
    power_spectrum = [value ** 2 for value in magnitudes]

    # 5. Mel Filter Bank
    mel_energies = apply_mel_filterbank(
        power_spectrum,
        filters
    )

    # 6. Log Mel Energies
    import math
    log_mel_energies = [
        math.log(value + 1e-10)
        for value in mel_energies
    ]

    # 7. DCT
    dct_coefficients = calculate_dct(log_mel_energies)

    # 8. Mengambil 20 koefisien MFCC
    mfcc_features = extract_mfcc(
        dct_coefficients,
        N_MFCC
    )

    return mfcc_features


def main():

    # Membaca satu file audio
    audio_path = Path(
        "dataset/genres_original/blues/blues.00000.wav"
    )

    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    # Normalisasi
    normalized = normalize_audio(samples)

    # Segmentasi
    segments = segment_audio(normalized)

    # Mengambil segmen pertama
    first_segment = segments[0]

    # Framing
    frames = framing(first_segment)

    # Membuat Hann Window
    window = hann_window(FRAME_LENGTH)

    # Membuat Mel Filter Bank
    filters = build_mel_filterbank(
        SAMPLE_RATE,
        FRAME_LENGTH,
        N_MEL_FILTERS
    )

    # Menghitung MFCC untuk seluruh frame
    all_mfcc = []

    for frame in frames:
        mfcc_features = calculate_mfcc_frame(
            frame,
            window,
            filters
        )

        all_mfcc.append(mfcc_features)

    # Menampilkan hasil
    print("HASIL EKSTRAKSI MFCC")
    print("------------------------------")
    print("Nama file       :", audio_path.name)
    print("Durasi segmen   : 3 detik")
    print("Jumlah frame    :", len(frames))
    print("MFCC per frame  :", N_MFCC)
    print("Ukuran matriks  :", len(all_mfcc), "x", len(all_mfcc[0]))

    print("\nCONTOH MFCC FRAME PERTAMA")

    for i, value in enumerate(all_mfcc[0]):
        print(f"MFCC {i + 1:02d}: {value:.6f}")

    print("\nCONTOH MFCC FRAME KEDUA")

    for i, value in enumerate(all_mfcc[1]):
        print(f"MFCC {i + 1:02d}: {value:.6f}")


if __name__ == "__main__":
    main()
