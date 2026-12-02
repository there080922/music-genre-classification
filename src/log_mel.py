
import math

from mel_filterbank import (
    build_mel_filterbank,
    apply_mel_filterbank,
    SAMPLE_RATE,
    FRAME_LENGTH,
    N_MEL_FILTERS
)

from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio, framing
from windowing import hann_window, apply_window
from fft import fft, calculate_magnitude


EPSILON = 1e-10


# Mengubah energi Mel menjadi log Mel
def calculate_log_mel(mel_energies):
    log_energies = []

    for energy in mel_energies:
        log_energy = math.log(energy + EPSILON)
        log_energies.append(log_energy)

    return log_energies


def main():
    # Membaca audio
    audio_path = "dataset/genres_original/blues/blues.00000.wav"

    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    # Normalisasi dan segmentasi
    normalized = normalize_audio(samples)
    segments = segment_audio(normalized)

    # Framing dan windowing
    frames = framing(segments[0])
    window = hann_window(FRAME_LENGTH)
    windowed_frame = apply_window(frames[0], window)

    # FFT dan power spectrum
    fft_result = fft(windowed_frame)
    magnitudes = calculate_magnitude(fft_result)
    power_spectrum = [value ** 2 for value in magnitudes]

    # Mel Filter Bank
    filters = build_mel_filterbank(
        SAMPLE_RATE,
        FRAME_LENGTH,
        N_MEL_FILTERS
    )

    mel_energies = apply_mel_filterbank(
        power_spectrum,
        filters
    )

    # Log Mel
    log_mel_energies = calculate_log_mel(mel_energies)

    # Menampilkan hasil
    print("HASIL LOG MEL ENERGIES")
    print("------------------------------")
    print("Jumlah energi Mel :", len(mel_energies))
    print("Jumlah log Mel    :", len(log_mel_energies))

    print("\nCONTOH HASIL LOG MEL")

    for i, value in enumerate(log_mel_energies):
        print(f"Filter {i + 1:02d}: {value:.6f}")


if __name__ == "__main__":
    main()
