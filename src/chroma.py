
import math

from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio, framing
from windowing import hann_window, apply_window
from fft import fft, calculate_magnitude


# KONFIGURASI
SAMPLE_RATE = 22050
FRAME_LENGTH = 2048

CHROMA_NOTES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]


# Mengubah frekuensi menjadi indeks Chroma
def frequency_to_chroma_index(frequency):

    # Frekuensi nol atau negatif diabaikan
    if frequency <= 0:
        return None

    # Menghitung nomor MIDI
    midi_number = 69 + 12 * math.log2(frequency / 440)

    # Membulatkan nomor MIDI
    midi_number = round(midi_number)

    # Mengubah menjadi indeks 0-11
    chroma_index = midi_number % 12

    return chroma_index


# Menghitung fitur Chroma untuk satu frame
def calculate_chroma(magnitudes, sample_rate, n_fft):

    # Menyiapkan 12 kelas nada dengan energi awal nol
    chroma_features = [0.0] * 12

    # Memproses setiap bin FFT
    for k, magnitude in enumerate(magnitudes):

        # Menghitung frekuensi bin
        frequency = k * sample_rate / n_fft

        # Memetakan frekuensi ke kelas nada
        chroma_index = frequency_to_chroma_index(frequency)

        # Mengumpulkan energi
        if chroma_index is not None:
            chroma_features[chroma_index] += magnitude ** 2

    return chroma_features


def main():

    # Membaca file audio
    audio_path = "dataset/genres_original/blues/blues.00000.wav"

    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    # Normalisasi dan segmentasi
    normalized = normalize_audio(samples)
    segments = segment_audio(normalized)

    # Mengambil segmen pertama
    frames = framing(segments[0])

    # Mengambil frame pertama
    first_frame = frames[0]

    # Windowing
    window = hann_window(FRAME_LENGTH)
    windowed_frame = apply_window(first_frame, window)

    # FFT
    fft_result = fft(windowed_frame)
    magnitudes = calculate_magnitude(fft_result)

    # Menghitung Chroma
    chroma_features = calculate_chroma(
        magnitudes,
        SAMPLE_RATE,
        FRAME_LENGTH
    )

    # Menampilkan hasil
    print("HASIL EKSTRAKSI CHROMA")
    print("------------------------------")
    print("Nama file          : blues.00000.wav")
    print("Jumlah bin FFT     :", len(magnitudes))
    print("Jumlah fitur Chroma:", len(chroma_features))

    print("\nNILAI CHROMA")

    for i, value in enumerate(chroma_features):
        print(f"{CHROMA_NOTES[i]:<3}: {value:.6f}")


if __name__ == "__main__":
    main()
