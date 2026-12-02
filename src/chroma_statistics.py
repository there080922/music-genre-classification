
from chroma import (
    SAMPLE_RATE,
    FRAME_LENGTH,
    CHROMA_NOTES,
    calculate_chroma
)
from inspect_audio import read_audio
from normalization import normalize_audio
from framing import segment_audio, framing
from windowing import hann_window, apply_window
from fft import fft, calculate_magnitude


def calculate_chroma_statistics(chroma_matrix):
    """
    Menghitung mean dan standard deviation
    untuk setiap kelas nada Chroma.
    """

    n_frames = len(chroma_matrix)

    if n_frames == 0:
        return [], []

    n_chroma = len(chroma_matrix[0])

    means = []
    stds = []

    for i in range(n_chroma):
        values = [frame[i] for frame in chroma_matrix]

        mean = sum(values) / n_frames

        variance = sum(
            (value - mean) ** 2 for value in values
        ) / n_frames

        std = variance ** 0.5

        means.append(mean)
        stds.append(std)

    return means, stds


def extract_chroma_statistics(segment):
    """
    Mengekstraksi Chroma dari seluruh frame
    dalam satu segmen, lalu menghitung statistiknya.
    """

    frames = framing(segment)
    window = hann_window(FRAME_LENGTH)

    chroma_matrix = []

    for frame in frames:
        windowed_frame = apply_window(frame, window)

        fft_result = fft(windowed_frame)

        magnitudes = calculate_magnitude(fft_result)

        chroma_features = calculate_chroma(
            magnitudes,
            SAMPLE_RATE,
            FRAME_LENGTH
        )

        chroma_matrix.append(chroma_features)

    means, stds = calculate_chroma_statistics(chroma_matrix)

    feature_vector = means + stds

    return chroma_matrix, means, stds, feature_vector


def main():
    audio_path = "dataset/genres_original/blues/blues.00000.wav"

    audio = read_audio(audio_path)

    samples = audio["samples"][0]

    normalized = normalize_audio(samples)

    segments = segment_audio(normalized)

    first_segment = segments[0]

    chroma_matrix, means, stds, feature_vector = (
        extract_chroma_statistics(first_segment)
    )

    print("HASIL STATISTIK CHROMA")
    print("------------------------------")
    print("Nama file             : blues.00000.wav")
    print("Jumlah frame          :", len(chroma_matrix))
    print("Fitur Chroma per frame:", len(chroma_matrix[0]))
    print("Jumlah nilai mean     :", len(means))
    print("Jumlah nilai std      :", len(stds))
    print("Total fitur Chroma    :", len(feature_vector))

    print("\nNILAI MEAN CHROMA")
    for note, value in zip(CHROMA_NOTES, means):
        print(f"{note:<3}: {value:.6f}")

    print("\nNILAI STANDARD DEVIATION CHROMA")
    for note, value in zip(CHROMA_NOTES, stds):
        print(f"{note:<3}: {value:.6f}")

    print("\nTOTAL VEKTOR FITUR CHROMA")
    print("Jumlah fitur:", len(feature_vector))


if __name__ == "__main__":
    main()
