
from pathlib import Path
from inspect_audio import read_audio


def normalize_audio(samples):
    """
    Melakukan normalisasi amplitudo pada seluruh sampel audio.
    Hasil normalisasi berada pada rentang -1 sampai 1.
    """

    if not samples:
        return []

    # Cari amplitudo absolut terbesar
    max_amplitude = max(abs(sample) for sample in samples)

    # Hindari pembagian dengan nol
    if max_amplitude == 0:
        return [0.0 for sample in samples]

    # Normalisasi setiap sampel
    normalized_samples = [
        sample / max_amplitude
        for sample in samples
    ]

    return normalized_samples


def main():
    dataset_path = Path("dataset/genres_original")
    audio_files = sorted(dataset_path.glob("*/*.wav"))

    if not audio_files:
        print("File WAV tidak ditemukan!")
        return

    audio_path = audio_files[0]

    # Baca audio
    audio = read_audio(audio_path)
    samples = audio["samples"][0]

    # Normalisasi audio
    normalized_samples = normalize_audio(samples)

    print("NORMALISASI AUDIO")
    print("------------------------------")
    print("Nama file :", audio_path.name)
    print("Genre     :", audio_path.parent.name)

    print("\nSEBELUM NORMALISASI")
    print("------------------------------")
    print("Nilai minimum :", min(samples))
    print("Nilai maksimum:", max(samples))

    print("\nSETELAH NORMALISASI")
    print("------------------------------")
    print("Nilai minimum :", min(normalized_samples))
    print("Nilai maksimum:", max(normalized_samples))

    print("\nCONTOH HASIL NORMALISASI")
    print("------------------------------")
    print("10 sampel pertama:")
    print(normalized_samples[:10])


if __name__ == "__main__":
    main()
