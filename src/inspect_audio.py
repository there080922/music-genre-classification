
import wave
from pathlib import Path


# Lokasi dataset
DATASET_PATH = Path("dataset/genres_original")


def decode_sample(raw_bytes, sample_width):
    """
    Mengubah byte audio menjadi angka amplitudo.
    Mendukung PCM 8-bit, 16-bit, 24-bit, dan 32-bit.
    """

    if sample_width == 1:
        # PCM 8-bit menggunakan bilangan unsigned
        return raw_bytes[0] - 128

    # PCM dengan ukuran lebih dari 8-bit menggunakan signed integer
    return int.from_bytes(raw_bytes, byteorder="little", signed=True)


def read_audio(file_path):
    """
    Membaca file WAV dan mengambil informasi serta sampel audionya.
    """

    with wave.open(str(file_path), "rb") as audio:
        channels = audio.getnchannels()
        sample_rate = audio.getframerate()
        sample_width = audio.getsampwidth()
        total_frames = audio.getnframes()
        compression = audio.getcomptype()

        if compression != "NONE":
            raise ValueError("File bukan audio PCM tanpa kompresi.")

        if sample_width not in (1, 2, 3, 4):
            raise ValueError("Ukuran sampel audio tidak didukung.")

        raw_data = audio.readframes(total_frames)

    # Menyimpan sampel untuk setiap channel
    audio_samples = [[] for _ in range(channels)]

    # Ukuran satu frame = ukuran sampel × jumlah channel
    frame_width = sample_width * channels

    # Membaca sampel satu per satu
    for i in range(0, len(raw_data), frame_width):
        frame = raw_data[i:i + frame_width]

        for channel in range(channels):
            start = channel * sample_width
            end = start + sample_width

            sample_bytes = frame[start:end]
            value = decode_sample(sample_bytes, sample_width)

            audio_samples[channel].append(value)

    duration = total_frames / sample_rate

    return {
        "channels": channels,
        "sample_rate": sample_rate,
        "sample_width": sample_width,
        "total_frames": total_frames,
        "duration": duration,
        "samples": audio_samples
    }


def main():
    # Mengambil satu file WAV untuk percobaan
    audio_files = sorted(DATASET_PATH.glob("*/*.wav"))

    if not audio_files:
        print("File WAV tidak ditemukan!")
        print("Periksa kembali lokasi folder dataset.")
        return

    audio_path = audio_files[0]

    print("FILE AUDIO")
    print("------------------------------")
    print("Nama file      :", audio_path.name)
    print("Genre/folder   :", audio_path.parent.name)

    try:
        audio = read_audio(audio_path)

        print("\nINFORMASI AUDIO")
        print("------------------------------")
        print("Sample rate    :", audio["sample_rate"], "Hz")
        print("Jumlah channel :", audio["channels"])
        print("Sample width   :", audio["sample_width"], "byte")
        print("Total frames   :", audio["total_frames"])
        print("Durasi         :", round(audio["duration"], 2), "detik")

        # Menampilkan sampel dari channel pertama
        samples = audio["samples"][0]

        print("\nCONTOH AUDIO SAMPLES")
        print("------------------------------")
        print("10 sampel pertama:", samples[:10])
        print("Jumlah sampel    :", len(samples))
        print("Nilai minimum    :", min(samples))
        print("Nilai maksimum   :", max(samples))

    except Exception as error:
        print("\nGagal membaca audio:")
        print(error)


if __name__ == "__main__":
    main()
