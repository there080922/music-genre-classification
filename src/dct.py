
import math


N_MFCC = 20


# Menghitung Discrete Cosine Transform tipe II
def calculate_dct(log_mel_energies):
    N = len(log_mel_energies)
    dct_coefficients = []

    for n in range(N):
        total = 0

        for k in range(N):
            angle = (math.pi * n * (k + 0.5)) / N
            total += log_mel_energies[k] * math.cos(angle)

        dct_coefficients.append(total)

    return dct_coefficients


# Mengambil sejumlah koefisien MFCC
def extract_mfcc(dct_coefficients, n_mfcc):
    return dct_coefficients[:n_mfcc]


def main():
    # Contoh data Log Mel dari hasil tahap sebelumnya
    log_mel_energies = [
        5.271197, 6.364989, 6.494236, 4.626414,
        4.323133, 4.510965, 4.333016, 2.699713,
        2.691642, 2.560125, 1.909024, 1.374705,
        1.377664, 1.347984, 0.807241, 1.081471,
        3.061402, 4.734508, 3.877392, 1.362673,
        1.410815, 1.418215, 1.630392, 1.436941,
        1.741396, 1.656894, 1.356502, 1.513567,
        1.301201, 1.618554, 0.643444, 0.825485,
        1.313703, 1.033817, 1.047733, 0.591654,
        -0.442637, -0.903044, -3.554289, -7.066087
    ]

    # Menghitung DCT
    dct_coefficients = calculate_dct(log_mel_energies)

    # Mengambil 20 koefisien pertama
    mfcc_features = extract_mfcc(
        dct_coefficients,
        N_MFCC
    )

    print("HASIL DCT DAN MFCC")
    print("------------------------------")
    print("Jumlah nilai Log Mel :", len(log_mel_energies))
    print("Jumlah koefisien DCT :", len(dct_coefficients))
    print("Jumlah koefisien MFCC:", len(mfcc_features))

    print("\n20 KOEFISIEN MFCC")

    for i, value in enumerate(mfcc_features):
        print(f"MFCC {i + 1:02d}: {value:.6f}")


if __name__ == "__main__":
    main()
