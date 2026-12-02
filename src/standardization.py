
import math


def calculate_mean(values):
    if not values:
        return 0.0

    return sum(values) / len(values)


def calculate_std(values, mean):
    if not values:
        return 0.0

    variance = sum(
        (value - mean) ** 2
        for value in values
    ) / len(values)

    return math.sqrt(variance)


def fit_standardizer(training_data):
    """
    Menghitung mean dan standard deviation
    berdasarkan data latih saja.
    """

    if not training_data:
        raise ValueError("Data latih tidak boleh kosong.")

    number_of_features = len(training_data[0])

    means = []
    stds = []

    for feature_index in range(number_of_features):

        values = [
            row[feature_index]
            for row in training_data
        ]

        mean = calculate_mean(values)
        std = calculate_std(values, mean)

        means.append(mean)
        stds.append(std)

    return means, stds


def transform_standardizer(data, means, stds):
    """
    Menerapkan standardisasi menggunakan
    mean dan std dari data latih.
    """

    standardized_data = []

    for row in data:
        standardized_row = []

        for index, value in enumerate(row):

            if stds[index] == 0:
                standardized_value = 0.0
            else:
                standardized_value = (
                    value - means[index]
                ) / stds[index]

            standardized_row.append(standardized_value)

        standardized_data.append(standardized_row)

    return standardized_data


if __name__ == "__main__":

    # Contoh data sederhana untuk pengujian
    training_data = [
        [10, 100],
        [20, 200],
        [30, 300],
    ]

    testing_data = [
        [15, 150],
        [25, 250],
    ]

    # Menghitung parameter dari data latih
    means, stds = fit_standardizer(training_data)

    # Standardisasi data latih dan data uji
    scaled_train = transform_standardizer(
        training_data, means, stds
    )

    scaled_test = transform_standardizer(
        testing_data, means, stds
    )

    print("HASIL STANDARDISASI")
    print("------------------------------")
    print("Mean:", means)
    print("Standard deviation:", stds)

    print("\nData latih setelah standardisasi:")
    for row in scaled_train:
        print(row)

    print("\nData uji setelah standardisasi:")
    for row in scaled_test:
        print(row)
