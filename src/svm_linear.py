
class LinearSVM:
    def __init__(self, learning_rate=0.01, C=1.0, epochs=1000):
        self.learning_rate = learning_rate
        self.C = C
        self.epochs = epochs
        self.weights = []
        self.bias = 0.0
        self.loss_history = []

    def fit(self, X, y):
        if not X or len(X) != len(y):
            raise ValueError("Data X dan y harus tersedia dan berjumlah sama.")

        jumlah_data = len(X)
        jumlah_fitur = len(X[0])

        if any(len(row) != jumlah_fitur for row in X):
            raise ValueError("Jumlah fitur setiap data harus sama.")

        if any(label not in (-1, 1) for label in y):
            raise ValueError("Label binary SVM harus -1 atau 1.")

        self.weights = [0.0] * jumlah_fitur
        self.bias = 0.0
        self.loss_history = []

        for epoch in range(self.epochs):
            grad_w = self.weights.copy()
            grad_b = 0.0

            for i in range(jumlah_data):
                skor = sum(
                    self.weights[j] * X[i][j]
                    for j in range(jumlah_fitur)
                ) + self.bias

                margin = y[i] * skor

                if margin < 1:
                    for j in range(jumlah_fitur):
                        grad_w[j] -= (
                            self.C * y[i] * X[i][j] / jumlah_data
                        )

                    grad_b -= self.C * y[i] / jumlah_data

            for j in range(jumlah_fitur):
                self.weights[j] -= (
                    self.learning_rate * grad_w[j]
                )

            self.bias -= self.learning_rate * grad_b

            objective = self.calculate_objective(X, y)
            self.loss_history.append(objective)

            if (epoch + 1) % 100 == 0:
                print(
                    f"Epoch {epoch + 1}: "
                    f"Objective = {objective:.6f}"
                )

    def decision_function_one(self, x):
        return sum(
            self.weights[j] * x[j]
            for j in range(len(self.weights))
        ) + self.bias

    def decision_function(self, X):
        return [
            self.decision_function_one(x)
            for x in X
        ]

    def predict_one(self, x):
        return 1 if self.decision_function_one(x) >= 0 else -1

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def calculate_hinge_loss(self, X, y):
        total_loss = 0.0

        for i in range(len(X)):
            score = self.decision_function_one(X[i])
            total_loss += max(0, 1 - y[i] * score)

        return total_loss / len(X)

    def calculate_objective(self, X, y):
        regularization = 0.5 * sum(
            weight ** 2 for weight in self.weights
        )

        hinge_loss = self.calculate_hinge_loss(X, y)

        return regularization + self.C * hinge_loss

    def confusion_matrix(self, y_actual, y_predicted):
        if len(y_actual) != len(y_predicted) or not y_actual:
            raise ValueError("Label aktual dan prediksi harus sama panjang dan tidak kosong.")

        tp = tn = fp = fn = 0

        for actual, predicted in zip(y_actual, y_predicted):
            if actual == 1 and predicted == 1:
                tp += 1
            elif actual == -1 and predicted == -1:
                tn += 1
            elif actual == -1 and predicted == 1:
                fp += 1
            elif actual == 1 and predicted == -1:
                fn += 1

        return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}

    def calculate_metrics(self, y_actual, y_predicted):
        cm = self.confusion_matrix(y_actual, y_predicted)

        tp = cm["TP"]
        tn = cm["TN"]
        fp = cm["FP"]
        fn = cm["FN"]

        accuracy = (tp + tn) / len(y_actual)
        precision = tp / (tp + fp) if tp + fp > 0 else 0
        recall = tp / (tp + fn) if tp + fn > 0 else 0

        f1_score = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0 else 0
        )

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score
        }


class OneVsRestSVM:
    def __init__(self, learning_rate=0.01, C=1.0, epochs=1000):
        self.learning_rate = learning_rate
        self.C = C
        self.epochs = epochs
        self.classes = []
        self.models = {}

    def fit(self, X, y):
        if not X or len(X) != len(y):
            raise ValueError("Data X dan y harus tersedia dan berjumlah sama.")

        self.classes = sorted(set(y))
        self.models = {}

        if len(self.classes) < 2:
            raise ValueError("One-vs-Rest membutuhkan minimal dua kelas.")

        for kelas in self.classes:
            print(f"Melatih model untuk kelas: {kelas}")

            y_binary = [
                1 if label == kelas else -1
                for label in y
            ]

            model = LinearSVM(
                learning_rate=self.learning_rate,
                C=self.C,
                epochs=self.epochs
            )

            model.fit(X, y_binary)
            self.models[kelas] = model

    def decision_function_one(self, x):
        return {
            kelas: self.models[kelas].decision_function_one(x)
            for kelas in self.classes
        }

    def predict_one(self, x):
        scores = self.decision_function_one(x)

        return max(scores, key=scores.get)

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def confusion_matrix(self, y_actual, y_predicted):
        if len(y_actual) != len(y_predicted) or not y_actual:
            raise ValueError("Label aktual dan prediksi harus sama panjang dan tidak kosong.")

        matrix = [
            [0 for _ in self.classes]
            for _ in self.classes
        ]

        for actual, predicted in zip(y_actual, y_predicted):
            indeks_actual = self.classes.index(actual)
            indeks_predicted = self.classes.index(predicted)
            matrix[indeks_actual][indeks_predicted] += 1

        return matrix

    def calculate_class_metrics(self, matrix):
        results = {}
        total_data = sum(sum(row) for row in matrix)
        jumlah_kelas = len(self.classes)

        for i, kelas in enumerate(self.classes):
            tp = matrix[i][i]
            fp = sum(
                matrix[j][i] for j in range(jumlah_kelas)
            ) - tp
            fn = sum(matrix[i]) - tp
            tn = total_data - tp - fp - fn

            precision = tp / (tp + fp) if tp + fp > 0 else 0
            recall = tp / (tp + fn) if tp + fn > 0 else 0

            f1_score = (
                2 * precision * recall / (precision + recall)
                if precision + recall > 0 else 0
            )

            results[kelas] = {
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score
            }

        return results

    def calculate_macro_metrics(self, class_metrics):
        jumlah_kelas = len(self.classes)

        return {
            "macro_precision": sum(
                nilai["precision"]
                for nilai in class_metrics.values()
            ) / jumlah_kelas,
            "macro_recall": sum(
                nilai["recall"]
                for nilai in class_metrics.values()
            ) / jumlah_kelas,
            "macro_f1": sum(
                nilai["f1_score"]
                for nilai in class_metrics.values()
            ) / jumlah_kelas
        }

    def calculate_accuracy(self, y_actual, y_predicted):
        if len(y_actual) != len(y_predicted) or not y_actual:
            raise ValueError("Label aktual dan prediksi harus sama panjang dan tidak kosong.")

        jumlah_benar = sum(
            actual == predicted
            for actual, predicted in zip(y_actual, y_predicted)
        )

        return jumlah_benar / len(y_actual)


def evaluate_multiclass(model, y_actual, y_predicted):
    cm = model.confusion_matrix(y_actual, y_predicted)
    accuracy = model.calculate_accuracy(y_actual, y_predicted)
    class_metrics = model.calculate_class_metrics(cm)
    macro_metrics = model.calculate_macro_metrics(class_metrics)

    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nCONFUSION MATRIX:")
    print("Aktual \\ Prediksi")

    for i, row in enumerate(cm):
        print(f"Kelas {model.classes[i]}:", row)

    print("\nHASIL EVALUASI PER KELAS:")

    for kelas, nilai in class_metrics.items():
        print(f"\nKelas {kelas}:")
        print("TP:", nilai["TP"])
        print("FP:", nilai["FP"])
        print("FN:", nilai["FN"])
        print("TN:", nilai["TN"])
        print(f"Precision: {nilai['precision']:.4f}")
        print(f"Recall   : {nilai['recall']:.4f}")
        print(f"F1-Score : {nilai['f1_score']:.4f}")

    print("\nHASIL MACRO AVERAGE:")
    print(f"Macro Precision: {macro_metrics['macro_precision']:.4f}")
    print(f"Macro Recall   : {macro_metrics['macro_recall']:.4f}")
    print(f"Macro F1-Score : {macro_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    # Contoh pengujian binary SVM
    X = [
        [1, 2],
        [2, 1],
        [2, 3],
        [6, 5],
        [7, 7],
        [8, 6]
    ]

    y = [-1, -1, -1, 1, 1, 1]

    model = LinearSVM(
        learning_rate=0.01,
        C=1.0,
        epochs=1000
    )

    model.fit(X, y)

    X_test = [
        [3, 2],
        [7, 5]
    ]

    y_test = [-1, 1]
    prediksi_test = model.predict(X_test)

    print("\nHASIL PREDIKSI BINARY:")
    for i in range(len(X_test)):
        print(
            "Data:", X_test[i],
            "| Aktual:", y_test[i],
            "| Prediksi:", prediksi_test[i]
        )

    metrics = model.calculate_metrics(y_test, prediksi_test)

    print("\nHASIL EVALUASI BINARY:")
    for nama, nilai in metrics.items():
        print(f"{nama}: {nilai:.4f}")

    # Contoh pengujian One-vs-Rest
    X_ovr = [
        [1, 2], [2, 1], [2, 3],
        [6, 5], [7, 7], [8, 6],
        [1, 7], [2, 8], [3, 7]
    ]

    y_ovr = [0, 0, 0, 1, 1, 1, 2, 2, 2]

    model_ovr = OneVsRestSVM(
        learning_rate=0.01,
        C=1.0,
        epochs=1000
    )

    model_ovr.fit(X_ovr, y_ovr)

    X_ovr_test = [
        [2, 2],
        [7, 6],
        [2, 7]
    ]

    y_ovr_test = [0, 1, 2]
    prediksi_ovr = model_ovr.predict(X_ovr_test)

    print("\nHASIL PREDIKSI ONE-VS-REST:")
    for data, aktual, prediksi in zip(
        X_ovr_test, y_ovr_test, prediksi_ovr
    ):
        print(
            "Data:", data,
            "| Aktual:", aktual,
            "| Prediksi:", prediksi
        )

    evaluate_multiclass(
        model_ovr,
        y_ovr_test,
        prediksi_ovr
    )
