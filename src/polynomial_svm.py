
from svm_linear import LinearSVM


class PolynomialSVM:
    def __init__(
        self,
        learning_rate=0.001,
        C=1.0,
        epochs=100
    ):
        self.learning_rate = learning_rate
        self.C = C
        self.epochs = epochs
        self.model = None

    def transform_features(self, X):
        transformed = []

        for row in X:
            new_row = []

            # Fitur linear
            for value in row:
                new_row.append(value)

            # Fitur interaksi dan kuadrat
            for i in range(len(row)):
                for j in range(i, len(row)):
                    new_row.append(row[i] * row[j])

            transformed.append(new_row)

        return transformed

    def fit(self, X, y):
        X_poly = self.transform_features(X)

        self.model = LinearSVM(
            learning_rate=self.learning_rate,
            C=self.C,
            epochs=self.epochs
        )

        self.model.fit(X_poly, y)

    def decision_function_one(self, x):
        x_poly = self.transform_features([x])[0]
        return self.model.decision_function_one(x_poly)

    def predict_one(self, x):
        score = self.decision_function_one(x)
        return 1 if score >= 0 else -1

    def predict(self, X):
        return [self.predict_one(x) for x in X]
