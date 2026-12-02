from polynomial_svm import PolynomialSVM

model = PolynomialSVM()

X = [[2, 3, 4]]

result = model.transform_features(X)

print("Fitur awal:", X[0])
print("Fitur hasil transformasi:", result[0])
print("Jumlah fitur awal:", len(X[0]))
print("Jumlah fitur setelah transformasi:", len(result[0]))