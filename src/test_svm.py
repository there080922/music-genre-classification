from sklearn.svm import SVC

model = SVC(kernel="linear")

print("SVM berhasil diimpor!")
print("Kernel:", model.kernel)