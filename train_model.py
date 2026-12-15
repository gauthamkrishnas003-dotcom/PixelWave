import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

# 1. Load the data you collected
df = pd.read_csv("data/gesture_data.csv")
print("Samples per gesture:")
print(df["label"].value_counts())

X = df.drop("label", axis=1).values    # the 42 numbers
y = df["label"]                        # the gesture name

# 2. Split: 80% for learning, 20% kept hidden for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Try three different algorithms
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "SVM": SVC(kernel="rbf"),
}

best_name, best_model, best_acc = None, None, 0

print("\nModel comparison:")
for name, model in models.items():
    model.fit(X_train, y_train)                       # learn
    acc = accuracy_score(y_test, model.predict(X_test))   # test
    print(f"  {name}: {acc:.4f}")
    if acc > best_acc:
        best_name, best_model, best_acc = name, model, acc

# 4. Save the trained model FIRST (so it is never lost)
joblib.dump(best_model, "models/gesture_model.pkl")
print(f"\nBest model: {best_name} ({best_acc:.4f})")
print("Saved models/gesture_model.pkl")

# 5. Detailed report for the winner
print()
print(classification_report(y_test, best_model.predict(X_test)))

# 6. Confusion matrix picture
ConfusionMatrixDisplay.from_estimator(best_model, X_test, y_test)
plt.title(f"Confusion Matrix - {best_name}")
plt.savefig("data/confusion_matrix.png")
print("Saved data/confusion_matrix.png")