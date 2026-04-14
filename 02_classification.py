"""
02 – Classification
===================
Supervised learning example that classifies iris flowers into one of three
species based on petal and sepal measurements.

Key concepts:
  * Loading a real-world dataset (Iris)
  * Logistic Regression vs Decision Tree
  * Accuracy, confusion matrix, classification report
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

# ── 1. Load dataset ──────────────────────────────────────────────────────────
iris = load_iris()
X, y = iris.data, iris.target
class_names = iris.target_names

print("=== Iris Dataset ===")
print(f"Samples   : {X.shape[0]}")
print(f"Features  : {X.shape[1]}  ({', '.join(iris.feature_names)})")
print(f"Classes   : {', '.join(class_names)}\n")

# ── 2. Train / test split & feature scaling ───────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── 3. Train two classifiers ─────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=200, random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=42),
}

for name, clf in models.items():
    clf.fit(X_train_scaled, y_train)
    y_pred = clf.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"=== {name} ===")
    print(f"Accuracy : {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names))

# ── 4. Plot confusion matrix for the best model (Logistic Regression) ────────
best_model = models["Logistic Regression"]
y_pred_best = best_model.predict(X_test_scaled)
cm = confusion_matrix(y_test, y_pred_best)

fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title("Logistic Regression – Confusion Matrix (Iris)")
plt.tight_layout()
plt.savefig("02_classification.png", dpi=100)
plt.show()
print("Plot saved to 02_classification.png")
