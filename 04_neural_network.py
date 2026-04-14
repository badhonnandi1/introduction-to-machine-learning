"""
04 – Neural Network (Multi-Layer Perceptron)
============================================
Demonstrates a simple neural network built with scikit-learn's
MLPClassifier on the hand-written digits dataset (8×8 pixel images).

Key concepts:
  * Feature normalisation
  * Multi-class classification with a neural network
  * Training / validation loss curve
  * Visualising misclassified examples
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

# ── 1. Load the Digits dataset ───────────────────────────────────────────────
digits = load_digits()
X, y = digits.data, digits.target

print("=== Digits Dataset ===")
print(f"Samples   : {X.shape[0]}")
print(f"Features  : {X.shape[1]}  (8×8 pixel image flattened)")
print(f"Classes   : {np.unique(y)}\n")

# ── 2. Pre-process ───────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── 3. Build and train the neural network ───────────────────────────────────
# Architecture: input(64) → hidden(128) → hidden(64) → output(10)
mlp = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    max_iter=300,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    verbose=False,
)
mlp.fit(X_train_scaled, y_train)

print(f"Training stopped after {mlp.n_iter_} iterations.")

# ── 4. Evaluate ──────────────────────────────────────────────────────────────
y_pred = mlp.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Test accuracy : {acc:.4f}\n")
print(classification_report(y_test, y_pred))

# ── 5. Plot loss curve ───────────────────────────────────────────────────────
plt.figure(figsize=(8, 4))
plt.plot(mlp.loss_curve_, label="Training loss")
if mlp.validation_scores_ is not None:
    # Convert validation scores (accuracy) to loss-like decreasing curve
    val_loss = [1 - s for s in mlp.validation_scores_]
    plt.plot(val_loss, label="Validation loss (1 - accuracy)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Neural Network – Training & Validation Loss")
plt.legend()
plt.tight_layout()
plt.savefig("04_neural_network_loss.png", dpi=100)
plt.show()
print("Loss curve saved to 04_neural_network_loss.png")

# ── 6. Show a few misclassified examples ────────────────────────────────────
wrong_idx = np.where(y_pred != y_test)[0]
n_show = min(10, len(wrong_idx))

fig, axes = plt.subplots(2, 5, figsize=(10, 4))
axes = axes.ravel()
for i in range(n_show):
    idx = wrong_idx[i]
    axes[i].imshow(X_test[idx].reshape(8, 8), cmap="gray_r")
    axes[i].set_title(f"True:{y_test[idx]}  Pred:{y_pred[idx]}", fontsize=9)
    axes[i].axis("off")
for i in range(n_show, len(axes)):
    axes[i].axis("off")
fig.suptitle("Misclassified Examples", fontsize=12)
plt.tight_layout()
plt.savefig("04_neural_network_errors.png", dpi=100)
plt.show()
print("Misclassified examples saved to 04_neural_network_errors.png")
