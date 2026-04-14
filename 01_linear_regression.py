"""
01 – Linear Regression
======================
Supervised learning example that predicts a continuous value (house price)
from a single feature (house size in square feet).

Key concepts:
  * Training / test split
  * Fitting a LinearRegression model
  * Evaluating with Mean Squared Error (MSE) and R² score
  * Plotting the regression line
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# ── 1. Create a simple synthetic dataset ────────────────────────────────────
np.random.seed(42)
n_samples = 100

# House size in hundreds of sq ft (e.g. 10 = 1 000 sq ft)
X = np.random.uniform(5, 35, n_samples).reshape(-1, 1)
# Price in thousands of dollars – roughly linear with some noise
y = 50 + 8 * X.squeeze() + np.random.normal(0, 20, n_samples)

# ── 2. Split into training and test sets (80 / 20) ───────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── 3. Train the model ───────────────────────────────────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)

print("=== Linear Regression ===")
print(f"Intercept : {model.intercept_:.2f}")
print(f"Slope     : {model.coef_[0]:.2f}")

# ── 4. Evaluate on the test set ──────────────────────────────────────────────
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MSE       : {mse:.2f}")
print(f"R² score  : {r2:.4f}")

# ── 5. Plot results ──────────────────────────────────────────────────────────
x_line = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
y_line = model.predict(x_line)

plt.figure(figsize=(8, 5))
plt.scatter(X_test, y_test, color="steelblue", alpha=0.7, label="Test data")
plt.plot(x_line, y_line, color="tomato", linewidth=2, label="Regression line")
plt.xlabel("House size (hundreds of sq ft)")
plt.ylabel("Price (thousands $)")
plt.title("Linear Regression – House Price Prediction")
plt.legend()
plt.tight_layout()
plt.savefig("01_linear_regression.png", dpi=100)
plt.show()
print("Plot saved to 01_linear_regression.png")
