"""
03 – Clustering (Unsupervised Learning)
=======================================
Groups unlabelled data points into clusters using the K-Means algorithm.

Key concepts:
  * Unsupervised learning – no labels required
  * Choosing k with the Elbow method (inertia curve)
  * Fitting KMeans and visualising cluster assignments
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

# ── 1. Generate synthetic blob data ─────────────────────────────────────────
np.random.seed(42)
X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.9, random_state=42)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ── 2. Elbow method – find the optimal k ────────────────────────────────────
inertias = []
k_range = range(1, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init="auto")
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(7, 4))
plt.plot(list(k_range), inertias, marker="o", color="steelblue")
plt.xlabel("Number of clusters (k)")
plt.ylabel("Inertia (within-cluster sum of squares)")
plt.title("Elbow Method – Choosing k")
plt.xticks(list(k_range))
plt.tight_layout()
plt.savefig("03_clustering_elbow.png", dpi=100)
plt.show()
print("Elbow plot saved to 03_clustering_elbow.png")

# ── 3. Fit K-Means with the chosen k=4 ───────────────────────────────────────
k_best = 4
kmeans = KMeans(n_clusters=k_best, random_state=42, n_init="auto")
labels = kmeans.fit_predict(X_scaled)
centers = kmeans.cluster_centers_

print(f"\n=== K-Means Clustering (k={k_best}) ===")
print(f"Inertia : {kmeans.inertia_:.4f}")
for i in range(k_best):
    count = np.sum(labels == i)
    print(f"  Cluster {i}: {count} points")

# ── 4. Plot clusters ─────────────────────────────────────────────────────────
colors = ["#e6194b", "#3cb44b", "#4363d8", "#f58231"]

plt.figure(figsize=(7, 6))
for i in range(k_best):
    mask = labels == i
    plt.scatter(X_scaled[mask, 0], X_scaled[mask, 1],
                color=colors[i], alpha=0.6, label=f"Cluster {i}")
plt.scatter(centers[:, 0], centers[:, 1],
            marker="X", s=200, color="black", zorder=5, label="Centroids")
plt.xlabel("Feature 1 (scaled)")
plt.ylabel("Feature 2 (scaled)")
plt.title(f"K-Means Clustering – k={k_best}")
plt.legend()
plt.tight_layout()
plt.savefig("03_clustering_result.png", dpi=100)
plt.show()
print("Cluster plot saved to 03_clustering_result.png")
