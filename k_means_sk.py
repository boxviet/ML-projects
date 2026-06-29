# ...existing code...
from data import *

print(points)

# ...existing code...
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt

# Convert points to numpy array (expect shape (n_samples, n_features))
X = np.asarray(points)

# Choose number of clusters (change as needed)
k = 3

# Fit KMeans
kmeans = KMeans(random_state=42, n_init=10)
kmeans.fit(X)

labels = kmeans.labels_
centers = kmeans.cluster_centers_

print("K =", k)
print("Labels:", labels)
print("Centroids:\n", centers)
print("Inertia (sum of squared distances):", kmeans.inertia_)

# Quick scatter plot if data is 2D
if X.shape[1] == 2:
    plt.figure(figsize=(6, 5))
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10', s=30, alpha=0.8)
    plt.scatter(centers[:, 0], centers[:, 1], c='black', marker='x', s=100)
    plt.title(f'KMeans clustering (k={k})')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
    plt.show()
else:
    print("Data is not 2D — skipping scatter plot.")
# ...existing code...