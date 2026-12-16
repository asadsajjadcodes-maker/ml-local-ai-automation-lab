import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler


# Create sample data: two curved "moon" shapes
# K-Means struggles with shapes like this, DBSCAN does not
X, _ = make_moons(
    n_samples=300,     # total number of points
    noise=0.08,        # small random jitter around each moon
    random_state=1     # same data every run
)


# Scale the data so both features have mean 0 and std 1
# DBSCAN uses distances, so features must be on the same scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# Create DBSCAN model
model = DBSCAN(
    eps=0.3,           # max distance for two points to count as neighbours
    min_samples=1      # points needed nearby to form a dense region
)

# Train and discover clusters
# Each point gets a cluster label; -1 means noise (outlier)
labels = model.fit_predict(X_scaled)

# Show results
print(f"Cluster Labels: {np.unique(labels)}")
print(f"Number of clusters: {len(set(labels)) - (1 if -1 in labels else 0)}")  # don't count noise as a cluster
print(f"Noise points : {np.sum(labels == -1)}")

# Visualize clusters: each colour is one cluster
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,          # colour points by cluster label
    cmap="viridis",
    s=30               # point size
)
plt.title("DBSCAN Clustering")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()
