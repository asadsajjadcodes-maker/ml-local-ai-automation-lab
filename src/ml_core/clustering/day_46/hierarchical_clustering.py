import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import dendrogram, linkage


# Customer data: [monthly spending, monthly visits]
X = np.array([
    [100, 2],
    [120, 3],
    [150, 2],
    [130, 4],
    [500, 8],
    [550, 9],
    [600, 10],
    [520, 8],
    [1000, 15],
    [1100, 17],
    [1200, 18],
    [1050, 16]
])

# Put both features on a similar scale.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Calculate distances and merge customers into a hierarchy.
linked = linkage(X_scaled, method="ward")

# Draw the dendrogram to show how clusters are merged.
plt.figure(figsize=(10, 5))
dendrogram(linked)
plt.title("Customer hierarchical clustering")
plt.xlabel("Customer index")
plt.ylabel("Distance")
plt.show()

# Create the model and choose three clusters.
model = AgglomerativeClustering(
    n_clusters=3,
    linkage="ward"
)

# Assign every customer to a cluster.
labels = model.fit_predict(X_scaled)

print("Cluster assignments:")
print(labels)

# Plot the final customer groups.
plt.figure(figsize=(8, 5))
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=100
)
plt.xlabel("Monthly spending(scaled)")
plt.ylabel("Monthly visits(scaled)")
plt.title("Hierarchical Customer Clustering")
plt.show()