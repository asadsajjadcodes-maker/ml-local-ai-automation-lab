import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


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

# Scale both features so spending does not dominate visit count.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Configure the clustering model.
model = KMeans(
    n_clusters=3,
    random_state=1,
    n_init=10
)

# Fit the model to discover three customer groups.
model.fit(X_scaled)

# Get the cluster assigned to each customer.
labels = model.labels_


print("Cluster assignments")
print(labels)

# Get cluster centers
print("Centroids")
print(model.cluster_centers_)


# Visualize the clusters
plt.scatter(
    X_scaled[:, 0],
    X_scaled[:, 1],
    c=labels,
    cmap="viridis",
    s=100
)
plt.scatter(
    model.cluster_centers_[:, 0],
    model.cluster_centers_[:, 1],
    color="red",
    marker="X",
    s=200,
    label="Centroids"
)

plt.xlabel("Monthly spending (scaled)")
plt.ylabel("Monthly visits (scaled)")
plt.title("Customer Segmentation Using K-Means")
plt.legend()
plt.show()