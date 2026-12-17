import matplotlib.pyplot as plt
from sklearn.cluster import  KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score


# Make 200 sample points split into 4 groups (blobs)
X, _ = make_blobs(
    n_samples=200,
    centers= 4,
    random_state=1
)


# Make the K-Means model that looks for 4 clusters
model = KMeans(
    n_clusters=4,     # number of groups to find
    n_init=20,        # try 20 starting points and keep the best one
    random_state=1    # same result every run
)


# Train the model and get the cluster label for each point
labels = model.fit_predict(X)


# Evaluation: silhouette score goes from -1 to 1 (closer to 1 = better clusters)
silh_score = silhouette_score(X, labels)

print(f"Silhouette Score : {round(silh_score, 2)}")

# Draw the points, using the color to show their groups
plt.scatter(
    X[:, 0],
    X[:, 1],
    c=labels
)
plt.title("K-means : four groups")
plt.show()
