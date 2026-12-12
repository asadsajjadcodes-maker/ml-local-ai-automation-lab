import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Load a built-in sample dataset of wine measurements.
wine = load_wine()

# Separate the input values and the target class labels.
X = wine.data
y = wine.target

# Show how many rows and features are in the original data.
print(f"Original shape : {X.shape}")

# Give every feature a similar scale so one feature does not dominate PCA.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create a PCA model that keeps only two principal components.
pca = PCA(n_components=2)

# Use PCA to reduce the 13 features to two columns.
X_pca = pca.fit_transform(X_scaled)

# Show the new data shape after dimensionality reduction.
print(f"Reduced shape : {X_pca.shape}")

# Check how much of the original information each component keeps.
print(f"Explained variance: {pca.explained_variance_ratio_}")

# Add both component scores to see how much information is kept overall.
print(f"Total explained variance : {pca.explained_variance_ratio_.sum()}")

# Plot each wine sample using its two PCA values.
plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=y,
    cmap="viridis",
    s=40
)

# Label the chart axes and title.
plt.xlabel("Principal component 1")
plt.ylabel("Principal component 2")
plt.title("Wine dataset: PCA")

# Display the final scatter plot.
plt.show()
