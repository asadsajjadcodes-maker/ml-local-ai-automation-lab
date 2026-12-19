import matplotlib.pyplot as plt 
from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture

# Make 100 sample points split into 3 groups (blobs)
X, _ = make_blobs(
    n_samples=100,
    centers=3,
    cluster_std=2.5,  # spread the points out so the groups overlap
    random_state=1    # same data every run
)


# Make the Gaussian Mixture model
model = GaussianMixture(
    n_components= 3,  # number of groups to find
    random_state=1    # same result every run
)


# Train the model and get the group number for each point
labels =model.fit_predict(X)

# Get the chance of each point being in each group
# One row per point, one column per group
probabilities = model.predict_proba(X)


# Find the point the model is least sure about
# max(axis=1) = the biggest chance in each row (how sure the model is)
# argmin()    = the row number where that chance is smallest
uncertain = probabilities.max(axis=1).argmin()

# round(3) keeps 3 decimals so the numbers are easy to read
print(f"First point probabilities : {probabilities[0].round(3)}")
print(f"Least certain point       : {probabilities[uncertain].round(3)}")


# Draw the points, using the color to show their groups
plt.scatter(
    X[:, 0],
    X[:, 1],
    c= labels
)

plt.title("Gaussian Mixture Model")
plt.show()
