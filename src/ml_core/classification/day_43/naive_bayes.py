import numpy as np
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix


# ---------------------------------------------------------
# Dataset: Features & Binary Target Labels
# ---------------------------------------------------------
# Input features: [study hours, sleep hours] (shape: [12, 2])
X = np.array([
    [1, 3],
    [2, 4],
    [2, 2],
    [3, 3],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 8],
    [8, 7],
    [9, 8],
    [3, 5],
    [6, 6]
])

# Target labels: 0 = Fail, 1 = Pass
y = np.array([
    0, 0, 0, 0,
    0, 1, 1, 1,
    1, 1, 0, 1
])


# ---------------------------------------------------------
# Train/Test Split (Stratified)
# ---------------------------------------------------------
# Partition data 75% train / 25% test while preserving class balance via stratify=y
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=1,
    stratify=y
)


# ---------------------------------------------------------
# Gaussian Naive Bayes Initialization & Training
# ---------------------------------------------------------
# GaussianNB models each feature per class using a Gaussian (normal) distribution
model = GaussianNB()

# Estimate per-class feature means, variances, and class priors from training data
model.fit(X_train, y_train)


# ---------------------------------------------------------
# Evaluation on Held-Out Test Split
# ---------------------------------------------------------
# Predict class labels using the test data
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
conf_matrix = confusion_matrix(y_test, predictions)

print(f"Actual     : {y_test}")
print(f"Predictions: {predictions}")
print(f"Accuracy   : {accuracy:.4f}")
print("Confusion Matrix:")
print(conf_matrix)


# ---------------------------------------------------------
# Inference & Class Probabilities on Unseen Data
# ---------------------------------------------------------
# Predict class and posterior probabilities for a new student [6 study hours, 8 sleep hours]
new_student = np.array([[6, 8]])

new_prediction = model.predict(new_student)
probabilities = model.predict_proba(new_student)

print(f"\nPrediction for new student [6, 8]: {new_prediction}")
# Format probabilities explicitly to avoid scientific notation
print(f"Fail (0) Probability: {probabilities[0][0]:.6f}")
print(f"Pass (1) Probability: {probabilities[0][1]:.6f}")
