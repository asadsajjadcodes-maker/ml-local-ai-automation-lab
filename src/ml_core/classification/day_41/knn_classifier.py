import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# ---------------------------------------------------------
# Dataset: Features & Binary Target Labels
# ---------------------------------------------------------
# Input features: [Hours studied, Hours slept] (shape: [12, 2])
X = np.array([
    [1, 2],
    [2, 3],
    [3, 3],
    [6, 7],
    [7, 8],
    [8, 7],
    [2, 2],
    [3, 4],
    [6, 6],
    [7, 7],
    [1, 3],
    [8, 8]
])

# Target labels: 0 = Fail, 1 = Pass
y = np.array([
    0, 0, 0,
    1, 1, 1,
    0, 0, 1,
    1, 0, 1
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
# Pipeline Initialization & Training
# ---------------------------------------------------------
# KNN relies on Euclidean distances, so features must be standardized first.
# Using a Pipeline ensures StandardScaler is fit strictly on X_train (no leakage).
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

# Fit the scaler on training data and store scaled training points for neighbor lookup
model.fit(X_train, y_train)


# ---------------------------------------------------------
# Evaluation on Held-Out Test Split
# ---------------------------------------------------------
# Scale X_test using training statistics and predict majority class among 3 nearest neighbors
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
conf_matrix = confusion_matrix(y_test, predictions)

print(f"Actual     : {y_test}")
print(f"Predictions: {predictions}")
print(f"Accuracy   : {accuracy}")
print("Confusion Matrix:")
print(conf_matrix)


# ---------------------------------------------------------
# Inference on Unseen Data
# ---------------------------------------------------------
# Predict pass/fail outcome for a new student [6, 8]
new_student = np.array([
    [6, 8]
])

new_prediction = model.predict(new_student)
print(f"New student prediction for [6, 8]: {new_prediction}")
