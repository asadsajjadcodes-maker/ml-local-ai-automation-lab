import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# ---------------------------------------------------------
# Dataset: Features & Binary Target Labels
# ---------------------------------------------------------
# Input features: [Hours studied, Hours slept] (shape: [16, 2])
X = np.array([
    [1, 3],
    [2, 4],
    [3, 5],
    [4, 4],
    [5, 6],
    [6, 7],
    [7, 8],
    [8, 7],
    [2, 3],
    [3, 4],
    [6, 6],
    [7, 7],
    [1, 4],
    [8, 8],
    [5, 5],
    [4, 6]
])

# Target labels: 0 = Fail, 1 = Pass
y = np.array([
    0, 0, 0, 0,
    1, 1, 1, 1,
    0, 0, 1, 1,
    0, 1, 1, 0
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
# Random Forest Ensemble Initialization & Training
# ---------------------------------------------------------
# Build an ensemble of 100 decorrelated decision trees trained via bootstrap sampling
model = RandomForestClassifier(
    n_estimators=100,    # Number of decision trees in the forest
    random_state=1
)

# Train all trees in the ensemble on the training split
model.fit(X_train, y_train)


# ---------------------------------------------------------
# Evaluation on Held-Out Test Split
# ---------------------------------------------------------
# Aggregate majority-vote predictions across all trees for test examples
predictions = model.predict(X_test)

# Compute overall accuracy and confusion matrix
accuracy = accuracy_score(y_test, predictions)
con_matrix = confusion_matrix(y_test, predictions)

print(f"Predictions: {predictions}")
print(f"Actual     : {y_test}")
print(f"Accuracy   : {accuracy}")
print("Confusion Matrix:")
print(con_matrix)


# ---------------------------------------------------------
# Inference on Unseen Data
# ---------------------------------------------------------
# Predict pass/fail outcome for a new student [6 hours studied, 9 hours slept]
new_student = np.array([
    [6, 9]
])

new_prediction = model.predict(new_student)
print(f"New student prediction for [6, 9]: {new_prediction}")
