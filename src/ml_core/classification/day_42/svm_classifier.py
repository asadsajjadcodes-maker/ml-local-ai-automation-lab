import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score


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
# Linear Support Vector Classifier Initialization & Training
# ---------------------------------------------------------
# SVC(kernel="linear") finds the maximum-margin linear hyperplane separating classes
model = SVC(kernel="linear")

# Fit the SVM hyperplane using support vectors from the training split
model.fit(X_train, y_train)


# ---------------------------------------------------------
# Evaluation on Held-Out Test Split
# ---------------------------------------------------------
# Predict class labels on unseen test examples
predictions = model.predict(X_test)

conf_matrix = confusion_matrix(y_test, predictions)
accuracy = accuracy_score(y_test, predictions)

print(f"Actual     : {y_test}")
print(f"Predictions: {predictions}")
print(f"Accuracy   : {accuracy}")
print("Confusion Matrix:")
print(conf_matrix)


# ---------------------------------------------------------
# Inference on Unseen Data
# ---------------------------------------------------------
# Classify a new student [6 study hours, 8 sleep hours]
new_student = np.array([[6, 8]])
new_prediction = model.predict(new_student)

print(f"New student prediction for [6, 8]: {new_prediction}")
