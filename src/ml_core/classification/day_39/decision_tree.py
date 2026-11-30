import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text

# ---------------------------------------------------------
# Training Data (Feature & Binary Target Labels)
# ---------------------------------------------------------
# Input feature: hours studied per student (shape: [12, 1])
X = np.array([
    [1],
    [2],
    [3],
    [3.5],
    [4],
    [5],
    [6],
    [7],
    [7.5],
    [8],
    [9],
    [10]
], dtype=float)

# Target labels: 0 = Fail, 1 = Pass
y = np.array([
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1
])


# ---------------------------------------------------------
# Model Initialization & Training
# ---------------------------------------------------------
# Restrict max_depth=1 (a decision stump) to learn a single clean split threshold
model = DecisionTreeClassifier(
    max_depth=1,
    random_state=42
)

# Fit the decision tree to find the optimal split minimizing Gini impurity
model.fit(X, y)


# ---------------------------------------------------------
# Model Interpretability (Export Learned Decision Rules)
# ---------------------------------------------------------
# Extract human-readable if/else rules from the trained tree
tree_rules = export_text(
    model,
    feature_names=["hours_studied"]
)

print("Learned Decision Tree Rules:")
print(tree_rules)


# ---------------------------------------------------------
# Inference on Unseen Data
# ---------------------------------------------------------
# New student study-hour records to classify
new_students = np.array([
    [2.5],
    [4.5],
    [6.5]
])

prediction = model.predict(new_students)
print(f"New students predictions: {prediction}")
