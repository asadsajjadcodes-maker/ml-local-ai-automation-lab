import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve,
    roc_auc_score
)

# ---------------------------------------------------------
# Ground Truth & Predicted Probabilities
# ---------------------------------------------------------
# Actual class labels (0 = Negative, 1 = Positive)
y_true = np.array([
    0, 0, 0, 0, 1, 1, 1, 1
])

# Predicted probabilities for the positive class (class 1)
# Derived from model inference (e.g., LogisticRegression.predict_proba)
probabilities = np.array([
    0.10, 0.20, 0.35, 0.60, 0.45, 0.70, 0.80, 0.91
])


# ---------------------------------------------------------
# ROC Curve (FPR, TPR, Thresholds)
# ---------------------------------------------------------
# roc_curve evaluates classification thresholds across all unique probability scores:
# - FPR (False Positive Rate) = FP / (FP + TN) -> Fall-out
# - TPR (True Positive Rate)  = TP / (TP + FN) -> Sensitivity / Recall
# Note: scikit-learn prepends `inf` to thresholds to anchor the curve at (0, 0)
fpr, tpr, thresholds = roc_curve(
    y_true,
    probabilities
)


# ---------------------------------------------------------
# Area Under the ROC Curve (AUC)
# ---------------------------------------------------------
# Measures overall discriminatory power regardless of the chosen classification threshold:
# - AUC = 1.0 : Perfect classifier
# - AUC = 0.5 : Random guess classifier
# - AUC < 0.5 : Worse than random (inverted predictions)
auc = roc_auc_score(
    y_true,
    probabilities
)

print(f"FPR        : {fpr}")
print(f"TPR        : {tpr}")
print(f"Thresholds : {thresholds}")
print(f"AUC Score  : {auc:.4f}")


# ---------------------------------------------------------
# Plot ROC Curve
# ---------------------------------------------------------
plt.figure(figsize=(7, 5))

# Model ROC curve
plt.plot(
    fpr,
    tpr,
    color="darkorange",
    lw=2,
    label=f"ROC curve (AUC = {auc:.4f})"
)

# Random classifier reference line (diagonal baseline)
plt.plot(
    [0, 1],
    [0, 1],
    color="navy",
    linestyle="--",
    label="Random classifier (AUC = 0.50)"
)

# Proper bounding and labeling
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel("False Positive Rate (FPR)")
plt.ylabel("True Positive Rate (TPR)")
plt.title("Receiver Operating Characteristic (ROC) Curve")
plt.legend(loc="lower right")
plt.grid(True, linestyle=":", alpha=0.6)
plt.show()
