<div align="center">

# Machine Learning → Deep Learning → AI Engineering

### A Practical, Code-First Machine Learning & AI Engineering Lab

Building end-to-end mastery in machine learning, deep learning, and production AI engineering by implementing core algorithms from scratch in **Python** and **NumPy**, transitioning to industry-standard libraries like **Scikit-Learn** and **PyTorch**, and serving models with **FastAPI**.

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific_Computing-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-11557c?style=for-the-badge)](https://matplotlib.org/)
[![Learning](https://img.shields.io/badge/Status-Day_49_Completed-2ea44f?style=for-the-badge)](https://github.com/asadsajjadcodes-maker/ml-local-ai-automation-lab)

[Repository](https://github.com/asadsajjadcodes-maker/ml-local-ai-automation-lab) · [My GitHub Profile](https://github.com/asadsajjadcodes-maker)

</div>

---

## 📖 About This Repository

This repository documents my step-by-step engineering progression from foundational machine learning mathematics to deep learning architectures and production AI systems. Every concept is built from first principles before adopting high-level abstractions, ensuring deep mathematical and practical intuition.

- **Phase 1 Target Deadline:** January 20, 2027
- **Long-Term Roadmap:** 2-Year Advanced AI Engineering Mastery Track (through January 2029)

---

## 📈 Progress at a Glance

**Completed: 49 Learning Days (Up to Day 49)** · **Current Stage: Gaussian Mixture Models**

| Day | Topic | Core Implementation & Concepts Practised | Implementation | Status |
|---:|---|---|:---:|:---:|
| **01** | Weights and Predictions | Map input features to target predictions using a linear weight and compute total absolute error | [`weights_and_predictions.py`](src/ml_core/foundations/day_01/weights_and_predictions.py) | ✅ |
| **02** | Learning and Weight Updates | Iteratively refine a model weight using prediction error and a controlled learning rate | [`learning_weight.py`](src/ml_core/foundations/day_02/learning_weight.py) | ✅ |
| **03** | Error, Squared Error, and MSE | Quantify model performance by computing residuals, squared errors, and Mean Squared Error (MSE) | [`loss.py`](src/ml_core/foundations/day_03/loss.py) | ✅ |
| **04** | Gradient Descent | Derive analytical gradients of squared loss and update parameters opposite to the gradient slope | [`gradient_descent.py`](src/ml_core/foundations/day_04/gradient_descent.py) | ✅ |
| **05** | Multiple Training Examples | Aggregate and average losses and gradients across a full batch of training examples | [`multiple_examples.py`](src/ml_core/foundations/day_05/multiple_examples.py) | ✅ |
| **06** | Linear Regression Training | Train a full univariate linear regression model ($y = wx + b$) over 3,500 epochs and run inference | [`linear_regression.py`](src/ml_core/foundations/day_06/linear_regression.py) | ✅ |
| **07** | NumPy Foundations | Replace Python loops with vectorized NumPy array broadcasting for forward pass and MSE calculation | [`numpy_basics.py`](src/ml_core/foundations/day_07/numpy_basics.py) | ✅ |
| **08** | Multiple Features and Dot Products | Combine multiple input features into 2D matrices and compute vectorized predictions via `np.dot` | [`multiple_features.py`](src/ml_core/foundations/day_08/multiple_features.py) | ✅ |
| **09** | Training a Multi-Feature Model | Optimize multiple feature weights and bias simultaneously using matrix transpose gradient descent | [`multi_feature_training.py`](src/ml_core/foundations/day_09/multi_feature_training.py) | ✅ |
| **10** | Feature Scaling | Apply column-wise Min-Max normalization to multi-scale features for stable gradient convergence | [`feature_scaling.py`](src/ml_core/foundations/day_10/feature_scaling.py) | ✅ |
| **11** | Train/Test Split | Shuffle datasets deterministically (`seed=42`), partition 80/20 train/test splits, and evaluate generalization | [`train_test_split.py`](src/ml_core/foundations/day_11/train_test_split.py) | ✅ |
| **12** | Overfitting vs. Underfitting | Build diagnostic heuristics comparing training MSE and testing MSE to detect high bias or high variance | [`overfitting.py`](src/ml_core/foundations/day_12/overfitting.py) | ✅ |
| **13** | Validation and Model Selection | Compare candidate models systematically and select the optimal architecture via lowest validation MSE | [`model_selection.py`](src/ml_core/foundations/day_13/model_selection.py) | ✅ |
| **14** | Data Leakage and Scaling Safely | Prevent data leakage by fitting Min-Max scalers strictly on the 70% training split before transforming val/test sets | [`leakage_and_scaling.py`](src/ml_core/foundations/day_14/leakage_and_scaling.py) | ✅ |
| **15** | Complete ML Workflow (Train/Val/Test) | End-to-end pipeline: shuffle, split (70/15/15), zero-safe scaling, multi-model selection, and held-out test evaluation | [`complete_ml_workflow.py`](src/ml_core/foundations/day_15/complete_ml_workflow.py) | ✅ |
| **16** | Model Evaluation: MSE, MAE, and RMSE | Implement MAE, MSE, and RMSE from scratch in NumPy and analyze metric sensitivity to extreme outliers | [`mae_mse_rmse.py`](src/ml_core/foundations/day_16/mae_mse_rmse.py) | ✅ |
| **17** | Debugging Gradient Descent & Target Scaling | Normalize both input features ($X$) and target values ($y$) without leakage, select models, and invert scaling for dollar-denominated predictions | [`debugging_gradient_descent.py`](src/ml_core/foundations/day_17/debugging_gradient_descent.py) | ✅ |
| **18** | Regression Metrics with Scikit-Learn | Benchmark regression predictions and outlier impact using `scikit-learn`'s `mean_absolute_error`, `mean_squared_error`, and `root_mean_squared_error` | [`regression_metrics.py`](src/ml_core/foundations/day_18/regression_metrics.py) | ✅ |
| **19** | Residual and Error Analysis | Compute individual residuals ($y - \hat{y}$), analyze directional bias with mean residual & evaluation metrics (MAE, MSE, RMSE), and plot residual patterns via Matplotlib | [`residual_analysis.py`](src/ml_core/foundations/day_19/residual_analysis.py) | ✅ |
| **20** | Feature Engineering | Construct domain-specific ratios, polynomial transformations, and feature interactions; combine matrices via `np.column_stack` | [`feature_engineering.py`](src/ml_core/foundations/day_20/feature_engineering.py) | ✅ |
| **21** | Categorical Features & One-Hot Encoding | Separate numeric and categorical columns, encode multi-column categories with Scikit-Learn's `OneHotEncoder` (`handle_unknown="ignore"`, `sparse_output=False`), and assemble the unified feature matrix via `np.column_stack` | [`one_hot_encoding.py`](src/ml_core/foundations/day_21/one_hot_encoding.py) | ✅ |
| **22** | Handling Missing Values & Imputation | Detect missing values with `np.isnan`, prevent data leakage by fitting `SimpleImputer` (median strategy) strictly on training data, and transform test sets consistently | [`missing_values.py`](src/ml_core/foundations/day_22/missing_values.py) | ✅ |
| **23** | End-to-End Preprocessing Pipelines | Build modular `Pipeline` workflows with `ColumnTransformer` (numeric imputation & standard scaling, categorical imputation & one-hot encoding), fit strictly on training data, and train `LinearRegression` | [`preprocessing_pipeline.py`](src/ml_core/foundations/day_23/preprocessing_pipeline.py) | ✅ |
| **24** | Linear Regression with Scikit-Learn | Train Scikit-Learn's `LinearRegression` on train/test splits, inspect learned parameters (`coef_`, `intercept_`), evaluate test performance via MAE & MSE, and predict on unseen inputs | [`linear_regression_sklearn.py`](src/ml_core/foundations/day_24/linear_regression_sklearn.py) | ✅ |
| **25** | Multiple Linear Regression with Scikit-Learn | Train a multivariate `LinearRegression` model on multi-feature data (size, bedrooms, age), inspect weight vectors (`coef_`) and bias (`intercept_`), evaluate generalization via MAE & MSE, and predict on unseen multivariate samples | [`multiple_linear_regression.py`](src/ml_core/foundations/day_25/multiple_linear_regression.py) | ✅ |
| **26** | Polynomial Features & Non-Linear Regression | Transform single features into higher-order polynomial spaces via `PolynomialFeatures` to capture non-linear quadratic relationships, train `LinearRegression`, and evaluate predictions | [`polynomial_regression.py`](src/ml_core/foundations/day_26/polynomial_regression.py) | ✅ |
| **27** | Model Complexity & Bias-Variance Trade-Off | Evaluate polynomial models across degrees ($d \in [1, 20]$), benchmark train vs. test MSE, and visualize underfitting vs. overfitting prediction curves via Matplotlib | [`model_complexity.py`](src/ml_core/foundations/day_27/model_complexity.py) | ✅ |
| **28** | Regularization: Ridge vs. Lasso | Compare unregularized `LinearRegression`, L2 `Ridge` (weight shrinkage), and L1 `Lasso` (sparsity & feature selection) on multi-feature noisy data using scaled pipelines | [`ridge_lasso.py`](src/ml_core/foundations/day_28/ridge_lasso.py) | ✅ |
| **29** | K-Fold Cross-Validation & Model Selection | Evaluate models using 5-Fold Cross-Validation (`cross_val_score`) in leak-free pipelines, quantify stability via fold variance ($\sigma$), select the optimal hyperparameter, and evaluate on held-out test data | [`cross_validation.py`](src/ml_core/foundations/day_29/cross_validation.py) | ✅ |
| **30** | Hyperparameter Tuning with GridSearchCV | Automate hyperparameter search over $\alpha$ values for Ridge and Lasso using 10-fold `GridSearchCV` inside `StandardScaler` pipelines, compare CV scores, and evaluate on held-out test data | [`hyperparameter_tuning.py`](src/ml_core/foundations/day_30/hyperparameter_tuning.py) | ✅ |
| **31** | End-to-End House Price Prediction Project | Build a complete regression workflow handling missing values, mixed numeric/categorical features (`ColumnTransformer`, `SimpleImputer`, `OneHotEncoder`), `GridSearchCV` Ridge tuning, `DummyRegressor` baseline comparison, residual analysis, and unseen category inference | [`house_price_project.py`](src/ml_core/foundations/day_31/house_price_project.py) | ✅ |
| **32** | Introduction to Classification (Decision Trees) | Train a binary `DecisionTreeClassifier` on multi-feature student data (`hours studied`, `hours slept`) to predict discrete class labels (`0 = Fail`, `1 = Pass`) | [`first_classifier.py`](src/ml_core/classification/day_32/first_classifier.py) | ✅ |
| **33** | Logistic Regression & Class Probabilities | Train a binary `LogisticRegression` model, inspect predicted class probabilities (`predict_proba`) alongside discrete class labels (`predict`), and evaluate confidence | [`logistic_regression.py`](src/ml_core/classification/day_33/logistic_regression.py) | ✅ |
| **34** | Classification Metrics & Evaluation | Evaluate binary classification performance using Confusion Matrix, Accuracy, Precision, Recall, F1 Score, and detailed `classification_report` | [`classification_metrics.py`](src/ml_core/classification/day_34/classification_metrics.py) | ✅ |
| **35** | Binary Classifier from Scratch | Implement binary logistic classification from scratch in pure NumPy: Sigmoid activation, gradient descent parameter optimization, Binary Cross-Entropy loss, and unseen sample inference | [`binary_classifier_from_scratch.py`](src/ml_core/classification/day_35/binary_classifier_from_scratch.py) | ✅ |
| **36** | Zero-Safe Classification Metrics | Evaluate NumPy-based binary predictions using Confusion Matrix, Accuracy, Precision, Recall, and F1 Score with `zero_division=0` safety handling | [`classification_metrics.py`](src/ml_core/classification/day_36/classification_metrics.py) | ✅ |
| **37** | Confusion Matrix Decomposition & Manual Metrics | Extract confusion matrix quadrants (TN, FP, FN, TP) and manually derive Accuracy, Precision, Recall, and F1 Score from matrix elements | [`confusion_matrix.py`](src/ml_core/classification/day_37/confusion_matrix.py) | ✅ |
| **38** | ROC Curve & AUC Score | Compute classification thresholds, False Positive Rate (FPR), True Positive Rate (TPR), and Area Under the ROC Curve (AUC) with Scikit-Learn, and visualize trade-offs via Matplotlib | [`roc_auc.py`](src/ml_core/classification/day_38/roc_auc.py) | ✅ |
| **39** | Decision Tree Rules & Interpretability | Train a depth-constrained `DecisionTreeClassifier` (`max_depth=1`), extract human-readable decision threshold rules via `export_text`, and run inference on unseen data | [`decision_tree.py`](src/ml_core/classification/day_39/decision_tree.py) | ✅ |
| **40** | Random Forest Ensemble Classification | Split multi-feature student data with `stratify=y`, train a 100-tree `RandomForestClassifier` ensemble, evaluate accuracy and confusion matrix on held-out samples, and predict on unseen inputs | [`random_forest.py`](src/ml_core/classification/day_40/random_forest.py) | ✅ |
| **41** | K-Nearest Neighbors (KNN) & Feature Scaling Pipeline | Build a leak-free `make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3))` on stratified splits, evaluate test accuracy and confusion matrix, and classify unseen student data | [`knn_classifier.py`](src/ml_core/classification/day_41/knn_classifier.py) | ✅ |
| **42** | Support Vector Machine (Linear SVM) | Train a linear-kernel Support Vector Classifier (`SVC(kernel="linear")`) on stratified splits, evaluate accuracy and confusion matrix on held-out test samples, and predict on unseen inputs | [`svm_classifier.py`](src/ml_core/classification/day_42/svm_classifier.py) | ✅ |
| **43** | Gaussian Naive Bayes Classification | Train a `GaussianNB` probabilistic classifier on stratified splits, evaluate test accuracy and confusion matrix, and inspect posterior class probabilities (`predict_proba`) on unseen inputs | [`naive_bayes.py`](src/ml_core/classification/day_43/naive_bayes.py) | ✅ |
| **44** | K-Means Customer Segmentation | Scale monthly spending and visit data, train a 3-cluster `KMeans` model, inspect cluster assignments and centroids, and visualize customer segments | [`kmeans.py`](src/ml_core/clustering/day_44/kmeans.py) | ✅ |
| **45** | Principal Component Analysis (PCA) | Scale the Wine dataset features, reduce 13 dimensions to 2 principal components, inspect explained variance, and visualize the reduced data | [`pca.py`](src/ml_core/dimensionality_reduction/day_45/pca.py) | ✅ |
| **46** | Hierarchical Customer Clustering | Standardize spending and visit features, build a Ward-linkage hierarchy, visualize the dendrogram, and assign customers to three clusters | [`hierarchical_clustering.py`](src/ml_core/clustering/day_46/hierarchical_clustering.py) | ✅ |
| **47** | DBSCAN Density-Based Clustering | Generate non-linear `make_moons` data, standardize features, train a `DBSCAN` model (`eps`, `min_samples`), count clusters and noise points (label `-1`), and visualize the discovered clusters | [`dbscan.py`](src/ml_core/clustering/day_47/dbscan.py) | ✅ |
| **48** | Evaluating Clustering | Generate 4 blobs with `make_blobs`, cluster them with `KMeans`, measure quality with the silhouette score, and visualize the groups | [`cluster_evaluation.py`](src/ml_core/clustering/day_48/cluster_evaluation.py) | ✅ |
| **49** | Gaussian Mixture Models (GMM) | Generate 3 overlapping blobs with `make_blobs`, group them with `GaussianMixture`, inspect each point's group probabilities (`predict_proba`), find the least certain point, and visualize the groups | [`gaussian_mixture.py`](src/ml_core/clustering/day_49/gaussian_mixture.py) | ✅ |

---

## 🗂️ Repository Structure

```text
ml-local-ai-automation-lab/
├── src/
│   └── ml_core/
│       ├── foundations/
│       │   ├── day_01/   # Linear predictions & absolute loss
│       │   ├── day_02/   # Iterative weight learning
│       │   ├── day_03/   # Squared error & Mean Squared Error (MSE)
│       │   ├── day_04/   # Single-feature Gradient Descent
│       │   ├── day_05/   # Batch Gradient Descent across multiple examples
│       │   ├── day_06/   # Full Linear Regression (weight + bias) & inference
│       │   ├── day_07/   # Vectorized operations with NumPy arrays
│       │   ├── day_08/   # Multivariate features & matrix dot products
│       │   ├── day_09/   # Multi-feature Linear Regression training
│       │   ├── day_10/   # Min-Max feature normalization
│       │   ├── day_11/   # Reproducible shuffling & Train/Test evaluation
│       │   ├── day_12/   # Diagnosing Overfitting vs. Underfitting
│       │   ├── day_13/   # Validation-driven model selection
│       │   ├── day_14/   # Leakage-free preprocessing pipelines
│       │   ├── day_15/   # End-to-end Train/Val/Test ML workflow
│       │   ├── day_16/   # MAE, MSE & RMSE from scratch + outlier analysis
│       │   ├── day_17/   # Target scaling, gradient debugging & inverse transforms
│       │   ├── day_18/   # Standardized regression metrics with Scikit-Learn
│       │   ├── day_19/   # Residual and error analysis with Matplotlib diagnostics
│       │   ├── day_20/   # Feature engineering: ratios, polynomial & interaction terms
│       │   ├── day_21/   # Categorical encoding with OneHotEncoder & matrix assembly
│       │   ├── day_22/   # Missing data handling & imputation with SimpleImputer
│       │   ├── day_23/   # Full preprocessing pipelines with ColumnTransformer & Pipeline
│       │   ├── day_24/   # Scikit-Learn Linear Regression: fitting, coef_/intercept_ & inference
│       │   ├── day_25/   # Multivariate Linear Regression: multi-feature fitting, weights vector & inference
│       │   ├── day_26/   # Polynomial regression: non-linear feature transformation & evaluation
│       │   ├── day_27/   # Model complexity: polynomial degrees, bias-variance trade-off & Matplotlib visualization
│       │   ├── day_28/   # Regularization: Ridge (L2 shrinkage) vs. Lasso (L1 sparsity & feature selection)
│       │   ├── day_29/   # K-Fold Cross-Validation: leak-free pipeline evaluation, fold variance & model selection
│       │   ├── day_30/   # Hyperparameter tuning: GridSearchCV over Ridge & Lasso alpha values
│       │   └── day_31/   # End-to-end House Price Project: preprocessing pipeline, GridSearchCV, baseline & inference
│       ├── classification/
│       │   ├── day_32/   # Binary classification with DecisionTreeClassifier
│       │   ├── day_33/   # Logistic Regression: class probabilities (predict_proba) & binary classification
│       │   ├── day_34/   # Classification metrics: Confusion Matrix, Accuracy, Precision, Recall, F1 & report
│       │   ├── day_35/   # Binary classifier from scratch: Sigmoid, BCE loss, gradient descent & inference
│       │   ├── day_36/   # Zero-safe classification metrics with NumPy arrays & zero_division=0 handling
│       │   ├── day_37/   # Confusion matrix decomposition: TN, FP, FN, TP extraction & manual metrics derivation
│       │   ├── day_38/   # ROC curve, AUC score calculation & threshold trade-off visualization
│       │   ├── day_39/   # Decision tree rules: max_depth=1 stump, export_text interpretability & inference
│       │   ├── day_40/   # Random Forest ensemble: stratified split, 100 trees, evaluation & inference
│       │   ├── day_41/   # K-Nearest Neighbors: StandardScaler pipeline, k=3 classification & inference
│       │   ├── day_42/   # Support Vector Machine: linear-kernel SVC, evaluation & inference
│       │   └── day_43/   # Gaussian Naive Bayes: GaussianNB classification, predict_proba & evaluation
│       ├── clustering/
│       │   ├── day_44/   # K-Means customer segmentation with scaled features, centroids & visualization
│       │   ├── day_46/   # Hierarchical clustering with Ward linkage, dendrogram & customer visualization
│       │   ├── day_47/   # DBSCAN: density-based clustering on moon-shaped data, noise detection & visualization
│       │   ├── day_48/   # Clustering evaluation: K-Means on blobs with silhouette score & visualization
│       │   └── day_49/   # Gaussian Mixture Model: overlapping blobs, group probabilities & visualization
│       └── dimensionality_reduction/
│           └── day_45/   # PCA: feature scaling, 2-component reduction & variance visualization
├── .gitattributes
├── .gitignore
└── README.md
```

---

## 🧠 8-Step Engineering Discipline

For every concept introduced in this lab, I follow a structured 8-step engineering workflow:

1. **Quest Briefing** — Understand why the concept matters in real-world production AI systems.
2. **Simple Explanation** — Build first-principles intuition before touching formulas.
3. **Manual Calculation** — Work through the mathematics by hand with small, concrete numbers.
4. **Guided Coding** — Design clean, readable implementations with clear variable semantics.
5. **Independent Challenge** — Implement, experiment, debug edge cases, and verify outputs.
6. **Boss Battle** — Stress-test conceptual and practical mastery on unseen problems.
7. **GitHub Quest** — Run verification checks, document insights, and commit cleanly.
8. **Progression** — Review and reinforce foundations before advancing to the next milestone.

---

## 🚀 Getting Started

### Prerequisites

- **Python 3.12+**
- **NumPy**, **Pandas**, **Scikit-Learn**, & **Matplotlib**

```bash
pip install numpy pandas scikit-learn matplotlib
```

### Running Any Daily Experiment

Navigate to the repository root and execute any script directly:

```bash
python src/ml_core/classification/day_32/first_classifier.py
python src/ml_core/classification/day_33/logistic_regression.py
python src/ml_core/classification/day_34/classification_metrics.py
python src/ml_core/classification/day_35/binary_classifier_from_scratch.py
python src/ml_core/classification/day_36/classification_metrics.py
python src/ml_core/classification/day_37/confusion_matrix.py
python src/ml_core/classification/day_38/roc_auc.py
python src/ml_core/classification/day_39/decision_tree.py
python src/ml_core/classification/day_40/random_forest.py
python src/ml_core/classification/day_41/knn_classifier.py
python src/ml_core/classification/day_42/svm_classifier.py
python src/ml_core/classification/day_43/naive_bayes.py
python src/ml_core/clustering/day_44/kmeans.py
python src/ml_core/dimensionality_reduction/day_45/pca.py
python src/ml_core/clustering/day_46/hierarchical_clustering.py
python src/ml_core/clustering/day_47/dbscan.py
python src/ml_core/clustering/day_48/cluster_evaluation.py
python src/ml_core/clustering/day_49/gaussian_mixture.py
```

---

<div align="center">

**Progress: 49 Learning Days Completed**
*Learn the concept. Implement it. Test it. Understand why it works.*

</div>
