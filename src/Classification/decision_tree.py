
import pandas as pd
from sklearn.inspection import permutation_importance
from pathlib import Path
from scipy import sparse
from scipy.stats import randint

from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    cross_val_score
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import FunctionTransformer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from PreProcessing import make_preprocessor


# ==========================================
# 1. Load Dataset
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_PATH = BASE_DIR / "data" / "H2.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)


# ==========================================
# 2. Data Preparation
# ==========================================

col_drop = [
    "IsCanceled",
    "Hotel",
    "ReservationStatus",
    "ReservationStatusDate",
    "Agent",
    "Country",
    "Company",
    "ADR",
    "ArrivalDateYear"
]

features = df.drop(columns=col_drop, errors="ignore")
target = df["IsCanceled"]

numerical_columns = features.select_dtypes(
    include="number"
).columns.tolist()

categorical_columns = features.select_dtypes(
    exclude="number"
).columns.tolist()

print("\nFeatures shape:", features.shape)
print("Target shape:", target.shape)
print("Numerical columns:", len(numerical_columns))
print("Categorical columns:", len(categorical_columns))


# ==========================================
# 3. Train-Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    features,
    target,
    test_size=0.2,
    random_state=42,
    stratify=target
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)


# ==========================================
# 4. Handle Sparse Matrix for PCA
# ==========================================

def convert_to_dense(X):
    if sparse.issparse(X):
        return X.toarray()
    return X


# ==========================================
# 5. Create Decision Tree Pipeline
# ==========================================

def create_decision_tree_pipeline(use_pca=False):

    steps = [
        (
            "preprocessor",
            make_preprocessor(
                numerical_columns,
                categorical_columns
            )
        )
    ]

    if use_pca:
        steps.extend([
            (
                "to_dense",
                FunctionTransformer(convert_to_dense)
            ),
            (
                "pca",
                PCA(
                    n_components=0.95,
                    random_state=42
                )
            )
        ])

    steps.append(
        (
            "classifier",
            DecisionTreeClassifier(random_state=42)
        )
    )

    return Pipeline(steps)


# ==========================================
# 6. Create Both Models
# ==========================================

decision_tree = create_decision_tree_pipeline(
    use_pca=False
)

decision_tree_pca = create_decision_tree_pipeline(
    use_pca=True
)


# ==========================================
# 7. Train Baseline Decision Tree
# ==========================================

print("\nTraining Decision Tree without PCA...")

decision_tree.fit(X_train, y_train)

print("Baseline training completed!")


# ==========================================
# 8. Train Decision Tree with PCA
# ==========================================

print("\nTraining Decision Tree with PCA...")

decision_tree_pca.fit(X_train, y_train)

print("PCA training completed!")


# ==========================================
# 9. Evaluation Function
# ==========================================

def evaluate_model(model, X_test, y_test, model_name):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n" + "=" * 45)
    print(model_name)
    print("=" * 45)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1 Score:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_prob))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


# ==========================================
# 10. Evaluate Baseline Decision Tree
# ==========================================

evaluate_model(
    decision_tree,
    X_test,
    y_test,
    "Decision Tree without PCA"
)


# ==========================================
# 11. Evaluate Decision Tree with PCA
# ==========================================

evaluate_model(
    decision_tree_pca,
    X_test,
    y_test,
    "Decision Tree with PCA"
)


# ==========================================
# 12. Baseline Overfitting Analysis
# ==========================================

print("\n========== Baseline Overfitting Analysis ==========")

train_accuracy = decision_tree.score(X_train, y_train)
test_accuracy = decision_tree.score(X_test, y_test)

tree = decision_tree.named_steps["classifier"]

print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)
print("Tree Depth:", tree.get_depth())
print("Number of Leaves:", tree.get_n_leaves())


# ==========================================
# 13. Hyperparameter Search Space
# ==========================================

param_distributions = {
    "classifier__criterion": [
        "gini",
        "entropy",
        "log_loss"
    ],

    "classifier__max_depth": [
        5, 10, 15, 20, 25, 30, None
    ],

    "classifier__min_samples_split": randint(2, 50),

    "classifier__min_samples_leaf": randint(1, 30),

    "classifier__max_features": [
        None,
        "sqrt",
        "log2"
    ]
}


# ==========================================
# 14. RandomizedSearchCV
# ==========================================

random_search = RandomizedSearchCV(
    estimator=decision_tree,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="f1",
    cv=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

print("\nStarting Hyperparameter Tuning...")

random_search.fit(X_train, y_train)

print("\nHyperparameter Tuning completed!")

print("\nBest Parameters:")
print(random_search.best_params_)

print("\nBest Cross-Validation F1 Score:")
print(random_search.best_score_)


# ==========================================
# 15. Evaluate Tuned Decision Tree
# ==========================================

best_tree = random_search.best_estimator_

evaluate_model(
    best_tree,
    X_test,
    y_test,
    "Tuned Decision Tree"
)


# ==========================================
# 16. Tuned Model Overfitting Analysis
# ==========================================

print("\n========== Tuned Model Overfitting Analysis ==========")

print("Training Accuracy:", best_tree.score(X_train, y_train))
print("Testing Accuracy:", best_tree.score(X_test, y_test))

tuned_tree = best_tree.named_steps["classifier"]

print("Tree Depth:", tuned_tree.get_depth())
print("Number of Leaves:", tuned_tree.get_n_leaves())


# ==========================================
# 17. Baseline Cross Validation
# ==========================================

print("\nStarting Baseline Cross Validation...")

baseline_cv_scores = cross_val_score(
    decision_tree,
    X_train,
    y_train,
    scoring="f1",
    cv=5,
    n_jobs=-1
)

print("\nBaseline Cross Validation F1:")
print("Scores:", baseline_cv_scores)
print("Mean:", baseline_cv_scores.mean())
print("Standard Deviation:", baseline_cv_scores.std())


# ==========================================
# 18. Compare Cross Validation Results
# ==========================================

print("\n========== Cross Validation Comparison ==========")

print("Baseline CV F1:", baseline_cv_scores.mean())

print("Tuned CV F1:", random_search.best_score_)

print(
    "CV F1 Improvement:",
    random_search.best_score_ - baseline_cv_scores.mean()
)

# ==========================================
# Feature Importance Analysis
# ==========================================

best_tree_model = best_tree.named_steps["classifier"]

feature_names = best_tree.named_steps["preprocessor"].get_feature_names_out()

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": best_tree_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== Top 15 Important Features ==========")
print(importance_df.head(15).to_string(index=False))



perm_result = permutation_importance(
    best_tree,
    X_test,
    y_test,
    n_repeats=5,
    random_state=42,
    scoring="f1",
    n_jobs=-1
)

permutation_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": perm_result.importances_mean
})

permutation_df = permutation_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n========== Permutation Importance ==========")
print(permutation_df.head(15).to_string(index=False))



